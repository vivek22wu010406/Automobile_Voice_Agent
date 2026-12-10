"""Full-duplex real-time voice session controller coordinating streaming STT, barge-in, Claude, and Cartesia TTS."""

import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any

from backend.agent.orchestrator import AgentOrchestrator, TurnInterruptionTracker
from backend.config.logging_utils import mask_sensitive_text
from backend.config.settings import Settings
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.sarvam_client import STTStreamEvent, SarvamSTTClient, SarvamStreamingSession
from backend.services.session_manager import BaseSessionManager
from backend.services.voice_pipeline import status_for_exception

logger = logging.getLogger(__name__)

_TRAILING_CONTINUATION_WORDS = frozenset(
    {
        "and",
        "or",
        "with",
        "under",
        "below",
        "above",
        "for",
        "in",
        "about",
        "like",
        "actually",
        "wait",
        "sorry",
        "no",
        "between",
        "around",
    }
)

_STREAM_DONE = object()


def _ends_with_continuation(text: str) -> bool:
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if not words:
        return False
    # Very short 1-word fragments like "actually" or trailing prepositions get a slightly longer coalesce window.
    return words[-1] in _TRAILING_CONTINUATION_WORDS


@dataclass
class ActiveTurnHandle:
    """State for one currently executing assistant turn."""

    turn_id: int
    user_text: str
    eou_started: float
    tracker: TurnInterruptionTracker = field(default_factory=TurnInterruptionTracker)
    task: asyncio.Task[None] | None = None
    first_audio_sent: bool = False
    completed: bool = False
    cancelled: bool = False


class DuplexVoiceSession:
    """Manages one full-duplex customer WebSocket conversation session.

    Responsibilities:
    - Forwards continuous 16-bit PCM frames to a persistent/auto-reconnecting Sarvam streaming STT session.
    - Streams live partial and final transcripts back to the browser.
    - Coalesces split speech segments and merges unspoken superseded utterances when customers self-correct.
    - Enforces `turn_id` epoch fencing so stale LLM sentences or TTS chunks can never leak after barge-in.
    - Cancels in-flight Claude and Cartesia tasks immediately on browser VAD barge-in or verbal interruption.
    - Emits separate EOU-referenced latency telemetry (`eou_to_first_audio_ms`, etc.).
    """

    def __init__(
        self,
        *,
        settings: Settings,
        session_manager: BaseSessionManager,
        sarvam_client: SarvamSTTClient,
        orchestrator: AgentOrchestrator,
        cartesia_client: CartesiaTTSClient,
        send_event: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str | None = None,
        language_code: str = "auto",
        input_sample_rate: int = 16000,
        output_sample_rate: int | None = None,
        voice_id: str | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = session_manager
        self._sarvam = sarvam_client
        self._orchestrator = orchestrator
        self._tts = cartesia_client
        self._send_raw = send_event

        self._session_id: str | None = session_id.strip() if session_id and session_id.strip() else None
        self._language_code = language_code or "auto"
        self._detected_language: str | None = None
        self._input_sample_rate = input_sample_rate if input_sample_rate in (8000, 16000) else 16000
        self._output_sample_rate = output_sample_rate or settings.cartesia_sample_rate
        self._voice_id = voice_id
        self._max_tts_concurrency = max(1, settings.tts_max_concurrent_sentences)

        self._send_lock = asyncio.Lock()
        self._closed = False

        # Turn & barge-in state
        self._current_turn_id = 0
        self._active_turn: ActiveTurnHandle | None = None

        # Incremental STT & utterance coalescing state
        self._speech_active = False
        self._last_eou_perf: float | None = None
        self._last_eou_stt_ms: float = 0.0
        self._coalesce_segments: list[str] = []
        self._unspoken_prefix: str = ""
        self._coalesce_task: asyncio.Task[None] | None = None

        # Outbound PCM queue to Sarvam streaming session
        self._pcm_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=400)
        self._stt_session: SarvamStreamingSession | None = None
        self._stt_ready = asyncio.Event()
        self._stt_mode: str = "realtime"
        self._stt_worker_task: asyncio.Task[None] | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def current_turn_id(self) -> int:
        return self._current_turn_id

    async def start(self) -> None:
        """Ensure conversation session exists and start background Sarvam streaming worker."""
        session, _lock = await self._sessions.get_or_create_session(self._session_id)
        self._session_id = session.session_id

        if self._settings.has_sarvam_key():
            self._stt_worker_task = asyncio.create_task(self._run_stt_supervisor())
            try:
                await asyncio.wait_for(self._stt_ready.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("[DUPLEX_STT] initial STT handshake still connecting; continuing asynchronously")
        else:
            self._stt_mode = "unconfigured"

        await self._emit(
            {
                "type": "session_ready",
                "session_id": self._session_id,
                "stt_mode": self._stt_mode,
                "input_sample_rate": self._input_sample_rate,
                "output_sample_rate": self._output_sample_rate,
            }
        )

    async def close(self) -> None:
        """Cleanly cancel all active tasks and close the STT stream."""
        if self._closed:
            return
        self._closed = True

        if self._coalesce_task and not self._coalesce_task.done():
            self._coalesce_task.cancel()

        await self.handle_barge_in(reason="session_closed")

        try:
            self._pcm_q.put_nowait(None)
        except asyncio.QueueFull:
            pass

        if self._stt_worker_task and not self._stt_worker_task.done():
            self._stt_worker_task.cancel()
            await asyncio.gather(self._stt_worker_task, return_exceptions=True)

    async def feed_pcm(self, pcm_bytes: bytes) -> None:
        """Enqueue a raw 16-bit PCM frame from the browser AudioWorklet."""
        if self._closed or not pcm_bytes:
            return
        if self._pcm_q.full():
            try:
                _ = self._pcm_q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await self._pcm_q.put(pcm_bytes)

    async def flush_stt(self) -> None:
        """Forward a speech-end flush hint to Sarvam STT."""
        self._last_eou_perf = time.perf_counter()
        if self._stt_session is not None:
            try:
                await self._stt_session.flush()
            except Exception:
                pass

    async def submit_text_turn(self, text: str) -> None:
        """Directly submit a user utterance (used for typed turns and deterministic duplex tests)."""
        clean = text.strip()
        if not clean or self._closed:
            return
        if self._coalesce_task and not self._coalesce_task.done():
            self._coalesce_task.cancel()
        await self.handle_barge_in(reason="new_user_turn", preserve_unspoken_prefix=True)
        combined = " ".join(part for part in [self._unspoken_prefix, clean] if part).strip()
        self._unspoken_prefix = ""
        self._coalesce_segments.clear()
        await self._launch_turn(combined, eou_started=time.perf_counter(), eou_to_transcript_ms=0.0)

    async def handle_barge_in(
        self,
        *,
        interrupted_turn_id: int | None = None,
        played_indices: list[int] | None = None,
        reason: str = "vad",
        preserve_unspoken_prefix: bool = False,
    ) -> None:
        """Immediately preempt any active assistant turn and fence off stale audio."""
        active = self._active_turn
        if active is None or active.completed or active.cancelled:
            return
        if interrupted_turn_id is not None and interrupted_turn_id != active.turn_id:
            return

        active.cancelled = True
        cancelled_id = active.turn_id
        # Advance turn epoch immediately so no queued packets from `cancelled_id` can be emitted.
        self._current_turn_id += 1

        if not active.first_audio_sent and preserve_unspoken_prefix and active.user_text:
            # Customer continued speaking before the AI uttered a word: merge with upcoming utterance!
            self._unspoken_prefix = active.user_text
            active.tracker.mark_barge_in(played_indices=[])
        else:
            self._unspoken_prefix = ""
            active.tracker.mark_barge_in(played_indices=played_indices)

        if active.task and not active.task.done():
            active.task.cancel()
            await asyncio.gather(active.task, return_exceptions=True)

        logger.info(
            "[DUPLEX_BARGE_IN] session=%s cancelled_turn=%d reason=%s first_audio_sent=%s played_indices=%s",
            self._session_id,
            cancelled_id,
            reason,
            active.first_audio_sent,
            played_indices,
        )
        await self._emit({"type": "turn_cancelled", "turn_id": cancelled_id, "reason": reason})

    # ---------------- Internal STT streaming supervisor ----------------

    async def _run_stt_supervisor(self) -> None:
        """Keep a Sarvam streaming STT socket alive across idle timeouts for the life of the WS."""
        while not self._closed:
            try:
                async with self._sarvam.connect_streaming(
                    language_code=self._language_code,
                    sample_rate=self._input_sample_rate,
                ) as stt_session:
                    self._stt_session = stt_session
                    self._stt_mode = stt_session.mode
                    self._stt_ready.set()

                    sender_task = asyncio.create_task(self._stt_audio_sender(stt_session))
                    keepalive_task = asyncio.create_task(self._stt_keepalive(stt_session))
                    try:
                        async for ev in stt_session.events():
                            if self._closed:
                                break
                            await self._on_stt_event(ev)
                    finally:
                        sender_task.cancel()
                        keepalive_task.cancel()
                        await asyncio.gather(sender_task, keepalive_task, return_exceptions=True)
                        self._stt_session = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._stt_ready.set()
                if self._closed:
                    return
                logger.warning("[DUPLEX_STT_RECONNECT] error=%s; retrying in 0.5s", type(exc).__name__)
                await self._emit(
                    {
                        "type": "error",
                        "turn_id": None,
                        "stage": "stt",
                        "detail": f"Speech recognition stream reconnecting ({type(exc).__name__})",
                    }
                )
                await asyncio.sleep(0.5)

    async def _stt_audio_sender(self, stt_session: SarvamStreamingSession) -> None:
        while not self._closed:
            chunk = await self._pcm_q.get()
            if chunk is None:
                return
            await stt_session.send_pcm(chunk)

    async def _stt_keepalive(self, stt_session: SarvamStreamingSession) -> None:
        while not self._closed:
            await asyncio.sleep(25.0)
            await stt_session.ping()

    async def _on_stt_event(self, ev: STTStreamEvent) -> None:
        if ev.kind == "speech_start":
            self._speech_active = True
            if self._coalesce_task and not self._coalesce_task.done():
                self._coalesce_task.cancel()
            await self._emit({"type": "stt_vad", "state": "speech_start", "utterance_idx": ev.utterance_idx})
            return

        if ev.kind == "partial":
            if ev.language_code:
                self._detected_language = ev.language_code
            await self._emit(
                {
                    "type": "stt_partial",
                    "utterance_idx": ev.utterance_idx,
                    "text": ev.text,
                    "language": ev.language_code or self._detected_language,
                }
            )
            # If real words are recognized while a previous turn is still running, preempt it immediately.
            if ev.text and self._active_turn is not None and not self._active_turn.completed:
                await self.handle_barge_in(reason="stt_partial", preserve_unspoken_prefix=True)
            return

        if ev.kind == "speech_end":
            self._speech_active = False
            self._last_eou_perf = time.perf_counter()
            await self._emit({"type": "stt_vad", "state": "speech_end", "utterance_idx": ev.utterance_idx})
            return

        if ev.kind == "final":
            self._speech_active = False
            if ev.language_code:
                self._detected_language = ev.language_code
            now = time.perf_counter()
            eou_base = self._last_eou_perf if self._last_eou_perf is not None else now
            eou_stt_ms = round(max(0.0, (now - eou_base) * 1000), 1)
            self._last_eou_perf = eou_base
            self._last_eou_stt_ms = eou_stt_ms

            await self._emit(
                {
                    "type": "stt_final",
                    "utterance_idx": ev.utterance_idx,
                    "text": ev.text,
                    "language": ev.language_code or self._detected_language,
                    "eou_stt_ms": eou_stt_ms,
                }
            )

            if not ev.text:
                return

            # Preempt any still-running prior turn (preserving unspoken prefix if AI hasn't spoken yet).
            if self._active_turn is not None and not self._active_turn.completed:
                await self.handle_barge_in(reason="stt_final", preserve_unspoken_prefix=True)

            self._coalesce_segments.append(ev.text)
            if self._coalesce_task and not self._coalesce_task.done():
                self._coalesce_task.cancel()

            wait_ms = (
                self._settings.utterance_continuation_ms
                if _ends_with_continuation(ev.text)
                else self._settings.utterance_coalesce_ms
            )
            self._coalesce_task = asyncio.create_task(self._coalesce_and_dispatch(wait_ms / 1000.0))
            return

        if ev.kind == "error":
            await self._emit(
                {
                    "type": "error",
                    "turn_id": None,
                    "stage": "stt",
                    "detail": ev.text or "Speech recognition error",
                }
            )

    async def _coalesce_and_dispatch(self, delay_sec: float) -> None:
        try:
            if delay_sec > 0:
                await asyncio.sleep(delay_sec)
            while self._speech_active:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return

        parts = [p for p in [self._unspoken_prefix, *self._coalesce_segments] if p]
        self._unspoken_prefix = ""
        self._coalesce_segments.clear()
        combined = " ".join(parts).strip()
        if not combined:
            return

        eou_started = self._last_eou_perf or time.perf_counter()
        eou_stt_ms = self._last_eou_stt_ms
        self._last_eou_perf = None
        await self._launch_turn(combined, eou_started=eou_started, eou_to_transcript_ms=eou_stt_ms)

    # ---------------- Cancellable Claude -> Cartesia turn runner ----------------

    async def _launch_turn(self, user_text: str, *, eou_started: float, eou_to_transcript_ms: float) -> None:
        self._current_turn_id += 1
        turn_id = self._current_turn_id
        handle = ActiveTurnHandle(turn_id=turn_id, user_text=user_text, eou_started=eou_started)
        self._active_turn = handle
        handle.task = asyncio.create_task(self._run_turn_pipeline(handle, eou_to_transcript_ms))

    async def _run_turn_pipeline(self, handle: ActiveTurnHandle, eou_to_transcript_ms: float) -> None:
        turn_id = handle.turn_id
        eou_started = handle.eou_started

        def since_eou() -> float:
            return round(max(0.0, (time.perf_counter() - eou_started) * 1000), 1)

        def is_current() -> bool:
            return not self._closed and not handle.cancelled and self._current_turn_id == turn_id

        await self._emit_for_turn(turn_id, {"type": "turn_started", "turn_id": turn_id, "user_text": handle.user_text})

        out_q: asyncio.Queue[Any] = asyncio.Queue()
        sentence_q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        ordered_q: asyncio.Queue[tuple[int, asyncio.Queue[Any]] | None] = asyncio.Queue()
        semaphore = asyncio.Semaphore(self._max_tts_concurrency)
        tts_language = self._detected_language or self._language_code
        synth_tasks: list[asyncio.Task[None]] = []
        tts_stats: list[dict[str, Any]] = []
        final_holder: dict[str, Any] = {}
        tools_triggered = False

        metrics: dict[str, Any] = {
            "eou_to_transcript_ms": eou_to_transcript_ms,
            "eou_to_first_claude_token_ms": None,
            "eou_to_first_tool_ms": None,
            "eou_to_tools_done_ms": None,
            "eou_to_first_text_ms": None,
            "eou_to_first_audio_ms": None,
            "eou_to_complete_ms": None,
            "ack_triggered": False,
        }

        async def delayed_ack() -> None:
            delay_ms = self._settings.duplex_ack_delay_ms
            if delay_ms <= 0:
                return
            await asyncio.sleep(delay_ms / 1000.0)
            if is_current() and not handle.first_audio_sent and (tools_triggered or metrics["eou_to_first_text_ms"] is None):
                metrics["ack_triggered"] = True
                await out_q.put({"type": "ack", "turn_id": turn_id, "ms": since_eou()})

        async def agent_producer() -> None:
            nonlocal tools_triggered
            index = 0
            try:
                async for ev in self._orchestrator.process_message_stream(
                    message=handle.user_text,
                    session_id=self._session_id,
                    interruption_tracker=handle.tracker,
                ):
                    if not is_current():
                        break
                    etype = ev["type"]
                    if etype == "speakable":
                        if metrics["eou_to_first_text_ms"] is None:
                            metrics["eou_to_first_text_ms"] = since_eou()
                        await out_q.put(
                            {"type": "text", "turn_id": turn_id, "index": index, "text": ev["text"], "ms": since_eou()}
                        )
                        await sentence_q.put((index, ev["text"]))
                        index += 1
                    elif etype == "claude_first_token":
                        if metrics["eou_to_first_claude_token_ms"] is None:
                            metrics["eou_to_first_claude_token_ms"] = since_eou()
                    elif etype == "tool_start":
                        tools_triggered = True
                        if metrics["eou_to_first_tool_ms"] is None:
                            metrics["eou_to_first_tool_ms"] = since_eou()
                        await out_q.put({"type": "tool_start", "turn_id": turn_id, "names": ev["names"], "ms": since_eou()})
                    elif etype == "tool_done":
                        metrics["eou_to_tools_done_ms"] = since_eou()
                        await out_q.put(
                            {"type": "tool_done", "turn_id": turn_id, "timings": ev["timings"], "ms": since_eou()}
                        )
                    elif etype == "final":
                        final_holder.update(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await out_q.put(
                    {
                        "type": "error",
                        "turn_id": turn_id,
                        "stage": "agent",
                        "status": status_for_exception(exc),
                        "detail": str(exc),
                    }
                )
            finally:
                await sentence_q.put(None)

        async def synthesize_sentence(index: int, text: str, chunk_q: asyncio.Queue[Any]) -> None:
            stats: dict[str, Any] = {"index": index}
            try:
                async with semaphore:
                    if not is_current():
                        return
                    stats["requested_ms"] = since_eou()
                    async for pcm in self._tts.stream_synthesize(
                        text,
                        voice_id=self._voice_id,
                        language=tts_language,
                        sample_rate=self._output_sample_rate,
                        stats=stats,
                    ):
                        if not is_current():
                            return
                        await chunk_q.put((pcm, stats["sample_rate"]))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await chunk_q.put(exc)
            finally:
                tts_stats.append(stats)
                await chunk_q.put(None)

        async def tts_scheduler() -> None:
            while True:
                item = await sentence_q.get()
                if item is None or not is_current():
                    await ordered_q.put(None)
                    return
                index, text = item
                chunk_q: asyncio.Queue[Any] = asyncio.Queue()
                synth_tasks.append(asyncio.create_task(synthesize_sentence(index, text, chunk_q)))
                await ordered_q.put((index, chunk_q))

        async def tts_emitter() -> None:
            seq = 0
            try:
                while True:
                    item = await ordered_q.get()
                    if item is None or not is_current():
                        return
                    index, chunk_q = item
                    while True:
                        chunk = await chunk_q.get()
                        if chunk is None or not is_current():
                            break
                        if isinstance(chunk, Exception):
                            await out_q.put(
                                {
                                    "type": "error",
                                    "turn_id": turn_id,
                                    "stage": "tts",
                                    "index": index,
                                    "status": status_for_exception(chunk),
                                    "detail": str(chunk),
                                }
                            )
                            continue
                        pcm, rate = chunk
                        now = since_eou()
                        handle.first_audio_sent = True
                        if metrics["eou_to_first_audio_ms"] is None:
                            metrics["eou_to_first_audio_ms"] = now
                        await out_q.put(
                            {
                                "type": "audio",
                                "turn_id": turn_id,
                                "index": index,
                                "seq": seq,
                                "encoding": "pcm_s16le",
                                "sample_rate": rate,
                                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                                "ms": now,
                            }
                        )
                        seq += 1
                    if is_current():
                        await out_q.put({"type": "audio_end", "turn_id": turn_id, "index": index, "ms": since_eou()})
            finally:
                await out_q.put(_STREAM_DONE)

        ack_task = asyncio.create_task(delayed_ack())
        agent_task = asyncio.create_task(agent_producer())
        scheduler_task = asyncio.create_task(tts_scheduler())
        emitter_task = asyncio.create_task(tts_emitter())

        try:
            while True:
                ev = await out_q.get()
                if ev is _STREAM_DONE:
                    break
                if not is_current():
                    break
                await self._emit_for_turn(turn_id, ev)

            await agent_task
            if not is_current():
                return

            agent_metrics = final_holder.get("metrics", {})
            metrics["eou_to_complete_ms"] = since_eou()
            metrics["claude_iterations"] = agent_metrics.get("claude_iterations", [])
            metrics["tools"] = agent_metrics.get("tools", [])
            metrics["discarded_preamble_chars"] = agent_metrics.get("discarded_preamble_chars", 0)
            metrics["tts_sentences"] = sorted(tts_stats, key=lambda s: s["index"])

            handle.completed = True
            logger.info(
                "[DUPLEX_TURN_DONE] session=%s turn_id=%d eou_stt_ms=%s eou_1st_audio_ms=%s complete_ms=%s user=\"%s\"",
                self._session_id,
                turn_id,
                metrics["eou_to_transcript_ms"],
                metrics["eou_to_first_audio_ms"],
                metrics["eou_to_complete_ms"],
                mask_sensitive_text(handle.user_text),
            )
            await self._emit_for_turn(turn_id, {"type": "turn_metrics", "turn_id": turn_id, "metrics": metrics})
            await self._emit_for_turn(
                turn_id,
                {
                    "type": "turn_done",
                    "turn_id": turn_id,
                    "ok": bool(final_holder),
                    "session_id": final_holder.get("session_id", self._session_id),
                    "user_text": handle.user_text,
                    "reply_text": final_holder.get("reply_text", ""),
                    "tools_used": final_holder.get("tools_used", []),
                    "turn_count": final_holder.get("turn_count"),
                },
            )
        except asyncio.CancelledError:
            raise
        finally:
            for t in [ack_task, agent_task, scheduler_task, emitter_task, *synth_tasks]:
                if not t.done():
                    t.cancel()
            await asyncio.gather(ack_task, agent_task, scheduler_task, emitter_task, *synth_tasks, return_exceptions=True)

    async def _emit_for_turn(self, turn_id: int, payload: dict[str, Any]) -> None:
        if self._closed or self._current_turn_id != turn_id:
            return
        await self._emit(payload)

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._send_lock:
            if self._closed:
                return
            try:
                await self._send_raw(payload)
            except Exception:
                self._closed = True
