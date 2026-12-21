"""Full-duplex real-time voice session controller coordinating streaming STT, barge-in, Claude, and Cartesia TTS."""

import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any, Literal

from backend.agent.language import romanised_language, script_language, spoken_car_names
from backend.agent.orchestrator import AgentOrchestrator, TurnInterruptionTracker
from backend.agent.vocabulary import TranscriptNormalizer
from backend.config.logging_utils import mask_sensitive_text
from backend.config.settings import Settings
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.sarvam_client import STTStreamEvent, SarvamSTTClient, SarvamStreamingSession
from backend.services.echo_guard import is_echo
from backend.services.greeting import GreetingService, pcm_duration_ms
from backend.services.session_manager import BaseSessionManager, ConversationSession
from backend.services.spoken_fallbacks import SpokenFallbacks
from backend.services.voice_pipeline import status_for_exception

logger = logging.getLogger(__name__)

# Repairs known mishearings of dealership vocabulary ("a mere pet" -> "Ameerpet") in final transcripts.
_NORMALIZER = TranscriptNormalizer()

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
        # Articles and prepositions: "what is the price of the ..." is not a finished request.
        "the",
        "a",
        "an",
        "of",
        "to",
        "from",
        "my",
        "than",
        "because",
    }
)

_STREAM_DONE = object()
# Speech normally starts within 0.3 s and then arrives faster than it plays: a longer pause is a failure.
_TTS_STALL_S = 5.0


# Short utterances that are real interruptions even though they are below the word minimum.
_INTERRUPT_WORDS = frozenset(
    {
        "stop", "wait", "hello", "hi", "no", "yes", "yeah", "yep", "ok", "okay", "correct", "wrong", "right",
        "sorry", "excuse", "listen", "enough", "repeat", "pardon",
        "haan", "ha", "nahi", "nahin", "ruko", "bas", "theek", "thik", "accha",
        "avunu", "kaadu", "kadu", "ledu", "aagu", "agu", "sare", "aapu", "aagandi", "agandi", "aapandi", "apandi",
        "vaddu", "chaalu", "chalu", "vinandi", "rukiye", "suniye", "suno",
        "ఆగు", "ఆగండి", "ఆపు", "ఆపండి", "వద్దు", "చాలు", "వినండి", "सुनिए", "అవును", "కాదు", "లేదు", "సరే", "హలో", "ఓకే",
        "रुको", "रुकिए", "बस", "नहीं", "हाँ", "हां", "ठीक", "हैलो", "ओके",
    }
)
# What noise and half-heard syllables come out as. On their own they are not something to answer.
_FRAGMENT_WORDS = frozenset(
    {"the", "a", "an", "i", "and", "so", "that", "that's", "is", "it", "of", "to", "uh", "um", "hmm", "mm", "oh", "ah"}
)
# The page pauses the agent while a sound is checked; how long to wait for it to report what was played.
_BARGE_IN_REPORT_S = 0.5


def _words(text: str) -> list[str]:
    """Whole words in any script (regex word classes split Telugu and Hindi words at vowel signs)."""
    words = (w.strip(".,!?;:\"'()।…-").lower() for w in text.split())
    return [w for w in words if any(ch.isalnum() for ch in w)]


def _is_fragment(text: str) -> bool:
    """True for a lone letter, punctuation or filler word: noise rather than a customer turn."""
    return all(
        w in _FRAGMENT_WORDS or (sum(ch.isalpha() for ch in w) == 1 and not any(ch.isdigit() for ch in w))
        for w in _words(text)
    )


def _is_substantive_interruption(text: str, min_words: int) -> bool:
    """True if `text` is enough speech to interrupt a turn in progress (not a stray noise fragment)."""
    words = _words(text)
    if script_language(text) in ("te", "hi") or (sum(map(len, words)) >= 8 and romanised_language(text)):
        min_words = min(min_words, 2)  # Telugu and Hindi say in two words what takes English three or more
    if len(words) >= min_words:
        return True
    return any(word in _INTERRUPT_WORDS for word in words)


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
        greeting: GreetingService | None = None,
        fallbacks: SpokenFallbacks | None = None,
        listen: bool = True,
    ) -> None:
        # listen=False: no microphone on this connection, it only delivers the greeting.
        self._listen = listen
        self._greeting = greeting
        self._fallbacks = fallbacks
        self._greeting_task: asyncio.Task[None] | None = None
        self._greeting_delivered = False
        self._session: ConversationSession | None = None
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

        # Reply the page has paused because of a sound that may or may not be the customer interrupting.
        self._suspect_turn_id: int | None = None
        self._suspect_confirmed = False
        self._suspect_since = 0.0
        self._suspect_resolved = asyncio.Event()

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
        self._prewarm_task: asyncio.Task[None] | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def start(self) -> None:
        """Ensure conversation session exists and start background Sarvam streaming worker."""
        session, _lock = await self._sessions.get_or_create_session(self._session_id)
        self._session_id = session.session_id
        self._session = session
        if self._listen and self._settings.claude_prewarm_on_session_start:
            # Cache the static prompt prefix while the greeting plays, so turn 1 reads it from cache.
            self._prewarm_task = asyncio.create_task(self._orchestrator.prewarm())

        if not self._listen:
            self._stt_mode = "off"
        elif self._settings.has_sarvam_key():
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
        if self._greeting is not None and session.greeting.status == "pending":
            # In the background: a cold audio cache must not hold up the customer's microphone.
            self._greeting_task = asyncio.create_task(self._deliver_greeting(self._greeting, session))

    async def _deliver_greeting(self, greeting: GreetingService, session: ConversationSession) -> None:
        """Send the greeting once per session; a reconnection finds it already claimed."""
        audio = await greeting.audio()
        if audio is None or self._closed:
            return
        if self._current_turn_id > 0 or self._speech_active or self._coalesce_segments:
            return  # The customer spoke first: answer them instead of talking over them.
        if not greeting.claim(session, pcm_duration_ms(*audio)):
            return
        self._greeting_delivered = True
        try:
            await self._emit(greeting.event(audio))
        finally:
            if self._closed:
                self._greeting_delivered = False
                greeting.release(session)

    async def greeting_sent(self) -> bool:
        """Wait for the greeting decision; True if this connection carries the greeting."""
        if self._greeting_task is not None:
            await self._greeting_task
        return self._greeting_delivered

    def report_greeting(self, completed: bool, played_ms: int | None) -> None:
        """Browser report: the greeting finished, or was cut off after `played_ms`."""
        if self._greeting is not None and self._session is not None and self._greeting_delivered:
            self._greeting.report(self._session, completed, played_ms)

    async def close(self) -> None:
        """Cleanly cancel all active tasks and close the STT stream."""
        if self._closed:
            return
        self._closed = True

        if self._coalesce_task and not self._coalesce_task.done():
            self._coalesce_task.cancel()
        if self._prewarm_task and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        if self._greeting_task and not self._greeting_task.done():
            self._greeting_task.cancel()
            await asyncio.gather(self._greeting_task, return_exceptions=True)
        # Connection lost mid-greeting without a report: some of it was heard, unknown how much.
        self.report_greeting(completed=False, played_ms=None)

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
        last_fraction: float | None = None,
    ) -> None:
        """Immediately preempt any active assistant turn and fence off stale audio.

        `played_indices` (sentences that started playing) and `last_fraction` (share of the last one that
        was heard) come from the browser; history then keeps only that part of the reply.
        """
        try:
            await self._cut_turn(
                interrupted_turn_id, played_indices, reason, preserve_unspoken_prefix, last_fraction
            )
        finally:
            if played_indices is not None:
                self._clear_suspect()  # only now may the next turn start: it builds on the corrected history

    async def _cut_turn(
        self,
        interrupted_turn_id: int | None,
        played_indices: list[int] | None,
        reason: str,
        preserve_unspoken_prefix: bool,
        last_fraction: float | None,
    ) -> None:
        active = self._active_turn
        if active is not None and active.cancelled and played_indices is not None and interrupted_turn_id is not None:
            await self.report_playback(interrupted_turn_id, played_indices, last_fraction)
        if active is None or active.cancelled:
            return
        if interrupted_turn_id is not None and interrupted_turn_id != active.turn_id:
            return
        if active.completed:
            # All audio was sent, but it plays for much longer than it takes to send.
            if played_indices is not None:
                active.cancelled = True
                await self._apply_heard(active, played_indices, last_fraction)
                await self._emit({"type": "turn_cancelled", "turn_id": active.turn_id, "reason": reason})
            return
        if reason == "browser_vad" and not active.first_audio_sent:
            # Sound in the room while the agent is still thinking (or only the filler phrase is
            # playing) says nothing yet: let speech recognition decide whether it was a real request.
            logger.info("[DUPLEX_BARGE_IN_IGNORED] session=%s turn=%d reason=browser_vad_before_audio",
                        self._session_id, active.turn_id)
            return

        active.cancelled = True
        cancelled_id = active.turn_id
        # Advance turn epoch immediately so no queued packets from `cancelled_id` can be emitted.
        self._current_turn_id += 1

        active.tracker.mark_barge_in(played_indices=played_indices, last_fraction=last_fraction)
        # Also when a sentence had only just started: not one word of it was heard.
        nothing_heard = not active.first_audio_sent or not active.tracker.spoken_sentences()
        if nothing_heard and (preserve_unspoken_prefix or played_indices is not None) and active.user_text:
            # Customer continued speaking before the AI uttered a word: merge with upcoming utterance!
            self._unspoken_prefix = active.user_text
            played_indices = []
            active.tracker.mark_barge_in(played_indices=[])
        else:
            self._unspoken_prefix = ""

        if active.task and not active.task.done():
            active.task.cancel()
            await asyncio.gather(active.task, return_exceptions=True)
        if played_indices is not None:
            # Claude may have finished writing (and committed the full reply) before the interruption.
            await self._orchestrator.apply_heard(active.tracker)

        logger.info(
            "[DUPLEX_BARGE_IN] session=%s cancelled_turn=%d reason=%s first_audio_sent=%s played_indices=%s",
            self._session_id,
            cancelled_id,
            reason,
            active.first_audio_sent,
            played_indices,
        )
        await self._emit({"type": "turn_cancelled", "turn_id": cancelled_id, "reason": reason})

    def suspect_barge_in(self, turn_id: int) -> None:
        """The page heard a sound during this reply (it keeps playing). Recognised words decide what it was."""
        if self._active_turn is not None and self._active_turn.turn_id == turn_id and not self._active_turn.cancelled:
            self._suspect_turn_id = turn_id
            self._suspect_since = time.perf_counter()
            self._suspect_confirmed = False
            self._suspect_resolved.clear()

    def playback_done(self, turn_id: int) -> None:
        """The page carried on (no words came) or had finished playing: what is said now is a new turn."""
        if self._suspect_turn_id == turn_id:
            self._clear_suspect()

    def _clear_suspect(self) -> None:
        self._suspect_turn_id = None
        self._suspect_resolved.set()

    async def _judge_suspect(self, text: str, final: bool) -> bool:
        """True when `text` settles that the sound was not an interruption (it is then ignored)."""
        turn_id = self._suspect_turn_id
        if turn_id is None:
            return False
        reply = self._active_turn.tracker.emitted_sentences if self._active_turn is not None else []
        if (
            self._suspect_confirmed or not is_echo(text, " ".join(reply))
        ) and _is_substantive_interruption(text, self._settings.barge_in_min_words):
            if not self._suspect_confirmed:
                self._suspect_confirmed = True
                logger.info("[DUPLEX_INTERRUPTED] session=%s turn=%d after_ms=%.0f text=%r", self._session_id, turn_id,
                            (time.perf_counter() - self._suspect_since) * 1000, mask_sensitive_text(text))
                await self._emit({"type": "barge_in_confirmed", "turn_id": turn_id})
            return False
        if final and not self._suspect_confirmed:
            logger.info("[DUPLEX_SOUND_IGNORED] session=%s turn=%d text=%r",
                        self._session_id, turn_id, mask_sensitive_text(text))
            self._clear_suspect()
            await self._emit({"type": "playback_resume", "turn_id": turn_id})
            return True
        return False

    async def _apply_heard(
        self, turn: ActiveTurnHandle, played_indices: list[int], last_fraction: float | None
    ) -> None:
        turn.tracker.mark_barge_in(played_indices=played_indices, last_fraction=last_fraction)
        corrected = await self._orchestrator.apply_heard(turn.tracker)
        if corrected and not turn.tracker.spoken_sentences() and self._active_turn is turn:
            self._unspoken_prefix = turn.user_text  # never answered: goes with what they say next

    async def report_playback(self, turn_id: int, played_indices: list[int], last_fraction: float | None) -> None:
        """Browser report after the server cancelled a turn itself: what was really played of it.

        Audio that arrives while the customer is speaking is held back, so audio sent is not audio heard.
        """
        turn = self._active_turn
        if turn is not None and turn.cancelled and turn.turn_id == turn_id:
            await self._apply_heard(turn, played_indices, last_fraction)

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
            if self._suspect_turn_id is not None:
                await self._judge_suspect(ev.text, final=False)
                return  # once confirmed, the page stops the reply and reports what was heard
            # If real words are recognized while a reply is already playing, preempt it immediately. While
            # the reply is still being prepared, a cough or nearby talk must not throw it away: the final
            # transcript decides then (real words are merged with the question, noise is ignored).
            # A turn whose text stopped mid-sentence ("... the price of the") and has not spoken yet is
            # preempted by any word: the customer is finishing their sentence, and the unspoken turn's
            # text is merged with what follows (preserve_unspoken_prefix), so nothing is lost.
            active = self._active_turn
            if (
                ev.text
                and active is not None
                and not active.completed
                and (
                    (active.first_audio_sent and _is_substantive_interruption(ev.text, self._settings.barge_in_min_words))
                    or (
                        not active.first_audio_sent
                        and _ends_with_continuation(active.user_text)
                        and re.search(r"[^\W_]", ev.text) is not None
                    )
                )
            ):
                await self.handle_barge_in(reason="stt_partial", preserve_unspoken_prefix=True)
            return

        if ev.kind == "speech_end":
            self._speech_active = False
            self._last_eou_perf = time.perf_counter()
            await self._emit({"type": "stt_vad", "state": "speech_end", "utterance_idx": ev.utterance_idx})
            return

        if ev.kind == "final":
            self._speech_active = False
            raw_text = ev.text
            if self._settings.stt_normalize_transcripts and ev.text:
                normalized, corrections = _NORMALIZER.normalize(ev.text)
                if corrections:
                    ev = ev.model_copy(update={"text": normalized})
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
                    **({"raw_text": raw_text} if raw_text != ev.text else {}),
                    "language": ev.language_code or self._detected_language,
                    "eou_stt_ms": eou_stt_ms,
                }
            )

            if not ev.text:
                self._resume_unanswered()
                return

            if await self._judge_suspect(ev.text, final=True) or (
                self._suspect_turn_id is None and not self._coalesce_segments and _is_fragment(ev.text)
            ):
                await self._emit({"type": "stt_ignored", "utterance_idx": ev.utterance_idx, "text": ev.text})
                self._resume_unanswered()
                return

            active = self._active_turn
            if self._suspect_turn_id is None and active is not None and not active.completed and not active.cancelled:
                if not _is_substantive_interruption(ev.text, self._settings.barge_in_min_words):
                    # A stray word or noise fragment must not throw away the answer being prepared.
                    logger.info(
                        "[DUPLEX_FRAGMENT_IGNORED] session=%s turn=%d text=%r",
                        self._session_id, active.turn_id, mask_sensitive_text(ev.text),
                    )
                    await self._emit({"type": "stt_ignored", "utterance_idx": ev.utterance_idx, "text": ev.text})
                    return
                # Preempt the running turn (preserving unspoken prefix if AI hasn't spoken yet).
                await self.handle_barge_in(reason="stt_final", preserve_unspoken_prefix=True)

            self._coalesce_segments.append(ev.text)
            if self._coalesce_task and not self._coalesce_task.done():
                self._coalesce_task.cancel()

            wait_ms = (
                self._settings.utterance_continuation_ms
                if _ends_with_continuation(ev.text)
                else self._settings.utterance_coalesce_ms
            )
            if self._session is not None and self._orchestrator.phone_number_unfinished(
                self._session, " ".join(self._coalesce_segments)
            ):
                wait_ms = max(wait_ms, self._settings.phone_pause_ms)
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

    def _resume_unanswered(self) -> None:
        """A cough or noise stopped a reply that was still being prepared, and turned out to be no words:
        answer the customer's question anyway instead of waiting for them to speak again."""
        active = self._active_turn
        if (
            not self._unspoken_prefix
            or self._coalesce_segments
            or self._suspect_turn_id is not None
            or (active is not None and not active.completed and not active.cancelled)
            or (self._coalesce_task is not None and not self._coalesce_task.done())
        ):
            return
        logger.info("[DUPLEX_RESUME] session=%s reason=no_words_after_barge_in", self._session_id)
        self._coalesce_task = asyncio.create_task(self._coalesce_and_dispatch(0.0))

    async def _coalesce_and_dispatch(self, delay_sec: float) -> None:
        try:
            if delay_sec > 0:
                await asyncio.sleep(delay_sec)
            while self._speech_active:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return

        if self._suspect_turn_id is not None:
            # A real interruption: first learn how much of the reply was heard.
            try:
                await asyncio.wait_for(self._suspect_resolved.wait(), _BARGE_IN_REPORT_S)
            except asyncio.TimeoutError:
                self._clear_suspect()
                await self.handle_barge_in(reason="stt_final", preserve_unspoken_prefix=True)
            except asyncio.CancelledError:
                return

        parts = [p for p in [self._unspoken_prefix, *self._coalesce_segments] if p]
        self._unspoken_prefix = ""
        self._coalesce_segments.clear()
        combined = " ".join(parts).strip()
        if not combined:
            return
        if self._settings.stt_normalize_transcripts:
            # Segments are normalised one by one; this also repairs a term split across two finals.
            combined, _ = _NORMALIZER.normalize(combined)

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

    @property
    def _reply_language(self) -> str | None:
        return self._session.metadata.get("reply_language") if self._session is not None else None

    async def _fallback(self, kind: Literal["check", "wait", "retry"]) -> tuple[str, tuple[bytes, int] | None] | None:
        """Recorded phrase in the language of the conversation."""
        if self._fallbacks is None:
            return None
        return await self._fallbacks.get(kind, self._reply_language)

    async def _run_turn_pipeline(self, handle: ActiveTurnHandle, eou_to_transcript_ms: float) -> None:
        turn_id = handle.turn_id
        eou_started = handle.eou_started

        def since_eou() -> float:
            return round(max(0.0, (time.perf_counter() - eou_started) * 1000), 1)

        def is_current() -> bool:
            return not self._closed and not handle.cancelled and self._current_turn_id == turn_id

        await self._emit_for_turn(turn_id, {"type": "turn_started", "turn_id": turn_id, "user_text": handle.user_text})

        out_q: asyncio.Queue[Any] = asyncio.Queue()
        # (sentence index, text, recorded audio instead of synthesis)
        sentence_q: asyncio.Queue[tuple[int, str, tuple[bytes, int] | None] | None] = asyncio.Queue()
        ordered_q: asyncio.Queue[tuple[int, asyncio.Queue[Any]] | None] = asyncio.Queue()
        semaphore = asyncio.Semaphore(self._max_tts_concurrency)
        tts_language = self._detected_language or self._language_code
        synth_tasks: list[asyncio.Task[None]] = []
        tts_stats: list[dict[str, Any]] = []
        final_holder: dict[str, Any] = {}
        tools_triggered = False
        silent_tools = getattr(self._orchestrator, "silent_tools", frozenset())
        started_tools: list[str] = []
        # Set once Claude's first output is known to be speech or a tool call (or the turn ends).
        reply_kind_known = asyncio.Event()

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

        async def send_notice(text: str, pcm: bytes, rate: int) -> None:
            """A recorded phrase that is not part of the reply."""
            await out_q.put({"type": "notice", "turn_id": turn_id, "text": text, "sample_rate": rate,
                             "pcm_b64": base64.b64encode(pcm).decode("ascii"), "ms": since_eou()})

        async def delayed_ack() -> None:
            delay_ms = self._settings.duplex_ack_delay_ms
            if delay_ms <= 0:
                return
            await asyncio.sleep(delay_ms / 1000.0)
            # Decide only once we know what Claude is doing: the filler is for data lookups,
            # not for plain replies or for saving the caller's details.
            await reply_kind_known.wait()
            # No filler when every tool started so far only saves records (e.g. the caller's name, or a
            # test-drive request: its reply follows at once and would only wait behind the filler).
            only_silent = bool(started_tools) and all(
                name in silent_tools or name == "request_test_drive" for name in started_tools
            )
            if (
                is_current()
                and not handle.first_audio_sent
                and not only_silent
                and started_tools
                and metrics["eou_to_first_text_ms"] is None
            ):
                phrase = await self._fallback("check") if self._reply_language in ("te", "hi") else None
                if phrase and phrase[1]:
                    if is_current() and metrics["eou_to_first_text_ms"] is None:
                        metrics["ack_triggered"] = True
                        await send_notice(phrase[0], *phrase[1])
                    return
                metrics["ack_triggered"] = True
                await out_q.put({"type": "ack", "turn_id": turn_id, "ms": since_eou()})

        async def delayed_notice() -> None:
            """Say "One moment, please." when the reply is unusually late."""
            delay = self._settings.turn_notice_ms / 1000 - (time.perf_counter() - eou_started)
            if self._settings.turn_notice_ms <= 0:
                return
            await asyncio.sleep(max(0.0, delay))
            if not is_current() or metrics["eou_to_first_text_ms"] is not None:
                return
            phrase = await self._fallback("wait")
            if phrase and phrase[1] and is_current() and metrics["eou_to_first_text_ms"] is None:
                await send_notice(phrase[0], *phrase[1])

        async def apologise(index: int) -> None:
            phrase = await self._fallback("retry")
            if phrase is None or not is_current():
                return
            text, audio = phrase
            metrics["fallback_spoken"] = audio is not None
            await out_q.put({"type": "text", "turn_id": turn_id, "index": index, "text": text, "ms": since_eou()})
            if audio is not None:
                await sentence_q.put((index, text, audio))

        next_index = 0  # of the sentence that would be spoken next

        async def run_agent(deadline: asyncio.Timeout) -> None:
            nonlocal tools_triggered, next_index
            async for ev in self._orchestrator.process_message_stream(
                message=handle.user_text,
                session_id=self._session_id,
                interruption_tracker=handle.tracker,
            ):
                if not is_current():
                    break
                if next_index or ev["type"] == "speakable":
                    # Once it speaks, the time limit restarts with every sign of progress.
                    deadline.reschedule(asyncio.get_running_loop().time() + self._settings.turn_timeout_ms / 1000)
                etype = ev["type"]
                if etype in ("speakable", "tool_use_start", "final"):
                    reply_kind_known.set()
                if etype == "speakable":
                    if metrics["eou_to_first_text_ms"] is None:
                        metrics["eou_to_first_text_ms"] = since_eou()
                    await out_q.put(
                        {"type": "text", "turn_id": turn_id, "index": next_index, "text": ev["text"], "ms": since_eou()}
                    )
                    await sentence_q.put((next_index, ev["text"], None))
                    next_index += 1
                elif etype == "claude_first_token":
                    if metrics["eou_to_first_claude_token_ms"] is None:
                        metrics["eou_to_first_claude_token_ms"] = since_eou()
                elif etype == "tool_use_start":
                    started_tools.append(ev["name"])
                elif etype == "tool_start":
                    tools_triggered = any(name not in silent_tools for name in ev["names"])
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

        async def agent_producer() -> None:
            try:
                async with asyncio.timeout(self._settings.turn_timeout_ms / 1000) as deadline:
                    await run_agent(deadline)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await out_q.put(
                    {
                        "type": "error",
                        "turn_id": turn_id,
                        "stage": "agent",
                        "status": status_for_exception(exc),
                        "detail": str(exc) or "The reply took too long.",
                    }
                )
                logger.error("[DUPLEX_TURN_FAILED] session=%s turn_id=%d error=%s after_ms=%s",
                             self._session_id, turn_id, type(exc).__name__, since_eou())
                await apologise(next_index)
            finally:
                reply_kind_known.set()
                await sentence_q.put(None)

        async def synthesize_sentence(index: int, text: str, chunk_q: asyncio.Queue[Any]) -> None:
            stats: dict[str, Any] = {"index": index}
            try:
                async with semaphore:
                    if not is_current():
                        return
                    stats["requested_ms"] = since_eou()
                    async with asyncio.timeout(_TTS_STALL_S) as limit:
                        # The voice must match what is written, not what the customer spoke.
                        language = script_language(text) or tts_language
                        async for pcm in self._tts.stream_synthesize(
                            spoken_car_names(text, language),
                            voice_id=self._voice_id,
                            language=language,
                            sample_rate=self._output_sample_rate,
                            stats=stats,
                        ):
                            if not is_current():
                                return
                            limit.reschedule(asyncio.get_running_loop().time() + _TTS_STALL_S)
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
                index, text, recorded = item
                chunk_q: asyncio.Queue[Any] = asyncio.Queue()
                if recorded is not None:
                    chunk_q.put_nowait(recorded)
                    chunk_q.put_nowait(None)
                else:
                    synth_tasks.append(asyncio.create_task(synthesize_sentence(index, text, chunk_q)))
                await ordered_q.put((index, chunk_q))

        async def replace_lost_reply(index: int) -> None:
            """No sentence could be synthesized: say so, and forget the reply, as it was never heard."""
            handle.tracker.mark_barge_in(played_indices=[])
            await self._orchestrator.apply_heard(handle.tracker)
            phrase = await self._fallback("retry")
            if phrase is None or phrase[1] is None or not is_current():
                return
            text, (pcm, rate) = phrase
            metrics["fallback_spoken"] = True
            await out_q.put({"type": "text", "turn_id": turn_id, "index": index, "text": text, "ms": since_eou()})
            await send_audio(index, pcm, rate)
            await out_q.put({"type": "audio_end", "turn_id": turn_id, "index": index, "ms": since_eou()})

        audio_seq = 0

        async def send_audio(index: int, pcm: bytes, rate: int) -> None:
            nonlocal audio_seq
            now = since_eou()
            handle.first_audio_sent = True
            if metrics["eou_to_first_audio_ms"] is None:
                metrics["eou_to_first_audio_ms"] = now
            await out_q.put(
                {
                    "type": "audio",
                    "turn_id": turn_id,
                    "index": index,
                    "seq": audio_seq,
                    "encoding": "pcm_s16le",
                    "sample_rate": rate,
                    "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                    "ms": now,
                }
            )
            audio_seq += 1

        async def tts_emitter() -> None:
            tts_failed = False
            try:
                while True:
                    item = await ordered_q.get()
                    if item is None or not is_current():
                        if tts_failed and not handle.first_audio_sent and is_current():
                            await replace_lost_reply(next_index)
                        return
                    index, chunk_q = item
                    while True:
                        chunk = await chunk_q.get()
                        if chunk is None or not is_current():
                            break
                        if isinstance(chunk, Exception):
                            tts_failed = True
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
                        await send_audio(index, *chunk)
                    if is_current():
                        await out_q.put({"type": "audio_end", "turn_id": turn_id, "index": index, "ms": since_eou()})
            finally:
                await out_q.put(_STREAM_DONE)

        ack_task = asyncio.create_task(delayed_ack())
        notice_task = asyncio.create_task(delayed_notice())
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
            for t in [ack_task, notice_task, agent_task, scheduler_task, emitter_task, *synth_tasks]:
                if not t.done():
                    t.cancel()
            await asyncio.gather(ack_task, notice_task, agent_task, scheduler_task, emitter_task, *synth_tasks, return_exceptions=True)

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
