"""End-to-end voice conversation pipeline connecting AudioPreprocessor, Sarvam STT, Claude Orchestrator, and Cartesia TTS."""

import asyncio
import base64
from collections.abc import AsyncIterator
from dataclasses import dataclass
import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from backend.agent.orchestrator import AgentOrchestrator
from backend.integrations.cartesia_client import (
    CartesiaTTSClient,
    TTSAuthError,
    TTSConfigurationError,
    TTSRateLimitError,
    TTSRequestError,
)
from backend.integrations.claude_client import (
    ConfigurationError,
    LLMAuthError,
    LLMRateLimitError,
    LLMRequestError,
)
from backend.integrations.sarvam_client import SarvamSTTClient, TranscriptionResult
from backend.services.audio_preprocessor import AudioPreprocessor, PreprocessedAudio
from backend.services.session_manager import SessionEndedError

logger = logging.getLogger(__name__)

_STREAM_DONE = object()


def status_for_exception(exc: BaseException) -> int:
    """HTTP-style status used for in-band streaming error events."""
    if isinstance(exc, (ConfigurationError, TTSConfigurationError)):
        return 503
    if isinstance(exc, (LLMRateLimitError, TTSRateLimitError)):
        return 429
    if isinstance(exc, SessionEndedError):
        return 409
    if isinstance(exc, (LLMRequestError, TTSRequestError, ValueError)):
        return 400
    if isinstance(exc, (LLMAuthError, TTSAuthError)):
        return 502
    return 502


@dataclass
class PreparedVoiceTurn:
    """Audio preprocessing + STT output, computed before streaming starts."""

    processed: PreprocessedAudio
    stt: TranscriptionResult
    request_started: float
    preprocess_ms: float
    stt_ms: float
    transcript_ready_ms: float


class EmptyTranscriptError(Exception):
    """Raised when Speech-to-Text produces an empty or whitespace-only transcript."""


class VoiceChatResult(BaseModel):
    """Complete result from one voice conversation turn."""

    session_id: str
    transcript: str
    detected_language: str | None = None
    reply_text: str
    tools_used: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    turn_count: int
    audio_bytes: bytes
    audio_content_type: str
    sample_rate: int
    audio_metadata: PreprocessedAudio
    timings_ms: dict[str, float]


class VoicePipeline:
    """Coordinates audio preprocessing -> STT -> agent reasoning/tools -> TTS."""

    def __init__(
        self,
        preprocessor: AudioPreprocessor,
        stt_client: SarvamSTTClient,
        orchestrator: AgentOrchestrator,
        tts_client: CartesiaTTSClient,
        max_tts_concurrency: int = 2,
    ) -> None:
        self._preprocessor = preprocessor
        self._stt = stt_client
        self._orchestrator = orchestrator
        self._tts = tts_client
        self._max_tts_concurrency = max(1, max_tts_concurrency)

    async def prepare_turn(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str | None = None,
        language_code: str = "unknown",
        request_started: float | None = None,
    ) -> PreparedVoiceTurn:
        """Preprocess + transcribe. Raises typed errors so routes can return proper HTTP codes."""
        started = request_started if request_started is not None else time.perf_counter()

        t0 = time.perf_counter()
        processed = self._preprocessor.preprocess(audio_bytes=audio_bytes, filename=filename, content_type=content_type)
        preprocess_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        stt_result = await self._stt.transcribe(
            audio_bytes=processed.audio_bytes,
            filename=processed.filename,
            content_type=processed.content_type,
            language_code=language_code,
        )
        stt_ms = (time.perf_counter() - t1) * 1000

        if not stt_result.transcript.strip():
            raise EmptyTranscriptError("No speech could be transcribed from the audio.")

        return PreparedVoiceTurn(
            processed=processed,
            stt=stt_result,
            request_started=started,
            preprocess_ms=round(preprocess_ms, 1),
            stt_ms=round(stt_ms, 1),
            transcript_ready_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    async def stream_turn(
        self,
        prepared: PreparedVoiceTurn,
        session_id: str | None = None,
        language_code: str = "unknown",
        voice_id: str | None = None,
        sample_rate: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream a voice turn: verified sentences -> Cartesia -> PCM audio chunks, in order.

        Events: transcript, claude_first_token, tool_start, tool_done, text, audio, audio_end,
        error, metrics, done. Timings (`ms`) are relative to request receipt.
        """
        rs = prepared.request_started

        def since() -> float:
            return round((time.perf_counter() - rs) * 1000, 1)

        out_q: asyncio.Queue = asyncio.Queue()
        sentence_q: asyncio.Queue = asyncio.Queue()
        ordered_q: asyncio.Queue = asyncio.Queue()
        semaphore = asyncio.Semaphore(self._max_tts_concurrency)
        tts_language = prepared.stt.language_code or language_code
        synth_tasks: list[asyncio.Task] = []
        tts_stats: list[dict[str, Any]] = []
        final_holder: dict[str, Any] = {}
        metrics: dict[str, Any] = {
            "preprocess_ms": prepared.preprocess_ms,
            "stt_ms": prepared.stt_ms,
            "transcript_ready_ms": prepared.transcript_ready_ms,
            "first_claude_token_ms": None,
            "first_tool_start_ms": None,
            "tools_done_ms": None,
            "first_speakable_text_ms": None,
            "first_tts_request_ms": None,
            "first_audio_chunk_ms": None,
            "last_audio_chunk_ms": None,
        }

        yield {
            "type": "transcript",
            "text": prepared.stt.transcript,
            "language": prepared.stt.language_code,
            "ms": prepared.transcript_ready_ms,
        }

        async def agent_producer() -> None:
            index = 0
            try:
                async for ev in self._orchestrator.process_message_stream(
                    message=prepared.stt.transcript,
                    session_id=session_id,
                ):
                    etype = ev["type"]
                    if etype == "speakable":
                        if metrics["first_speakable_text_ms"] is None:
                            metrics["first_speakable_text_ms"] = since()
                        await out_q.put({"type": "text", "index": index, "text": ev["text"], "ms": since()})
                        await sentence_q.put((index, ev["text"]))
                        index += 1
                    elif etype == "claude_first_token":
                        if metrics["first_claude_token_ms"] is None:
                            metrics["first_claude_token_ms"] = since()
                    elif etype == "tool_start":
                        if metrics["first_tool_start_ms"] is None:
                            metrics["first_tool_start_ms"] = since()
                        await out_q.put({"type": "tool_start", "names": ev["names"], "ms": since()})
                    elif etype == "tool_done":
                        metrics["tools_done_ms"] = since()
                        await out_q.put({"type": "tool_done", "timings": ev["timings"], "ms": since()})
                    elif etype == "final":
                        final_holder.update(ev)
            except Exception as exc:  # noqa: BLE001 - surfaced in-band to the client
                await out_q.put(
                    {"type": "error", "stage": "agent", "status": status_for_exception(exc), "detail": str(exc)}
                )
            finally:
                await sentence_q.put(None)

        async def synthesize_sentence(index: int, text: str, chunk_q: asyncio.Queue) -> None:
            stats: dict[str, Any] = {"index": index}
            try:
                async with semaphore:
                    stats["requested_ms"] = since()
                    if metrics["first_tts_request_ms"] is None:
                        metrics["first_tts_request_ms"] = stats["requested_ms"]
                    async for pcm in self._tts.stream_synthesize(
                        text,
                        voice_id=voice_id,
                        language=tts_language,
                        sample_rate=sample_rate,
                        stats=stats,
                    ):
                        await chunk_q.put((pcm, stats["sample_rate"]))
            except Exception as exc:  # noqa: BLE001
                await chunk_q.put(exc)
            finally:
                tts_stats.append(stats)
                await chunk_q.put(None)

        async def tts_scheduler() -> None:
            while True:
                item = await sentence_q.get()
                if item is None:
                    await ordered_q.put(None)
                    return
                index, text = item
                chunk_q: asyncio.Queue = asyncio.Queue()
                synth_tasks.append(asyncio.create_task(synthesize_sentence(index, text, chunk_q)))
                await ordered_q.put((index, chunk_q))

        async def tts_emitter() -> None:
            seq = 0
            try:
                while True:
                    item = await ordered_q.get()
                    if item is None:
                        return
                    index, chunk_q = item
                    while True:
                        chunk = await chunk_q.get()
                        if chunk is None:
                            break
                        if isinstance(chunk, Exception):
                            await out_q.put(
                                {
                                    "type": "error",
                                    "stage": "tts",
                                    "index": index,
                                    "status": status_for_exception(chunk),
                                    "detail": str(chunk),
                                }
                            )
                            continue
                        pcm, rate = chunk
                        now = since()
                        if metrics["first_audio_chunk_ms"] is None:
                            metrics["first_audio_chunk_ms"] = now
                        metrics["last_audio_chunk_ms"] = now
                        await out_q.put(
                            {
                                "type": "audio",
                                "index": index,
                                "seq": seq,
                                "encoding": "pcm_s16le",
                                "sample_rate": rate,
                                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                                "ms": now,
                            }
                        )
                        seq += 1
                    await out_q.put({"type": "audio_end", "index": index, "ms": since()})
            finally:
                await out_q.put(_STREAM_DONE)

        agent_task = asyncio.create_task(agent_producer())
        scheduler_task = asyncio.create_task(tts_scheduler())
        emitter_task = asyncio.create_task(tts_emitter())

        try:
            while True:
                event = await out_q.get()
                if event is _STREAM_DONE:
                    break
                yield event

            await agent_task
            agent_metrics = final_holder.get("metrics", {})
            metrics.update(
                {
                    "claude_iterations": agent_metrics.get("claude_iterations", []),
                    "tools": agent_metrics.get("tools", []),
                    "discarded_preamble_chars": agent_metrics.get("discarded_preamble_chars", 0),
                    "agent_total_ms": agent_metrics.get("agent_total_ms"),
                    "tts_sentences": sorted(tts_stats, key=lambda s: s["index"]),
                    "total_ms": since(),
                    "usage": {
                        "claude_calls": len(agent_metrics.get("claude_iterations", [])),
                        "claude_input_tokens": sum(
                            (i.get("input_tokens") or 0) for i in agent_metrics.get("claude_iterations", [])
                        ),
                        "claude_output_tokens": sum(
                            (i.get("output_tokens") or 0) for i in agent_metrics.get("claude_iterations", [])
                        ),
                        "cartesia_requests": len(tts_stats),
                        "cartesia_chars": sum(s.get("chars") or 0 for s in tts_stats),
                        "sarvam_audio_seconds": prepared.processed.duration_seconds,
                    },
                }
            )
            logger.info(
                "[VOICE_STREAM_DONE] session=%s first_token_ms=%s first_text_ms=%s first_audio_ms=%s total_ms=%s",
                final_holder.get("session_id"),
                metrics["first_claude_token_ms"],
                metrics["first_speakable_text_ms"],
                metrics["first_audio_chunk_ms"],
                metrics["total_ms"],
            )
            yield {"type": "metrics", "metrics": metrics}
            yield {
                "type": "done",
                "ok": bool(final_holder),
                "session_id": final_holder.get("session_id", session_id),
                "transcript": prepared.stt.transcript,
                "detected_language": prepared.stt.language_code,
                "reply_text": final_holder.get("reply_text", ""),
                "tools_used": final_holder.get("tools_used", []),
                "tool_calls": final_holder.get("tool_calls", []),
                "turn_count": final_holder.get("turn_count"),
                "audio_metadata": {
                    "audio_format": prepared.processed.audio_format,
                    "mode": prepared.processed.mode,
                    "sample_rate": prepared.processed.sample_rate,
                    "channels": prepared.processed.channels,
                    "duration_seconds": prepared.processed.duration_seconds,
                    "transforms_applied": prepared.processed.transforms_applied,
                },
            }
        finally:
            for task in [agent_task, scheduler_task, emitter_task, *synth_tasks]:
                if not task.done():
                    task.cancel()
            await asyncio.gather(agent_task, scheduler_task, emitter_task, *synth_tasks, return_exceptions=True)

    async def process_voice_turn(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str | None = None,
        session_id: str | None = None,
        language_code: str = "unknown",
        voice_id: str | None = None,
        sample_rate: int | None = None,
    ) -> VoiceChatResult:
        """Execute a complete voice turn and return text, tools, audio, and timings."""
        total_start = time.perf_counter()

        t0 = time.perf_counter()
        processed = self._preprocessor.preprocess(
            audio_bytes=audio_bytes,
            filename=filename,
            content_type=content_type,
        )
        preprocess_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        stt_result = await self._stt.transcribe(
            audio_bytes=processed.audio_bytes,
            filename=processed.filename,
            content_type=processed.content_type,
            language_code=language_code,
        )
        stt_ms = (time.perf_counter() - t1) * 1000

        if not stt_result.transcript.strip():
            raise EmptyTranscriptError("No speech could be transcribed from the audio.")

        t2 = time.perf_counter()
        agent_result = await self._orchestrator.process_message(
            message=stt_result.transcript,
            session_id=session_id,
        )
        agent_ms = (time.perf_counter() - t2) * 1000

        tts_language = stt_result.language_code or language_code
        t3 = time.perf_counter()
        tts_result = await self._tts.synthesize(
            text=agent_result.reply_text,
            voice_id=voice_id,
            language=tts_language,
            sample_rate=sample_rate,
        )
        tts_ms = (time.perf_counter() - t3) * 1000

        total_ms = (time.perf_counter() - total_start) * 1000
        timings_ms = {
            "preprocess": round(preprocess_ms, 1),
            "stt": round(stt_ms, 1),
            "agent": round(agent_ms, 1),
            "tts": round(tts_ms, 1),
            "total": round(total_ms, 1),
        }

        logger.info(
            "[VOICE_PIPELINE_DONE] session=%s turn=%d tools_used=%s timings_ms=%s",
            agent_result.session_id,
            agent_result.turn_count,
            agent_result.tools_used,
            timings_ms,
        )

        return VoiceChatResult(
            session_id=agent_result.session_id,
            transcript=stt_result.transcript,
            detected_language=stt_result.language_code,
            reply_text=agent_result.reply_text,
            tools_used=agent_result.tools_used,
            tool_calls=agent_result.tool_calls,
            turn_count=agent_result.turn_count,
            audio_bytes=tts_result.audio_bytes,
            audio_content_type=tts_result.content_type,
            sample_rate=tts_result.sample_rate,
            audio_metadata=processed,
            timings_ms=timings_ms,
        )
