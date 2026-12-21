"""Sarvam AI Speech-to-Text integration module (STT only; never LLM or TTS)."""

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.types.realtime_audio_input import RealtimeAudioInput
from sarvamai.types.realtime_flush import RealtimeFlush
from sarvamai.types.realtime_ping import RealtimePing

from backend.agent.vocabulary import build_stt_keyterms
from backend.config.logging_utils import mask_sensitive_text
from backend.config.settings import Settings

logger = logging.getLogger(__name__)

# Sarvam realtime "fast" mode caps individual audio_input frames at 16,000 raw bytes.
_MAX_REALTIME_PCM_CHUNK_BYTES = 6400  # 200 ms at 16 kHz mono 16-bit PCM

# Default recognition bias: Hyundai models, Hyderabad localities and pricing terms (see vocabulary.py).
# `SarvamSTTClient.configure_vocabulary()` replaces it with the dealership's own catalog at startup.
DEALERSHIP_KEYTERMS: tuple[str, ...] = tuple(build_stt_keyterms("Hyundai"))


class STTError(Exception):
    """Base exception for Speech-to-Text failures."""


class STTConfigurationError(STTError):
    """Raised when SARVAM_API_KEY is missing or invalidly configured."""


class STTAuthError(STTError):
    """Raised when Sarvam AI authentication fails."""


class STTRateLimitError(STTError):
    """Raised when Sarvam AI rate limits or quotas are exceeded."""


class STTRequestError(STTError):
    """Raised when Sarvam AI rejects the audio upload or request parameters."""


class STTServiceError(STTError):
    """Raised when Sarvam AI is unreachable or returns a server error."""


class TranscriptionResult(BaseModel):
    """Structured speech-to-text transcription returned by SarvamSTTClient."""

    transcript: str
    language_code: str | None = None
    model: str
    provider: str = "sarvam"


class STTStreamEvent(BaseModel):
    """Normalized live streaming event emitted by SarvamStreamingSession."""

    kind: Literal["session_begin", "speech_start", "partial", "speech_end", "final", "error"]
    utterance_idx: int = 0
    text: str = ""
    language_code: str | None = None
    confidence: float | None = None
    is_fatal: bool = False
    error_code: str | None = None


_LANGUAGE_ALIASES: dict[str, str] = {
    "": "unknown",
    "auto": "unknown",
    "unknown": "unknown",
    "en": "en-IN",
    "english": "en-IN",
    "en-in": "en-IN",
    "te": "te-IN",
    "telugu": "te-IN",
    "te-in": "te-IN",
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "hi-in": "hi-IN",
}

_REALTIME_LANGUAGE_ALIASES: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "unknown": "auto",
    "en": "en-IN",
    "english": "en-IN",
    "en-in": "en-IN",
    "te": "te-IN",
    "telugu": "te-IN",
    "te-in": "te-IN",
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "hi-in": "hi-IN",
    "od-in": "or-IN",
}


def normalize_language_code(language_code: str | None) -> str:
    """Normalize user-friendly language inputs into Sarvam batch/standard BCP-47 language codes."""
    if language_code is None:
        return "unknown"
    cleaned = language_code.strip()
    lower = cleaned.lower()
    if lower in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[lower]
    return cleaned


def normalize_realtime_language_code(language_code: str | None) -> str:
    """Normalize user-friendly language inputs into Sarvam realtime streaming language codes."""
    if language_code is None:
        return "auto"
    cleaned = language_code.strip()
    lower = cleaned.lower()
    if lower in _REALTIME_LANGUAGE_ALIASES:
        return _REALTIME_LANGUAGE_ALIASES[lower]
    return cleaned


class SarvamStreamingSession:
    """Bidirectional adapter over Sarvam's official async WebSocket STT streaming socket."""

    def __init__(self, socket: Any, *, mode: Literal["realtime", "standard"], sample_rate: int) -> None:
        self._socket = socket
        self._mode = mode
        self._sample_rate = sample_rate
        self._std_utterance_idx = 0
        self._closed = False

    @property
    def mode(self) -> Literal["realtime", "standard"]:
        return self._mode

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    async def send_pcm(self, pcm_bytes: bytes) -> None:
        """Stream raw mono 16-bit little-endian PCM bytes in safe frame sizes."""
        if not pcm_bytes or self._closed:
            return
        # Align to 2-byte int16 sample boundary.
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return
        aligned = pcm_bytes[:usable]
        for offset in range(0, usable, _MAX_REALTIME_PCM_CHUNK_BYTES):
            chunk = aligned[offset : offset + _MAX_REALTIME_PCM_CHUNK_BYTES]
            b64 = base64.b64encode(chunk).decode("ascii")
            if self._mode == "realtime":
                await self._socket.send_realtime_audio_input(RealtimeAudioInput(audio=b64))
            else:
                await self._socket.transcribe(audio=b64, encoding="audio/wav", sample_rate=self._sample_rate)

    async def flush(self) -> None:
        """Force Sarvam to finalize any buffered speech."""
        if self._closed:
            return
        if self._mode == "realtime":
            await self._socket.send_realtime_flush(RealtimeFlush())
        else:
            await self._socket.flush()

    async def ping(self) -> None:
        """Send keep-alive ping on realtime WebSocket connections."""
        if self._closed:
            return
        if self._mode == "realtime" and hasattr(self._socket, "send_realtime_ping"):
            await self._socket.send_realtime_ping(RealtimePing())

    def mark_closed(self) -> None:
        self._closed = True

    async def events(self) -> AsyncIterator[STTStreamEvent]:
        """Yield normalized partial, final, VAD, and error events until the socket closes."""
        while not self._closed:
            try:
                msg = await self._socket.recv()
            except Exception as exc:
                self._closed = True
                exc_name = type(exc).__name__
                # Normal WebSocket closure when context exits.
                if "ConnectionClosed" in exc_name or isinstance(exc, StopAsyncIteration):
                    return
                logger.warning("[SARVAM_WS_CLOSED] mode=%s reason=%s", self._mode, exc_name)
                return

            parsed = self._normalize_message(msg)
            if parsed is not None:
                yield parsed
                if parsed.kind == "error" and parsed.is_fatal:
                    self._closed = True
                    return

    def _normalize_message(self, msg: Any) -> STTStreamEvent | None:
        if self._mode == "realtime":
            ev_name = getattr(msg, "event", None) or (msg.get("event") if isinstance(msg, dict) else None)
            if ev_name == "session.begin":
                return STTStreamEvent(kind="session_begin")
            if ev_name == "vad.speech_start":
                return STTStreamEvent(
                    kind="speech_start",
                    utterance_idx=int(self._field(msg, "utterance_idx", 0) or 0),
                    confidence=self._field(msg, "confidence", None),
                )
            if ev_name == "vad.speech_end":
                return STTStreamEvent(
                    kind="speech_end",
                    utterance_idx=int(self._field(msg, "utterance_idx", 0) or 0),
                    confidence=self._field(msg, "confidence", None),
                )
            if ev_name == "transcript.partial":
                text = (self._field(msg, "text", "") or "").strip()
                return STTStreamEvent(
                    kind="partial",
                    utterance_idx=int(self._field(msg, "utterance_idx", 0) or 0),
                    text=text,
                    language_code=self._field(msg, "language", None),
                )
            if ev_name == "transcript.final":
                text = (self._field(msg, "text", "") or "").strip()
                lang = self._field(msg, "language", None)
                logger.info(
                    "[SARVAM_WS_FINAL] mode=realtime utt=%s lang=%s text=\"%s\"",
                    self._field(msg, "utterance_idx", 0),
                    lang,
                    mask_sensitive_text(text),
                )
                return STTStreamEvent(
                    kind="final",
                    utterance_idx=int(self._field(msg, "utterance_idx", 0) or 0),
                    text=text,
                    language_code=lang,
                    confidence=self._field(msg, "language_confidence", None),
                )
            if ev_name == "error":
                code = str(self._field(msg, "code", "unknown"))
                message = str(self._field(msg, "message", "Sarvam streaming error"))
                fatal = bool(self._field(msg, "is_fatal", False))
                logger.error("[SARVAM_WS_ERROR] code=%s fatal=%s", code, fatal)
                return STTStreamEvent(
                    kind="error",
                    text=message,
                    error_code=code,
                    is_fatal=fatal,
                )
            return None

        # Standard /speech-to-text/ws fallback normalization
        mtype = self._field(msg, "type", None)
        data = self._field(msg, "data", None)
        if mtype == "events" and data is not None:
            sig = str(self._field(data, "signal_type", "") or "").upper()
            if "START" in sig:
                return STTStreamEvent(kind="speech_start", utterance_idx=self._std_utterance_idx)
            if "END" in sig:
                return STTStreamEvent(kind="speech_end", utterance_idx=self._std_utterance_idx)
            return None
        if mtype == "data" and data is not None:
            text = (self._field(data, "transcript", "") or "").strip()
            lang = self._field(data, "language_code", None)
            idx = self._std_utterance_idx
            self._std_utterance_idx += 1
            logger.info(
                "[SARVAM_WS_FINAL] mode=standard utt=%d lang=%s text=\"%s\"",
                idx,
                lang,
                mask_sensitive_text(text),
            )
            return STTStreamEvent(kind="final", utterance_idx=idx, text=text, language_code=lang)
        if mtype == "error":
            err_msg = str(self._field(data, "message", "Sarvam streaming error")) if data else "Sarvam streaming error"
            return STTStreamEvent(kind="error", text=err_msg, error_code="stream_error", is_fatal=True)
        return None

    @staticmethod
    def _field(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)


class SarvamSTTClient:
    """Async wrapper around the official Sarvam AI Python SDK for Speech-to-Text."""

    def __init__(self, settings: Settings, sdk_client: Any | None = None) -> None:
        self._settings = settings
        self._client = sdk_client
        self._keyterms: tuple[str, ...] = DEALERSHIP_KEYTERMS
        self._context_prompt: str | None = None

        if self._client is None and settings.has_sarvam_key():
            self._client = AsyncSarvamAI(
                api_subscription_key=settings.sarvam_api_key.get_secret_value().strip(),
                timeout=30.0,
            )

    def configure_vocabulary(self, keyterms: list[str] | tuple[str, ...], context_prompt: str | None = None) -> None:
        """Set the recognition bias (key terms, at most 50, or none) and the context prompt for new streams."""
        self._keyterms = tuple(keyterms)[:50]
        self._context_prompt = context_prompt or None
        logger.info(
            "[SARVAM_VOCABULARY] keyterms=%d context_prompt=%s", len(self._keyterms), bool(self._context_prompt)
        )

    def _ensure_client(self) -> Any:
        if self._client is None:
            raise STTConfigurationError(
                "SARVAM_API_KEY is not configured. Please set a valid key in your .env file."
            )
        return self._client

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str = "audio/wav",
        language_code: str | None = "unknown",
    ) -> TranscriptionResult:
        """Transcribe audio bytes into text using Sarvam AI's speech-to-text API."""
        if not audio_bytes:
            raise STTRequestError("Cannot transcribe empty audio payload.")

        client = self._ensure_client()
        normalized_lang = normalize_language_code(language_code)
        started = time.perf_counter()

        logger.info(
            "[SARVAM_STT_REQUEST] model=%s language=%s bytes=%d content_type=%s",
            self._settings.sarvam_stt_model,
            normalized_lang,
            len(audio_bytes),
            content_type,
        )

        try:
            response = await client.speech_to_text.transcribe(
                file=(filename, audio_bytes, content_type),
                model=self._settings.sarvam_stt_model,
                mode="transcribe",
                language_code=normalized_lang,
            )
        except ApiError as exc:
            status_code = exc.status_code or 502
            logger.error("[SARVAM_STT_ERROR] status=%s", status_code)
            if status_code in (401, 403):
                raise STTAuthError("Authentication with Sarvam AI failed. Please verify SARVAM_API_KEY.") from exc
            if status_code == 429:
                raise STTRateLimitError("Sarvam AI rate limit reached. Please try again shortly.") from exc
            if status_code in (400, 413, 415, 422):
                raise STTRequestError(f"Sarvam AI rejected the audio request (status {status_code}).") from exc
            raise STTServiceError(f"Sarvam AI returned server error (status {status_code}).") from exc
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            logger.error("[SARVAM_STT_ERROR] network_error=%s", type(exc).__name__)
            raise STTServiceError("Unable to reach Sarvam AI right now. Please try again.") from exc
        except Exception as exc:
            logger.exception("[SARVAM_STT_ERROR] unexpected=%s", type(exc).__name__)
            raise STTServiceError(f"Unexpected Sarvam STT failure: {type(exc).__name__}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        transcript = self._extract_field(response, "transcript", "") or ""
        detected_lang = self._extract_field(response, "language_code", normalized_lang)

        logger.info(
            "[SARVAM_STT_RESPONSE] language=%s elapsed_ms=%.1f transcript=\"%s\"",
            detected_lang,
            elapsed_ms,
            mask_sensitive_text(transcript),
        )

        return TranscriptionResult(
            transcript=transcript.strip(),
            language_code=detected_lang,
            model=self._settings.sarvam_stt_model,
        )

    @asynccontextmanager
    async def connect_streaming(
        self,
        *,
        language_code: str | None = "auto",
        sample_rate: int | None = None,
        use_realtime: bool = True,
        keyterms: tuple[str, ...] | list[str] | None = None,
    ) -> AsyncIterator[SarvamStreamingSession]:
        """Open a live streaming STT WebSocket session (realtime saaras:v4 with standard fallback)."""
        client = self._ensure_client()
        rate = sample_rate if sample_rate in (8000, 16000) else self._settings.stt_stream_sample_rate
        if rate not in (8000, 16000):
            rate = 16000
        terms = self._keyterms if keyterms is None else keyterms
        keyterms_json = json.dumps(list(terms)[:50]) if terms else None
        realtime_extra: dict[str, Any] = {}
        if self._context_prompt:
            realtime_extra["prompt"] = self._context_prompt

        if use_realtime and hasattr(client, "speech_to_text_realtime_streaming"):
            rt_lang = normalize_realtime_language_code(language_code)
            try:
                logger.info(
                    "[SARVAM_WS_CONNECT] mode=realtime model=%s lang=%s rate=%d stream_type=%s",
                    self._settings.sarvam_stt_model,
                    rt_lang,
                    rate,
                    self._settings.stt_stream_type,
                )
                async with client.speech_to_text_realtime_streaming.connect(
                    language_code=rt_lang,
                    model=self._settings.sarvam_stt_model,
                    stream_type=self._settings.stt_stream_type,
                    mode="transcribe",
                    endpointing="vad",
                    encoding="linear16",
                    sample_rate=str(rate),
                    silence_duration_ms=str(self._settings.stt_silence_duration_ms),
                    min_speech_duration_ms=str(self._settings.stt_min_speech_duration_ms),
                    keyterms=keyterms_json,
                    **realtime_extra,
                ) as ws:
                    session = SarvamStreamingSession(ws, mode="realtime", sample_rate=rate)
                    try:
                        yield session
                    finally:
                        session.mark_closed()
                return
            except Exception as exc:
                # If realtime endpoint rejects with 4000 (e.g. tier fallback), try standard streaming WS.
                err_text = str(exc)
                if "4000" not in err_text and "beta" not in err_text.lower():
                    logger.error("[SARVAM_WS_CONNECT_ERROR] mode=realtime error=%s", type(exc).__name__)
                    raise STTServiceError(f"Unable to open Sarvam realtime STT stream: {type(exc).__name__}") from exc
                logger.warning("[SARVAM_WS_FALLBACK] realtime rejected; falling back to standard streaming WS")

        std_lang = normalize_language_code(language_code)
        logger.info(
            "[SARVAM_WS_CONNECT] mode=standard model=%s lang=%s rate=%d",
            self._settings.sarvam_stt_model,
            std_lang,
            rate,
        )
        try:
            async with client.speech_to_text_streaming.connect(
                language_code=std_lang,
                model=self._settings.sarvam_stt_model,
                mode="transcribe",
                sample_rate=str(rate),
                input_audio_codec="pcm_s16le",
                vad_signals="true",
                flush_signal="true",
                high_vad_sensitivity="true",
                keyterms=keyterms_json,
            ) as ws:
                session = SarvamStreamingSession(ws, mode="standard", sample_rate=rate)
                try:
                    yield session
                finally:
                    session.mark_closed()
        except Exception as exc:
            logger.error("[SARVAM_WS_CONNECT_ERROR] mode=standard error=%s", type(exc).__name__)
            raise STTServiceError(f"Unable to open Sarvam streaming STT session: {type(exc).__name__}") from exc

    @staticmethod
    def _extract_field(response: Any, key: str, default: Any = None) -> Any:
        if isinstance(response, dict):
            return response.get(key, default)
        return getattr(response, key, default)
