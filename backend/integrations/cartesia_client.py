"""Cartesia AI Text-to-Speech integration module (TTS only; never STT or LLM)."""

import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel

from backend.config.logging_utils import mask_sensitive_text
from backend.config.settings import Settings

logger = logging.getLogger(__name__)


class TTSError(Exception):
    """Base exception for Text-to-Speech failures."""


class TTSConfigurationError(TTSError):
    """Raised when CARTESIA_API_KEY is missing or unconfigured."""


class TTSAuthError(TTSError):
    """Raised when Cartesia AI authentication fails."""


class TTSRateLimitError(TTSError):
    """Raised when Cartesia AI rate limits or quotas are exceeded."""


class TTSRequestError(TTSError):
    """Raised when Cartesia AI rejects the synthesis request parameters."""


class TTSServiceError(TTSError):
    """Raised when Cartesia AI is unreachable, returns a server error, or yields empty audio."""


class SpeechSynthesisResult(BaseModel):
    """Generated speech audio bytes and synthesis metadata."""

    audio_bytes: bytes
    content_type: str = "audio/wav"
    sample_rate: int
    model_id: str
    voice_id: str
    provider: str = "cartesia"


_TTS_LANGUAGE_ALIASES: dict[str, str] = {
    "": "en",
    "unknown": "en",
    "auto": "en",
    "english": "en",
    "en": "en",
    "en-in": "en",
    "en-us": "en",
    "en-gb": "en",
    "telugu": "te",
    "te": "te",
    "te-in": "te",
    "hindi": "hi",
    "hi": "hi",
    "hi-in": "hi",
}

# Minimum PCM bytes per streamed chunk (100 ms at 8 kHz, 16-bit mono) to limit event overhead.
_MIN_STREAM_CHUNK_BYTES = 1600


def normalize_tts_language(language: str | None) -> str:
    """Normalize BCP-47 or human language tags to Cartesia ISO-639-1 codes."""
    if not language:
        return "en"
    cleaned = language.strip().lower()
    if cleaned in _TTS_LANGUAGE_ALIASES:
        return _TTS_LANGUAGE_ALIASES[cleaned]
    if "-" in cleaned:
        return cleaned.split("-", 1)[0]
    return cleaned


class CartesiaTTSClient:
    """Async HTTP client for Cartesia AI's /tts/bytes endpoint with a persistent connection pool."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client = http_client is None

    def _get_api_key(self) -> str:
        if not self._settings.has_cartesia_key():
            raise TTSConfigurationError(
                "CARTESIA_API_KEY is not configured. Please set a valid key in your .env file."
            )
        return self._settings.cartesia_api_key.get_secret_value().strip()

    def _get_http_client(self) -> httpx.AsyncClient:
        """Return a reused AsyncClient so TCP/TLS connections are kept alive across requests."""
        if self._client is None or (self._owns_client and self._client.is_closed):
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5, keepalive_expiry=120.0),
            )
            self._owns_client = True
            logger.info("[CARTESIA_HTTP] created persistent connection pool")
        return self._client

    async def aclose(self) -> None:
        """Close the owned connection pool (no-op for injected clients)."""
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            logger.info("[CARTESIA_HTTP] closed persistent connection pool")

    def _build_request(
        self,
        text: str,
        voice_id: str | None,
        language: str | None,
        sample_rate: int | None,
        speed: float | None,
        volume: float | None,
        container: str,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        clean_text = text.strip()
        if not clean_text:
            raise TTSRequestError("Cannot synthesize empty text.")

        api_key = self._get_api_key()
        selected_voice = (voice_id or self._settings.cartesia_voice_id).strip()
        effective_sample_rate = sample_rate if sample_rate is not None else self._settings.cartesia_sample_rate
        effective_speed = speed if speed is not None else self._settings.cartesia_speed
        effective_volume = volume if volume is not None else self._settings.cartesia_volume
        normalized_lang = normalize_tts_language(language)

        headers = {
            "X-API-Key": api_key,
            "Cartesia-Version": self._settings.cartesia_api_version,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model_id": self._settings.cartesia_tts_model,
            "transcript": clean_text,
            "voice": {"mode": "id", "id": selected_voice},
            "output_format": {
                "container": container,
                "encoding": "pcm_s16le",
                "sample_rate": effective_sample_rate,
            },
            "generation_config": {
                "speed": effective_speed,
                "volume": effective_volume,
            },
            "language": normalized_lang,
        }
        meta = {
            "text": clean_text,
            "voice_id": selected_voice,
            "sample_rate": effective_sample_rate,
            "speed": effective_speed,
            "volume": effective_volume,
            "language": normalized_lang,
        }

        logger.info(
            "[CARTESIA_TTS_REQUEST] url=%s version=%s model=%s voice=%s lang=%s rate=%d speed=%.2f vol=%.2f container=%s chars=%d text=\"%s\"",
            self._settings.cartesia_api_url,
            self._settings.cartesia_api_version,
            self._settings.cartesia_tts_model,
            selected_voice,
            normalized_lang,
            effective_sample_rate,
            effective_speed,
            effective_volume,
            container,
            len(clean_text),
            mask_sensitive_text(clean_text),
        )
        return headers, payload, meta

    @staticmethod
    def _raise_for_status(status_code: int) -> None:
        if status_code in (401, 403):
            logger.error("[CARTESIA_TTS_ERROR] auth_status=%d", status_code)
            raise TTSAuthError("Authentication with Cartesia AI failed. Please verify CARTESIA_API_KEY.")
        if status_code == 429:
            logger.warning("[CARTESIA_TTS_ERROR] rate_limit_status=429")
            raise TTSRateLimitError("Cartesia AI rate limit reached. Please try again shortly.")
        if status_code in (400, 422):
            logger.error("[CARTESIA_TTS_ERROR] invalid_request_status=%d", status_code)
            raise TTSRequestError(f"Cartesia AI rejected the synthesis request (status {status_code}).")
        if status_code != 200:
            logger.error("[CARTESIA_TTS_ERROR] server_status=%d", status_code)
            raise TTSServiceError(f"Cartesia AI returned server error (status {status_code}).")

    async def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        language: str | None = "en",
        sample_rate: int | None = None,
        speed: float | None = None,
        volume: float | None = None,
    ) -> SpeechSynthesisResult:
        """Convert response text into a complete playable WAV via Cartesia /tts/bytes."""
        headers, payload, meta = self._build_request(
            text, voice_id, language, sample_rate, speed, volume, container="wav"
        )
        started = time.perf_counter()

        try:
            response = await self._get_http_client().post(
                self._settings.cartesia_api_url,
                headers=headers,
                json=payload,
            )
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            logger.error("[CARTESIA_TTS_ERROR] network_error=%s", type(exc).__name__)
            raise TTSServiceError("Unable to reach Cartesia AI right now. Please try again.") from exc
        except httpx.HTTPError as exc:
            logger.error("[CARTESIA_TTS_ERROR] http_error=%s", type(exc).__name__)
            raise TTSServiceError(f"Cartesia HTTP request error: {type(exc).__name__}") from exc

        self._raise_for_status(response.status_code)

        audio_bytes = response.content
        if not audio_bytes:
            logger.error("[CARTESIA_TTS_ERROR] empty_audio_returned")
            raise TTSServiceError("Cartesia AI returned an empty audio stream.")

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "[CARTESIA_TTS_RESPONSE] bytes=%d elapsed_ms=%.1f model=%s rate=%d",
            len(audio_bytes),
            elapsed_ms,
            self._settings.cartesia_tts_model,
            meta["sample_rate"],
        )

        return SpeechSynthesisResult(
            audio_bytes=audio_bytes,
            content_type="audio/wav",
            sample_rate=meta["sample_rate"],
            model_id=self._settings.cartesia_tts_model,
            voice_id=meta["voice_id"],
        )

    async def stream_synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        language: str | None = "en",
        sample_rate: int | None = None,
        speed: float | None = None,
        volume: float | None = None,
        stats: dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream raw pcm_s16le audio for `text` as it arrives from Cartesia.

        Yields even-length PCM byte chunks (whole 16-bit samples). If `stats` is provided it is
        filled with `ttfb_ms` (first audio byte), `total_ms`, `bytes`, and `sample_rate`.
        """
        headers, payload, meta = self._build_request(
            text, voice_id, language, sample_rate, speed, volume, container="raw"
        )
        started = time.perf_counter()
        info = stats if stats is not None else {}
        info.update({"sample_rate": meta["sample_rate"], "chars": len(meta["text"]), "bytes": 0, "ttfb_ms": None})

        try:
            async with self._get_http_client().stream(
                "POST",
                self._settings.cartesia_api_url,
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    self._raise_for_status(response.status_code)

                pending = b""
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    if info["ttfb_ms"] is None:
                        info["ttfb_ms"] = round((time.perf_counter() - started) * 1000, 1)
                    pending += chunk
                    if len(pending) >= _MIN_STREAM_CHUNK_BYTES:
                        usable = len(pending) - (len(pending) % 2)
                        out, pending = pending[:usable], pending[usable:]
                        info["bytes"] += len(out)
                        yield out
                usable = len(pending) - (len(pending) % 2)
                if usable > 0:
                    info["bytes"] += usable
                    yield pending[:usable]
        except TTSError:
            raise
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            logger.error("[CARTESIA_TTS_ERROR] network_error=%s", type(exc).__name__)
            raise TTSServiceError("Unable to reach Cartesia AI right now. Please try again.") from exc
        except httpx.HTTPError as exc:
            logger.error("[CARTESIA_TTS_ERROR] http_error=%s", type(exc).__name__)
            raise TTSServiceError(f"Cartesia HTTP request error: {type(exc).__name__}") from exc

        info["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if info["bytes"] == 0:
            logger.error("[CARTESIA_TTS_ERROR] empty_audio_returned")
            raise TTSServiceError("Cartesia AI returned an empty audio stream.")

        logger.info(
            "[CARTESIA_TTS_STREAM] bytes=%d ttfb_ms=%s total_ms=%s rate=%d chars=%d",
            info["bytes"],
            info["ttfb_ms"],
            info["total_ms"],
            meta["sample_rate"],
            len(meta["text"]),
        )
