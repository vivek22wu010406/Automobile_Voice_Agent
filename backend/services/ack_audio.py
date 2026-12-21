"""Cached acknowledgement audio ("Certainly, let me check that for you.").

Generated once with the configured Cartesia voice/settings, kept in memory, and persisted
to a local cache file keyed by the synthesis parameters so restarts do not re-spend TTS
credits. The browser downloads it once and plays it locally the instant a recording is
submitted, in parallel with backend processing.
"""

import asyncio
import hashlib
import logging
from pathlib import Path

from backend.config.settings import PROJECT_ROOT, Settings
from backend.integrations.cartesia_client import CartesiaTTSClient

logger = logging.getLogger(__name__)

ACK_TEXT = "Certainly, let me check that for you."
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "ack_audio"


class AcknowledgementAudioCache:
    """Lazily synthesizes and caches the acknowledgement WAV."""

    def __init__(
        self,
        settings: Settings,
        tts_client: CartesiaTTSClient,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        text: str = ACK_TEXT,
        language: str = "en",
    ) -> None:
        self._settings = settings
        self._tts = tts_client
        self._cache_dir = cache_dir
        self._text = text
        self._language = language
        self._audio: bytes | None = None
        self._lock = asyncio.Lock()

    @property
    def text(self) -> str:
        return self._text

    @property
    def cache_key(self) -> str:
        """Stable hash of every parameter that affects the generated audio."""
        s = self._settings
        raw = "|".join(
            [
                self._text,
                s.cartesia_tts_model,
                s.cartesia_voice_id,
                str(s.cartesia_sample_rate),
                f"{s.cartesia_speed:.3f}",
                f"{s.cartesia_volume:.3f}",
                s.cartesia_api_version,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _cache_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"ack_{self.cache_key}.wav"

    async def get_audio(self) -> bytes:
        """Return cached acknowledgement WAV bytes, synthesizing at most once."""
        if self._audio is not None:
            return self._audio

        async with self._lock:
            if self._audio is not None:
                return self._audio

            path = self._cache_path()
            if path is not None and path.exists() and path.stat().st_size > 44:
                self._audio = path.read_bytes()
                logger.info("[ACK_AUDIO] loaded from disk cache bytes=%d key=%s", len(self._audio), self.cache_key)
                return self._audio

            result = await self._tts.synthesize(text=self._text, language=self._language)
            self._audio = result.audio_bytes
            logger.info("[ACK_AUDIO] synthesized via Cartesia bytes=%d chars=%d", len(self._audio), len(self._text))

            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(self._audio)
                except OSError as exc:
                    logger.warning("[ACK_AUDIO] could not write disk cache: %s", exc)
            return self._audio

    async def prewarm(self) -> None:
        """Best-effort background warm-up (also warms the Cartesia connection pool)."""
        try:
            await self.get_audio()
        except Exception as exc:  # noqa: BLE001 - startup warm-up must never crash the app
            logger.warning("[ACK_AUDIO] prewarm skipped: %s", type(exc).__name__)
