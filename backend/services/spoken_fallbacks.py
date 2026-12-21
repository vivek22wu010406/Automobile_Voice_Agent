"""Short recorded phrases for when the live reply is late or fails, so a caller never hears silence.

They are synthesized once and kept on disk (see AcknowledgementAudioCache), so they play even while
Claude or the speech provider is unavailable.
"""

import asyncio
import logging
from typing import Literal

from backend.config.settings import Settings
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.services.ack_audio import ACK_TEXT, AcknowledgementAudioCache
from backend.services.greeting import wav_to_pcm16

logger = logging.getLogger(__name__)

Kind = Literal["check", "wait", "retry"]

PHRASES: dict[Kind, dict[str, str]] = {
    # A lookup is running. (In English the page plays its own copy of this one.)
    "check": {
        "en": ACK_TEXT,
        "te": "తప్పకుండా, ఇప్పుడే చూసి చెబుతాను.",
        "hi": "ज़रूर, अभी देखकर बताती हूँ।",
    },
    # The reply is taking longer than usual.
    "wait": {
        "en": "One moment, please.",
        "te": "ఒక్క క్షణం, దయచేసి.",
        "hi": "एक क्षण, कृपया।",
    },
    # The reply failed; the customer's words were not answered.
    "retry": {
        "en": "I'm sorry, I had a small problem just now. Could you please say that again?",
        "te": "క్షమించండి, ఇప్పుడు చిన్న సమస్య వచ్చింది. దయచేసి మళ్ళీ చెప్పగలరా?",
        "hi": "माफ़ कीजिए, अभी एक छोटी सी समस्या आ गई। क्या आप कृपया दोबारा कह सकते हैं?",
    },
}
# A phrase that is not recorded yet needs the speech provider, which may be what is failing.
_MAX_WAIT_S = 2.0


class SpokenFallbacks:
    def __init__(self, settings: Settings, tts_client: CartesiaTTSClient) -> None:
        self._caches = {
            (kind, language): AcknowledgementAudioCache(settings, tts_client, text=text, language=language)
            for kind, texts in PHRASES.items()
            for language, text in texts.items()
        }

    async def get(self, kind: Kind, language: str | None) -> tuple[str, tuple[bytes, int] | None]:
        """(text, (pcm, sample_rate)) in the caller's language; audio is None if it was never recorded."""
        cache = self._caches.get((kind, language or "en")) or self._caches[(kind, "en")]
        try:
            async with asyncio.timeout(_MAX_WAIT_S):
                return cache.text, wav_to_pcm16(await cache.get_audio())
        except Exception as exc:  # noqa: BLE001 - last resort: the text is still shown
            logger.error("[FALLBACK_AUDIO] kind=%s language=%s unavailable: %s", kind, language, type(exc).__name__)
            return cache.text, None

    async def prewarm(self) -> None:
        for cache in self._caches.values():
            await cache.prewarm()
