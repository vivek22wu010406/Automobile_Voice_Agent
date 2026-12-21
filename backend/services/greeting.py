"""Welcome greeting: one owner for its words, its cached audio and whether the customer heard it.

The text comes from `build_greeting(settings.dealership_name)` and lives in the audio cache, so the
spoken words, the transcript and what Claude is told can never differ. Lifecycle state is stored on
the `ConversationSession`, which makes "once per session" hold across reconnections.
"""

import base64
from collections.abc import Callable
import logging
from typing import Any

from backend.services.ack_audio import AcknowledgementAudioCache
from backend.services.session_manager import ConversationSession

logger = logging.getLogger(__name__)

# A report this close to the end counts as fully heard (the clip ends with a short silence).
_END_TOLERANCE_MS = 250


def wav_to_pcm16(audio: bytes) -> tuple[bytes, int]:
    """Return (pcm, sample_rate) of a PCM16 WAV; chunk sizes may be streaming placeholders."""
    if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError("greeting audio is not a WAV file")
    sample_rate = 8000
    offset = 12
    while offset + 8 <= len(audio):
        chunk_id = audio[offset : offset + 4]
        size = int.from_bytes(audio[offset + 4 : offset + 8], "little")
        start = offset + 8
        if chunk_id == b"fmt ":
            sample_rate = int.from_bytes(audio[start + 4 : start + 8], "little")
        elif chunk_id == b"data":
            pcm = audio[start : start + size]
            return pcm[: len(pcm) - len(pcm) % 2], sample_rate
        offset = start + size + size % 2
    raise ValueError("greeting WAV has no audio data")


class GreetingService:
    """Decides when the greeting plays and records what the customer heard of it."""

    def __init__(
        self,
        audio_cache: AcknowledgementAudioCache,
        transcript_sink: Callable[[str, str, str, bool], None] | None = None,
    ) -> None:
        self._cache = audio_cache
        # Called as (session_id, "agent", text, interrupted) once it is known the greeting was given.
        self._transcript_sink = transcript_sink

    @property
    def text(self) -> str:
        return self._cache.text

    async def audio(self) -> tuple[bytes, int] | None:
        """Cached greeting as (pcm, sample_rate), or None when speech synthesis is unavailable."""
        try:
            return wav_to_pcm16(await self._cache.get_audio())
        except Exception as exc:  # noqa: BLE001 - a call must go on without its greeting
            logger.warning("[GREETING] audio unavailable: %s", type(exc).__name__)
            return None

    def claim(self, session: ConversationSession, duration_ms: int) -> bool:
        """Reserve the one playback of this session. Synchronous, so two connections cannot both win."""
        state = session.greeting
        if state.status != "pending" or session.turn_count > 0 or session.status == "ended":
            return False
        state.status = "playing"
        state.duration_ms = duration_ms
        return True

    def release(self, session: ConversationSession) -> None:
        """The claimed greeting never reached the browser: the next connection may play it."""
        if session.greeting.status == "playing":
            session.greeting.status = "pending"

    def report(self, session: ConversationSession, completed: bool, played_ms: int | None = None) -> None:
        """Apply the browser's playback outcome. Only the first report of a playback counts."""
        state = session.greeting
        if state.status != "playing":
            return
        if completed:
            played_ms = state.duration_ms
        elif played_ms is not None:
            played_ms = max(0, min(int(played_ms), state.duration_ms))
            completed = played_ms >= state.duration_ms - _END_TOLERANCE_MS
        state.played_ms = played_ms
        state.status = "completed" if completed else "interrupted"
        if state.status == "interrupted" and played_ms is not None and state.duration_ms:
            # Speech runs at a steady pace, so the share of time played gives the words heard.
            words = self.text.split()
            state.heard_text = " ".join(words[: int(len(words) * played_ms / state.duration_ms)])
        logger.info(
            "[GREETING] session=%s status=%s played_ms=%s duration_ms=%d",
            session.session_id, state.status, played_ms, state.duration_ms,
        )
        if state.heard != "no":
            self._save(session, interrupted=not completed)

    def mark_shown(self, session: ConversationSession) -> None:
        """Text channel: the customer read the greeting in the start-session response."""
        if session.greeting.status == "pending" and session.turn_count == 0:
            session.greeting.status = "shown"
            self._save(session, interrupted=False)

    def _save(self, session: ConversationSession, *, interrupted: bool) -> None:
        if self._transcript_sink is None:
            return
        try:
            self._transcript_sink(session.session_id, "agent", self.text, interrupted)
        except Exception:  # noqa: BLE001 - a storage failure must never break a live call
            logger.exception("[GREETING] transcript save failed session=%s", session.session_id)

    def event(self, audio: tuple[bytes, int]) -> dict[str, Any]:
        """Browser event carrying the words to show and the audio to play."""
        pcm, rate = audio
        return {
            "type": "greeting",
            "text": self.text,
            "encoding": "pcm_s16le",
            "sample_rate": rate,
            "duration_ms": pcm_duration_ms(pcm, rate),
            "pcm_b64": base64.b64encode(pcm).decode("ascii"),
        }


def pcm_duration_ms(pcm: bytes, sample_rate: int) -> int:
    return round(len(pcm) / 2 / sample_rate * 1000)
