"""Pydantic request and response schemas for voice preprocessing, STT, and TTS endpoints."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class AudioMetadataResponse(BaseModel):
    """Diagnostic metadata produced by AudioPreprocessor."""

    audio_format: str
    mode: str
    sample_rate: int | None = None
    channels: int | None = None
    duration_seconds: float | None = None
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    silence_ratio: float | None = None
    is_low_volume: bool = False
    transforms_applied: list[str] = Field(default_factory=list)


class TranscribeResponse(BaseModel):
    """Response returned by POST /api/v1/voice/transcribe."""

    transcript: str
    language_code: str | None = None
    model: str
    provider: str
    audio_metadata: AudioMetadataResponse


class SpeakRequest(BaseModel):
    """Request payload for synthesizing speech via POST /api/v1/voice/speak."""

    text: str = Field(..., min_length=1, max_length=2000, description="Text to convert to speech.")
    voice_id: str | None = Field(default=None, description="Optional Cartesia voice UUID override.")
    language: str = Field(default="en", description="Language code such as 'en', 'en-IN', or 'te'.")
    sample_rate: int | None = Field(
        default=None,
        ge=8000,
        le=44100,
        description="Optional output WAV sample rate in Hz (defaults to CARTESIA_SAMPLE_RATE=8000).",
    )

    @field_validator("text")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be blank or whitespace only")
        return stripped


class VoiceChatResponse(BaseModel):
    """End-to-end voice turn response returned by POST /api/v1/voice/chat."""

    session_id: str
    transcript: str
    detected_language: str | None = None
    reply_text: str
    tools_used: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    turn_count: int
    audio_base64: str
    audio_content_type: str = "audio/wav"
    sample_rate: int
    timings_ms: dict[str, float]
    audio_metadata: AudioMetadataResponse
