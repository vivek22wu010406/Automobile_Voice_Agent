"""Application configuration and structured logging setup."""

from functools import lru_cache
import logging
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider API keys (stored as SecretStr so they never leak in repr/logs)
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), alias="ANTHROPIC_API_KEY")
    sarvam_api_key: SecretStr = Field(default=SecretStr(""), alias="SARVAM_API_KEY")
    cartesia_api_key: SecretStr = Field(default=SecretStr(""), alias="CARTESIA_API_KEY")

    # Claude LLM settings
    claude_model: str = Field(default="claude-sonnet-4-6", alias="CLAUDE_MODEL")
    claude_max_tokens: int = Field(default=1024, ge=64, le=4096, alias="CLAUDE_MAX_TOKENS")
    claude_temperature: float = Field(default=0.3, ge=0.0, le=1.0, alias="CLAUDE_TEMPERATURE")

    # Dealership identity
    dealership_name: str = Field(default="Apex Horizon Motors", alias="DEALERSHIP_NAME")
    dealership_city: str = Field(default="Bengaluru", alias="DEALERSHIP_CITY")

    # Runtime settings
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Orchestration safety limits
    max_conversation_messages: int = Field(default=60, ge=4, le=200)
    max_tool_iterations: int = Field(default=5, ge=1, le=10)

    # Voice provider defaults (used in Phases 5B & 6)
    sarvam_stt_model: str = Field(default="saaras:v4", alias="SARVAM_STT_MODEL")
    cartesia_api_url: str = Field(
        default="https://api.cartesia.ai/tts/bytes",
        alias="CARTESIA_API_URL",
    )
    cartesia_api_version: str = Field(default="2026-08-14", alias="CARTESIA_API_VERSION")
    cartesia_tts_model: str = Field(default="sonic-3.6", alias="CARTESIA_TTS_MODEL")
    cartesia_voice_id: str = Field(
        default="39d518b7-fd0b-4676-9b8b-29d64ff31e12",
        alias="CARTESIA_VOICE_ID",
    )
    cartesia_sample_rate: int = Field(default=8000, ge=8000, le=44100, alias="CARTESIA_SAMPLE_RATE")
    cartesia_speed: float = Field(default=0.6, ge=0.25, le=2.0, alias="CARTESIA_SPEED")
    cartesia_volume: float = Field(default=1.0, ge=0.1, le=2.0, alias="CARTESIA_VOLUME")

    # Latency optimizations
    ack_prewarm_on_startup: bool = Field(default=True, alias="ACK_PREWARM_ON_STARTUP")
    tts_max_concurrent_sentences: int = Field(default=2, ge=1, le=4, alias="TTS_MAX_CONCURRENT_SENTENCES")

    # Full-duplex real-time voice settings
    stt_stream_sample_rate: int = Field(default=16000, alias="STT_STREAM_SAMPLE_RATE")
    stt_stream_type: str = Field(default="fast", alias="STT_STREAM_TYPE")
    stt_silence_duration_ms: int = Field(default=450, ge=150, le=2000, alias="STT_SILENCE_DURATION_MS")
    stt_min_speech_duration_ms: int = Field(default=120, ge=40, le=1000, alias="STT_MIN_SPEECH_DURATION_MS")
    utterance_coalesce_ms: int = Field(default=200, ge=0, le=1500, alias="UTTERANCE_COALESCE_MS")
    utterance_continuation_ms: int = Field(default=550, ge=100, le=2000, alias="UTTERANCE_CONTINUATION_MS")
    duplex_ack_delay_ms: int = Field(default=550, ge=0, le=3000, alias="DUPLEX_ACK_DELAY_MS")

    @staticmethod
    def _is_configured(secret: SecretStr) -> bool:
        raw = secret.get_secret_value().strip()
        return bool(raw) and not raw.lower().startswith("your_")

    def has_anthropic_key(self) -> bool:
        """Return True if a non-placeholder ANTHROPIC_API_KEY is configured."""
        return self._is_configured(self.anthropic_api_key)

    def has_sarvam_key(self) -> bool:
        """Return True if a non-placeholder SARVAM_API_KEY is configured."""
        return self._is_configured(self.sarvam_api_key)

    def has_cartesia_key(self) -> bool:
        """Return True if a non-placeholder CARTESIA_API_KEY is configured."""
        return self._is_configured(self.cartesia_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def configure_logging(log_level: str = "INFO") -> None:
    """Configure application-wide structured logging without leaking secrets."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
