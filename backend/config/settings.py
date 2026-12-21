"""Application configuration and structured logging setup."""

from functools import lru_cache
import logging
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# Used when DEALERSHIP_NAME is not set. The only place the name is written down.
DEFAULT_DEALERSHIP_NAME = "Bharath Hyundai Motors"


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
    # Reasoning depth. "low" suits short voice replies; "" sends nothing (model default).
    claude_effort: str = Field(default="low", alias="CLAUDE_REASONING_EFFORT")
    # "disabled" skips thinking on models that allow it (Haiku 5.5, Sonnet 4.6/5, Opus 4.x/5 at <= high
    # effort): the reply starts sooner and can be spoken before a record-keeping tool call. "adaptive"
    # lets the model think; "" sends nothing. Models that reject "disabled" fall back to the default.
    claude_thinking: str = Field(default="disabled", alias="CLAUDE_THINKING_MODE")
    # Prompt caching for the static prefix (tools + system prompt) and the growing conversation.
    claude_prompt_caching: bool = Field(default=True, alias="CLAUDE_PROMPT_CACHING")
    # Write the static prefix into the cache when a voice session opens, so the first turn is fast.
    # Run the lookup that a clear price or comparison question needs before calling Claude, so the
    # answer comes from one Claude call instead of two. Claude can still call any other tool.
    prefetch_lookups: bool = Field(default=True, alias="PREFETCH_LOOKUPS")
    claude_prewarm_on_session_start: bool = Field(default=True, alias="CLAUDE_PREWARM_ON_SESSION_START")

    # Dealership identity
    dealership_name: str = Field(default=DEFAULT_DEALERSHIP_NAME, alias="DEALERSHIP_NAME")
    dealership_city: str = Field(default="Bengaluru", alias="DEALERSHIP_CITY")

    # Data files (relative paths resolve against the project root)
    vehicle_data_csv: str = Field(default="data/hyundai_variants.csv", alias="VEHICLE_DATA_CSV")
    customer_db_path: str = Field(default="data/customers.db", alias="CUSTOMER_DB_PATH")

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
    # Wait after a final transcript before answering, in case Sarvam splits one sentence into two
    # finals. Kept short: if the customer keeps talking before the agent speaks, the unspoken turn is
    # cancelled and merged with the new speech anyway (see DuplexVoiceSession.handle_barge_in).
    # Repair known speech-recognition mishearings of model names, Hyderabad areas and price terms.
    stt_normalize_transcripts: bool = Field(default=True, alias="STT_NORMALIZE_TRANSCRIPTS")
    # Send Sarvam a list of car and area names to listen for. Off: measured with office-like noise, the
    # list turned noise into "Exter." (8 of 60 sounds) or "Hyderabad.", and none were invented without it,
    # while names that were really said are still recognised (the context prompt mentions the cars).
    stt_keyterms_enabled: bool = Field(default=False, alias="STT_KEYTERMS_ENABLED")
    utterance_coalesce_ms: int = Field(default=60, ge=0, le=1500, alias="UTTERANCE_COALESCE_MS")
    # Pause allowed in the middle of a mobile number before answering that digits are missing.
    phone_pause_ms: int = Field(default=1500, ge=100, le=5000, alias="PHONE_PAUSE_MS")
    utterance_continuation_ms: int = Field(default=550, ge=100, le=2000, alias="UTTERANCE_CONTINUATION_MS")
    # A new utterance interrupts a turn in progress only if it has at least this many words
    # (or is a short command such as "stop" / "no"); shorter fragments are treated as noise.
    barge_in_min_words: int = Field(default=3, ge=1, le=10, alias="BARGE_IN_MIN_WORDS")
    # Live turns: say "one moment" when no reply has started by then, and give up with a spoken apology
    # when the reply does not start (or stops arriving) for this long. Normal turns start within 4 s.
    turn_notice_ms: int = Field(default=4000, ge=0, le=30000, alias="TURN_NOTICE_MS")
    turn_timeout_ms: int = Field(default=10000, ge=1000, le=60000, alias="TURN_TIMEOUT_MS")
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
