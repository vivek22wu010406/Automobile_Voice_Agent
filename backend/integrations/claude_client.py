"""Anthropic Claude API integration module (LLM reasoning and tool selection only)."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
import logging
import time
from typing import Any, Literal

import anthropic

from backend.config.settings import Settings

logger = logging.getLogger(__name__)

# Models that accept `role: "system"` messages inside `messages[]` (no beta header).
_MID_CONVERSATION_SYSTEM_MODELS: tuple[str, ...] = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-fable-",
    "claude-mythos-",
)
# Models on which thinking cannot be turned off ({"type": "disabled"} returns a 400).
_THINKING_ALWAYS_ON_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-",
    "claude-mythos-",
)


class LLMError(Exception):
    """Base exception for Claude API integration failures."""


class ConfigurationError(LLMError):
    """Raised when required API credentials or configuration are missing."""


class LLMAuthError(LLMError):
    """Raised when Anthropic API authentication fails."""


class LLMRateLimitError(LLMError):
    """Raised when Anthropic API rate limits or quotas are exceeded."""


class LLMRequestError(LLMError):
    """Raised when the request payload sent to Claude is invalid."""


class LLMServiceError(LLMError):
    """Raised when Anthropic API is unreachable or returns a server error."""


@dataclass
class ClaudeStreamEvent:
    """Normalized streaming event emitted by ClaudeClient.stream_message().

    kind:
      - "text": a text delta (`text`)
      - "tool_use_start": Claude started a tool_use block (`tool_name`)
      - "message_complete": final assembled Message (`message`) with timing (`ttft_ms`, `total_ms`)
    """

    kind: Literal["text", "tool_use_start", "message_complete"]
    text: str = ""
    tool_name: str = ""
    message: Any = None
    ttft_ms: float | None = None
    total_ms: float | None = None


class ClaudeClient:
    """Async wrapper around the official Anthropic Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: anthropic.AsyncAnthropic | None = None

        if settings.has_anthropic_key():
            self._client = anthropic.AsyncAnthropic(
                api_key=settings.anthropic_api_key.get_secret_value().strip(),
                timeout=30.0,
                max_retries=2,
            )

    def _ensure_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            raise ConfigurationError(
                "ANTHROPIC_API_KEY is not configured. Please set a valid key in your .env file."
            )
        return self._client

    @property
    def supports_system_messages(self) -> bool:
        """True if the model accepts `role: "system"` entries inside `messages` (mid-conversation)."""
        return self._settings.claude_model.startswith(_MID_CONVERSATION_SYSTEM_MODELS)

    def _thinking_param(self) -> dict[str, Any] | None:
        mode = (self._settings.claude_thinking or "").strip().lower()
        model = self._settings.claude_model
        if mode == "adaptive":
            return {"type": "adaptive"}
        if mode == "disabled":
            if model.startswith(_THINKING_ALWAYS_ON_MODELS):
                return None  # these models reject "disabled": keep their default (adaptive)
            effort = (self._settings.claude_effort or "").strip().lower()
            if effort in ("xhigh", "max"):
                return None  # "disabled" is only accepted at effort high or below
            return {"type": "disabled"}
        return None

    def _build_kwargs(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Request body shared by streaming, non-streaming and pre-warm calls.

        Caching layout (prefix order is tools -> system -> messages): one explicit breakpoint on the
        static system prompt (covers the tool definitions before it too) and top-level automatic
        caching for the growing conversation. Per-turn state never edits `system`: it goes into
        `messages` (see AgentOrchestrator), so the cached prefix stays byte-identical across turns.
        """
        caching = self._settings.claude_prompt_caching
        system: Any = system_prompt
        if caching:
            system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
        kwargs: dict[str, Any] = {
            "model": self._settings.claude_model,
            "max_tokens": self._settings.claude_max_tokens if max_tokens is None else max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        if caching and messages:
            kwargs["cache_control"] = {"type": "ephemeral"}
        effort = (self._settings.claude_effort or "").strip().lower()
        if effort:
            kwargs["output_config"] = {"effort": effort}
        thinking = self._thinking_param()
        if thinking is not None:
            kwargs["thinking"] = thinking
        return kwargs

    @staticmethod
    def _usage_fields(message: Any) -> dict[str, Any]:
        usage = getattr(message, "usage", None)
        return {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None) or 0,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None) or 0,
        }

    async def prewarm(self, system_prompt: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """Write the static prefix (tools + system) into the prompt cache before the first real turn.

        A `max_tokens=0` request runs prefill only: no output is generated or billed. Best effort: a
        failure is logged and ignored, the first turn then simply pays the cache write itself.
        """
        if not self._settings.claude_prompt_caching or self._client is None:
            return None
        started = time.perf_counter()
        kwargs = self._build_kwargs(
            system_prompt,
            [{"role": "user", "content": "(call connected)"}],
            tools,
            max_tokens=0,
        )
        kwargs.pop("cache_control", None)  # only the static prefix is worth caching here
        try:
            response = await self._client.messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - pre-warm must never affect a call
            logger.warning("[CLAUDE_PREWARM] skipped: %s", type(exc).__name__)
            return None
        fields = self._usage_fields(response)
        logger.info(
            "[CLAUDE_PREWARM] elapsed_ms=%.1f cache_write=%s cache_read=%s",
            (time.perf_counter() - started) * 1000,
            fields["cache_creation_input_tokens"],
            fields["cache_read_input_tokens"],
        )
        return fields

    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> anthropic.types.Message:
        """Send a conversation turn to Claude and return the raw Message response."""
        client = self._ensure_client()
        started = time.perf_counter()

        logger.info(
            "[CLAUDE_REQUEST] model=%s messages=%d tools=%d max_tokens=%d",
            self._settings.claude_model,
            len(messages),
            len(tools or []),
            self._settings.claude_max_tokens,
        )

        kwargs = self._build_kwargs(system_prompt, messages, tools)

        try:
            response = await client.messages.create(**kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000
            fields = self._usage_fields(response)
            logger.info(
                "[CLAUDE_RESPONSE] stop_reason=%s blocks=%d elapsed_ms=%.1f input_tokens=%s "
                "cache_read=%s cache_write=%s output_tokens=%s",
                getattr(response, "stop_reason", None),
                len(getattr(response, "content", [])),
                elapsed_ms,
                fields["input_tokens"],
                fields["cache_read_input_tokens"],
                fields["cache_creation_input_tokens"],
                fields["output_tokens"],
            )
            if getattr(response, "stop_reason", None) == "refusal":
                raise LLMRequestError("Claude declined to answer this request.")
            return response
        except anthropic.AuthenticationError as exc:
            logger.error("[CLAUDE_ERROR] Authentication failed (status %s)", getattr(exc, "status_code", 401))
            raise LLMAuthError("Authentication with Claude API failed. Please verify ANTHROPIC_API_KEY.") from exc
        except anthropic.RateLimitError as exc:
            logger.warning("[CLAUDE_ERROR] Rate limit hit")
            raise LLMRateLimitError("AI service is temporarily busy. Please try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            logger.error("[CLAUDE_ERROR] Invalid request: %s", exc.message)
            raise LLMRequestError(f"Invalid request sent to Claude API: {exc.message}") from exc
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            logger.error("[CLAUDE_ERROR] Network/timeout error: %s", type(exc).__name__)
            raise LLMServiceError("Unable to reach Claude API right now. Please try again.") from exc
        except anthropic.APIStatusError as exc:
            logger.error("[CLAUDE_ERROR] API status %s", exc.status_code)
            raise LLMServiceError(f"Claude API error (status {exc.status_code}).") from exc

    @staticmethod
    def _translate_error(exc: Exception) -> LLMError:
        """Map Anthropic SDK exceptions onto domain LLM errors (shared by streaming)."""
        if isinstance(exc, anthropic.AuthenticationError):
            logger.error("[CLAUDE_ERROR] Authentication failed (status %s)", getattr(exc, "status_code", 401))
            return LLMAuthError("Authentication with Claude API failed. Please verify ANTHROPIC_API_KEY.")
        if isinstance(exc, anthropic.RateLimitError):
            logger.warning("[CLAUDE_ERROR] Rate limit hit")
            return LLMRateLimitError("AI service is temporarily busy. Please try again shortly.")
        if isinstance(exc, anthropic.BadRequestError):
            logger.error("[CLAUDE_ERROR] Invalid request: %s", exc.message)
            return LLMRequestError(f"Invalid request sent to Claude API: {exc.message}")
        if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
            logger.error("[CLAUDE_ERROR] Network/timeout error: %s", type(exc).__name__)
            return LLMServiceError("Unable to reach Claude API right now. Please try again.")
        if isinstance(exc, anthropic.NotFoundError):
            logger.error("[CLAUDE_ERROR] Model or resource not found (status 404)")
            return LLMRequestError(
                "Configured CLAUDE_MODEL was not found by Anthropic API (status 404). "
                "Please set a valid model slug such as 'claude-sonnet-4-6' in your .env file."
            )
        if isinstance(exc, anthropic.APIStatusError):
            logger.error("[CLAUDE_ERROR] API status %s", exc.status_code)
            return LLMServiceError(f"Claude API error (status {exc.status_code}).")
        logger.exception("[CLAUDE_ERROR] Unexpected streaming error: %s", type(exc).__name__)
        return LLMServiceError(f"Unexpected Claude streaming error: {type(exc).__name__}")

    async def stream_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: dict[str, Any] | None = None,
    ) -> AsyncIterator[ClaudeStreamEvent]:
        """Stream one Claude turn: yields text deltas / tool_use starts as generated, then the final Message.

        `tool_choice` (for example a required tool) is sent only when thinking is off, which it requires."""
        client = self._ensure_client()
        started = time.perf_counter()
        ttft_ms: float | None = None

        logger.info(
            "[CLAUDE_STREAM_REQUEST] model=%s messages=%d tools=%d max_tokens=%d",
            self._settings.claude_model,
            len(messages),
            len(tools or []),
            self._settings.claude_max_tokens,
        )

        kwargs = self._build_kwargs(system_prompt, messages, tools)
        if tool_choice and tools and kwargs.get("thinking", {"type": "disabled"}).get("type") == "disabled":
            kwargs["tool_choice"] = tool_choice

        try:
            async with client.messages.stream(**kwargs) as stream:
                async for event in stream:
                    etype = getattr(event, "type", None)
                    if etype == "text":
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - started) * 1000, 1)
                        yield ClaudeStreamEvent(kind="text", text=event.text)
                    elif etype == "content_block_start" and getattr(event.content_block, "type", None) == "tool_use":
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - started) * 1000, 1)
                        yield ClaudeStreamEvent(kind="tool_use_start", tool_name=event.content_block.name)
                final_message = await stream.get_final_message()
        except LLMError:
            raise
        except anthropic.APIError as exc:
            raise self._translate_error(exc) from exc

        total_ms = round((time.perf_counter() - started) * 1000, 1)
        fields = self._usage_fields(final_message)
        logger.info(
            "[CLAUDE_RESPONSE] stop_reason=%s blocks=%d elapsed_ms=%.1f input_tokens=%s cache_read=%s "
            "cache_write=%s output_tokens=%s",
            getattr(final_message, "stop_reason", None),
            len(getattr(final_message, "content", [])),
            total_ms,
            fields["input_tokens"],
            fields["cache_read_input_tokens"],
            fields["cache_creation_input_tokens"],
            fields["output_tokens"],
        )
        logger.info("[CLAUDE_STREAM_TIMING] ttft_ms=%s total_ms=%s", ttft_ms, total_ms)
        if getattr(final_message, "stop_reason", None) == "refusal":
            raise LLMRequestError("Claude declined to answer this request.")
        yield ClaudeStreamEvent(kind="message_complete", message=final_message, ttft_ms=ttft_ms, total_ms=total_ms)

    @staticmethod
    def serialize_content_blocks(content: list[Any]) -> list[dict[str, Any]]:
        """Convert Anthropic SDK response blocks into plain JSON-serializable dicts."""
        serialized: list[dict[str, Any]] = []
        for block in content:
            btype = getattr(block, "type", None)
            if isinstance(block, dict):
                serialized.append(block)
            elif btype == "thinking":
                # Thinking blocks must go back unchanged (even with empty text) when tool use continues.
                serialized.append({"type": "thinking", "thinking": block.thinking, "signature": block.signature})
            elif btype == "redacted_thinking":
                serialized.append({"type": "redacted_thinking", "data": block.data})
            elif btype == "text":
                if not block.text:
                    continue  # an empty text block is rejected when sent back
                serialized.append({"type": "text", "text": block.text})
            elif getattr(block, "type", None) == "tool_use":
                serialized.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )
        return serialized
