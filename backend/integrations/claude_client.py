"""Anthropic Claude API integration module (LLM reasoning and tool selection only)."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
import logging
import time
from typing import Any, Literal

import anthropic

from backend.config.settings import Settings

logger = logging.getLogger(__name__)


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

        kwargs: dict[str, Any] = {
            "model": self._settings.claude_model,
            "max_tokens": self._settings.claude_max_tokens,
            "system": system_prompt,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        try:
            response = await client.messages.create(**kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000
            usage = getattr(response, "usage", None)
            logger.info(
                "[CLAUDE_RESPONSE] stop_reason=%s blocks=%d elapsed_ms=%.1f input_tokens=%s output_tokens=%s",
                getattr(response, "stop_reason", None),
                len(getattr(response, "content", [])),
                elapsed_ms,
                getattr(usage, "input_tokens", "n/a"),
                getattr(usage, "output_tokens", "n/a"),
            )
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
    ) -> AsyncIterator[ClaudeStreamEvent]:
        """Stream one Claude turn: yields text deltas / tool_use starts as generated, then the final Message."""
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

        kwargs: dict[str, Any] = {
            "model": self._settings.claude_model,
            "max_tokens": self._settings.claude_max_tokens,
            "system": system_prompt,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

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
        usage = getattr(final_message, "usage", None)
        logger.info(
            "[CLAUDE_RESPONSE] stop_reason=%s blocks=%d elapsed_ms=%.1f input_tokens=%s output_tokens=%s",
            getattr(final_message, "stop_reason", None),
            len(getattr(final_message, "content", [])),
            total_ms,
            getattr(usage, "input_tokens", "n/a"),
            getattr(usage, "output_tokens", "n/a"),
        )
        logger.info("[CLAUDE_STREAM_TIMING] ttft_ms=%s total_ms=%s", ttft_ms, total_ms)
        yield ClaudeStreamEvent(kind="message_complete", message=final_message, ttft_ms=ttft_ms, total_ms=total_ms)

    @staticmethod
    def serialize_content_blocks(content: list[Any]) -> list[dict[str, Any]]:
        """Convert Anthropic SDK response blocks into plain JSON-serializable dicts."""
        serialized: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, dict):
                serialized.append(block)
            elif getattr(block, "type", None) == "text":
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
