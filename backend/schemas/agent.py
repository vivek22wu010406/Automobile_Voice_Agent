"""Pydantic request and response schemas for agent session and health endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class StartSessionRequest(BaseModel):
    """Optional payload when starting a new agent conversation session."""

    session_id: str | None = Field(
        default=None,
        description="Optional custom session ID. Auto-generated UUID if omitted.",
    )


class StartSessionResponse(BaseModel):
    """Response returned when a new conversation session is started."""

    session_id: str
    status: str
    created_at: datetime
    greeting: str


class SendMessageRequest(BaseModel):
    """Incoming customer message payload for an existing session."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer text message.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank or whitespace only")
        return stripped


class AgentMessageResponse(BaseModel):
    """Structured response returned after processing one customer turn."""

    session_id: str
    reply_text: str
    tools_used: list[str]
    tool_calls: list[dict[str, Any]]
    turn_count: int
    status: str


class SessionHistoryResponse(BaseModel):
    """Detailed view of a session and its stored conversation history."""

    session_id: str
    status: str
    turn_count: int
    created_at: datetime
    updated_at: datetime
    ended_at: datetime | None = None
    messages: list[dict[str, Any]]


class EndSessionResponse(BaseModel):
    """Response returned when an active session is ended."""

    session_id: str
    status: str
    turn_count: int
    ended_at: datetime | None = None


class HealthResponse(BaseModel):
    """Application readiness and provider key configuration summary (booleans only)."""

    status: str
    phase: str
    dealership: str
    city: str
    claude_model: str
    anthropic_configured: bool
    sarvam_configured: bool
    cartesia_configured: bool
