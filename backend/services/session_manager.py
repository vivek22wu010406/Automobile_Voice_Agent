"""Session-scoped conversation memory behind a storage-agnostic interface.

For the MVP, `InMemorySessionManager` keeps sessions in Python memory (temporary
and non-persistent across server restarts). Callers depend on `BaseSessionManager`
so Redis or PostgreSQL can replace the backing store in a later phase without
rewriting the orchestrator or API routes.
"""

from abc import ABC, abstractmethod
import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SessionError(Exception):
    """Base exception for session lifecycle failures."""


class SessionNotFoundError(SessionError):
    """Raised when an operation references an unknown session ID."""


class SessionEndedError(SessionError):
    """Raised when a message is sent to a session that has already ended."""


class SessionExistsError(SessionError):
    """Raised when explicitly creating a session with an ID that already exists."""


class ConversationSession(BaseModel):
    """Represents a single customer conversation session."""

    session_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    turn_count: int = 0
    status: Literal["active", "ended"] = "active"
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseSessionManager(ABC):
    """Abstract contract for conversation session storage backends."""

    @abstractmethod
    async def create_session(
        self,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        """Create and register a new conversation session."""

    @abstractmethod
    async def get_or_create_session(
        self,
        session_id: str | None = None,
    ) -> tuple[ConversationSession, asyncio.Lock]:
        """Retrieve an existing session or create a new one, returning (session, lock)."""

    @abstractmethod
    async def get_session(self, session_id: str) -> ConversationSession | None:
        """Return a session by ID, or None if it does not exist."""

    @abstractmethod
    async def end_session(self, session_id: str) -> ConversationSession | None:
        """Mark an existing session as ended while retaining history for inspection."""

    @abstractmethod
    async def delete_session(self, session_id: str) -> bool:
        """Delete a session from storage. Returns True if it existed."""

    @abstractmethod
    def append_message(
        self,
        session: ConversationSession,
        role: Literal["user", "assistant"],
        content: Any,
    ) -> None:
        """Append a message block to the session history."""

    @abstractmethod
    def rollback_to(self, session: ConversationSession, length: int) -> None:
        """Restore session messages to an earlier snapshot length after a failed turn."""


class InMemorySessionManager(BaseSessionManager):
    """In-memory session store with per-session asyncio locks for MVP usage."""

    def __init__(self, max_messages: int = 60) -> None:
        self._max_messages = max_messages
        self._sessions: dict[str, ConversationSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._registry_lock = asyncio.Lock()

    async def create_session(
        self,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        clean_id = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        async with self._registry_lock:
            if clean_id in self._sessions:
                raise SessionExistsError(f"Session '{clean_id}' already exists.")
            session = ConversationSession(
                session_id=clean_id,
                metadata=dict(metadata or {}),
            )
            self._sessions[clean_id] = session
            self._locks[clean_id] = asyncio.Lock()
            logger.info("[SESSION_CREATE] session=%s status=active", clean_id)
            return session

    async def get_or_create_session(
        self,
        session_id: str | None = None,
    ) -> tuple[ConversationSession, asyncio.Lock]:
        clean_id = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        async with self._registry_lock:
            if clean_id not in self._sessions:
                self._sessions[clean_id] = ConversationSession(session_id=clean_id)
                self._locks[clean_id] = asyncio.Lock()
                logger.info("[SESSION_CREATE] session=%s status=active", clean_id)
            else:
                existing = self._sessions[clean_id]
                logger.info(
                    "[SESSION_LOAD] session=%s status=%s turns=%d history_messages=%d",
                    clean_id,
                    existing.status,
                    existing.turn_count,
                    len(existing.messages),
                )
            return self._sessions[clean_id], self._locks[clean_id]

    async def get_session(self, session_id: str) -> ConversationSession | None:
        async with self._registry_lock:
            session = self._sessions.get(session_id)
            if session is not None:
                logger.info(
                    "[SESSION_HISTORY] session=%s status=%s turns=%d history_messages=%d",
                    session_id,
                    session.status,
                    session.turn_count,
                    len(session.messages),
                )
            return session

    async def end_session(self, session_id: str) -> ConversationSession | None:
        async with self._registry_lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.status != "ended":
                session.status = "ended"
                session.ended_at = datetime.now(timezone.utc)
                session.updated_at = session.ended_at
                logger.info(
                    "[SESSION_END] session=%s turns=%d total_messages=%d",
                    session_id,
                    session.turn_count,
                    len(session.messages),
                )
            return session

    async def delete_session(self, session_id: str) -> bool:
        async with self._registry_lock:
            existed = session_id in self._sessions
            self._sessions.pop(session_id, None)
            self._locks.pop(session_id, None)
            if existed:
                logger.info("[SESSION_DELETE] session=%s", session_id)
            return existed

    def append_message(
        self,
        session: ConversationSession,
        role: Literal["user", "assistant"],
        content: Any,
    ) -> None:
        session.messages.append({"role": role, "content": content})
        session.updated_at = datetime.now(timezone.utc)
        self._trim_if_needed(session)

    def rollback_to(self, session: ConversationSession, length: int) -> None:
        removed = len(session.messages) - length
        del session.messages[length:]
        session.updated_at = datetime.now(timezone.utc)
        logger.warning(
            "[SESSION_ROLLBACK] session=%s rolled_back_messages=%d restored_len=%d",
            session.session_id,
            max(0, removed),
            length,
        )

    def _trim_if_needed(self, session: ConversationSession) -> None:
        """Trim oldest messages while ensuring history starts on a plain user text turn."""
        if len(session.messages) <= self._max_messages:
            return

        excess = len(session.messages) - self._max_messages
        cut_index = excess
        while cut_index < len(session.messages):
            msg = session.messages[cut_index]
            if msg["role"] == "user" and isinstance(msg["content"], str):
                break
            cut_index += 1

        if cut_index < len(session.messages):
            del session.messages[:cut_index]
            logger.info("[SESSION_TRIM] session=%s trimmed_messages=%d", session.session_id, cut_index)


SessionManager = InMemorySessionManager
