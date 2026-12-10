"""FastAPI route handlers for agent session lifecycle and conversation turns."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.agent.orchestrator import AgentOrchestrator
from backend.integrations.claude_client import (
    ConfigurationError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMServiceError,
)
from backend.schemas.agent import (
    AgentMessageResponse,
    EndSessionResponse,
    SendMessageRequest,
    SessionHistoryResponse,
    StartSessionRequest,
    StartSessionResponse,
)
from backend.services.session_manager import (
    BaseSessionManager,
    SessionEndedError,
    SessionExistsError,
)

router = APIRouter(prefix="/api/v1/agent", tags=["Agent"])


def get_orchestrator(request: Request) -> AgentOrchestrator:
    """Retrieve the configured AgentOrchestrator from application state."""
    return request.app.state.orchestrator


def get_session_manager(request: Request) -> BaseSessionManager:
    """Retrieve the configured BaseSessionManager from application state."""
    return request.app.state.session_manager


@router.post("/sessions", response_model=StartSessionResponse, status_code=status.HTTP_201_CREATED)
async def start_session(
    request: Request,
    payload: StartSessionRequest | None = None,
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> StartSessionResponse:
    """Start a new dealership AI agent conversation session."""
    requested_id = payload.session_id if payload else None
    try:
        session = await sessions.create_session(session_id=requested_id)
    except SessionExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    dealership_name = request.app.state.settings.dealership_name
    return StartSessionResponse(
        session_id=session.session_id,
        status=session.status,
        created_at=session.created_at,
        greeting=f"Hello! Welcome to {dealership_name}. How may I assist you today?",
    )


@router.post(
    "/sessions/{session_id}/messages",
    response_model=AgentMessageResponse,
    status_code=status.HTTP_200_OK,
)
async def send_message_to_session(
    session_id: str,
    payload: SendMessageRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> AgentMessageResponse:
    """Send a customer message to an existing session and receive the agent response."""
    session = await sessions.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' was not found.",
        )

    try:
        result = await orchestrator.process_message(
            message=payload.message,
            session_id=session_id,
        )
        return AgentMessageResponse(**result.model_dump())
    except SessionEndedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except LLMRequestError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (LLMAuthError, LLMServiceError, LLMError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    status_code=status.HTTP_200_OK,
)
async def get_session_history(
    session_id: str,
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> SessionHistoryResponse:
    """Retrieve conversation history and metadata for an existing session."""
    session = await sessions.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' was not found.",
        )

    return SessionHistoryResponse(
        session_id=session.session_id,
        status=session.status,
        turn_count=session.turn_count,
        created_at=session.created_at,
        updated_at=session.updated_at,
        ended_at=session.ended_at,
        messages=session.messages,
    )


@router.post(
    "/sessions/{session_id}/end",
    response_model=EndSessionResponse,
    status_code=status.HTTP_200_OK,
)
async def end_session(
    session_id: str,
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> EndSessionResponse:
    """End an active session while retaining its conversation history."""
    session = await sessions.end_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' was not found.",
        )

    return EndSessionResponse(
        session_id=session.session_id,
        status=session.status,
        turn_count=session.turn_count,
        ended_at=session.ended_at,
    )
