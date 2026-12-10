"""FastAPI application entry point and dependency wiring."""

import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.tools import DealershipToolRunner
from backend.api.routes.agent_routes import router as agent_router
from backend.api.routes.realtime_routes import router as realtime_router
from backend.api.routes.voice_routes import router as voice_router
from backend.config.settings import PROJECT_ROOT, Settings, configure_logging, get_settings
from backend.database.repository import BaseDealershipRepository, DealershipRepository
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.claude_client import ClaudeClient
from backend.integrations.sarvam_client import SarvamSTTClient
from backend.schemas.agent import HealthResponse
from backend.services.ack_audio import AcknowledgementAudioCache
from backend.services.audio_preprocessor import AudioPreprocessor
from backend.services.session_manager import BaseSessionManager, SessionManager
from backend.services.voice_pipeline import VoicePipeline

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    claude_client: ClaudeClient | None = None,
    repository: BaseDealershipRepository | None = None,
    session_manager: BaseSessionManager | None = None,
    audio_preprocessor: AudioPreprocessor | None = None,
    sarvam_client: SarvamSTTClient | None = None,
    cartesia_client: CartesiaTTSClient | None = None,
    voice_pipeline: VoicePipeline | None = None,
    ack_cache: AcknowledgementAudioCache | None = None,
    greeting_cache: AcknowledgementAudioCache | None = None,
) -> FastAPI:
    """Build and wire the FastAPI application with modular backend services."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        background: list[asyncio.Task] = []
        if app_settings.ack_prewarm_on_startup and app_settings.has_cartesia_key():
            # Warm the acknowledgement & greeting caches and Cartesia connection pool without blocking startup.
            background.append(asyncio.create_task(app.state.ack_cache.prewarm()))
            background.append(asyncio.create_task(app.state.greeting_cache.prewarm()))
        yield
        for task in background:
            task.cancel()
        await app.state.cartesia_client.aclose()

    application = FastAPI(
        title="Automobile Dealership AI Voice Agent",
        description="Modular AI Voice Agent for Automobile Dealerships.",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    repo = repository or DealershipRepository(
        dealership_name=app_settings.dealership_name,
        city=app_settings.dealership_city,
    )
    sessions = session_manager or SessionManager(
        max_messages=app_settings.max_conversation_messages,
    )
    tool_runner = DealershipToolRunner(repository=repo)
    llm_client = claude_client or ClaudeClient(settings=app_settings)
    orchestrator = AgentOrchestrator(
        settings=app_settings,
        claude_client=llm_client,
        session_manager=sessions,
        tool_runner=tool_runner,
    )
    preprocessor = audio_preprocessor or AudioPreprocessor()
    stt_client = sarvam_client or SarvamSTTClient(settings=app_settings)
    tts_client = cartesia_client or CartesiaTTSClient(settings=app_settings)
    pipeline = voice_pipeline or VoicePipeline(
        preprocessor=preprocessor,
        stt_client=stt_client,
        orchestrator=orchestrator,
        tts_client=tts_client,
        max_tts_concurrency=app_settings.tts_max_concurrent_sentences,
    )

    application.state.settings = app_settings
    application.state.repository = repo
    application.state.session_manager = sessions
    application.state.tool_runner = tool_runner
    application.state.orchestrator = orchestrator
    application.state.audio_preprocessor = preprocessor
    application.state.sarvam_client = stt_client
    application.state.cartesia_client = tts_client
    application.state.voice_pipeline = pipeline
    application.state.ack_cache = ack_cache or AcknowledgementAudioCache(
        settings=app_settings,
        tts_client=tts_client,
    )
    greeting_text = f"Hello! Welcome to {app_settings.dealership_name}. How may I assist you today?"
    application.state.greeting_cache = greeting_cache or AcknowledgementAudioCache(
        settings=app_settings,
        tts_client=tts_client,
        text=greeting_text,
    )

    application.include_router(agent_router)
    application.include_router(voice_router)
    application.include_router(realtime_router)

    frontend_dir = PROJECT_ROOT / "frontend"
    frontend_index = frontend_dir / "index.html"
    if frontend_dir.exists():
        application.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_voice_ui() -> FileResponse:
        return FileResponse(frontend_index)

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            phase="phase-8-mvp",
            dealership=app_settings.dealership_name,
            city=app_settings.dealership_city,
            claude_model=app_settings.claude_model,
            anthropic_configured=app_settings.has_anthropic_key(),
            sarvam_configured=app_settings.has_sarvam_key(),
            cartesia_configured=app_settings.has_cartesia_key(),
        )

    logger.info(
        "Initialized Dealership AI Agent (%s, %s) | Anthropic key configured: %s",
        app_settings.dealership_name,
        app_settings.dealership_city,
        app_settings.has_anthropic_key(),
    )
    return application


app = create_app()
