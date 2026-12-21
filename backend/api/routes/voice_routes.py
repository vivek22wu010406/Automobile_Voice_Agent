"""FastAPI routes for voice audio preprocessing, STT, TTS, and full voice chat."""

import base64
from collections.abc import AsyncIterator
import json
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

_STREAM_SAMPLE_RATES = {8000, 16000, 22050, 24000, 44100}

from backend.integrations.cartesia_client import (
    CartesiaTTSClient,
    TTSAuthError,
    TTSConfigurationError,
    TTSError,
    TTSRateLimitError,
    TTSRequestError,
    TTSServiceError,
)
from backend.integrations.claude_client import (
    ConfigurationError,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMServiceError,
)
from backend.integrations.sarvam_client import (
    STTAuthError,
    STTConfigurationError,
    STTError,
    STTRateLimitError,
    STTRequestError,
    STTServiceError,
    SarvamSTTClient,
)
from backend.schemas.voice import (
    AudioMetadataResponse,
    SpeakRequest,
    TranscribeResponse,
    VoiceChatResponse,
)
from backend.services.audio_preprocessor import (
    AudioDurationError,
    AudioPreprocessor,
    AudioTooLargeError,
    EmptyAudioError,
    InvalidAudioError,
    PreprocessedAudio,
    SilentAudioError,
    UnsupportedAudioFormatError,
)
from backend.services.ack_audio import AcknowledgementAudioCache
from backend.services.session_manager import BaseSessionManager, SessionEndedError
from backend.services.voice_pipeline import EmptyTranscriptError, VoicePipeline

router = APIRouter(prefix="/api/v1/voice", tags=["Voice"])


def get_audio_preprocessor(request: Request) -> AudioPreprocessor:
    """Retrieve the configured AudioPreprocessor from application state."""
    return request.app.state.audio_preprocessor


def get_sarvam_client(request: Request) -> SarvamSTTClient:
    """Retrieve the configured SarvamSTTClient from application state."""
    return request.app.state.sarvam_client


def get_cartesia_client(request: Request) -> CartesiaTTSClient:
    """Retrieve the configured CartesiaTTSClient from application state."""
    return request.app.state.cartesia_client


def get_voice_pipeline(request: Request) -> VoicePipeline:
    """Retrieve the configured VoicePipeline from application state."""
    return request.app.state.voice_pipeline


def get_session_manager(request: Request) -> BaseSessionManager:
    """Retrieve the configured BaseSessionManager from application state."""
    return request.app.state.session_manager


def get_ack_cache(request: Request) -> AcknowledgementAudioCache:
    """Retrieve the acknowledgement audio cache from application state."""
    return request.app.state.ack_cache


def get_greeting_cache(request: Request) -> AcknowledgementAudioCache:
    """Retrieve the New Session greeting audio cache from application state."""
    return request.app.state.greeting_cache


def _to_audio_metadata_response(processed: PreprocessedAudio) -> AudioMetadataResponse:
    return AudioMetadataResponse(
        audio_format=processed.audio_format,
        mode=processed.mode,
        sample_rate=processed.sample_rate,
        channels=processed.channels,
        duration_seconds=processed.duration_seconds,
        rms_dbfs=processed.rms_dbfs,
        peak_dbfs=processed.peak_dbfs,
        silence_ratio=processed.silence_ratio,
        is_low_volume=processed.is_low_volume,
        transforms_applied=processed.transforms_applied,
    )


@router.post("/transcribe", response_model=TranscribeResponse, status_code=status.HTTP_200_OK)
async def transcribe_audio(
    file: UploadFile = File(..., description="Uploaded customer audio recording."),
    language_code: str = Form(
        default="unknown",
        description="Optional language code or alias ('en-IN', 'te-IN', 'en', 'te', 'unknown').",
    ),
    preprocessor: AudioPreprocessor = Depends(get_audio_preprocessor),
    sarvam_client: SarvamSTTClient = Depends(get_sarvam_client),
) -> TranscribeResponse:
    """Validate/preprocess customer audio and transcribe it via Sarvam AI STT."""
    raw_bytes = await file.read()

    try:
        processed = preprocessor.preprocess(
            audio_bytes=raw_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type,
        )
    except (EmptyAudioError, InvalidAudioError, AudioDurationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AudioTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
    except UnsupportedAudioFormatError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except SilentAudioError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    try:
        result = await sarvam_client.transcribe(
            audio_bytes=processed.audio_bytes,
            filename=processed.filename,
            content_type=processed.content_type,
            language_code=language_code,
        )
    except STTConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except STTRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except STTRequestError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (STTAuthError, STTServiceError, STTError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return TranscribeResponse(
        transcript=result.transcript,
        language_code=result.language_code,
        model=result.model,
        provider=result.provider,
        audio_metadata=_to_audio_metadata_response(processed),
    )


@router.post(
    "/speak",
    status_code=status.HTTP_200_OK,
    responses={200: {"content": {"audio/wav": {}}, "description": "Playable WAV speech audio"}},
)
async def synthesize_speech(
    payload: SpeakRequest,
    cartesia_client: CartesiaTTSClient = Depends(get_cartesia_client),
) -> Response:
    """Convert text into playable WAV speech audio using Cartesia AI TTS."""
    try:
        result = await cartesia_client.synthesize(
            text=payload.text,
            voice_id=payload.voice_id,
            language=payload.language,
            sample_rate=payload.sample_rate,
        )
    except TTSConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except TTSRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except TTSRequestError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (TTSAuthError, TTSServiceError, TTSError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return Response(
        content=result.audio_bytes,
        media_type=result.content_type,
        headers={
            "Content-Disposition": 'inline; filename="speech.wav"',
            "X-TTS-Provider": result.provider,
            "X-TTS-Model": result.model_id,
            "X-TTS-Voice-Id": result.voice_id,
            "X-Sample-Rate": str(result.sample_rate),
        },
    )


@router.get(
    "/ack",
    status_code=status.HTTP_200_OK,
    responses={200: {"content": {"audio/wav": {}}, "description": "Cached acknowledgement WAV audio"}},
)
async def get_acknowledgement_audio(
    ack_cache: AcknowledgementAudioCache = Depends(get_ack_cache),
) -> Response:
    """Return the cached "Certainly, let me check that for you." WAV (synthesized at most once)."""
    try:
        audio = await ack_cache.get_audio()
    except TTSConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except TTSRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except (TTSAuthError, TTSServiceError, TTSRequestError, TTSError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return Response(
        content=audio,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=86400",
            "ETag": f'"{ack_cache.cache_key}"',
            "Content-Disposition": 'inline; filename="acknowledgement.wav"',
        },
    )


@router.get(
    "/greeting",
    status_code=status.HTTP_200_OK,
    responses={200: {"content": {"audio/wav": {}}, "description": "Cached New Session greeting WAV audio"}},
)
async def get_greeting_audio(
    greeting_cache: AcknowledgementAudioCache = Depends(get_greeting_cache),
) -> Response:
    """Return the cached New Session dealership greeting WAV (synthesized at most once)."""
    try:
        audio = await greeting_cache.get_audio()
    except TTSConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except TTSRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except (TTSAuthError, TTSServiceError, TTSRequestError, TTSError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return Response(
        content=audio,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=86400",
            "ETag": f'"{greeting_cache.cache_key}"',
            "Content-Disposition": 'inline; filename="greeting.wav"',
        },
    )


@router.post("/chat", response_model=VoiceChatResponse, status_code=status.HTTP_200_OK)
async def voice_chat(
    file: UploadFile = File(..., description="Recorded or uploaded customer audio."),
    session_id: str | None = Form(
        default=None,
        description="Optional existing session ID. Omit or leave blank to start a new session.",
    ),
    language_code: str = Form(
        default="unknown",
        description="Language hint ('unknown', 'en-IN', 'te-IN').",
    ),
    voice_id: str | None = Form(default=None, description="Optional Cartesia voice UUID override."),
    sample_rate: int | None = Form(
        default=None,
        ge=8000,
        le=44100,
        description="Optional output TTS WAV sample rate in Hz (defaults to CARTESIA_SAMPLE_RATE=8000).",
    ),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> VoiceChatResponse:
    """Run complete voice turn: preprocess -> Sarvam STT -> Claude + tools -> Cartesia TTS."""
    clean_session_id = session_id.strip() if session_id and session_id.strip() else None
    if clean_session_id is not None:
        existing = await sessions.get_session(clean_session_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{clean_session_id}' was not found.",
            )

    raw_bytes = await file.read()

    try:
        result = await pipeline.process_voice_turn(
            audio_bytes=raw_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type,
            session_id=clean_session_id,
            language_code=language_code,
            voice_id=voice_id,
            sample_rate=sample_rate,
        )
    except (
        EmptyAudioError,
        InvalidAudioError,
        AudioDurationError,
        STTRequestError,
        TTSRequestError,
        LLMRequestError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AudioTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
    except UnsupportedAudioFormatError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except (SilentAudioError, EmptyTranscriptError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except SessionEndedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ConfigurationError, STTConfigurationError, TTSConfigurationError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (LLMRateLimitError, STTRateLimitError, TTSRateLimitError) as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except (
        LLMAuthError,
        LLMServiceError,
        LLMError,
        STTAuthError,
        STTServiceError,
        STTError,
        TTSAuthError,
        TTSServiceError,
        TTSError,
    ) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return VoiceChatResponse(
        session_id=result.session_id,
        transcript=result.transcript,
        detected_language=result.detected_language,
        reply_text=result.reply_text,
        tools_used=result.tools_used,
        tool_calls=result.tool_calls,
        turn_count=result.turn_count,
        audio_base64=base64.b64encode(result.audio_bytes).decode("ascii"),
        audio_content_type=result.audio_content_type,
        sample_rate=result.sample_rate,
        timings_ms=result.timings_ms,
        audio_metadata=_to_audio_metadata_response(result.audio_metadata),
    )


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "content": {"application/x-ndjson": {}},
            "description": (
                "Newline-delimited JSON events: transcript, tool_start, tool_done, text, audio "
                "(base64 pcm_s16le chunks), audio_end, error, metrics, done."
            ),
        }
    },
)
async def voice_chat_stream(
    request: Request,
    file: UploadFile = File(..., description="Recorded or uploaded customer audio."),
    session_id: str | None = Form(
        default=None,
        description="Optional existing session ID. Omit or leave blank to start a new session.",
    ),
    language_code: str = Form(default="unknown", description="Language hint ('unknown', 'en-IN', 'te-IN')."),
    voice_id: str | None = Form(default=None, description="Optional Cartesia voice UUID override."),
    sample_rate: int | None = Form(
        default=None,
        description="Optional TTS sample rate (8000, 16000, 22050, 24000, 44100). Defaults to CARTESIA_SAMPLE_RATE.",
    ),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
    sessions: BaseSessionManager = Depends(get_session_manager),
) -> StreamingResponse:
    """Streaming voice turn: verified answer sentences are synthesized and streamed as audio chunks
    while Claude is still generating the rest of the reply."""
    request_started = time.perf_counter()
    settings = request.app.state.settings

    if sample_rate is not None and sample_rate not in _STREAM_SAMPLE_RATES:
        raise HTTPException(status_code=422, detail=f"sample_rate must be one of {sorted(_STREAM_SAMPLE_RATES)}")

    clean_session_id = session_id.strip() if session_id and session_id.strip() else None
    if clean_session_id is not None:
        existing = await sessions.get_session(clean_session_id)
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{clean_session_id}' was not found.")
        if existing.status == "ended":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Session '{clean_session_id}' has already ended.")

    # Fail fast with real HTTP codes before the stream starts.
    if not settings.has_anthropic_key():
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY is not configured. Please set a valid key in your .env file.")
    if not settings.has_cartesia_key():
        raise HTTPException(status_code=503, detail="CARTESIA_API_KEY is not configured. Please set a valid key in your .env file.")

    raw_bytes = await file.read()
    try:
        prepared = await pipeline.prepare_turn(
            audio_bytes=raw_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type,
            language_code=language_code,
            request_started=request_started,
        )
    except (EmptyAudioError, InvalidAudioError, AudioDurationError, STTRequestError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AudioTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
    except UnsupportedAudioFormatError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except (SilentAudioError, EmptyTranscriptError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except STTConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except STTRateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except (STTAuthError, STTServiceError, STTError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    events = pipeline.stream_turn(
        prepared,
        session_id=clean_session_id,
        language_code=language_code,
        voice_id=voice_id,
        sample_rate=sample_rate,
    )

    async def ndjson() -> AsyncIterator[bytes]:
        async for event in events:
            yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")

    return StreamingResponse(
        ndjson(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
