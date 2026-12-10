"""Independent tests for CartesiaTTSClient and POST /api/v1/voice/speak using mocked HTTP."""

import io
import json
from typing import Any
import wave

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.config.settings import Settings
from backend.integrations.cartesia_client import (
    CartesiaTTSClient,
    TTSAuthError,
    TTSConfigurationError,
    TTSRateLimitError,
    TTSRequestError,
    TTSServiceError,
    normalize_tts_language,
)
from backend.main import create_app


def make_valid_wav(sample_rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(b"\x01\x00" * 400)
    return buf.getvalue()


def make_settings(cartesia_key: str = "cartesia-test-key") -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="",
        SARVAM_API_KEY="",
        CARTESIA_API_KEY=cartesia_key,
        CARTESIA_API_URL="https://api.cartesia.ai/tts/bytes",
        CARTESIA_API_VERSION="2026-08-14",
        CARTESIA_TTS_MODEL="sonic-3.6",
        CARTESIA_VOICE_ID="39d518b7-fd0b-4676-9b8b-29d64ff31e12",
        CARTESIA_SAMPLE_RATE=8000,
        CARTESIA_SPEED=0.6,
        CARTESIA_VOLUME=1.0,
    )


def make_mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_cartesia_client_sends_exact_config_headers_and_payload() -> None:
    assert normalize_tts_language("en-IN") == "en"
    assert normalize_tts_language("te-IN") == "te"
    assert normalize_tts_language(None) == "en"

    wav_bytes = make_valid_wav(8000)
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(status_code=200, content=wav_bytes, headers={"content-type": "audio/wav"})

    async with make_mock_client(handler) as http_client:
        client = CartesiaTTSClient(settings=make_settings(), http_client=http_client)
        result = await client.synthesize(
            text="Yes, we have the Hyundai Creta SX in stock.",
            language="en-IN",
        )

    assert captured["url"] == "https://api.cartesia.ai/tts/bytes"
    assert captured["headers"]["x-api-key"] == "cartesia-test-key"
    assert "authorization" not in captured["headers"]
    assert captured["headers"]["cartesia-version"] == "2026-08-14"
    assert captured["json"] == {
        "model_id": "sonic-3.6",
        "transcript": "Yes, we have the Hyundai Creta SX in stock.",
        "voice": {"mode": "id", "id": "39d518b7-fd0b-4676-9b8b-29d64ff31e12"},
        "output_format": {
            "container": "wav",
            "encoding": "pcm_s16le",
            "sample_rate": 8000,
        },
        "generation_config": {
            "speed": 0.6,
            "volume": 1.0,
        },
        "language": "en",
    }

    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"
    assert result.content_type == "audio/wav"
    assert result.sample_rate == 8000
    assert result.model_id == "sonic-3.6"
    assert result.voice_id == "39d518b7-fd0b-4676-9b8b-29d64ff31e12"
    assert result.provider == "cartesia"


async def test_cartesia_client_validation_and_error_mapping() -> None:
    no_key_client = CartesiaTTSClient(settings=make_settings(cartesia_key=""))
    with pytest.raises(TTSConfigurationError):
        await no_key_client.synthesize("Hello")

    async with make_mock_client(lambda _r: httpx.Response(200, content=make_valid_wav())) as http_ok:
        client_ok = CartesiaTTSClient(settings=make_settings(), http_client=http_ok)
        with pytest.raises(TTSRequestError):
            await client_ok.synthesize("   ")

    async with make_mock_client(lambda _r: httpx.Response(200, content=b"")) as http_empty:
        with pytest.raises(TTSServiceError):
            await CartesiaTTSClient(settings=make_settings(), http_client=http_empty).synthesize("Hello")

    async with make_mock_client(lambda _r: httpx.Response(401, json={"error": "bad key"})) as http_401:
        with pytest.raises(TTSAuthError):
            await CartesiaTTSClient(settings=make_settings(), http_client=http_401).synthesize("Hello")

    async with make_mock_client(lambda _r: httpx.Response(429, json={"error": "rate limit"})) as http_429:
        with pytest.raises(TTSRateLimitError):
            await CartesiaTTSClient(settings=make_settings(), http_client=http_429).synthesize("Hello")

    async with make_mock_client(lambda _r: httpx.Response(400, json={"error": "bad voice"})) as http_400:
        with pytest.raises(TTSRequestError):
            await CartesiaTTSClient(settings=make_settings(), http_client=http_400).synthesize("Hello")

    def raise_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with make_mock_client(raise_timeout) as http_timeout:
        with pytest.raises(TTSServiceError):
            await CartesiaTTSClient(settings=make_settings(), http_client=http_timeout).synthesize("Hello")


def test_voice_speak_endpoint_returns_playable_wav_and_maps_errors() -> None:
    wav_bytes = make_valid_wav(8000)
    settings = make_settings()
    http_ok = make_mock_client(lambda _r: httpx.Response(200, content=wav_bytes))
    app = create_app(settings=settings, cartesia_client=CartesiaTTSClient(settings=settings, http_client=http_ok))
    client = TestClient(app)

    resp = client.post(
        "/api/v1/voice/speak",
        json={"text": "Welcome to Apex Horizon Motors.", "language": "en-IN"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.headers["content-disposition"] == 'inline; filename="speech.wav"'
    assert resp.headers["x-tts-provider"] == "cartesia"
    assert resp.headers["x-tts-model"] == "sonic-3.6"
    assert resp.headers["x-tts-voice-id"] == "39d518b7-fd0b-4676-9b8b-29d64ff31e12"
    assert resp.headers["x-sample-rate"] == "8000"
    assert resp.content[:4] == b"RIFF"
    assert resp.content[8:12] == b"WAVE"

    # Blank text -> 422
    assert client.post("/api/v1/voice/speak", json={"text": "   "}).status_code == 422

    # Missing CARTESIA_API_KEY -> 503
    no_key_app = create_app(settings=make_settings(cartesia_key=""))
    assert TestClient(no_key_app).post("/api/v1/voice/speak", json={"text": "Hello"}).status_code == 503

    # Rate limit -> 429
    http_429 = make_mock_client(lambda _r: httpx.Response(429, json={"error": "rate limit"}))
    rl_app = create_app(settings=settings, cartesia_client=CartesiaTTSClient(settings=settings, http_client=http_429))
    assert TestClient(rl_app).post("/api/v1/voice/speak", json={"text": "Hello"}).status_code == 429

    # Upstream error -> 502
    http_500 = make_mock_client(lambda _r: httpx.Response(500, json={"error": "boom"}))
    err_app = create_app(settings=settings, cartesia_client=CartesiaTTSClient(settings=settings, http_client=http_500))
    assert TestClient(err_app).post("/api/v1/voice/speak", json={"text": "Hello"}).status_code == 502
