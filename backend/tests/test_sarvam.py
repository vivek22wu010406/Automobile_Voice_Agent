"""Independent tests for SarvamSTTClient and POST /api/v1/voice/transcribe (Phase 5B)."""

from dataclasses import dataclass
import io
import math
import struct
from typing import Any
import wave

from fastapi.testclient import TestClient
import httpx
import pytest
from sarvamai.core.api_error import ApiError

from backend.config.settings import Settings
from backend.integrations.sarvam_client import (
    STTAuthError,
    STTConfigurationError,
    STTRateLimitError,
    STTRequestError,
    STTServiceError,
    SarvamSTTClient,
)
from backend.main import create_app


def make_sine_wav(
    sample_rate: int = 16000,
    channels: int = 1,
    duration_s: float = 0.4,
    amplitude: int = 12000,
) -> bytes:
    total_frames = int(sample_rate * duration_s)
    samples: list[int] = []
    for i in range(total_frames):
        val = int(amplitude * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
        for _ in range(channels):
            samples.append(val)
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_out:
        wav_out.setnchannels(channels)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(pcm)
    return buf.getvalue()


@dataclass
class FakeSpeechToTextResponse:
    transcript: str
    language_code: str | None = None
    request_id: str = "req-123"


class FakeSpeechToTextResource:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def transcribe(self, **kwargs) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeSarvamSDK:
    def __init__(self, handler) -> None:
        self.speech_to_text = FakeSpeechToTextResource(handler)


def make_settings(sarvam_key: str = "sarvam-test-key") -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="",
        SARVAM_API_KEY=sarvam_key,
        CARTESIA_API_KEY="",
        SARVAM_STT_MODEL="saaras:v4",
    )


def test_sarvam_client_configures_api_subscription_key_header() -> None:
    """Verify SarvamSTTClient configures the SDK with the exact api-subscription-key header."""
    client = SarvamSTTClient(settings=make_settings(sarvam_key="  sarvam-header-check  "))
    headers = client._client._client_wrapper.get_headers()
    assert headers["api-subscription-key"] == "sarvam-header-check"
    assert "Authorization" not in headers
    assert "X-API-Key" not in headers


async def test_sarvam_client_english_telugu_and_auto_detect() -> None:
    def handler(kwargs: dict[str, Any]) -> FakeSpeechToTextResponse:
        lang = kwargs["language_code"]
        if lang == "te-IN":
            return FakeSpeechToTextResponse(
                transcript="హ్యుందాయ్ క్రెటా ధర ఎంత?",
                language_code="te-IN",
            )
        if lang == "en-IN":
            return FakeSpeechToTextResponse(
                transcript="Do you have a Hyundai Creta?",
                language_code="en-IN",
            )
        return FakeSpeechToTextResponse(
            transcript="What are your showroom timings?",
            language_code="en-IN",
        )

    sdk = FakeSarvamSDK(handler)
    client = SarvamSTTClient(settings=make_settings(), sdk_client=sdk)
    wav_bytes = make_sine_wav()

    res_en = await client.transcribe(wav_bytes, language_code="english")
    assert res_en.transcript == "Do you have a Hyundai Creta?"
    assert res_en.language_code == "en-IN"
    assert sdk.speech_to_text.calls[-1]["model"] == "saaras:v4"
    assert sdk.speech_to_text.calls[-1]["mode"] == "transcribe"

    res_te = await client.transcribe(wav_bytes, language_code="telugu")
    assert "క్రెటా" in res_te.transcript
    assert res_te.language_code == "te-IN"

    res_auto = await client.transcribe(wav_bytes, language_code="auto")
    assert res_auto.transcript == "What are your showroom timings?"
    assert sdk.speech_to_text.calls[-1]["language_code"] == "unknown"


async def test_sarvam_client_errors_and_missing_key() -> None:
    wav_bytes = make_sine_wav()

    no_key_client = SarvamSTTClient(settings=make_settings(sarvam_key=""))
    with pytest.raises(STTConfigurationError):
        await no_key_client.transcribe(wav_bytes)

    with pytest.raises(STTRequestError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(lambda _: None)).transcribe(b"")

    def raise_status(status_code: int):
        def _inner(_kwargs):
            raise ApiError(status_code=status_code, body={"message": "error"})

        return _inner

    with pytest.raises(STTAuthError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(raise_status(401))).transcribe(wav_bytes)

    with pytest.raises(STTRateLimitError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(raise_status(429))).transcribe(wav_bytes)

    with pytest.raises(STTRequestError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(raise_status(400))).transcribe(wav_bytes)

    with pytest.raises(STTServiceError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(raise_status(500))).transcribe(wav_bytes)

    def raise_timeout(_kwargs):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(STTServiceError):
        await SarvamSTTClient(settings=make_settings(), sdk_client=FakeSarvamSDK(raise_timeout)).transcribe(wav_bytes)


def test_transcribe_endpoint_preprocesses_and_handles_errors() -> None:
    captured_wavs: list[bytes] = []

    def handler(kwargs: dict[str, Any]) -> FakeSpeechToTextResponse:
        _, payload_bytes, content_type = kwargs["file"]
        assert content_type == "audio/wav"
        captured_wavs.append(payload_bytes)
        if kwargs["language_code"] == "te-IN":
            return FakeSpeechToTextResponse(transcript="క్రెటా SX ధర ఎంత?", language_code="te-IN")
        return FakeSpeechToTextResponse(transcript="Is the Hyundai Creta available?", language_code="en-IN")

    settings = make_settings()
    sdk = FakeSarvamSDK(handler)
    app = create_app(settings=settings, sarvam_client=SarvamSTTClient(settings=settings, sdk_client=sdk))
    client = TestClient(app)

    # 1. Stereo 44.1 kHz WAV is preprocessed to 16 kHz mono WAV before reaching Sarvam
    stereo_44k = make_sine_wav(sample_rate=44100, channels=2, duration_s=0.4)
    resp = client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("mic.wav", stereo_44k, "audio/wav")},
        data={"language_code": "en"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "Is the Hyundai Creta available?"
    assert body["language_code"] == "en-IN"
    assert body["audio_metadata"]["sample_rate"] == 16000
    assert body["audio_metadata"]["channels"] == 1
    assert "stereo_to_mono" in body["audio_metadata"]["transforms_applied"]
    assert "resample_44100_to_16000" in body["audio_metadata"]["transforms_applied"]

    with wave.open(io.BytesIO(captured_wavs[-1]), "rb") as forwarded_wav:
        assert forwarded_wav.getframerate() == 16000
        assert forwarded_wav.getnchannels() == 1

    # 2. Telugu transcription forwards te-IN
    te_resp = client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("telugu.wav", make_sine_wav(), "audio/wav")},
        data={"language_code": "te"},
    )
    assert te_resp.status_code == 200
    assert te_resp.json()["language_code"] == "te-IN"

    # 3. Preprocessing validation errors map to clean HTTP status codes
    assert (
        client.post(
            "/api/v1/voice/transcribe",
            files={"file": ("empty.wav", b"", "audio/wav")},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/voice/transcribe",
            files={"file": ("notes.txt", b"not audio data", "text/plain")},
        ).status_code
        == 415
    )
    silent_wav = make_sine_wav(sample_rate=16000, channels=1, duration_s=0.4, amplitude=0)
    assert (
        client.post(
            "/api/v1/voice/transcribe",
            files={"file": ("silent.wav", silent_wav, "audio/wav")},
        ).status_code
        == 422
    )

    # 4. Missing SARVAM_API_KEY -> 503
    no_key_app = create_app(settings=make_settings(sarvam_key=""))
    no_key_client = TestClient(no_key_app)
    assert (
        no_key_client.post(
            "/api/v1/voice/transcribe",
            files={"file": ("ok.wav", make_sine_wav(), "audio/wav")},
        ).status_code
        == 503
    )

    # 5. Upstream Sarvam 500 -> 502
    def fail_500(_kwargs):
        raise ApiError(status_code=500, body={"error": "boom"})

    err_app = create_app(settings=settings, sarvam_client=SarvamSTTClient(settings=settings, sdk_client=FakeSarvamSDK(fail_500)))
    err_client = TestClient(err_app)
    assert (
        err_client.post(
            "/api/v1/voice/transcribe",
            files={"file": ("ok.wav", make_sine_wav(), "audio/wav")},
        ).status_code
        == 502
    )
