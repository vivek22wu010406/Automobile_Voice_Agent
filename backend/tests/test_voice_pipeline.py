"""End-to-end Phase 7 tests for VoicePipeline, POST /api/v1/voice/chat, and frontend/index.html."""

import base64
from dataclasses import dataclass, field
import io
import json
import math
import struct
from typing import Any
import wave

from fastapi.testclient import TestClient
import httpx

from backend.config.settings import Settings
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.claude_client import ClaudeClient
from backend.integrations.sarvam_client import SarvamSTTClient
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
class FakeTextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class FakeToolUseBlock:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 40


@dataclass
class FakeClaudeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ScriptedClaudeClient(ClaudeClient):
    def __init__(self, settings: Settings, handler) -> None:
        super().__init__(settings)
        self._handler = handler

    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> FakeClaudeMessage:
        return self._handler(messages)


@dataclass
class FakeSTTResponse:
    transcript: str
    language_code: str | None = "en-IN"
    request_id: str = "stt-1"


class FakeSarvamSDK:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)
        self.calls: list[dict[str, Any]] = []

        class _STT:
            def __init__(self, outer) -> None:
                self._outer = outer

            async def transcribe(self, **kwargs):
                self._outer.calls.append(kwargs)
                text = self._outer._transcripts.pop(0)
                return FakeSTTResponse(transcript=text, language_code="en-IN")

        self.speech_to_text = _STT(self)


def make_cartesia_mock_http(audio_bytes: bytes) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=audio_bytes, headers={"content-type": "audio/wav"})
        )
    )


def make_settings(
    anthropic_key: str = "sk-ant-test-key",
    sarvam_key: str = "sarvam-test-key",
    cartesia_key: str = "cartesia-test-key",
) -> Settings:
    return Settings(
        ANTHROPIC_API_KEY=anthropic_key,
        SARVAM_API_KEY=sarvam_key,
        CARTESIA_API_KEY=cartesia_key,
        DEALERSHIP_NAME="Apex Horizon Motors",
        DEALERSHIP_CITY="Bengaluru",
        CARTESIA_SAMPLE_RATE=8000,
    )


def test_complete_multiturn_voice_chat_workflow() -> None:
    """Verify Preprocess -> Sarvam STT -> Claude + Tools -> Cartesia TTS across two turns."""
    settings = make_settings()
    tts_wav = make_sine_wav(sample_rate=8000, channels=1, duration_s=0.3)

    sarvam_sdk = FakeSarvamSDK(
        transcripts=[
            "Do you have a Hyundai Creta?",
            "What is the price of the Creta SX?",
        ]
    )
    cartesia_http = make_cartesia_mock_http(tts_wav)

    def claude_handler(messages: list[dict[str, Any]]) -> FakeClaudeMessage:
        last = messages[-1]["content"]
        if isinstance(last, str) and "hyundai creta" in last.lower():
            return FakeClaudeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(
                        id="t1",
                        name="check_vehicle_availability",
                        input={"model_name": "Creta"},
                    )
                ],
            )
        if isinstance(last, list) and last[0].get("tool_use_id") == "t1":
            payload = json.loads(last[0]["content"])
            assert payload["found"] is True
            return FakeClaudeMessage(
                stop_reason="end_turn",
                content=[
                    FakeTextBlock(
                        text="Yes, we have the Hyundai Creta in stock. Which variant would you like?"
                    )
                ],
            )

        if isinstance(last, str) and "creta sx" in last.lower():
            return FakeClaudeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(
                        id="t2",
                        name="get_vehicle_price",
                        input={"model_name": "Creta", "variant_name": "SX", "fuel_type": "Petrol"},
                    )
                ],
            )
        if isinstance(last, list) and last[0].get("tool_use_id") == "t2":
            payload = json.loads(last[0]["content"])
            assert payload["matches"][0]["variants"][0]["ex_showroom_price_inr"] == 1590000
            return FakeClaudeMessage(
                stop_reason="end_turn",
                content=[
                    FakeTextBlock(
                        text="The Hyundai Creta SX Petrol is 15.90 lakh ex-showroom and 19.10 lakh on-road."
                    )
                ],
            )

        raise AssertionError(f"Unexpected conversation state: {messages}")

    app = create_app(
        settings=settings,
        claude_client=ScriptedClaudeClient(settings, claude_handler),
        sarvam_client=SarvamSTTClient(settings=settings, sdk_client=sarvam_sdk),
        cartesia_client=CartesiaTTSClient(settings=settings, http_client=cartesia_http),
    )
    client = TestClient(app)

    # Turn 1: stereo 44.1 kHz mic audio auto-creates session
    stereo_44k = make_sine_wav(sample_rate=44100, channels=2, duration_s=0.4)
    r1 = client.post(
        "/api/v1/voice/chat",
        files={"file": ("turn1.wav", stereo_44k, "audio/wav")},
        data={"language_code": "en-IN"},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    session_id = b1["session_id"]
    assert b1["turn_count"] == 1
    assert b1["transcript"] == "Do you have a Hyundai Creta?"
    assert b1["tools_used"] == ["check_vehicle_availability"]
    assert b1["audio_metadata"]["sample_rate"] == 16000
    assert b1["audio_metadata"]["channels"] == 1
    assert b1["sample_rate"] == 8000
    assert "total" in b1["timings_ms"]

    decoded_audio = base64.b64decode(b1["audio_base64"])
    assert decoded_audio[:4] == b"RIFF"
    assert decoded_audio[8:12] == b"WAVE"

    # Turn 2: reuse same session_id
    r2 = client.post(
        "/api/v1/voice/chat",
        files={"file": ("turn2.wav", make_sine_wav(), "audio/wav")},
        data={"session_id": session_id, "language_code": "en-IN"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["session_id"] == session_id
    assert b2["turn_count"] == 2
    assert b2["tools_used"] == ["get_vehicle_price"]
    assert "15.90 lakh" in b2["reply_text"]

    # Both turns are visible via agent session history endpoint
    hist = client.get(f"/api/v1/agent/sessions/{session_id}").json()
    assert hist["turn_count"] == 2
    assert len(hist["messages"]) == 8


def test_voice_chat_error_paths_and_frontend_served() -> None:
    settings = make_settings()
    tts_wav = make_sine_wav(sample_rate=8000, channels=1, duration_s=0.2)

    app = create_app(
        settings=settings,
        claude_client=ScriptedClaudeClient(
            settings,
            lambda _m: FakeClaudeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Hello!")]),
        ),
        sarvam_client=SarvamSTTClient(settings=settings, sdk_client=FakeSarvamSDK(["   "])),
        cartesia_client=CartesiaTTSClient(settings=settings, http_client=make_cartesia_mock_http(tts_wav)),
    )
    client = TestClient(app)

    # 1. Frontend served cleanly at GET / with no leaked keys
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Start Recording" in ui_resp.text
    assert "sk-ant-test-key" not in ui_resp.text
    assert "sarvam-test-key" not in ui_resp.text
    assert "cartesia-test-key" not in ui_resp.text

    # 2. Silent WAV -> 422
    silent = make_sine_wav(amplitude=0)
    assert (
        client.post(
            "/api/v1/voice/chat",
            files={"file": ("silent.wav", silent, "audio/wav")},
        ).status_code
        == 422
    )

    # 3. Empty STT transcript -> 422
    assert (
        client.post(
            "/api/v1/voice/chat",
            files={"file": ("blank.wav", make_sine_wav(), "audio/wav")},
        ).status_code
        == 422
    )

    # 4. Unknown session_id -> 404
    assert (
        client.post(
            "/api/v1/voice/chat",
            files={"file": ("ok.wav", make_sine_wav(), "audio/wav")},
            data={"session_id": "non-existent"},
        ).status_code
        == 404
    )

    # 5. Ended session -> 409
    sess_id = client.post("/api/v1/agent/sessions", json={}).json()["session_id"]
    client.post(f"/api/v1/agent/sessions/{sess_id}/end")
    ended_app = create_app(
        settings=settings,
        claude_client=ScriptedClaudeClient(
            settings,
            lambda _m: FakeClaudeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Hi")]),
        ),
        sarvam_client=SarvamSTTClient(settings=settings, sdk_client=FakeSarvamSDK(["Hello"])),
        cartesia_client=CartesiaTTSClient(settings=settings, http_client=make_cartesia_mock_http(tts_wav)),
        session_manager=app.state.session_manager,
    )
    assert (
        TestClient(ended_app)
        .post(
            "/api/v1/voice/chat",
            files={"file": ("ok.wav", make_sine_wav(), "audio/wav")},
            data={"session_id": sess_id},
        )
        .status_code
        == 409
    )

    # 6. Missing CARTESIA_API_KEY -> 503
    no_tts_settings = make_settings(cartesia_key="")
    no_tts_app = create_app(
        settings=no_tts_settings,
        claude_client=ScriptedClaudeClient(
            no_tts_settings,
            lambda _m: FakeClaudeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Hello!")]),
        ),
        sarvam_client=SarvamSTTClient(settings=no_tts_settings, sdk_client=FakeSarvamSDK(["Hello"])),
    )
    assert (
        TestClient(no_tts_app)
        .post(
            "/api/v1/voice/chat",
            files={"file": ("ok.wav", make_sine_wav(), "audio/wav")},
        )
        .status_code
        == 503
    )
