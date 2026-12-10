"""Stage 3 tests: sentence chunking, streaming accuracy gate, Cartesia streaming pool, and /api/v1/voice/chat/stream."""

import asyncio
import base64
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import io
import json
import math
import struct
from typing import Any
import wave

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.sentence_chunker import SentenceChunker, clean_for_speech
from backend.agent.tools import DealershipToolRunner
from backend.config.settings import Settings
from backend.database.repository import DealershipRepository
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.claude_client import ClaudeClient, ClaudeStreamEvent, LLMRateLimitError
from backend.integrations.sarvam_client import SarvamSTTClient, TranscriptionResult
from backend.main import create_app
from backend.services.session_manager import InMemorySessionManager


def make_speech_wav(sample_rate: int = 16000, duration_sec: float = 0.6) -> bytes:
    """Create a non-silent mono 16-bit PCM WAV sample for preprocessing + STT tests."""
    num_frames = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            sample = int(9000 * math.sin(2 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def make_settings(
    anthropic_key: str = "sk-ant-test-key",
    sarvam_key: str = "sarvam-test-key",
    cartesia_key: str = "cartesia-test-key",
) -> Settings:
    return Settings(
        ANTHROPIC_API_KEY=anthropic_key,
        SARVAM_API_KEY=sarvam_key,
        CARTESIA_API_KEY=cartesia_key,
        ACK_PREWARM_ON_STARTUP=False,
    )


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
    input_tokens: int = 120
    output_tokens: int = 40


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ScriptedStreamingClaudeClient(ClaudeClient):
    """Deterministic streaming Claude double yielding token-level events."""

    def __init__(self, settings: Settings, turns: list[list[ClaudeStreamEvent]]) -> None:
        super().__init__(settings)
        self._turns = list(turns)
        self.calls = 0

    async def stream_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[ClaudeStreamEvent]:
        idx = self.calls
        self.calls += 1
        events = self._turns[idx]
        for ev in events:
            if callable(ev):
                ev = ev()
            await asyncio.sleep(0)
            yield ev


class FakeSarvamClient(SarvamSTTClient):
    def __init__(self, settings: Settings, transcript: str = "Do you have a white Hyundai Creta?") -> None:
        super().__init__(settings)
        self._transcript = transcript

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str = "audio/wav",
        language_code: str | None = "unknown",
    ) -> TranscriptionResult:
        return TranscriptionResult(transcript=self._transcript, language_code="en-IN", model="saaras:v4")


def test_sentence_chunker_preserves_decimals_abbreviations_and_strips_markdown() -> None:
    chunker = SentenceChunker()
    tokens = [
        "**Yes**, the Hyundai Creta ",
        "SX(O) is available at Rs. 18.73 ",
        "lakh ex-showroom! ",
        "Mr. Sharma can book a test drive ",
        "today? ",
        "- Visit our Indiranagar showroom",
    ]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(chunker.feed(tok))
    tail = chunker.flush()
    if tail:
        emitted.append(tail)

    assert emitted == [
        "Yes, the Hyundai Creta SX(O) is available at Rs. 18.73 lakh ex-showroom!",
        "Mr. Sharma can book a test drive today?",
        "Visit our Indiranagar showroom",
    ]
    assert clean_for_speech("1. **First** point") == "First point"


async def test_accuracy_gate_discards_unverified_pre_tool_text_and_streams_verified_sentences() -> None:
    settings = make_settings()
    sessions = InMemorySessionManager()
    runner = DealershipToolRunner(DealershipRepository())

    # Iteration 1: Claude hallucinates unverified availability BEFORE calling the tool.
    # Iteration 2: After receiving verified tool results, Claude streams two verified sentences.
    turns = [
        [
            ClaudeStreamEvent(kind="text", text="Yes, we definitely have 10 white Cretas at 12 lakh! "),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability"),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[
                        FakeTextBlock(text="Yes, we definitely have 10 white Cretas at 12 lakh! "),
                        FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta"}),
                    ],
                ),
                ttft_ms=120.0,
                total_ms=350.0,
            ),
        ],
        [
            ClaudeStreamEvent(kind="text", text="Yes, the Hyundai Creta is available in Atlas White. "),
            ClaudeStreamEvent(kind="text", text="Would you like to check a specific variant?"),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[
                        FakeTextBlock(
                            text="Yes, the Hyundai Creta is available in Atlas White. Would you like to check a specific variant?"
                        )
                    ],
                ),
                ttft_ms=95.0,
                total_ms=290.0,
            ),
        ],
    ]
    claude = ScriptedStreamingClaudeClient(settings, turns)
    orchestrator = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions, tool_runner=runner)

    events = [ev async for ev in orchestrator.process_message_stream("Do you have a white Creta?")]
    speakable = [e["text"] for e in events if e["type"] == "speakable"]
    final = next(e for e in events if e["type"] == "final")

    # Unverified pre-tool text MUST NEVER be spoken.
    assert all("12 lakh" not in s and "10 white" not in s for s in speakable)
    assert speakable == [
        "Yes, the Hyundai Creta is available in Atlas White.",
        "Would you like to check a specific variant?",
    ]
    assert final["metrics"]["discarded_preamble_chars"] > 0
    assert final["tools_used"] == ["check_vehicle_availability"]
    # First verified sentence was emitted BEFORE the final event.
    first_speak_idx = next(i for i, e in enumerate(events) if e["type"] == "speakable")
    final_idx = next(i for i, e in enumerate(events) if e["type"] == "final")
    assert first_speak_idx < final_idx


async def test_streaming_non_tool_reply_and_error_rollback() -> None:
    settings = make_settings()
    sessions = InMemorySessionManager()

    # Turn 1: Greeting without any tool call -> released once end_turn confirms no tool call.
    # Turn 2: Raises LLMRateLimitError mid-stream -> session history rolls back cleanly.
    def raise_rate_limit() -> ClaudeStreamEvent:
        raise LLMRateLimitError("Rate limit exceeded")

    turns: list[Any] = [
        [
            ClaudeStreamEvent(kind="text", text="Hello! Welcome to Apex Horizon Motors. "),
            ClaudeStreamEvent(kind="text", text="How may I help you today?"),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[FakeTextBlock(text="Hello! Welcome to Apex Horizon Motors. How may I help you today?")],
                ),
                ttft_ms=80.0,
                total_ms=180.0,
            ),
        ],
        [
            ClaudeStreamEvent(kind="text", text="Partial reply..."),
            raise_rate_limit,
        ],
    ]
    claude = ScriptedStreamingClaudeClient(settings, turns)
    orchestrator = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions)

    turn1_events = [ev async for ev in orchestrator.process_message_stream("Hi there")]
    turn1_final = next(e for e in turn1_events if e["type"] == "final")
    sid = turn1_final["session_id"]
    assert [e["text"] for e in turn1_events if e["type"] == "speakable"] == [
        "Hello! Welcome to Apex Horizon Motors.",
        "How may I help you today?",
    ]

    sess_before = await sessions.get_session(sid)
    assert sess_before is not None
    msg_count_before = len(sess_before.messages)

    with pytest.raises(LLMRateLimitError):
        async for _ in orchestrator.process_message_stream("Trigger error", session_id=sid):
            pass

    sess_after = await sessions.get_session(sid)
    assert sess_after is not None
    assert len(sess_after.messages) == msg_count_before
    assert sess_after.turn_count == 1


async def test_cartesia_stream_synthesize_yields_even_pcm_chunks_and_reuses_pool() -> None:
    settings = make_settings()

    class OddChunkByteStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            # Odd-sized network packets to verify 16-bit sample alignment.
            yield b"\x01" * 901
            yield b"\x02" * 901
            yield b"\x03" * 198

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        assert body["output_format"]["container"] == "raw"
        assert body["output_format"]["encoding"] == "pcm_s16le"
        return httpx.Response(200, stream=OddChunkByteStream())

    tts = CartesiaTTSClient(settings=settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    client_ref = tts._get_http_client()
    stats: dict[str, Any] = {}
    chunks = [c async for c in tts.stream_synthesize("Yes, the Creta is in stock.", stats=stats)]
    assert tts._get_http_client() is client_ref
    assert calls == 1
    assert all(len(c) % 2 == 0 for c in chunks)
    assert sum(len(c) for c in chunks) == 2000
    assert stats["bytes"] == 2000
    assert stats["ttfb_ms"] is not None
    assert stats["total_ms"] is not None
    await client_ref.aclose()


def test_voice_chat_stream_endpoint_orders_sentences_and_validates_errors() -> None:
    settings = make_settings()
    turns = [
        [
            ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability"),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[
                        FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta"})
                    ],
                ),
                ttft_ms=90.0,
                total_ms=210.0,
            ),
        ],
        [
            ClaudeStreamEvent(kind="text", text="First verified sentence about the white Creta. "),
            ClaudeStreamEvent(kind="text", text="Second verified sentence with variant details."),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[
                        FakeTextBlock(
                            text="First verified sentence about the white Creta. Second verified sentence with variant details."
                        )
                    ],
                ),
                ttft_ms=80.0,
                total_ms=240.0,
            ),
        ],
    ]

    class OrderedTestTTS(CartesiaTTSClient):
        async def stream_synthesize(
            self,
            text: str,
            voice_id: str | None = None,
            language: str | None = "en",
            sample_rate: int | None = None,
            speed: float | None = None,
            volume: float | None = None,
            stats: dict[str, Any] | None = None,
        ) -> AsyncIterator[bytes]:
            # Sentence 1 intentionally finishes faster than Sentence 0, but emitter must preserve order 0 -> 1.
            if "First" in text:
                await asyncio.sleep(0.03)
                pcm = b"\x11\x00" * 400
            else:
                await asyncio.sleep(0.005)
                pcm = b"\x22\x00" * 400
            if stats is not None:
                stats.update({"sample_rate": 8000, "chars": len(text), "bytes": len(pcm), "ttfb_ms": 5.0, "total_ms": 10.0})
            yield pcm

    app = create_app(
        settings=settings,
        claude_client=ScriptedStreamingClaudeClient(settings, turns),
        sarvam_client=FakeSarvamClient(settings),
        cartesia_client=OrderedTestTTS(settings),
    )
    client = TestClient(app)
    wav_bytes = make_speech_wav()

    with client.stream(
        "POST",
        "/api/v1/voice/chat/stream",
        files={"file": ("query.wav", wav_bytes, "audio/wav")},
        data={"language_code": "en-IN"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in resp.iter_lines() if line.strip()]

    types = [e["type"] for e in events]
    assert types[0] == "transcript"
    assert "tool_start" in types and "tool_done" in types
    assert types[-2:] == ["metrics", "done"]

    audio_events = [e for e in events if e["type"] == "audio"]
    assert [e["index"] for e in audio_events] == [0, 1]
    assert [e["seq"] for e in audio_events] == [0, 1]
    assert base64.b64decode(audio_events[0]["pcm_b64"])[:2] == b"\x11\x00"
    assert base64.b64decode(audio_events[1]["pcm_b64"])[:2] == b"\x22\x00"

    done_ev = events[-1]
    assert done_ev["ok"] is True
    assert done_ev["tools_used"] == ["check_vehicle_availability"]
    assert done_ev["turn_count"] == 1
    session_id = done_ev["session_id"]

    metrics = events[-2]["metrics"]
    assert metrics["first_audio_chunk_ms"] is not None
    assert metrics["usage"]["claude_calls"] == 2
    assert metrics["usage"]["cartesia_requests"] == 2

    # Pre-stream validation errors return proper HTTP status codes.
    assert (
        client.post(
            "/api/v1/voice/chat/stream",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"session_id": "nonexistent-session"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/voice/chat/stream",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"sample_rate": "12345"},
        ).status_code
        == 422
    )
    client.post(f"/api/v1/agent/sessions/{session_id}/end")
    assert (
        client.post(
            "/api/v1/voice/chat/stream",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"session_id": session_id},
        ).status_code
        == 409
    )

    no_key_app = create_app(settings=make_settings(anthropic_key=""))
    assert (
        TestClient(no_key_app)
        .post("/api/v1/voice/chat/stream", files={"file": ("query.wav", wav_bytes, "audio/wav")})
        .status_code
        == 503
    )

    # Frontend HTML uses the streaming endpoint and fires fetch before acknowledgement.
    html = client.get("/").text
    assert 'fetch("/api/v1/voice/chat/stream"' in html
    assert html.index("const requestPromise = fetch(") < html.index("const ack = playAcknowledgement()")
