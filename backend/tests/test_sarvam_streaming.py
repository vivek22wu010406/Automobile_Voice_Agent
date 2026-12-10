"""Stage A tests: Sarvam streaming STT session adapter, partial/final events, chunk slicing, and standard WS fallback."""

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from backend.config.settings import Settings
from backend.integrations.sarvam_client import (
    DEALERSHIP_KEYTERMS,
    STTConfigurationError,
    SarvamSTTClient,
    normalize_realtime_language_code,
)


@dataclass
class FakeRealtimeEvent:
    event: str
    utterance_idx: int = 0
    text: str = ""
    language: str | None = "en-IN"
    confidence: float | None = None
    language_confidence: float | None = None
    code: str = ""
    message: str = ""
    is_fatal: bool = False


class FakeRealtimeSocket:
    def __init__(self, inbound: list[Any]) -> None:
        self._q: asyncio.Queue[Any] = asyncio.Queue()
        for item in inbound:
            self._q.put_nowait(item)
        self.sent_audio: list[bytes] = []
        self.flushed = 0
        self.pinged = 0

    async def send_realtime_audio_input(self, msg: Any) -> None:
        self.sent_audio.append(base64.b64decode(msg.audio))

    async def send_realtime_flush(self, _msg: Any) -> None:
        self.flushed += 1

    async def send_realtime_ping(self, _msg: Any) -> None:
        self.pinged += 1

    async def recv(self) -> Any:
        if self._q.empty():
            raise StopAsyncIteration
        return await self._q.get()


class FakeStandardSocket:
    def __init__(self, inbound: list[dict[str, Any]]) -> None:
        self._q: asyncio.Queue[Any] = asyncio.Queue()
        for item in inbound:
            self._q.put_nowait(item)
        self.sent_audio: list[bytes] = []
        self.flushed = 0

    async def transcribe(self, audio: str, encoding: str = "audio/wav", sample_rate: int = 16000) -> None:
        self.sent_audio.append(base64.b64decode(audio))

    async def flush(self) -> None:
        self.flushed += 1

    async def recv(self) -> Any:
        if self._q.empty():
            raise StopAsyncIteration
        return await self._q.get()


class FakeSarvamSDK:
    def __init__(self, realtime_socket: FakeRealtimeSocket | None = None, standard_socket: FakeStandardSocket | None = None, reject_realtime_4000: bool = False) -> None:
        self._rt_sock = realtime_socket
        self._std_sock = standard_socket
        self._reject_4000 = reject_realtime_4000
        self.realtime_kwargs: dict[str, Any] = {}
        self.standard_kwargs: dict[str, Any] = {}
        self.speech_to_text_realtime_streaming = self
        self.speech_to_text_streaming = _StandardConnector(self)

    @asynccontextmanager
    async def connect(self, **kwargs: Any):
        self.realtime_kwargs = kwargs
        if self._reject_4000:
            raise RuntimeError("WebSocket closed with code 4000 (beta denied)")
        yield self._rt_sock


class _StandardConnector:
    def __init__(self, parent: FakeSarvamSDK) -> None:
        self._parent = parent

    @asynccontextmanager
    async def connect(self, **kwargs: Any):
        self._parent.standard_kwargs = kwargs
        yield self._parent._std_sock


def test_normalize_realtime_language_codes_and_keyterms() -> None:
    assert normalize_realtime_language_code(None) == "auto"
    assert normalize_realtime_language_code("unknown") == "auto"
    assert normalize_realtime_language_code("en") == "en-IN"
    assert normalize_realtime_language_code("telugu") == "te-IN"
    assert normalize_realtime_language_code("od-IN") == "or-IN"
    assert len(DEALERSHIP_KEYTERMS) <= 50
    assert "Creta" in DEALERSHIP_KEYTERMS and "SX(O)" in DEALERSHIP_KEYTERMS


async def test_realtime_streaming_session_slices_audio_and_emits_partials_and_finals() -> None:
    rt_sock = FakeRealtimeSocket(
        [
            FakeRealtimeEvent(event="session.begin"),
            FakeRealtimeEvent(event="vad.speech_start", utterance_idx=0, confidence=0.82),
            FakeRealtimeEvent(event="transcript.partial", utterance_idx=0, text="black"),
            FakeRealtimeEvent(event="transcript.partial", utterance_idx=0, text="black Creta"),
            FakeRealtimeEvent(event="vad.speech_end", utterance_idx=0, confidence=0.05),
            FakeRealtimeEvent(event="transcript.final", utterance_idx=0, text="Do you have a black Creta?", language_confidence=0.98),
        ]
    )
    sdk = FakeSarvamSDK(realtime_socket=rt_sock)
    settings = Settings(SARVAM_API_KEY="sarvam-test-key", ACK_PREWARM_ON_STARTUP=False)
    client = SarvamSTTClient(settings=settings, sdk_client=sdk)

    async with client.connect_streaming(language_code="unknown", sample_rate=16000) as stream:
        assert stream.mode == "realtime"
        # Send 15,001 bytes (odd length + larger than 6,400 slice size) to test 2-byte alignment and frame slicing.
        await stream.send_pcm(b"\x01" * 15001)
        await stream.ping()
        await stream.flush()
        received = [ev async for ev in stream.events()]

    assert sdk.realtime_kwargs["language_code"] == "auto"
    assert sdk.realtime_kwargs["model"] == "saaras:v4"
    assert sdk.realtime_kwargs["stream_type"] == "fast"
    # 15,000 usable even bytes sliced into 6400 + 6400 + 2200
    assert [len(c) for c in rt_sock.sent_audio] == [6400, 6400, 2200]
    assert rt_sock.pinged == 1
    assert rt_sock.flushed == 1

    assert [e.kind for e in received] == [
        "session_begin",
        "speech_start",
        "partial",
        "partial",
        "speech_end",
        "final",
    ]
    assert received[3].text == "black Creta"
    assert received[5].text == "Do you have a black Creta?"


async def test_fallback_to_standard_streaming_ws_when_realtime_returns_4000() -> None:
    std_sock = FakeStandardSocket(
        [
            {"type": "events", "data": {"signal_type": "START_SPEECH"}},
            {"type": "events", "data": {"signal_type": "END_SPEECH"}},
            {"type": "data", "data": {"transcript": "What about automatic?", "language_code": "en-IN"}},
        ]
    )
    sdk = FakeSarvamSDK(standard_socket=std_sock, reject_realtime_4000=True)
    settings = Settings(SARVAM_API_KEY="sarvam-test-key", ACK_PREWARM_ON_STARTUP=False)
    client = SarvamSTTClient(settings=settings, sdk_client=sdk)

    async with client.connect_streaming(language_code="unknown", sample_rate=8000) as stream:
        assert stream.mode == "standard"
        await stream.send_pcm(b"\x00\x01" * 320)
        await stream.flush()
        events = [ev async for ev in stream.events()]

    assert [e.kind for e in events] == ["speech_start", "speech_end", "final"]
    assert events[-1].text == "What about automatic?"
    assert std_sock.flushed == 1


async def test_connect_streaming_without_api_key_raises_configuration_error() -> None:
    settings = Settings(SARVAM_API_KEY="", ACK_PREWARM_ON_STARTUP=False)
    client = SarvamSTTClient(settings=settings)
    with pytest.raises(STTConfigurationError):
        async with client.connect_streaming():
            pass
