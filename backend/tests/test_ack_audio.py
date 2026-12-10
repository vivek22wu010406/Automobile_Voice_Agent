"""Stage 1 tests: cached acknowledgement audio and GET /api/v1/voice/ack."""

import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from backend.config.settings import Settings
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.main import create_app
from backend.services.ack_audio import ACK_TEXT, AcknowledgementAudioCache


def make_wav(sample_rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x10\x00" * 800)
    return buf.getvalue()


def make_settings(cartesia_key: str = "cartesia-test-key", speed: float = 0.6) -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="",
        SARVAM_API_KEY="",
        CARTESIA_API_KEY=cartesia_key,
        CARTESIA_SPEED=speed,
        ACK_PREWARM_ON_STARTUP=False,
    )


class CountingTransport:
    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[bytes] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.payloads.append(request.content)
        return httpx.Response(200, content=make_wav())


async def test_ack_cache_synthesizes_once_and_persists_to_disk(tmp_path: Path) -> None:
    counter = CountingTransport()
    settings = make_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(counter.handler)) as http:
        tts = CartesiaTTSClient(settings=settings, http_client=http)
        cache = AcknowledgementAudioCache(settings=settings, tts_client=tts, cache_dir=tmp_path)

        first = await cache.get_audio()
        second = await cache.get_audio()
        assert first == second
        assert first[:4] == b"RIFF"
        assert counter.calls == 1
        assert ACK_TEXT.encode() in counter.payloads[0]

        # A fresh cache instance (e.g. after restart) loads from disk without calling Cartesia.
        restarted = AcknowledgementAudioCache(settings=settings, tts_client=tts, cache_dir=tmp_path)
        assert await restarted.get_audio() == first
        assert counter.calls == 1

        # Changing a synthesis parameter changes the cache key.
        other = AcknowledgementAudioCache(settings=make_settings(speed=1.0), tts_client=tts, cache_dir=tmp_path)
        assert other.cache_key != cache.cache_key


async def test_ack_prewarm_never_raises_without_key(tmp_path: Path) -> None:
    settings = make_settings(cartesia_key="")
    cache = AcknowledgementAudioCache(
        settings=settings,
        tts_client=CartesiaTTSClient(settings=settings),
        cache_dir=tmp_path,
    )
    await cache.prewarm()  # must not raise


def test_ack_endpoint_serves_cached_wav(tmp_path: Path) -> None:
    counter = CountingTransport()
    settings = make_settings()
    http = httpx.AsyncClient(transport=httpx.MockTransport(counter.handler))
    tts = CartesiaTTSClient(settings=settings, http_client=http)
    app = create_app(
        settings=settings,
        cartesia_client=tts,
        ack_cache=AcknowledgementAudioCache(settings=settings, tts_client=tts, cache_dir=tmp_path),
    )
    client = TestClient(app)

    r1 = client.get("/api/v1/voice/ack")
    r2 = client.get("/api/v1/voice/ack")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["content-type"].startswith("audio/wav")
    assert "max-age" in r1.headers["cache-control"]
    assert r1.content[:4] == b"RIFF"
    assert counter.calls == 1

    no_key = make_settings(cartesia_key="")
    no_key_app = create_app(
        settings=no_key,
        ack_cache=AcknowledgementAudioCache(
            settings=no_key, tts_client=CartesiaTTSClient(settings=no_key), cache_dir=tmp_path / "none"
        ),
    )
    assert TestClient(no_key_app).get("/api/v1/voice/ack").status_code == 503


def test_greeting_endpoint_synthesizes_once_and_reuses_cache(tmp_path: Path) -> None:
    counter = CountingTransport()
    settings = make_settings()
    http = httpx.AsyncClient(transport=httpx.MockTransport(counter.handler))
    tts = CartesiaTTSClient(settings=settings, http_client=http)
    greeting_text = f"Hello! Welcome to {settings.dealership_name}. How may I assist you today?"
    app = create_app(
        settings=settings,
        cartesia_client=tts,
        greeting_cache=AcknowledgementAudioCache(
            settings=settings, tts_client=tts, cache_dir=tmp_path, text=greeting_text
        ),
    )
    client = TestClient(app)

    r1 = client.get("/api/v1/voice/greeting")
    r2 = client.get("/api/v1/voice/greeting")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers["content-type"].startswith("audio/wav")
    assert "max-age" in r1.headers["cache-control"]
    assert r1.content[:4] == b"RIFF"
    assert r1.content == r2.content
    assert counter.calls == 1
    assert greeting_text.encode() in counter.payloads[0]


def test_frontend_plays_ack_in_parallel_with_request() -> None:
    app = create_app(settings=make_settings())
    html = TestClient(app).get("/").text
    assert "/api/v1/voice/ack" in html
    assert "/api/v1/voice/greeting" in html
    # Request must be started before acknowledgement playback (independent processing).
    assert html.index("const requestPromise = fetch(") < html.index("const ack = playAcknowledgement()")
    # New Session must unlock AudioContext before awaiting fetch().
    fn_start = html.index("async function startNewSession()")
    assert html.index("player.ensureContext();", fn_start) < html.index('fetch("/api/v1/agent/sessions"', fn_start)
