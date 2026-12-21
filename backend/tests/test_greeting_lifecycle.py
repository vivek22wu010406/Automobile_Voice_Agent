"""The greeting is owned by the backend: one text, one playback per session, and Claude knows what was heard."""

import asyncio
import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.prompts import build_dealership_system_prompt, build_greeting
from backend.database.customer_store import SQLiteCustomerStore
from backend.main import create_app
from backend.services.greeting import GreetingService, wav_to_pcm16
from backend.services.session_manager import ConversationSession, InMemorySessionManager
from backend.tests.test_realtime_duplex import (
    FakeGreetingAudio,
    FakeMessage,
    FakeStreamingTTS,
    FakeTextBlock,
    ProgrammableClaude,
    ProgrammableStreamingSTT,
    make_duplex_settings,
)
from backend.integrations.claude_client import ClaudeStreamEvent

DURATION = 4000  # FakeGreetingAudio length in ms


@pytest.fixture
def store(tmp_path: Path):
    s = SQLiteCustomerStore(tmp_path / "customers.db")
    yield s
    s.close()


async def _hello(_system, _messages):
    yield ClaudeStreamEvent(kind="text", text="Sure.")
    yield ClaudeStreamEvent(kind="message_complete",
                            message=FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Sure.")]))


def _app(store=None, audio=None):
    settings = make_duplex_settings()
    return create_app(
        settings=settings,
        sarvam_client=ProgrammableStreamingSTT(settings),
        claude_client=ProgrammableClaude(settings, _hello),
        cartesia_client=FakeStreamingTTS(settings),
        greeting_cache=audio or FakeGreetingAudio(),
        customer_store=store,
    )


def _url(session_id=None, listen=True):
    q = f"?session_id={session_id}" if session_id else "?"
    return f"/api/v1/voice/ws{q}" + ("" if listen else "&listen=false")


def _until_pong(ws):
    """Every event the server sent before answering a ping."""
    ws.send_json({"type": "ping"})
    out = []
    while (msg := ws.receive_json())["type"] != "pong":
        out.append(msg)
    return out


def _state(app, session_id):
    return app.state.session_manager._sessions[session_id].greeting


# ------------------------------------------------------------------ single source of truth


def test_every_greeting_text_comes_from_the_configured_dealership_name():
    settings = make_duplex_settings().model_copy(update={"dealership_name": "Zed Cars"})
    app = create_app(settings=settings, cartesia_client=FakeStreamingTTS(settings))
    expected = build_greeting("Zed Cars")
    assert "Zed Cars" in expected
    assert app.state.greeting.text == app.state.greeting_cache.text == expected
    client = TestClient(app)
    assert client.post("/api/v1/agent/sessions").json()["greeting"] == expected
    assert expected in app.state.orchestrator._system_prompt
    assert client.get("/health").json()["dealership"] == "Zed Cars"


def test_page_holds_no_greeting_text_dealership_name_or_greeting_request():
    html = TestClient(_app()).get("/").text
    for duplicate in ("Bharat", "Thank you for contacting", "/api/v1/voice/greeting"):
        assert duplicate not in html


# ------------------------------------------------------------------ once per session


def test_new_session_gets_text_and_audio_once_and_completion_is_recorded(store):
    audio = FakeGreetingAudio()
    app = _app(store, audio)
    client = TestClient(app)
    sid = client.post("/api/v1/agent/sessions").json()["session_id"]
    assert store.list_messages(sid) == []  # Not said yet, so not in the transcript yet.

    with client.websocket_connect(_url(sid)) as ws:
        assert ws.receive_json()["type"] == "session_ready"
        greeting = ws.receive_json()
        assert greeting["type"] == "greeting" and greeting["text"] == audio.text
        assert greeting["duration_ms"] == DURATION and greeting["sample_rate"] == 8000
        assert len(base64.b64decode(greeting["pcm_b64"])) == 64000
        assert _state(app, sid).status == "playing"
        ws.send_json({"type": "greeting_playback", "status": "completed", "played_ms": DURATION})
        ws.send_json({"type": "greeting_playback", "status": "interrupted", "played_ms": 10})  # Late duplicate.
        assert _until_pong(ws) == []
    assert _state(app, sid).status == "completed" and _state(app, sid).heard == "yes"
    assert [(m["speaker"], m["text"], m["interrupted"]) for m in store.list_messages(sid)] == [
        ("agent", audio.text, False)]

    with client.websocket_connect(_url(sid)) as ws:  # Reconnection
        assert [e["type"] for e in _until_pong(ws)] == ["session_ready"]
    assert audio.calls == 1


def test_start_live_without_a_session_greets_too():
    app = _app()
    with TestClient(app).websocket_connect(_url()) as ws:
        sid = ws.receive_json()["session_id"]
        assert ws.receive_json()["type"] == "greeting"
    assert sid


def test_lost_connection_mid_greeting_is_partly_heard_and_not_repeated(store):
    app = _app(store)
    client = TestClient(app)
    with client.websocket_connect(_url("drop")) as ws:
        ws.receive_json()
        assert ws.receive_json()["type"] == "greeting"
    state = _state(app, "drop")
    assert (state.status, state.heard, state.played_ms) == ("interrupted", "partly", None)
    assert [m["interrupted"] for m in store.list_messages("drop")] == [True]
    with client.websocket_connect(_url("drop")) as ws:
        assert [e["type"] for e in _until_pong(ws)] == ["session_ready"]


def test_conversation_already_under_way_is_not_greeted():
    app = _app()
    client = TestClient(app)
    asyncio.run(app.state.session_manager.create_session("s")).turn_count = 1
    with client.websocket_connect(_url("s")) as ws:
        assert [e["type"] for e in _until_pong(ws)] == ["session_ready"]


def test_missing_greeting_audio_never_blocks_the_call():
    app = _app(audio=FakeGreetingAudio(error=RuntimeError("no voice")))
    with TestClient(app).websocket_connect(_url("quiet")) as ws:
        assert [e["type"] for e in _until_pong(ws)] == ["session_ready"]
    assert _state(app, "quiet").heard == "no"  # Claude welcomes the customer itself.


def test_greeting_without_a_microphone_uses_no_speech_recognition():
    app = _app()
    client = TestClient(app)
    with client.websocket_connect(_url("nomic", listen=False)) as ws:
        assert ws.receive_json()["stt_mode"] == "off"
        assert ws.receive_json()["type"] == "greeting"
        ws.send_json({"type": "greeting_playback", "status": "completed"})
        _until_pong(ws)
    assert _state(app, "nomic").status == "completed"
    with client.websocket_connect(_url("nomic", listen=False)) as ws:
        ws.receive_json()
        assert ws.receive()["type"] == "websocket.close"


def test_only_one_of_two_connections_can_claim_and_an_undelivered_greeting_is_kept():
    service = GreetingService(FakeGreetingAudio())
    session = ConversationSession(session_id="s")
    assert service.claim(session, DURATION) and not service.claim(session, DURATION)
    service.release(session)
    assert service.claim(session, DURATION)


# ------------------------------------------------------------------ what was heard


@pytest.mark.parametrize(
    ("completed", "played_ms", "status", "heard", "words"),
    [
        (True, None, "completed", "yes", ""),
        (False, 3900, "completed", "yes", ""),  # Only the closing silence was cut.
        (False, 2000, "interrupted", "partly", "Hello! Thank you for contacting Test"),
        (False, 50, "interrupted", "no", ""),
        (False, -5, "interrupted", "no", ""),
        (False, None, "interrupted", "partly", ""),
    ],
)
def test_playback_report(completed, played_ms, status, heard, words):
    service = GreetingService(FakeGreetingAudio())
    session = ConversationSession(session_id="s")
    service.report(session, completed, played_ms)
    assert session.greeting.status == "pending"  # A report without a playback changes nothing.
    service.claim(session, DURATION)
    service.report(session, completed, played_ms)
    state = session.greeting
    assert (state.status, state.heard, state.heard_text) == (status, heard, words)


def test_streamed_wav_with_placeholder_sizes_is_read():
    wav = asyncio.run(FakeGreetingAudio().get_audio())
    at = wav.index(b"data") + 4
    pcm, rate = wav_to_pcm16(wav[:at] + b"\xff\xff\xff\xff" + wav[at + 4 :])
    assert (len(pcm), rate) == (64000, 8000)


# ------------------------------------------------------------------ what Claude is told


@pytest.mark.state_note
@pytest.mark.parametrize(
    ("status", "words", "expected"),
    [
        ("completed", "", "Do not greet or welcome them again"),
        ("pending", "", "did NOT hear the recorded greeting"),
        ("interrupted", "Hello! Thank you", "this is Zed Cars"),
        ("interrupted", "Hello! Thank you for contacting Zed Cars. How", "or mention the interruption."),
    ],
)
async def test_claude_is_told_once_what_the_customer_heard(status, words, expected):
    settings = make_duplex_settings().model_copy(
        update={"claude_model": "claude-haiku-5-5", "dealership_name": "Zed Cars"})
    seen = []

    async def handler(_system, messages):
        seen.append([dict(m) for m in messages])
        async for ev in _hello(_system, messages):
            yield ev

    sessions = InMemorySessionManager()
    claude = ProgrammableClaude(settings, handler)
    orch = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions)
    session, _ = await sessions.get_or_create_session("s")
    session.greeting.status = status
    session.greeting.heard_text = words
    for text in ("Hi", "And the Creta?"):
        async for _ in orch.process_message_stream(text, "s"):
            pass
    note = seen[0][-1]
    assert note["role"] == "system" and note["content"].startswith("GREETING: ") and expected in note["content"]
    assert ("this is Zed Cars" in note["content"]) == (expected == "this is Zed Cars")
    assert sum(m["role"] == "system" for m in seen[1]) == 1
    # The cached system prompt is the same whatever happened to the greeting.
    assert set(claude.system_prompts_seen) == {orch._system_prompt}


def test_prompt_no_longer_assumes_the_greeting_was_heard():
    for collects in (True, False):
        prompt = build_dealership_system_prompt("Zed Cars", "", collects_customer_details=collects)
        assert "has already heard" not in prompt and prompt.count(build_greeting("Zed Cars", collects)) == 1
