"""Phase 6 full-duplex test suite verifying all 8 real-time voice conversation scenarios."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import io
from typing import Any
import wave

from fastapi.testclient import TestClient

from backend.config.settings import Settings
from backend.database.customer_store import SQLiteCustomerStore
from backend.database.repository import DealershipRepository
from backend.integrations.cartesia_client import CartesiaTTSClient
from backend.integrations.claude_client import ClaudeClient, ClaudeStreamEvent
from backend.integrations.sarvam_client import STTStreamEvent, SarvamSTTClient
from backend.main import create_app
from backend.services.realtime_session import DuplexVoiceSession
from backend.services.session_manager import InMemorySessionManager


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
    input_tokens: int = 110
    output_tokens: int = 45


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ProgrammableStreamingSTT(SarvamSTTClient):
    """Controllable async streaming STT double allowing tests to push VAD, partial, and final events live."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.inbound_q: asyncio.Queue[STTStreamEvent | None] = asyncio.Queue()
        self.received_pcm_bytes = 0
        self.flushes = 0

    async def push(self, ev: STTStreamEvent | None) -> None:
        await self.inbound_q.put(ev)

    @asynccontextmanager
    async def connect_streaming(self, **kwargs: Any):
        parent = self

        class _Session:
            mode = "realtime"
            sample_rate = 16000

            async def send_pcm(self, pcm_bytes: bytes) -> None:
                parent.received_pcm_bytes += len(pcm_bytes)

            async def flush(self) -> None:
                parent.flushes += 1

            async def ping(self) -> None:
                pass

            async def events(self) -> AsyncIterator[STTStreamEvent]:
                while True:
                    item = await parent.inbound_q.get()
                    if item is None:
                        return
                    yield item

        yield _Session()


class ProgrammableClaude(ClaudeClient):
    """Handler-driven streaming Claude double supporting slow streams for mid-speech barge-in tests."""

    def __init__(self, settings: Settings, handler) -> None:
        super().__init__(settings)
        self._handler = handler
        self.user_inputs_seen: list[Any] = []
        self.system_prompts_seen: list[str] = []

    async def stream_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[ClaudeStreamEvent]:
        self.system_prompts_seen.append(system_prompt)
        self.user_inputs_seen.append(messages[-1]["content"])
        async for ev in self._handler(system_prompt, messages):
            yield ev


class FakeStreamingTTS(CartesiaTTSClient):
    def __init__(self, settings: Settings, per_sentence_delay: float = 0.01) -> None:
        super().__init__(settings)
        self._delay = per_sentence_delay
        self.synthesized_texts: list[str] = []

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
        self.synthesized_texts.append(text)
        await asyncio.sleep(self._delay)
        pcm = b"\x12\x00" * 800  # 1600 bytes aligned 16-bit PCM
        if stats is not None:
            stats.update({"sample_rate": 8000, "chars": len(text), "bytes": len(pcm), "ttfb_ms": 5.0, "total_ms": 8.0})
        yield pcm


class FakeGreetingAudio:
    """Stands in for AcknowledgementAudioCache: a 4-second greeting WAV, no speech provider."""

    def __init__(self, text: str = "Hello! Thank you for contacting Test Motors. How may I assist you today?",
                 error: Exception | None = None) -> None:
        self.text = text
        self.calls = 0
        self._error = error

    async def get_audio(self) -> bytes:
        self.calls += 1
        if self._error:
            raise self._error
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x01\x00" * 32000)
        return buf.getvalue()

    async def prewarm(self) -> None:
        await self.get_audio()


def make_duplex_settings() -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="sk-ant-test",
        SARVAM_API_KEY="sarvam-test",
        CARTESIA_API_KEY="cartesia-test",
        ACK_PREWARM_ON_STARTUP=False,
        UTTERANCE_COALESCE_MS=40,
        UTTERANCE_CONTINUATION_MS=120,
        DUPLEX_ACK_DELAY_MS=200,
    )


async def test_scenarios_4_2_7_8_continuous_speech_partials_never_trigger_tools_followups_and_ordered_audio() -> None:
    """Covers Scenarios 4 (speaking while listening), 2 (short follow-ups), 7 (context preserved), and 8 (ordered non-overlapping audio)."""
    settings = make_duplex_settings()
    repo = DealershipRepository()
    sessions = InMemorySessionManager()
    stt = ProgrammableStreamingSTT(settings)
    tts = FakeStreamingTTS(settings)

    async def claude_handler(system_prompt: str, messages: list[dict[str, Any]]) -> AsyncIterator[ClaudeStreamEvent]:
        last = messages[-1]["content"]
        # Turn 1: "Do you have a white Hyundai Creta?"
        if isinstance(last, str) and "white hyundai creta" in last.lower():
            yield ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta", "brand": "Hyundai"})],
                ),
            )
            return
        if isinstance(last, list) and last[0].get("tool_use_id") == "t1":
            yield ClaudeStreamEvent(kind="text", text="Yes, Atlas White is in stock for the Hyundai Creta. ")
            yield ClaudeStreamEvent(kind="text", text="Which variant or transmission would you prefer?")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[FakeTextBlock(text="Yes, Atlas White is in stock for the Hyundai Creta. Which variant or transmission would you prefer?")],
                ),
            )
            return
        # Turn 2 short follow-up: "what about automatic under 16 lakhs?"
        if isinstance(last, str) and "automatic" in last.lower():
            assert '"model_name": "Creta"' in system_prompt
            yield ClaudeStreamEvent(kind="tool_use_start", tool_name="search_vehicles")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[
                        FakeToolUseBlock(
                            id="t2",
                            name="search_vehicles",
                            input={"brand": "Hyundai", "model_name": "Creta", "transmission": "Automatic", "max_price_inr": 1600000},
                        )
                    ],
                ),
            )
            return
        if isinstance(last, list) and last[0].get("tool_use_id") == "t2":
            yield ClaudeStreamEvent(kind="text", text="The Creta SX Petrol IVT automatic is 15.90 lakh ex-showroom and is in stock.")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[FakeTextBlock(text="The Creta SX Petrol IVT automatic is 15.90 lakh ex-showroom and is in stock.")],
                ),
            )
            return
        raise AssertionError(f"Unexpected messages: {messages}")

    claude = ProgrammableClaude(settings, claude_handler)
    app = create_app(
        settings=settings,
        repository=repo,
        session_manager=sessions,
        sarvam_client=stt,
        claude_client=claude,
        cartesia_client=tts,
    )

    emitted: list[dict[str, Any]] = []
    turn1_done = asyncio.Event()
    turn2_done = asyncio.Event()

    async def collect(ev: dict[str, Any]) -> None:
        emitted.append(ev)
        if ev.get("type") == "turn_done" and ev.get("turn_id") == 1:
            turn1_done.set()
        if ev.get("type") == "turn_done" and ev.get("turn_id") == 2:
            turn2_done.set()

    duplex = DuplexVoiceSession(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        orchestrator=app.state.orchestrator,
        cartesia_client=tts,
        send_event=collect,
    )
    await duplex.start()
    try:
        # Stream mic PCM frames and partial transcripts first: Claude/tools MUST NOT run on partials!
        await duplex.feed_pcm(b"\x05\x00" * 640)
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="partial", utterance_idx=0, text="Do you have"))
        await stt.push(STTStreamEvent(kind="partial", utterance_idx=0, text="Do you have a white"))
        await asyncio.sleep(0.08)
        assert len(claude.user_inputs_seen) == 0, "Claude must never be called on unfinalized partials!"

        # Now finalize Turn 1 without pressing any Stop button
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=0, text="Do you have a white Hyundai Creta?"))
        await asyncio.wait_for(turn1_done.wait(), timeout=3.0)

        # Turn 2: short elliptical follow-up ("what about automatic under 16 lakhs?")
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=1, text="what about automatic under 16 lakhs?"))
        await asyncio.wait_for(turn2_done.wait(), timeout=3.0)
    finally:
        await stt.push(None)
        await duplex.close()

    assert stt.received_pcm_bytes == 1280
    t1_audios = [e for e in emitted if e.get("type") == "audio" and e.get("turn_id") == 1]
    assert [e["index"] for e in t1_audios] == [0, 1]
    assert [e["seq"] for e in t1_audios] == [0, 1]

    t2_done = next(e for e in emitted if e.get("type") == "turn_done" and e.get("turn_id") == 2)
    assert "15.90 lakh" in t2_done["reply_text"]
    assert t2_done["turn_count"] == 2


async def test_scenarios_1_5_barge_in_while_speaking_cancels_old_response_with_zero_stale_leak() -> None:
    """Covers Scenarios 1 (customer interrupts while AI is speaking) and 5 (old responses cancelled with zero stale audio)."""
    settings = make_duplex_settings()
    sessions = InMemorySessionManager()
    stt = ProgrammableStreamingSTT(settings)
    tts = FakeStreamingTTS(settings, per_sentence_delay=0.01)

    first_audio_ready = asyncio.Event()
    turn3_done = asyncio.Event()

    async def claude_handler(system_prompt: str, messages: list[dict[str, Any]]) -> AsyncIterator[ClaudeStreamEvent]:
        last = messages[-1]["content"]
        # Turn 1: tool call then multi-sentence post-tool streaming response
        if isinstance(last, str) and "white creta" in last.lower():
            yield ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta"})],
                ),
            )
            return
        if isinstance(last, list) and last[0].get("tool_use_id") == "t1":
            yield ClaudeStreamEvent(kind="text", text="Yes, the Hyundai Creta is available in Atlas White. ")
            # Pause while Sentence 0 is being played so customer interrupts mid-speech!
            await asyncio.sleep(2.0)
            yield ClaudeStreamEvent(kind="text", text="STALE SENTENCE THAT MUST NEVER REACH TTS OR CLIENT. ")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="unused")]),
            )
            return
        # Follow-up right after barge-in: "black Creta"
        if isinstance(last, str) and "black creta" in last.lower():
            prev_asst = messages[-2]["content"][0]["text"]
            assert "Atlas White." in prev_asst
            assert prev_asst.endswith("[interrupted by customer]")
            assert "STALE SENTENCE" not in prev_asst
            yield ClaudeStreamEvent(kind="text", text="Yes, Abyss Black is also in stock across our petrol Creta variants.")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[FakeTextBlock(text="Yes, Abyss Black is also in stock across our petrol Creta variants.")],
                ),
            )
            return
        raise AssertionError(f"Unexpected messages: {messages}")

    app = create_app(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        claude_client=ProgrammableClaude(settings, claude_handler),
        cartesia_client=tts,
    )

    emitted: list[dict[str, Any]] = []

    async def collect(ev: dict[str, Any]) -> None:
        emitted.append(ev)
        if ev.get("type") == "audio" and ev.get("turn_id") == 1:
            first_audio_ready.set()
        if ev.get("type") == "turn_done" and ev.get("turn_id") >= 2:
            turn3_done.set()

    duplex = DuplexVoiceSession(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        orchestrator=app.state.orchestrator,
        cartesia_client=tts,
        send_event=collect,
    )
    await duplex.start()
    try:
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=0, text="Do you have a white Creta?"))

        # Wait until Sentence 0 audio chunk is delivered, then simulate customer barge-in!
        await asyncio.wait_for(first_audio_ready.wait(), timeout=3.0)
        await duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[0], reason="browser_vad")

        cancel_idx = next(i for i, e in enumerate(emitted) if e.get("type") == "turn_cancelled" and e.get("turn_id") == 1)

        # Customer immediately says "black Creta"
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=1, text="black Creta"))
        await asyncio.wait_for(turn3_done.wait(), timeout=3.0)
    finally:
        await stt.push(None)
        await duplex.close()

    # Zero packets for turn_id == 1 may appear after turn_cancelled!
    after_cancel = emitted[cancel_idx + 1 :]
    assert all(e.get("turn_id") != 1 for e in after_cancel), f"Stale turn 1 event leaked: {after_cancel}"
    assert all("STALE SENTENCE" not in t for t in tts.synthesized_texts)


async def test_scenario_3_6_mid_utterance_requirement_change_and_no_duplicate_bookings() -> None:
    """Covers Scenario 3 (customer changes requirements midway before AI speaks) and Scenario 6 (no duplicate bookings)."""
    settings = make_duplex_settings()
    repo = DealershipRepository()
    sessions = InMemorySessionManager()
    stt = ProgrammableStreamingSTT(settings)
    tts = FakeStreamingTTS(settings)

    seen_user_prompts: list[str] = []
    final_booking_done = asyncio.Event()
    merged_turn_done = asyncio.Event()

    async def claude_handler(system_prompt: str, messages: list[dict[str, Any]]) -> AsyncIterator[ClaudeStreamEvent]:
        last = messages[-1]["content"]
        if isinstance(last, str):
            seen_user_prompts.append(last)
            if "petrol creta" in last.lower() and "diesel" not in last.lower():
                # First half of customer's thought: still thinking when customer adds "actually diesel automatic"
                await asyncio.sleep(1.5)
                return
            if "petrol creta" in last.lower() and "diesel automatic" in last.lower():
                yield ClaudeStreamEvent(kind="text", text="The Creta SX Diesel Automatic has one unit in stock.")
                yield ClaudeStreamEvent(
                    kind="message_complete",
                    message=FakeMessage(
                        stop_reason="end_turn",
                        content=[FakeTextBlock(text="The Creta SX Diesel Automatic has one unit in stock.")],
                    ),
                )
                return
            if "book" in last.lower():
                yield ClaudeStreamEvent(kind="tool_use_start", tool_name="book_test_drive")
                yield ClaudeStreamEvent(
                    kind="message_complete",
                    message=FakeMessage(
                        stop_reason="tool_use",
                        content=[
                            FakeToolUseBlock(
                                id="b1",
                                name="book_test_drive",
                                input={
                                    "customer_name": "Rahul Verma",
                                    "customer_phone": "9876543210",
                                    "model_name": "Creta",
                                    "preferred_date": "Tomorrow",
                                    "preferred_time": "10:30 AM",
                                },
                            )
                        ],
                    ),
                )
                return
        if isinstance(last, list) and last[0].get("tool_use_id") == "b1":
            yield ClaudeStreamEvent(kind="text", text="Your Creta test drive for tomorrow at 10:30 AM is confirmed.")
            yield ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[FakeTextBlock(text="Your Creta test drive for tomorrow at 10:30 AM is confirmed.")],
                ),
            )
            return
        raise AssertionError(f"Unexpected state: {messages}")

    app = create_app(
        settings=settings,
        repository=repo,
        session_manager=sessions,
        sarvam_client=stt,
        claude_client=ProgrammableClaude(settings, claude_handler),
        cartesia_client=tts,
    )

    done_count = 0

    async def collect(ev: dict[str, Any]) -> None:
        nonlocal done_count
        if ev.get("type") == "turn_done":
            done_count += 1
            if "SX Diesel Automatic" in ev.get("reply_text", ""):
                merged_turn_done.set()
            if done_count >= 3:
                final_booking_done.set()

    duplex = DuplexVoiceSession(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        orchestrator=app.state.orchestrator,
        cartesia_client=tts,
        send_event=collect,
    )
    await duplex.start()
    try:
        # Scenario 3: Customer says "Show me petrol Creta", pauses long enough for turn 1 to start thinking,
        # then before AI speaks a word, customer adds "actually diesel automatic"!
        await stt.push(STTStreamEvent(kind="final", utterance_idx=0, text="Show me petrol Creta"))
        await asyncio.sleep(0.08)  # turn 1 launched, still thinking (no audio sent)
        await stt.push(STTStreamEvent(kind="partial", utterance_idx=1, text="actually diesel"))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=1, text="actually diesel automatic"))
        await asyncio.wait_for(merged_turn_done.wait(), timeout=3.0)

        assert any("Show me petrol Creta actually diesel automatic" in p for p in seen_user_prompts)

        # Scenario 6: Customer requests a test-drive booking twice in the same session -> zero duplicate bookings!
        await duplex.submit_text_turn("Book test drive for Rahul Verma 9876543210 Creta Tomorrow 10:30 AM")
        await asyncio.sleep(0.15)
        await duplex.submit_text_turn("Book test drive for Rahul Verma 9876543210 Creta Tomorrow 10:30 AM")
        await asyncio.wait_for(final_booking_done.wait(), timeout=3.0)
    finally:
        await stt.push(None)
        await duplex.close()

    # Only ONE booking exists in the dealership repository!
    assert len(repo._bookings) == 1


def test_websocket_endpoint_and_worklet_static_serving() -> None:
    """Verify WS /api/v1/voice/ws, /static/audio-capture-worklet.js, and full-duplex UI wiring."""
    settings = make_duplex_settings()
    stt = ProgrammableStreamingSTT(settings)
    tts = FakeStreamingTTS(settings)

    async def claude_handler(system_prompt: str, messages: list[dict[str, Any]]) -> AsyncIterator[ClaudeStreamEvent]:
        yield ClaudeStreamEvent(kind="text", text="Welcome to Apex Horizon Motors! How can I help you today?")
        yield ClaudeStreamEvent(
            kind="message_complete",
            message=FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="Welcome to Apex Horizon Motors! How can I help you today?")],
            ),
        )

    app = create_app(
        settings=settings,
        sarvam_client=stt,
        claude_client=ProgrammableClaude(settings, claude_handler),
        cartesia_client=tts,
        greeting_cache=FakeGreetingAudio(),
    )
    client = TestClient(app)

    # 1. Verify AudioWorklet static module is served cleanly
    worklet_resp = client.get("/static/audio-capture-worklet.js")
    assert worklet_resp.status_code == 200
    assert "registerProcessor" in worklet_resp.text
    assert "dealership-audio-capture" in worklet_resp.text

    # 2. Verify main HTML exposes Live Conversation mode + preserves fallback mode
    html = client.get("/").text
    assert "/api/v1/voice/ws" in html
    assert "/static/audio-capture-worklet.js" in html
    assert "bargeInMetric" in html and "eouAnswerMetric" in html

    # 3. Verify bidirectional WebSocket endpoint end-to-end
    with client.websocket_connect("/api/v1/voice/ws?language_code=en-IN&input_sample_rate=16000") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        assert ready["stt_mode"] == "realtime"
        assert ws.receive_json()["type"] == "greeting"

        ws.send_json({"type": "ping", "client_ts": 42.5})
        pong = ws.receive_json()
        assert pong == {"type": "pong", "client_ts": 42.5}

        ws.send_bytes(b"\x01\x00" * 320)
        ws.send_json({"type": "text_input", "text": "Hello!"})

        received_types: list[str] = []
        while True:
            msg = ws.receive_json()
            received_types.append(msg["type"])
            if msg["type"] == "turn_done":
                assert "Apex Horizon Motors" in msg["reply_text"]
                break

    assert "turn_started" in received_types
    assert "text" in received_types
    assert "audio" in received_types
    assert "turn_metrics" in received_types


def test_only_real_speech_counts_as_an_interruption() -> None:
    from backend.services.realtime_session import _is_substantive_interruption as substantive

    # Fragments seen in a real noisy call: none of them may cancel an answer in progress.
    for noise in ["Indiranagar.", "And.", "I mean,", "However,", "Aa idea.", "I", "Creta."]:
        assert not substantive(noise, 3), noise
    for speech in ["what about the diesel one", "actually diesel automatic", "Stop.", "no no", "wait", "Haan", "ledu"]:
        assert substantive(speech, 3), speech


async def test_noise_fragments_while_thinking_do_not_restart_the_answer() -> None:
    """A stray word or room noise while the agent prepares its answer must not cancel that answer."""
    settings = make_duplex_settings()
    sessions = InMemorySessionManager()
    stt = ProgrammableStreamingSTT(settings)
    tts = FakeStreamingTTS(settings, per_sentence_delay=0.01)
    thinking = asyncio.Event()
    release = asyncio.Event()
    done = asyncio.Event()
    claude_calls = 0
    store = SQLiteCustomerStore(":memory:")

    async def claude_handler(system_prompt: str, messages: list[dict[str, Any]]) -> AsyncIterator[ClaudeStreamEvent]:
        nonlocal claude_calls
        claude_calls += 1
        assert messages[-1]["content"] == "Suggest a petrol automatic car with good mileage"
        thinking.set()
        await release.wait()  # the agent is still "thinking" while noise arrives
        text = "The i20 petrol automatic is a good option."
        yield ClaudeStreamEvent(kind="text", text=text)
        yield ClaudeStreamEvent(
            kind="message_complete",
            message=FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text=text)]),
        )

    app = create_app(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        claude_client=ProgrammableClaude(settings, claude_handler),
        cartesia_client=tts,
        customer_store=store,
    )
    emitted: list[dict[str, Any]] = []

    async def collect(ev: dict[str, Any]) -> None:
        emitted.append(ev)
        if ev.get("type") == "turn_done":
            done.set()

    duplex = DuplexVoiceSession(
        settings=settings,
        session_manager=sessions,
        sarvam_client=stt,
        orchestrator=app.state.orchestrator,
        cartesia_client=tts,
        send_event=collect,
    )
    await duplex.start()
    try:
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=0))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=0, text="Suggest a petrol automatic car with good mileage"))
        await asyncio.wait_for(thinking.wait(), timeout=3.0)

        # Room noise: a browser VAD trigger, a one-word partial and two fragment finals.
        await duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[], reason="browser_vad")
        await stt.push(STTStreamEvent(kind="speech_start", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="partial", utterance_idx=1, text="Indiranagar"))
        await stt.push(STTStreamEvent(kind="speech_end", utterance_idx=1))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=1, text="Indiranagar."))
        await stt.push(STTStreamEvent(kind="final", utterance_idx=2, text="I mean,"))
        await asyncio.sleep(0.3)
        release.set()
        await asyncio.wait_for(done.wait(), timeout=3.0)
    finally:
        await stt.push(None)
        await duplex.close()

    assert claude_calls == 1
    assert not [e for e in emitted if e.get("type") == "turn_cancelled"]
    assert [e["text"] for e in emitted if e.get("type") == "stt_ignored"] == ["Indiranagar.", "I mean,"]
    assert tts.synthesized_texts == ["The i20 petrol automatic is a good option."]
    assert any(e.get("type") == "audio" and e.get("turn_id") == 1 for e in emitted)

    # The live voice path saves the exchange, without the ignored noise fragments.
    (session_id,) = store.list_conversation_sessions()
    assert [(l["speaker"], l["text"]) for l in store.list_messages(session_id)] == [
        ("customer", "Suggest a petrol automatic car with good mileage"),
        ("agent", "The i20 petrol automatic is a good option."),
    ]
    store.close()
