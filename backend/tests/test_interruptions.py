"""History and transcript hold what the customer heard, whenever the interruption arrives."""

import asyncio
import json

import pytest

from backend.agent.orchestrator import AgentOrchestrator, TurnInterruptionTracker
from backend.database.customer_store import SQLiteCustomerStore
from backend.integrations.claude_client import ClaudeStreamEvent
from backend.services.realtime_session import DuplexVoiceSession
from backend.services.session_manager import InMemorySessionManager
from backend.tests.test_realtime_duplex import (
    FakeMessage, FakeStreamingTTS, FakeTextBlock, FakeToolUseBlock, ProgrammableClaude, ProgrammableStreamingSTT,
    make_duplex_settings,
)
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401

REPLY = "The Creta is a mid size SUV. It comes in petrol and diesel. It also has several automatic options."


def says(text):
    async def handler(_system, _messages):
        yield ClaudeStreamEvent(kind="text", text=text)
        yield ClaudeStreamEvent(
            kind="message_complete", message=FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text=text)])
        )
    return handler


class Call:
    def __init__(self, handler, runner, store, tts_delay=0.01):
        self.settings = make_duplex_settings()
        self.sessions, self.store, self.events = InMemorySessionManager(), store, []
        self.claude = ProgrammableClaude(self.settings, handler)
        orchestrator = AgentOrchestrator(
            settings=self.settings, claude_client=self.claude, session_manager=self.sessions, tool_runner=runner,
            transcript_sink=store.record_turn, transcript_amend=store.amend_turn,
        )

        async def send(event):
            self.events.append(event)

        self.duplex = DuplexVoiceSession(
            settings=self.settings, session_manager=self.sessions, sarvam_client=ProgrammableStreamingSTT(self.settings),
            orchestrator=orchestrator, cartesia_client=FakeStreamingTTS(self.settings, tts_delay),
            send_event=send, session_id="s1",
        )

    async def __aenter__(self):
        await self.duplex.start()
        return self

    async def __aexit__(self, *_):
        await self.duplex.close()

    async def until(self, kind, turn_id=1):
        async with asyncio.timeout(3):
            while not any(e["type"] == kind and e.get("turn_id") == turn_id for e in self.events):
                await asyncio.sleep(0.005)

    async def history(self):
        return (await self.sessions.get_or_create_session("s1"))[0].messages

    def transcript(self):
        return [(m["speaker"], m["text"], m["interrupted"]) for m in self.store.list_messages("s1")]


@pytest.mark.parametrize("moment", ["turn_done", "audio"])  # after everything was sent / while still sending
async def test_only_the_heard_part_is_remembered(runner, store, moment):
    async with Call(says(REPLY), runner, store, tts_delay=0.15) as call:
        await call.duplex.submit_text_turn("Tell me about the Creta.")
        await call.until(moment)
        await call.duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[0, 1], last_fraction=0.5, reason="browser_vad")
        heard = "The Creta is a mid size SUV. It comes in..."
        assert (await call.history())[-1]["content"][0]["text"] == f"{heard} [interrupted by customer]"
        assert call.transcript() == [("customer", "Tell me about the Creta.", False), ("agent", heard, True)]


async def test_words_spoken_before_the_reply_started_are_kept_once(runner, store):
    """Claude had finished and the reply was saved, but the customer went on before any audio was sent."""
    async with Call(says("Thank you. Which area or city are you calling from?"), runner, store, tts_delay=0.2) as call:
        await call.duplex.submit_text_turn("My name is Ravi")
        await call.until("text")
        await call.duplex.submit_text_turn("Kumar from Hyderabad")
        await call.until("turn_done", turn_id=3)
        customer = [m["content"] for m in await call.history() if m["role"] == "user"]
        assert customer == ["My name is Ravi Kumar from Hyderabad"]
        assert [line[:2] for line in call.transcript()][0] == ("customer", "My name is Ravi Kumar from Hyderabad")
        assert len(call.transcript()) == 2


@pytest.mark.parametrize("moment", ["turn_done", "audio"])
async def test_question_survives_an_interruption_on_the_first_word(runner, store, moment):
    async with Call(says(REPLY), runner, store, tts_delay=0.15) as call:
        await call.duplex.submit_text_turn("What about the Creta?")
        await call.until(moment)
        await call.duplex.handle_barge_in(
            interrupted_turn_id=1, played_indices=[0], last_fraction=0.02, reason="browser_vad",
            preserve_unspoken_prefix=False)  # as the page sends it once a sentence has started
        await call.duplex.submit_text_turn("Does it come in diesel?")
        await call.until("turn_done", turn_id=2 if moment == "turn_done" else 3)
        customer = [m["content"] for m in await call.history() if m["role"] == "user"]
        assert customer == ["What about the Creta? Does it come in diesel?"]


async def test_reply_held_back_by_the_browser_counts_as_unheard(runner, store):
    """Audio was sent while the customer was speaking, so the browser never played it."""
    async with Call(says(REPLY), runner, store, tts_delay=0.1) as call:
        await call.duplex.submit_text_turn("I want to know")
        await call.until("audio")
        await call.duplex.handle_barge_in(reason="stt_partial", preserve_unspoken_prefix=True)
        await call.duplex.report_playback(1, [], None)
        assert await call.history() == [] and call.transcript() == []
        await call.duplex.submit_text_turn("about the Creta")
        await call.until("turn_done", turn_id=3)
        assert (await call.history())[0]["content"] == "I want to know about the Creta"


async def test_a_reply_heard_to_the_end_is_untouched(runner, store):
    async with Call(says(REPLY), runner, store) as call:
        await call.duplex.submit_text_turn("Tell me about the Creta.")
        await call.until("turn_done")
        await call.duplex.submit_text_turn("And the Venue?")
        await call.until("turn_done", turn_id=2)
        # A late report about the first reply must not rewrite a conversation that moved on.
        await call.duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[0], reason="browser_vad")
        assert all("interrupted" not in str(m["content"]) for m in await call.history())
        assert all(not interrupted for *_, interrupted in call.transcript())


async def test_lookup_results_and_saved_details_survive_the_correction(runner, store):
    async def handler(_system, messages):
        if isinstance(messages[-1]["content"], str):
            text = "Thank you, Ravi. Which area or city are you calling from?"
            yield ClaudeStreamEvent(kind="text", text=text)
            yield ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details")
            yield ClaudeStreamEvent(kind="message_complete", message=FakeMessage(stop_reason="tool_use", content=[
                FakeTextBlock(text=text), FakeToolUseBlock(id="a", name="save_customer_details", input={"customer_name": "Ravi"})]))

    async with Call(handler, runner, store) as call:
        await call.duplex.submit_text_turn("I am Ravi")
        await call.until("turn_done")
        await call.duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[0], last_fraction=0.3, reason="browser_vad")
        history = await call.history()
        used = [b["id"] for m in history if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"]
        answered = [b["tool_use_id"] for m in history if m["role"] == "user" and isinstance(m["content"], list)
                    for b in m["content"] if b["type"] == "tool_result"]
        assert used == answered == ["a"]
        assert history[-1]["content"][0]["text"] == "Thank you, Ravi... [interrupted by customer]"
        assert store.get_customer("s1").customer_name == "Ravi"
        assert "Which area" not in json.dumps([m["content"] for m in history if m["role"] == "assistant"])


def test_partly_heard_sentence_is_cut_at_a_word():
    tracker = TurnInterruptionTracker()
    for sentence in ["హ్యుందాయ్ క్రెటా మిడ్-సైజ్ SUV.", "ఢిల్లీలో ఆన్-రోడ్ ధర సుమారు 12.74 లక్షలు."]:
        tracker.record_emitted(sentence)
    tracker.mark_barge_in([0, 1], last_fraction=0.5)
    assert tracker.spoken_sentences() == ["హ్యుందాయ్ క్రెటా మిడ్-సైజ్ SUV.", "ఢిల్లీలో ఆన్-రోడ్ ధర..."]
    tracker.mark_barge_in([0, 1], last_fraction=0.05)  # only the first sound of it
    assert tracker.spoken_sentences() == ["హ్యుందాయ్ క్రెటా మిడ్-సైజ్ SUV."]
