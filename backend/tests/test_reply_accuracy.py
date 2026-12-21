"""Accuracy of replies: history rollback, vehicle context, early lookups, the figure check, acknowledgements.

Claude is scripted (no API calls); tools, catalog and an in-memory customer store are real.
"""

import asyncio
from typing import Any

import pytest

from backend.agent.orchestrator import AgentOrchestrator, TurnInterruptionTracker
from backend.integrations.claude_client import ClaudeStreamEvent as E
from backend.integrations.claude_client import LLMError
from backend.services.session_manager import InMemorySessionManager
from backend.tests.test_voice_optimizations import ScriptedStream, _done, _settings, _Text, _ToolUse
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401 - pytest fixtures


def _orch(runner, sessions: InMemorySessionManager, turns: list[list[E]]) -> tuple[AgentOrchestrator, ScriptedStream]:
    claude = ScriptedStream(_settings(), turns)
    return AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions,
                             tool_runner=runner), claude


async def _run(orch: AgentOrchestrator, text: str, sid: str = "s", tracker: TurnInterruptionTracker | None = None):
    return [ev async for ev in orch.process_message_stream(text, session_id=sid, interruption_tracker=tracker)]


def _spoken(events: list[dict[str, Any]]) -> list[str]:
    return [e["text"] for e in events if e["type"] == "speakable"]


async def _prefill(sessions: InMemorySessionManager, sid: str, exchanges: int) -> list[dict[str, Any]]:
    session, _ = await sessions.get_or_create_session(sid)
    for i in range(exchanges):
        sessions.append_message(session, "user", f"question {i}")
        sessions.append_message(session, "assistant", [{"type": "text", "text": f"answer {i}"}])
    return [dict(m) for m in session.messages]


def _assert_valid_history(messages: list[dict[str, Any]]) -> None:
    """Every tool_use is answered by a tool_result in the next message, and history opens on plain user text."""
    assert messages and messages[0]["role"] == "user" and isinstance(messages[0]["content"], str)
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant" and isinstance(msg["content"], list):
            ids = {b["id"] for b in msg["content"] if b.get("type") == "tool_use"}
            if ids:
                nxt = messages[i + 1]["content"] if i + 1 < len(messages) else []
                answered = {b.get("tool_use_id") for b in nxt if isinstance(b, dict)}
                assert ids <= answered, f"orphan tool_use at message {i}"


# ------------------------------------------------------------------ issue 1: trimming vs rollback


async def test_trim_waits_for_turn_end_so_rollback_restores_history():
    sessions = InMemorySessionManager(max_messages=6)
    before = await _prefill(sessions, "t", 3)  # exactly at the limit
    session, _ = await sessions.get_or_create_session("t")
    snapshot = sessions.begin_turn(session)
    sessions.append_message(session, "user", "new question")  # over the limit, but inside a turn
    sessions.append_message(session, "assistant", [{"type": "tool_use", "id": "x", "name": "get_vehicle_price",
                                                    "input": {"model_name": "Creta"}}])
    assert len(session.messages) == 8  # not trimmed mid-turn
    sessions.rollback_to(session, snapshot)
    sessions.end_turn(session)
    assert session.messages == before


async def test_committed_turn_is_trimmed_at_turn_end():
    sessions = InMemorySessionManager(max_messages=6)
    await _prefill(sessions, "t", 3)
    session, _ = await sessions.get_or_create_session("t")
    sessions.begin_turn(session)
    sessions.append_message(session, "user", "new question")
    sessions.append_message(session, "assistant", [{"type": "text", "text": "new answer"}])
    sessions.end_turn(session)
    assert len(session.messages) <= 6
    assert session.messages[-1]["content"][0]["text"] == "new answer"
    _assert_valid_history(session.messages)


async def test_failed_turn_at_message_limit_restores_previous_history(runner):
    sessions = InMemorySessionManager(max_messages=6)
    before = await _prefill(sessions, "s", 3)

    class FailsOnSecondCall(ScriptedStream):
        async def stream_message(self, system_prompt, messages, tools=None):
            if len(self.seen) == 1:
                self.seen.append(list(messages))
                raise LLMError("upstream timeout")
                yield  # pragma: no cover - makes this an async generator
            async for ev in super().stream_message(system_prompt, messages, tools):
                yield ev

    claude = FailsOnSecondCall(_settings(), [[
        E(kind="tool_use_start", tool_name="get_vehicle_details"),
        _done([_ToolUse(id="d1", name="get_vehicle_details", input={"model_name": "Creta"})], "tool_use"),
    ]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    with pytest.raises(LLMError):
        await _run(orch, "Tell me about the Creta engine.")
    session, _ = await sessions.get_or_create_session("s")
    assert session.messages == before


async def test_cancelled_turn_at_message_limit_restores_previous_history(runner):
    sessions = InMemorySessionManager(max_messages=6)
    before = await _prefill(sessions, "s", 3)
    gate = asyncio.Event()

    class Hangs(ScriptedStream):
        async def stream_message(self, system_prompt, messages, tools=None):
            if len(self.seen) == 1:
                self.seen.append(list(messages))
                await gate.wait()  # cancelled here, after a tool pair was already added
            async for ev in super().stream_message(system_prompt, messages, tools):
                yield ev

    claude = Hangs(_settings(), [[
        E(kind="tool_use_start", tool_name="get_vehicle_details"),
        _done([_ToolUse(id="d1", name="get_vehicle_details", input={"model_name": "Creta"})], "tool_use"),
    ]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    task = asyncio.create_task(_run(orch, "Tell me about the Creta."))
    while len(claude.seen) < 2:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    session, _ = await sessions.get_or_create_session("s")
    assert session.messages == before


async def test_interrupted_turn_at_message_limit_commits_heard_speech_without_orphans(runner):
    sessions = InMemorySessionManager(max_messages=6)
    await _prefill(sessions, "s", 3)
    gate = asyncio.Event()
    say = "The Creta starts at about 12.74 lakh on-road."

    class HangsAfterSpeech(ScriptedStream):
        async def stream_message(self, system_prompt, messages, tools=None):
            async for ev in super().stream_message(system_prompt, messages, tools):
                yield ev
                if ev.kind == "text":
                    await gate.wait()  # customer barges in while this sentence plays

    claude = HangsAfterSpeech(_settings(), [[E(kind="text", text=say + " "), E(kind="text", text="More soon.")]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    tracker = TurnInterruptionTracker()
    task = asyncio.create_task(_run(orch, "What is the price of the Creta?", tracker=tracker))
    while not tracker.emitted_sentences:
        await asyncio.sleep(0)
    tracker.mark_barge_in([0])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    session, _ = await sessions.get_or_create_session("s")
    _assert_valid_history(session.messages)
    assert session.messages[-1]["content"][0]["text"].endswith("[interrupted by customer]")
    assert any(m["content"] == "What is the price of the Creta?" for m in session.messages)
    assert len(session.messages) <= 6


# ------------------------------------------------------------------ issue 4: whole-word colour detection


def _ctx_after(messages_and_calls: list[tuple[str, list[dict[str, Any]]]], start: dict[str, Any] | None = None):
    from backend.services.session_manager import ConversationSession

    session = ConversationSession(session_id="c", metadata={"active_context": dict(start)} if start else {})
    for text, calls in messages_and_calls:
        AgentOrchestrator._update_active_context(session, text, calls)
    return session.metadata.get("active_context") or {}


@pytest.mark.parametrize("text", [
    "Can I buy it on credit?",
    "My preferred date is Saturday.",
    "It should be under nine hundred thousand.",
    "I'm bored of hatchbacks, show me the Creta.",
    "Is it covered by the warranty?",
])
def test_words_containing_a_colour_do_not_set_a_colour(text):
    assert "color" not in _ctx_after([(text, [{"name": "get_vehicle_price", "input": {"model_name": "Creta"}}])])


@pytest.mark.parametrize(("text", "colour"), [
    ("Do you have the red one?", "red"),
    ("I like Fiery Red.", "Fiery Red"),
    ("Is the white Creta available?", "white"),
    ("Grey or black, either is fine.", "grey"),
])
def test_real_colour_words_are_still_detected(text, colour):
    assert _ctx_after([(text, [])], start={"model_name": "Creta"})["color"] == colour


# ------------------------------------------------------------------ issue 5: context on a model switch


def _call(name: str, **inp: Any) -> dict[str, Any]:
    return {"name": name, "input": inp}


def test_switching_model_drops_the_previous_models_filters():
    ctx = _ctx_after([
        ("Creta diesel automatic SX price, in white?",
         [_call("get_vehicle_price", model_name="Creta", fuel_type="Diesel", variant_name="SX")]),
        ("And the Exter?", [_call("get_vehicle_price", model_name="Exter")]),
    ])
    assert ctx["model_name"] == "Exter"
    for stale in ("fuel_type", "variant_name", "color"):
        assert stale not in ctx, stale


def test_switching_model_keeps_genuine_preferences():
    ctx = _ctx_after([
        ("Show me automatic SUVs under twelve lakh.",
         [_call("search_vehicles", category="SUV", transmission="Automatic", max_price_inr=1200000)]),
        ("What's the Venue price?", [_call("get_vehicle_price", model_name="Venue")]),
        ("And the Exter?", [_call("get_vehicle_price", model_name="Exter")]),
    ])
    assert ctx["model_name"] == "Exter"
    assert ctx["transmission"] == "Automatic" and ctx["max_price_inr"] == 1200000 and ctx["category"] == "SUV"


def test_test_drive_date_survives_a_model_switch():
    ctx = _ctx_after([
        ("Saturday for the Creta.", [_call("request_test_drive", model_name="Creta", preferred_date="Saturday",
                                           preferred_time="11 AM")]),
        ("Actually the Venue.", [_call("get_vehicle_price", model_name="Venue")]),
    ])
    assert ctx["model_name"] == "Venue" and ctx["preferred_date"] == "Saturday"


def test_a_comparison_leaves_no_single_model_in_focus():
    ctx = _ctx_after([
        ("Creta diesel price", [_call("get_vehicle_price", model_name="Creta", fuel_type="Diesel")]),
        ("Compare Venue and Exter", [_call("compare_vehicles", model_names=["Venue", "Exter"])]),
    ])
    assert "model_name" not in ctx and "fuel_type" not in ctx
    assert ctx["compared_models"] == ["Venue", "Exter"]


def test_same_model_follow_up_keeps_its_filters():
    ctx = _ctx_after([
        ("Creta diesel price", [_call("get_vehicle_price", model_name="Creta", fuel_type="Diesel")]),
        ("Is the Creta available in white?", [_call("check_vehicle_availability", model_name="Creta")]),
    ])
    assert ctx == {"model_name": "Creta", "fuel_type": "Diesel", "color": "white"}


# ------------------------------------------------------------------ issue 2: follow-ups use the vehicle in focus

from backend.agent.vocabulary import plan_prefetch  # noqa: E402

MODELS = ["Creta", "Creta N Line", "Venue", "Exter", "Verna", "Alcazar", "Aura"]
PRICE_CTX = {"model_name": "Creta", "last_lookup": "get_vehicle_price"}


@pytest.mark.parametrize(("text", "context", "expected"), [
    ("What about the diesel?", PRICE_CTX, [("get_vehicle_price", {"model_name": "Creta", "fuel_type": "Diesel"})]),
    ("What about automatic?", {**PRICE_CTX, "fuel_type": "Diesel"},
     [("get_vehicle_price", {"model_name": "Creta", "fuel_type": "Diesel"})]),
    ("And how much is it?", PRICE_CTX, [("get_vehicle_price", {"model_name": "Creta"})]),
    ("And the Exter?", {**PRICE_CTX, "fuel_type": "Diesel"}, [("get_vehicle_price", {"model_name": "Exter"})]),
    ("What about the Venue diesel?", PRICE_CTX, [("get_vehicle_price", {"model_name": "Venue", "fuel_type": "Diesel"})]),
    ("How does it compare with the Venue?", {"model_name": "Exter", "last_lookup": "get_vehicle_price"},
     [("compare_vehicles", {"model_names": ["Exter", "Venue"]})]),
    ("What about the diesel?", {"model_name": "Creta", "last_lookup": "get_vehicle_details"},
     [("get_vehicle_details", {"model_name": "Creta"})]),
])
def test_follow_ups_are_prefetched_from_context(text, context, expected):
    assert plan_prefetch(text, MODELS, context) == expected


@pytest.mark.parametrize(("text", "context"), [
    ("What about the diesel?", None),  # nothing in focus
    ("What about the diesel?", {"compared_models": ["Venue", "Exter"], "last_lookup": "compare_vehicles"}),  # ambiguous
    ("What about automatic?", {"last_lookup": "search_vehicles", "transmission": "Automatic"}),  # no model in focus
    ("Is there any discount or offer this month?", PRICE_CTX),  # not a vehicle follow-up
    ("Okay, thank you, bye.", PRICE_CTX),
    ("My name is Ravi.", PRICE_CTX),
    ("I would like to know whether you have any automatic cars for a family of five under fifteen lakh", PRICE_CTX),
    ("How does it compare with the Creta?", PRICE_CTX),  # the Creta is already in focus
])
def test_unclear_utterances_are_not_prefetched(text, context):
    assert plan_prefetch(text, MODELS, context) == []


def test_existing_patterns_are_unchanged_without_context():
    assert plan_prefetch("What is the price of Creta diesel automatic?", MODELS) == [
        ("get_vehicle_price", {"model_name": "Creta", "fuel_type": "Diesel"})]
    assert plan_prefetch("Compare Venue and Exter", MODELS) == [("compare_vehicles", {"model_names": ["Venue", "Exter"]})]
    assert plan_prefetch("What about the diesel?", MODELS) == []


async def test_follow_up_needs_one_claude_call(runner):
    sessions = InMemorySessionManager()
    a1 = "The Creta starts at about 12.74 lakh on-road."
    a2 = "The Creta diesel starts at about 15.17 lakh on-road."
    orch, claude = _orch(runner, sessions, [
        [E(kind="text", text=a1), _done([_Text(text=a1)], "end_turn")],
        [E(kind="text", text=a2), _done([_Text(text=a2)], "end_turn")],
    ])
    await _run(orch, "What is the price of the Creta?")
    events = await _run(orch, "What about the diesel?")
    final = events[-1]
    assert len(claude.seen) == 2  # one Claude call per turn
    assert final["metrics"]["prefetched"] == ["get_vehicle_price"]
    assert final["tool_calls"][0]["input"] == {"model_name": "Creta", "fuel_type": "Diesel"}
    assert _spoken(events) == [a2]


async def test_prefetch_is_skipped_when_the_same_data_is_already_in_history(runner):
    sessions = InMemorySessionManager()
    a1 = "The Creta diesel starts at about 15.17 lakh on-road."
    a2 = "The cheapest diesel automatic is the EX (O) AT at about 19.36 lakh."
    orch, claude = _orch(runner, sessions, [
        [E(kind="text", text=a1), _done([_Text(text=a1)], "end_turn")],
        [E(kind="text", text=a2), _done([_Text(text=a2)], "end_turn")],
    ])
    await _run(orch, "What is the price of the Creta diesel?")
    events = await _run(orch, "What about automatic?")
    assert events[-1]["metrics"]["prefetched"] == []  # same lookup as turn 1: answered from history
    assert len(claude.seen[1]) == len(claude.seen[0]) + 2  # only the new exchange was added


# ------------------------------------------------------------------ issue 3: accuracy gate

import json  # noqa: E402

from backend.agent.fact_check import FactCorpus, unsupported_claims  # noqa: E402


def _corpus(*results: dict[str, Any], said: str = "") -> FactCorpus:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": said or "hello"}]
    msgs += [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": json.dumps(r)}]}
             for r in results]
    return FactCorpus.from_messages(msgs)


@pytest.mark.parametrize("sentence", [
    "The Creta starts at about 12.74 lakh on-road.",
    "That is roughly 13 lakh.",
    "It gives 21.8 kmpl.",
    "Within your budget of 15 lakh, the Creta fits.",
    "Let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?",
    "Your test drive request is for Saturday at 11 AM.",
    "క్రెటా ధర సుమారు 12.74 లక్షలు.",
])
def test_supported_or_non_numeric_sentences_pass(sentence):
    corpus = _corpus({"on_road_price_inr": 1274312, "mileage_kmpl": 21.8}, said="budget fifteen lakhs")
    assert unsupported_claims(sentence, corpus) == []


@pytest.mark.parametrize("sentence", [
    "The Creta starts at about 11 lakh on-road.",
    "It has a 1.5-litre engine.",
    "The EMI would be about ₹25,000 a month.",
    "It goes up to 24.38 lakh.",
])
def test_figures_not_in_any_tool_result_are_flagged(sentence):
    assert unsupported_claims(sentence, _corpus({"on_road_price_inr": 1274312, "mileage_kmpl": 21.8}))


async def test_failed_lookup_does_not_unlock_live_speech(runner):
    invented = "The Zorba starts at about 9 lakh on-road."
    honest = "I'm sorry, the Zorba is not in our catalog."
    orch, _ = _orch(runner, InMemorySessionManager(), [
        [E(kind="tool_use_start", tool_name="get_vehicle_price"),
         _done([_ToolUse(id="p", name="get_vehicle_price", input={"model_name": "Zorba"})], "tool_use")],
        [E(kind="text", text=invented + " "), E(kind="text", text=honest),
         _done([_Text(text=invented + " " + honest)], "end_turn")],
    ])
    events = await _run(orch, "What is the Zorba price?")
    assert _spoken(events) == [honest]
    assert events[-1]["metrics"]["unsupported_claims_dropped"] == 1


async def test_save_only_turn_does_not_unlock_unverified_prices(runner):
    say = "Thanks for that, Ravi. The Exter starts at 4 lakh."
    orch, _ = _orch(runner, InMemorySessionManager(), [
        [E(kind="tool_use_start", tool_name="save_customer_details"),
         _done([_ToolUse(id="s", name="save_customer_details", input={"customer_name": "Ravi"})], "tool_use")],
        [E(kind="text", text=say), _done([_Text(text=say)], "end_turn")],
    ])
    events = await _run(orch, "I'm Ravi.")  # no lookup ran: only the save
    assert _spoken(events) == ["Thanks for that, Ravi."]


async def test_partial_result_speaks_only_supported_figures(runner):
    ok = "The Creta starts at about 12.74 lakh on-road."
    invented = "It has six airbags and a 1.5-litre engine."
    orch, claude = _orch(runner, InMemorySessionManager(), [
        [E(kind="text", text=ok + " "), E(kind="text", text=invented),
         _done([_Text(text=ok + " " + invented)], "end_turn")],
    ])
    sessions = orch._sessions  # noqa: SLF001
    events = await _run(orch, "What is the price of the Creta and its engine size?")
    assert _spoken(events) == [ok]
    session, _ = await sessions.get_or_create_session("s")
    assert session.messages[-1]["content"] == [{"type": "text", "text": ok}]  # history = what was heard


async def test_no_tool_reply_with_an_invented_figure_falls_back_safely(runner):
    emi = "For five years, the EMI would be about ₹24,500 a month."
    orch, _ = _orch(runner, InMemorySessionManager(), [[E(kind="text", text=emi), _done([_Text(text=emi)], "end_turn")]])
    events = await _run(orch, "What would the EMI be for five years?")
    assert _spoken(events) == ["I'm sorry, I don't have that detail on record right now. "
                               "A sales executive can confirm it for you."]


async def test_figures_from_an_earlier_lookup_are_still_allowed_without_a_new_tool(runner):
    sessions = InMemorySessionManager()
    a1 = "The Creta diesel starts at about 15.17 lakh on-road."
    a2 = "The diesel automatic starts at about 19.36 lakh, and the manual gives 21.8 kmpl."
    orch, _ = _orch(runner, sessions, [
        [E(kind="text", text=a1), _done([_Text(text=a1)], "end_turn")],
        [E(kind="text", text=a2), _done([_Text(text=a2)], "end_turn")],
    ])
    await _run(orch, "What is the price of the Creta diesel?")
    events = await _run(orch, "And the automatic one, and the mileage?")
    assert _spoken(events) == [a2]


def test_missing_colours_and_stock_are_reported_as_not_on_record(runner):
    for tool in ("check_vehicle_availability", "get_vehicle_details"):
        result = json.loads(asyncio.run(runner.execute(tool, {"model_name": "Creta"}, "s")))
        assert result["colors_on_record"] is False
        assert "not on record" in result["colors_note"] and "unavailable" in result["colors_note"]
    stock = json.loads(asyncio.run(runner.execute("check_vehicle_availability", {"model_name": "Creta"}, "s")))
    assert stock["stock_on_record"] is False and "never say the car is unavailable" in stock["message"]


# ------------------------------------------------------------------ issue 6: acknowledgments after a successful save


def _record_turn(reply: str, save_input: dict[str, Any]) -> list[E]:
    return [E(kind="text", text=reply), E(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=reply), _ToolUse(id="a", name="save_customer_details", input=save_input)], "tool_use")]


async def test_ack_is_spoken_only_after_the_save_succeeded_in_one_call(runner, store):
    reply = "Thank you for sharing your details, Ravi. Which area are you calling from?"
    orch, claude = _orch(runner, InMemorySessionManager(), [_record_turn(reply, {"customer_name": "Ravi"})])
    events = await _run(orch, "My name is Ravi.")
    kinds = [e["type"] for e in events]
    assert kinds.index("tool_done") < kinds.index("speakable")
    assert _spoken(events) == ["Thank you for sharing your details, Ravi.", "Which area are you calling from?"]
    assert len(claude.seen) == 1 and events[-1]["metrics"]["single_pass"] is True
    assert store.get_customer("s").customer_name == "Ravi"


async def test_ack_is_never_spoken_when_the_save_fails(runner, store):
    ack = "Thank you, I have noted your number. Is there anything else?"
    retry = "That number seems to be incomplete. Could you repeat all ten digits slowly?"
    sessions = InMemorySessionManager()
    orch, claude = _orch(runner, sessions, [
        _record_turn(ack, {"customer_phone": "98480 12"}),
        [E(kind="text", text=retry), _done([_Text(text=retry)], "end_turn")],
    ])
    events = await _run(orch, "You can reach me on nine eight four eight zero one two.")  # unclear: Claude
    assert " ".join(_spoken(events)) == retry
    assert len(claude.seen) == 2
    # The withheld acknowledgment is not left in history as if the customer had heard it.
    session, _ = await sessions.get_or_create_session("s")
    assert not any(ack in json.dumps(m["content"]) for m in session.messages)
    _assert_valid_history(session.messages)
    assert store.get_customer("s") is None


async def test_ack_is_spoken_after_save_then_lookup_continues_without_repeating(runner, store):
    ack = "Thank you for sharing your details, Priya."
    answer = "The Creta starts at about 12.74 lakh on-road."
    orch, claude = _orch(runner, InMemorySessionManager(), [
        [E(kind="text", text=ack), E(kind="tool_use_start", tool_name="save_customer_details"),
         E(kind="tool_use_start", tool_name="get_vehicle_details"),
         _done([_Text(text=ack), _ToolUse(id="a", name="save_customer_details", input={"customer_name": "Priya"}),
                _ToolUse(id="b", name="get_vehicle_details", input={"model_name": "Creta"})], "tool_use")],
        [E(kind="text", text=answer), _done([_Text(text=answer)], "end_turn")],
    ])
    events = await _run(orch, "I'm Priya, tell me about the Creta.")
    assert _spoken(events) == [ack, answer]
    note = claude.seen[1][-1]["content"][-1]
    assert note["type"] == "text" and "already heard" in note["text"]
