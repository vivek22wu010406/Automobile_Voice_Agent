"""Tests for the latency / intelligence work: vocabulary repair, model resolution, prefetch planning,
single-pass record turns, the conversation-state note, test-drive idempotency and the request shape."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
from typing import Any

import pytest

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.tools import DealershipToolRunner
from backend.agent.vocabulary import (
    TranscriptNormalizer,
    build_stt_keyterms,
    plan_prefetch,
    resolve_model_name,
)
from backend.config.settings import PROJECT_ROOT, Settings
from backend.database.customer_store import SQLiteCustomerStore
from backend.database.hyundai_catalog import PRICE_NOTE, build_unverified_showroom, load_hyundai_vehicles
from backend.database.repository import DealershipRepository
from backend.integrations.claude_client import ClaudeClient, ClaudeStreamEvent
from backend.services.session_manager import InMemorySessionManager

CSV = PROJECT_ROOT / "data" / "hyundai_variants.csv"
MODELS = ["Grand i10 Nios", "i20", "i20 N Line", "Aura", "Exter", "Venue", "Venue N Line", "Verna",
          "Creta", "Creta N Line", "Creta Electric", "Alcazar", "IONIQ 5"]


# ------------------------------------------------------------------ vocabulary


@pytest.mark.parametrize("heard,expected", [
    ("I'm calling from a mere pet.", "I'm calling from Ameerpet."),
    ("I'm calling from a mere pit.", "I'm calling from Ameerpet."),
    ("from amir peth", "from Ameerpet"),
    ("What is the on-road price of the Xtra automatic?", "What is the on-road price of the Exter automatic?"),
    ("test drive of the Xter on Saturday", "test drive of the Exter on Saturday"),
    ("Hyundai extra price", "Hyundai Exter price"),
    ("Kreta diesel ka price", "Creta diesel ka price"),
    ("grand i ten nios AMT", "Grand i10 Nios AMT"),
    ("I stay in kukat pally", "I stay in Kukatpally"),
    ("under 10 lacs", "under 10 lakh"),
])
def test_normalizer_repairs_known_mishearings(heard, expected):
    assert TranscriptNormalizer().normalize(heard)[0] == expected


@pytest.mark.parametrize("text", [
    "Is there any extra charge for registration?",
    "the extra cost is fine",
    "I live in Varna",
    "Venue and Aura",
    "My name is Ravi Kumar.",
    "Mere paas petrol car hai",
])
def test_normalizer_leaves_ordinary_words_alone(text):
    assert TranscriptNormalizer().normalize(text) == (text, [])


def test_model_resolution_is_conservative():
    assert resolve_model_name("Xtra", MODELS) == "Exter"
    assert resolve_model_name("Ionic 5", MODELS) == "IONIQ 5"
    assert resolve_model_name("Fortuner", MODELS) is None
    assert resolve_model_name("Punch", MODELS) is None


def test_keyterms_are_capped_and_lead_with_dealership_vocabulary():
    terms = build_stt_keyterms("Bharat Hyundai", MODELS)
    assert len(terms) <= 50 and terms[0] == "Bharat Hyundai"
    assert {"Exter", "Ameerpet", "Kukatpally", "on-road"} <= set(terms)
    assert "Nexon" not in terms


@pytest.mark.parametrize("text,expected", [
    ("What is the on-road price of the Exter automatic?", [("get_vehicle_price", {"model_name": "Exter"})]),
    ("Creta diesel price?", [("get_vehicle_price", {"model_name": "Creta", "fuel_type": "Diesel"})]),
    ("Creta N Line price", [("get_vehicle_price", {"model_name": "Creta N Line"})]),
    ("Venue or Exter, which one is better?", [("compare_vehicles", {"model_names": ["Venue", "Exter"]})]),
    ("How does it compare with the Venue?", []),  # needs conversation context -> left to Claude
    ("Does the Alcazar have a diesel option?", []),  # not a price question
    ("My name is Ravi.", []),
])
def test_prefetch_only_plans_unambiguous_lookups(text, expected):
    assert plan_prefetch(text, MODELS) == expected


# ------------------------------------------------------------------ tools


@pytest.fixture()
def store():
    s = SQLiteCustomerStore(":memory:")
    yield s
    s.close()


@pytest.fixture()
def runner(store):
    repo = DealershipRepository(
        vehicles=load_hyundai_vehicles(CSV),
        slots=[],
        showroom=build_unverified_showroom("Bharat Hyundai", ""),
        data_note=PRICE_NOTE,
    )
    return DealershipToolRunner(repository=repo, customer_store=store)


async def call(runner, name, args, session="s1"):
    return json.loads(await runner.execute(name, args, session))


async def test_misheard_model_is_resolved_and_flagged(runner):
    r = await call(runner, "get_vehicle_price", {"model_name": "Xtra"})
    assert r["found"] and r["matches"][0]["model_name"] == "Exter"
    assert "Exter" in r["model_name_note"]


async def test_exact_model_is_preferred_over_substring_matches(runner):
    r = await call(runner, "get_vehicle_price", {"model_name": "Creta"})
    assert [m["model_name"] for m in r["matches"]] == ["Creta"]
    assert set(r["related_models"]) == {"Creta N Line", "Creta Electric"}
    # Long variant lists are compact but still list every variant, with code-computed extremes.
    creta = r["matches"][0]
    assert creta["matching_variants"] == len(creta["variants"]) > 12
    assert set(creta["variants"][0]) <= {"variant_name", "fuel_type", "transmission", "is_automatic", "on_road_price_inr"}
    assert creta["cheapest"]["on_road_price_inr"] <= creta["costliest"]["on_road_price_inr"]


async def test_test_drive_request_is_idempotent(runner, store):
    await call(runner, "save_customer_details", {"customer_name": "Ravi", "customer_phone": "9848012345"})
    await call(runner, "save_customer_details", {"phone_confirmed": True})
    args = {"model_name": "Exter", "preferred_date": "Saturday", "preferred_time": "11 AM"}
    first = await call(runner, "request_test_drive", args)
    again = await call(runner, "request_test_drive", args)
    assert first["success"] and again["success"] and again.get("duplicate_request") is True
    assert len(store.list_test_drive_requests()) == 1
    # Misheard model name on the request still resolves to the catalog model.
    other = await call(runner, "request_test_drive", {**args, "model_name": "Xter", "preferred_time": "4 PM"})
    assert other["success"] and other["request"]["model_name"] == "Hyundai Exter"
    # Another time for the same car changes the request; the sales team never sees both.
    assert [r.preferred_time for r in store.list_test_drive_requests()] == ["4 PM"]


async def test_customer_snapshot_reports_what_is_on_record(runner):
    assert (runner.customer_snapshot("s1") or {}).get("still_needed") == ["name", "location", "mobile"]
    await call(runner, "save_customer_details", {"customer_name": "Ravi", "customer_location": "Ameerpet"})
    snap = runner.customer_snapshot("s1")
    assert snap["name"] == "Ravi" and snap["still_needed"] == ["mobile"]


# ------------------------------------------------------------------ orchestrator


@dataclass
class _Text:
    type: str = "text"
    text: str = ""


@dataclass
class _ToolUse:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Msg:
    content: list[Any]
    stop_reason: str
    usage: Any = None


class ScriptedStream(ClaudeClient):
    def __init__(self, settings: Settings, turns: list[list[ClaudeStreamEvent]]) -> None:
        super().__init__(settings)
        self._turns = list(turns)
        self.seen: list[list[dict[str, Any]]] = []
        self.tool_choices: list[dict[str, Any] | None] = []

    async def stream_message(self, system_prompt, messages, tools=None, tool_choice=None) -> AsyncIterator[ClaudeStreamEvent]:
        self.seen.append([dict(m) for m in messages])
        self.tool_choices.append(tool_choice)
        for ev in self._turns[len(self.seen) - 1]:
            await asyncio.sleep(0)
            yield ev


def _done(content: list[Any], stop: str) -> ClaudeStreamEvent:
    return ClaudeStreamEvent(kind="message_complete", message=_Msg(content=content, stop_reason=stop), ttft_ms=1, total_ms=2)


def _settings(**kw: Any) -> Settings:
    base = {"ANTHROPIC_API_KEY": "sk-ant-test", "ACK_PREWARM_ON_STARTUP": False, "CLAUDE_MODEL": "claude-haiku-5-5",
            "CLAUDE_REASONING_EFFORT": "low", "CLAUDE_THINKING_MODE": "disabled"}
    return Settings(**(base | kw))


async def _run(orch: AgentOrchestrator, text: str, session_id: str = "t1") -> list[dict[str, Any]]:
    return [ev async for ev in orch.process_message_stream(text, session_id=session_id)]


async def test_record_turn_is_spoken_after_the_save_succeeds_and_needs_one_call(runner, store):
    reply = "Nice to meet you, Ravi. Which area are you calling from?"
    claude = ScriptedStream(_settings(), [[
        ClaudeStreamEvent(kind="text", text=reply),
        ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
        _done([_Text(text=reply), _ToolUse(id="a", name="save_customer_details", input={"customer_name": "Ravi"})],
              "tool_use"),
    ]])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    events = await _run(orch, "My name is Ravi.")
    kinds = [e["type"] for e in events]
    # The reply is released once the save has run and succeeded (still without a second Claude call).
    assert kinds.index("tool_done") < kinds.index("speakable")
    assert len(claude.seen) == 1 and events[-1]["metrics"]["single_pass"] is True
    assert store.get_customer("t1").customer_name == "Ravi"


async def test_save_without_a_next_question_does_not_leave_the_customer_in_silence(runner):
    """Real call: the agent said only "Let me note your name." and then waited. The remark itself is
    not spoken either, and it leaves the history so it is not imitated later."""
    ack = "Thank you, Vivek. Let me note your name."
    ask = "Which city or area are you calling from?"
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text=ack),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=ack), _ToolUse(id="a", name="save_customer_details",
                                             input={"customer_name": "Vivek Rao"})], "tool_use"),
        ],
        [ClaudeStreamEvent(kind="text", text=ask), _done([_Text(text=ask)], "end_turn")],
    ])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    events = await _run(orch, "My name is Vivek Rao.")
    assert len(claude.seen) == 2 and events[-1]["reply_text"] == f"Thank you, Vivek. {ask}"
    session, _ = await sessions.get_or_create_session("t1")
    assert "note your name" not in str(session.messages)


def test_only_remarks_about_saving_are_left_unspoken():
    from backend.agent.orchestrator import _SAVE_TALK_PATTERN as talk

    for robotic in ["I have noted your name.", "I'll save them now.", "Let me note your name.", "Ameerpet noted.",
                    "Your details are all saved.", "That's noted.", "I’ve noted Hyderabad."]:
        assert talk.search(robotic), robotic
    for natural in ["Thank you, Vivek.", "I've noted a test drive request for the Exter this Saturday.",
                    "I have noted Hyderabad, may I have your mobile number?", "Please note these are indicative prices.",
                    "The mileage is not on record.", "The CNG variant can save you money on fuel."]:
        assert not talk.search(natural), natural


async def test_confirmation_without_offering_help_gets_the_missing_question(runner):
    await runner.execute("save_customer_details", {"customer_name": "Ravi", "customer_location": "Miyapur",
                                                   "customer_phone": "9848012345"}, "t1")
    ask = "How may I assist you today?"
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text="Thank you, Ravi."),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text="Thank you, Ravi."), _ToolUse(id="a", name="save_customer_details",
                                                            input={"phone_confirmed": True})], "tool_use"),
        ],
        [ClaudeStreamEvent(kind="text", text=ask), _done([_Text(text=ask)], "end_turn")],
    ])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    events = await _run(orch, "Yes, correct.")
    assert events[-1]["reply_text"] == f"Thank you, Ravi. {ask}"


async def test_empty_follow_up_after_a_save_leaves_no_empty_message_in_history(runner):
    bye = "That is perfectly fine, Ravi. Thank you for calling."
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text=bye),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=bye), _ToolUse(id="a", name="save_customer_details",
                                             input={"customer_name": "Ravi"})], "tool_use"),
        ],
        [_done([], "end_turn")],
    ])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    events = await _run(orch, "It's Ravi. I will not give my number, bye.")
    assert events[-1]["reply_text"] == bye
    session, _ = await sessions.get_or_create_session("t1")
    assert all(m["content"] for m in session.messages)


async def test_unconfirmed_phone_read_back_must_match_saved_digits(runner):
    wrong = "Let me repeat that: 9 8 4 8 0, 1 2 3 4 6. Is that correct?"
    right = "Sorry, let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?"
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text=wrong),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=wrong), _ToolUse(id="p", name="save_customer_details",
                                               input={"customer_phone": "9848012345"})], "tool_use"),
        ],
        [ClaudeStreamEvent(kind="text", text=right), _done([_Text(text=right)], "end_turn")],
    ])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    events = await _run(orch, "call me on nine eight four eight zero one two three four five")  # unclear: Claude
    # Read-back did not match what was saved, so Claude gets the tool result and speaks again.
    assert len(claude.seen) == 2 and events[-1]["metrics"]["single_pass"] is False


async def test_fact_before_a_save_is_not_spoken_unverified(runner):
    text = "Thanks Ravi. The Exter starts at 6 lakh."
    grounded = "The Exter starts at 7.92 lakh on-road."
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text=text),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=text), _ToolUse(id="s", name="save_customer_details", input={"customer_name": "Ravi"})],
                  "tool_use"),
        ],
        [  # the price is looked up before it is stated (a save alone verifies no price)
            ClaudeStreamEvent(kind="tool_use_start", tool_name="get_vehicle_price"),
            _done([_ToolUse(id="p", name="get_vehicle_price", input={"model_name": "Exter"})], "tool_use"),
        ],
        [ClaudeStreamEvent(kind="text", text=grounded), _done([_Text(text=grounded)], "end_turn")],
    ])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    events = await _run(orch, "I'm Ravi")
    spoken = [e["text"] for e in events if e["type"] == "speakable"]
    assert spoken == [grounded]


async def test_prefetch_answers_a_price_question_in_one_call(runner):
    answer = "The Exter starts at about 7.92 lakh on-road."
    claude = ScriptedStream(_settings(), [[ClaudeStreamEvent(kind="text", text=answer), _done([_Text(text=answer)], "end_turn")]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    events = await _run(orch, "What is the on-road price of the Exter automatic?")
    sent = claude.seen[0]
    assert sent[-2]["role"] == "assistant" and sent[-2]["content"][0]["name"] == "get_vehicle_price"
    assert sent[-1]["role"] == "user" and sent[-1]["content"][0]["type"] == "tool_result"
    assert len(claude.seen) == 1 and events[-1]["metrics"]["prefetched"] == ["get_vehicle_price"]
    assert [e["text"] for e in events if e["type"] == "speakable"] == [answer]


@pytest.mark.state_note
async def test_state_note_is_a_system_message_added_only_when_it_changes(runner):
    say = "Hello! May I know your name, please?"
    turn = [ClaudeStreamEvent(kind="text", text=say), _done([_Text(text=say)], "end_turn")]
    claude = ScriptedStream(_settings(), [turn, turn])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    await _run(orch, "Hello")
    await _run(orch, "Hello again")
    first, second = claude.seen
    assert first[-1]["role"] == "system" and '"still_needed"' in first[-1]["content"]
    # Unchanged state: no second note, so the conversation prefix stays cache-identical.
    assert second[-1] == {"role": "user", "content": "Hello again"}
    assert sum(1 for m in second if m["role"] == "system") == 1


# ------------------------------------------------------------------ request shape


def test_request_uses_caching_low_effort_and_no_thinking_on_haiku():
    client = ClaudeClient(_settings())
    kw = client._build_kwargs("SYSTEM", [{"role": "user", "content": "hi"}], [{"name": "t"}])
    assert kw["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"] == {"effort": "low"} and kw["thinking"] == {"type": "disabled"}
    assert "temperature" not in kw


def test_thinking_is_not_disabled_on_models_that_reject_it():
    client = ClaudeClient(_settings(CLAUDE_MODEL="claude-opus-5-5"))
    kw = client._build_kwargs("S", [{"role": "user", "content": "hi"}], None)
    assert "thinking" not in kw and "tools" not in kw
    assert not ClaudeClient(_settings(CLAUDE_MODEL="claude-sonnet-4-6")).supports_system_messages


def test_thinking_blocks_round_trip_unchanged():
    @dataclass
    class _Thinking:
        type: str = "thinking"
        thinking: str = ""
        signature: str = "sig"

    blocks = ClaudeClient.serialize_content_blocks([_Thinking(), _Text(text=""), _Text(text="Hi")])
    assert blocks == [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Hi"}]


def test_mid_sentence_pause_is_treated_as_unfinished():
    from backend.services.realtime_session import _ends_with_continuation

    assert _ends_with_continuation("I want to know the price of the")
    assert _ends_with_continuation("Show me SUVs under")
    assert not _ends_with_continuation("What is the price of the Verna?")


def test_suv_mishearing_is_repaired_only_before_a_budget_word():
    n = TranscriptNormalizer()
    assert n.normalize("Show me automatic SU versus under twelve lakh.")[0] == "Show me automatic SUVs under twelve lakh."
    assert n.normalize("compare SU versus sedan")[0] == "compare SU versus sedan"


async def test_self_directed_note_is_never_spoken_and_is_removed_from_history(runner):
    note = "Save first, then reply."
    reply = "Nice to meet you, Ravi. Which area are you calling from?"
    claude = ScriptedStream(_settings(), [
        [
            ClaudeStreamEvent(kind="text", text=note),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=note), _ToolUse(id="n", name="save_customer_details", input={"customer_name": "Ravi"})],
                  "tool_use"),
        ],
        [ClaudeStreamEvent(kind="text", text=reply), _done([_Text(text=reply)], "end_turn")],
    ])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    events = await _run(orch, "My name is Ravi.")
    assert " ".join(e["text"] for e in events if e["type"] == "speakable") == reply
    history = (await sessions.get_session("t1")).messages
    assert note not in json.dumps(history)


async def test_confirming_the_phone_ends_in_one_call_without_a_digit_read_back(runner):
    await call(runner, "save_customer_details", {"customer_phone": "9848012345"}, session="t1")
    reply = "Thank you, your number is confirmed. Which model are you interested in?"
    claude = ScriptedStream(_settings(), [[
        ClaudeStreamEvent(kind="text", text=reply),
        ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
        _done([_Text(text=reply), _ToolUse(id="c", name="save_customer_details",
                                           input={"customer_phone": "9848012345", "phone_confirmed": True})], "tool_use"),
    ]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    events = await _run(orch, "Yes, that's correct.")
    assert len(claude.seen) == 1 and events[-1]["metrics"]["single_pass"] is True
