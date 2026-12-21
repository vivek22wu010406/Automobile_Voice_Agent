"""Test drives: the real date is saved, and Claude knows today's date."""

from datetime import date
import json

import pytest

from backend.agent import booking
from backend.integrations.claude_client import ClaudeStreamEvent
from backend.tests.test_voice_optimizations import (  # noqa: F401
    ScriptedStream, _done, _run, _settings, _Text, _ToolUse, runner, store,
)

MONDAY = date(2026, 12, 21)
NUMBER = "9848012345"


@pytest.fixture(autouse=True)
def _today(monkeypatch):
    monkeypatch.setattr(booking, "india_today", lambda: MONDAY)


@pytest.mark.parametrize("said, day", [
    ("2026-12-22", date(2026, 12, 22)), ("tomorrow", date(2026, 12, 22)), ("Today", MONDAY),
    ("రేపు", date(2026, 12, 22)), ("कल", date(2026, 12, 22)), ("ఎల్లుండి", date(2026, 12, 23)),
    ("22 December", date(2026, 12, 22)), ("22nd Dec 2026", date(2026, 12, 22)), ("5 January", date(2027, 1, 5)),
    ("Tuesday 22 December", date(2026, 12, 22)), ("Friday, 1 January", date(2027, 1, 1)), ("Saturday", None),
    ("next week", None), ("2026-02-31", None), ("22 Foo", None),
])
def test_resolve_date(said, day):
    assert booking.resolve_date(said, MONDAY) == day


def test_calendar_lists_the_coming_days():
    note = booking.calendar_note(MONDAY)
    assert note["today"] == "Monday 21 December" and note["tomorrow"] == "Tuesday 22 December"
    assert note["following_days"].startswith("Wednesday 23 December, ") and "Saturday 26 December" in note["following_days"]
    assert "2026-" not in str(note)  # Claude would say it aloud like that


async def book(runner, **details):
    args = {"model_name": "Creta", "preferred_date": "2026-12-22", "preferred_time": "3:00 PM"} | details
    return json.loads(await runner.execute("request_test_drive", args, "t1"))


async def test_the_real_date_is_saved_and_words_for_it_are_no_second_request(runner, store):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_phone=NUMBER, phone_confirmed=True)
    assert (await book(runner))["request"]["preferred_date"] == "22 December 2026"
    assert (await book(runner, preferred_date="tomorrow")).get("duplicate_request") is True
    assert (await book(runner, preferred_date="next week"))["request"]["preferred_date"] == "next week"
    past = await book(runner, preferred_date="2025-12-22")
    assert past["success"] is False and "21 December 2026" in past["error"]
    assert [r.preferred_date for r in store.list_test_drive_requests()] == ["next week"]  # one request, changed


@pytest.mark.state_note
async def test_claude_is_told_todays_date(runner):
    from backend.agent.orchestrator import AgentOrchestrator
    from backend.services.session_manager import InMemorySessionManager

    claude = ScriptedStream(_settings(), [[ClaudeStreamEvent(kind="text", text="Sure."), _done([_Text(text="Sure.")], "end_turn")]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    await _run(orch, "Hello there.")
    assert '"today": "Monday 21 December"' in claude.seen[0][-1]["content"]


@pytest.mark.parametrize("language, clock, text", [
    ("en", "3:00 PM", "Thank you, Ravi. I have noted your test drive request for the Creta on 22 December at 3 PM. "
     "Our sales executive will call you shortly on the number you gave. Is there anything else I can help you with?"),
    (None, "11:30 am", "on 22 December at 11:30 AM."),
    ("te", "3:00 PM", "డిసెంబర్ 22, మధ్యాహ్నం 3 గంటలకు Creta"), ("te", "7 PM", "రాత్రి 7 గంటలకు"),
    ("te", "10:30 AM", "ఉదయం 10:30 గంటలకు"), ("hi", "5:00 PM", "22 दिसंबर, शाम 5 बजे Creta"), ("hi", "12 PM", "दोपहर 12 बजे"),
])
def test_recorded_reply(language, clock, text):
    reply = booking.recorded_reply(language, "Ravi", "Hyundai Creta", "22 December 2026", clock)
    assert text in reply and "9 8 4 8" not in reply


@pytest.mark.parametrize("name, day, clock", [
    ("Ravi", "next week", "3 PM"), ("Ravi", "22 December 2026", "evening"), ("", "22 December 2026", "3 PM"),
    ("Ravi", "22 December 2026", "3:00"), ("Ravi", "22 December 2026", "15 PM"),
])
def test_an_unclear_request_is_left_to_claude(name, day, clock):
    assert booking.recorded_reply("en", name, "Hyundai Creta", day, clock) is None


def _booking_turn(**details):
    args = {"model_name": "Creta", "preferred_date": "2026-12-22", "preferred_time": "3:00 PM", "customer_said_more": False}
    args = {k: v for k, v in (args | details).items() if v is not None}
    lead = "I'll note that request now."
    return [ClaudeStreamEvent(kind="text", text=lead),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=lead), _ToolUse(id="a", name="save_customer_details", input={"interested_model": "Creta"}),
                   _ToolUse(id="b", name="request_test_drive", input=args)], "tool_use")]


async def _call(runner, turns, said="Book a Creta test drive tomorrow at 3 PM."):
    from backend.agent.orchestrator import AgentOrchestrator
    from backend.services.session_manager import InMemorySessionManager
    claude = ScriptedStream(_settings(), turns)
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    events = await _run(orch, said)
    return orch, claude, sessions, events


CLAUDE = [ClaudeStreamEvent(kind="text", text="Claude answers this one."), _done([_Text(text="Claude answers this one.")], "end_turn")]


@pytest.mark.parametrize("said, start", [
    ("Book a Creta test drive tomorrow at 3 PM.", "Thank you, Ravi. I have noted"),
    ("రేపు 3 గంటలకు క్రెటా టెస్ట్ డ్రైవ్ కావాలి.", "ధన్యవాదాలు, Ravi గారు."),
    ("कल 3 बजे क्रेटा की टेस्ट ड्राइव चाहिए।", "धन्यवाद, Ravi जी."),
])
async def test_a_recorded_request_is_answered_without_a_second_claude_call(runner, store, said, start):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet", customer_phone=NUMBER,
                          phone_confirmed=True)
    orch, claude, sessions, events = await _call(runner, [_booking_turn(), CLAUDE], said)
    reply = events[-1]["reply_text"]
    assert len(claude.seen) == 1 and reply.startswith(start) and "note that request now" not in reply
    assert len(store.list_test_drive_requests()) == 1
    # Claude sees the reply in the next turn, so "No, thank you" makes sense to it.
    await _run(orch, "No, thank you.")
    assert claude.seen[1][-2]["content"] == [{"type": "text", "text": reply}]
    assert claude.seen[1][-1]["content"] == "No, thank you."


@pytest.mark.parametrize("details, customer", [
    ({"customer_said_more": True}, {}), ({"customer_said_more": None}, {}), ({"preferred_time": "evening"}, {}),
    ({"preferred_date": "next week"}, {}), ({"model_name": "Fortuner"}, {}), ({}, {"customer_name": None}),
    ({}, {"customer_location": None}), ({}, {"phone_confirmed": False}), ({"preferred_date": "2025-12-22"}, {}),
])
async def test_claude_replies_when_more_was_said_or_nothing_was_recorded(runner, store, details, customer):
    known = {"customer_name": "Ravi", "customer_location": "Ameerpet", "customer_phone": NUMBER, "phone_confirmed": True}
    store.upsert_customer(session_id="t1", **(known | customer))
    _, claude, _, events = await _call(runner, [_booking_turn(**details), CLAUDE])
    assert len(claude.seen) == 2 and "Claude answers this one." in events[-1]["reply_text"]
    assert "I have noted" not in events[-1]["reply_text"]


async def test_claude_replies_when_the_ready_made_reply_breaks(runner, store, monkeypatch):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet", customer_phone=NUMBER,
                          phone_confirmed=True)

    def broken(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(booking, "recorded_reply", broken)
    _, claude, _, events = await _call(runner, [_booking_turn(), CLAUDE])
    assert len(claude.seen) == 2 and "Claude answers this one." in events[-1]["reply_text"]
    assert len(store.list_test_drive_requests()) == 1


@pytest.mark.state_note
async def test_no_outdated_number_note_stays_in_history_after_yes(runner, store):
    """A note "NOT yet confirmed" after the customer's "yes" made Claude ask for the number again."""
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet")
    orch, claude, sessions, _ = await _call(runner, [CLAUDE], "nine eight four eight zero one two three four five")
    await _run(orch, "Yes.")
    assert not claude.seen  # both turns were answered by the backend
    await _run(orch, "What can you tell me about the Creta?")
    notes = [m["content"] for m in claude.seen[0] if m["role"] == "system"]
    assert not any("NOT yet confirmed" in n for n in notes) and "saved and confirmed" in notes[-1]


async def test_a_changed_mind_changes_the_request_and_a_second_car_adds_one(runner, store):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_phone=NUMBER, phone_confirmed=True)
    store.add_test_drive_request("another-call", "Asha", "9000000001", "Hyundai Creta", "22 December 2026", "3:00 PM")
    first = await book(runner, preferred_time="4:00 PM", changes_earlier_request=False)
    assert first["changed_request"] is False and first["message"].startswith("Request recorded. It is NOT")

    def mine():
        return [(r.model_name, r.preferred_date, r.preferred_time) for r in store.list_test_drive_requests()
                if r.session_id == "t1"]

    later = await book(runner, preferred_time="6:00 PM", changes_earlier_request=True)
    assert later["changed_request"] and mine() == [("Hyundai Creta", "22 December 2026", "6:00 PM")]
    # Same car, and Claude left out whether it is a change.
    await book(runner, preferred_date="2026-12-23", preferred_time="6:00 PM")
    assert mine() == [("Hyundai Creta", "23 December 2026", "6:00 PM")]
    # Another car instead of it, then one more car in addition.
    await book(runner, model_name="Venue", changes_earlier_request=True)
    assert mine() == [("Hyundai Venue", "22 December 2026", "3:00 PM")]
    await book(runner, model_name="Exter", changes_earlier_request=False)
    assert [m for m, *_ in mine()] == ["Hyundai Venue", "Hyundai Exter"]
    # Requests of other calls are never touched.
    assert [r.preferred_time for r in store.list_test_drive_requests() if r.session_id == "another-call"] == ["3:00 PM"]


@pytest.mark.parametrize("language, text", [
    ("en", "I have changed your test drive request to the Creta on 22 December at 6 PM."),
    ("te", "డిసెంబర్ 22, సాయంత్రం 6 గంటలకు Creta కోసం మార్చాను."), ("hi", "बदलकर 22 दिसंबर, शाम 6 बजे Creta के लिए"),
])
def test_the_reply_says_that_it_was_changed(language, text):
    assert text in booking.recorded_reply(language, "Ravi", "Hyundai Creta", "22 December 2026", "6:00 PM", changed=True)


async def test_one_more_test_drive_of_the_same_car_is_kept_and_the_right_one_changes(runner, store):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_phone=NUMBER, phone_confirmed=True)

    def mine():
        return [(r.preferred_date, r.preferred_time) for r in store.list_test_drive_requests()]

    await book(runner, preferred_date="2026-12-26", preferred_time="4:00 PM", changes_earlier_request=False)
    await book(runner, preferred_date="2026-12-27", preferred_time="4:00 PM", changes_earlier_request=False)
    assert mine() == [("26 December 2026", "4:00 PM"), ("27 December 2026", "4:00 PM")]
    await book(runner, preferred_date="2026-12-26", preferred_time="5:00 PM", changes_earlier_request=True)
    assert mine() == [("26 December 2026", "5:00 PM"), ("27 December 2026", "4:00 PM")]


async def test_a_changed_variant_is_saved(runner, store):
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_phone=NUMBER, phone_confirmed=True)

    def variants():
        return [r.variant_name for r in store.list_test_drive_requests()]

    await book(runner, variant_name="E", changes_earlier_request=False)
    changed = await book(runner, variant_name="SX", changes_earlier_request=True)
    assert changed["changed_request"] and variants() == ["SX"]
    # The same request again, with or without the variant, is still no second one.
    assert (await book(runner, variant_name="sx")).get("duplicate_request") and (await book(runner)).get("duplicate_request")
    await book(runner, preferred_time="5:00 PM", changes_earlier_request=True)
    assert variants() == ["SX"]  # a new time keeps the variant
