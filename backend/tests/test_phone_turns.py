"""Mobile numbers are read, counted, checked and confirmed by the backend; Claude only gets unclear cases."""

import asyncio

import pytest

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.phone_turns import decide, is_unfinished
from backend.integrations.claude_client import ClaudeStreamEvent
from backend.integrations.sarvam_client import STTStreamEvent
from backend.services.session_manager import InMemorySessionManager
from backend.tests.test_interruptions import Call, says
from backend.tests.test_voice_optimizations import ScriptedStream, _done, _run, _settings, _Text, _ToolUse, runner, store  # noqa: F401

NUMBER = "9848012345"
ASKED = "Thank you. May I have your 10-digit mobile number, please?"
READ_BACK = "Let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?"


def kind(text, **known):
    known = {"stored": None, "confirmed": False, "last_agent_text": ASKED} | known
    turn = decide(text, **known)
    return turn and turn.kind


@pytest.mark.parametrize("said", [
    "Nine eight four eight zero one two three four five.", "My number is 98480 12345.", "+91 98480-12345", "09848012345",
    "Oh, nine eight four eight zero one two three four five.", "ninety eight forty eight zero one two three four five",
    "nine one nine eight four eight zero one two three four five", "9848012345, 9848012345",
    "తొమ్మిది ఎనిమిది నాలుగు ఎనిమిది సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు", "నా నంబర్ ౯౮౪౮౦౧౨౩౪౫ అండి.",
    "నైన్ ఎయిట్ ఫోర్ ఎయిట్ జీరో వన్ టూ త్రీ ఫోర్ ఫైవ్", "नौ आठ चार आठ शून्य एक दो तीन चार पाँच", "मेरा नंबर ९८४८०१२३४५ है।",
])
def test_a_number_is_understood_however_it_is_said(said):
    turn = decide(said, stored=None, confirmed=False, last_agent_text=ASKED)
    assert (turn.kind, turn.digits) == ("valid", NUMBER)


def test_double_and_triple():
    assert decide("double nine double zero triple eight one two three", stored=None, confirmed=False,
                  last_agent_text=ASKED).digits == "9900888123"


@pytest.mark.parametrize("said, problem", [
    ("nine eight four eight zero one two three four", "too_few"), ("Six three.", "too_few"),
    ("98480123456", "too_many"), ("one eight four eight zero one two three four five", "bad_start"),
    ("౧౮౪౮౦౧౨౩౪౫", "bad_start"), ("९८४८०१२३४", "too_few"), ("0848012345", "bad_start"),
])
def test_why_a_number_is_invalid(said, problem):
    assert kind(said) == problem


@pytest.mark.parametrize("said", [
    "I don't want to share my number.", "My number is 9848012345 and what is the Creta price?", "Hyderabad.", "My number is",
    "Can I give it later?",
])
def test_anything_more_than_a_number_is_left_to_claude(said):
    assert kind(said) is None


@pytest.mark.parametrize("said", ["2", "12.5", "under 10 lakh", "రేపు మధ్యాహ్నం 2:00కి", "two thousand twenty"])
def test_other_numbers_are_not_taken_for_a_mobile_number(said):
    assert kind(said, last_agent_text="What is your budget?") is None


@pytest.mark.parametrize("said, expected", [
    ("Yes.", "confirmed"), ("Yes, that's correct.", "confirmed"), ("అవునండి, కరెక్ట్.", "confirmed"), ("हाँ जी, सही है।", "confirmed"),
    ("Haan sahi hai.", "confirmed"), ("Avunu, correct.", "confirmed"), ("Yes, correct now.", "confirmed"),
    ("No.", None), ("No, the last digit is six.", None), ("No, five.", None), ("Yes, and the Creta price?", None),
    ("No, it's 9848012346.", "changed"),
])
def test_answers_to_the_read_back(said, expected):
    assert kind(said, stored=NUMBER, last_agent_text=READ_BACK) == expected


def test_yes_counts_only_after_the_whole_number_was_heard():
    cut = "Let me repeat that: 9 8 4... [interrupted by customer]"
    assert kind("Yes.", stored=NUMBER, last_agent_text=cut) is None
    # The agent read back another number than the one on record (it did not save it): "yes" confirms what
    # the customer heard, so that number is saved and confirmed.
    heard = decide("Yes.", stored=NUMBER, confirmed=False, last_agent_text="The number is 9 8 4 8 0, 1 2 3 4 6. Correct?")
    assert heard is not None and (heard.kind, heard.digits) == ("confirmed", "9848012346")
    assert kind("Yes.", stored=NUMBER, confirmed=True, last_agent_text=READ_BACK) is None


def test_unfinished_numbers():
    assert is_unfinished("nine eight four", ASKED) and is_unfinished("My number is", ASKED)
    assert not is_unfinished(NUMBER, ASKED) and not is_unfinished("Yes.", ASKED) and not is_unfinished("3", "Which day?")


def asks(text):
    return [ClaudeStreamEvent(kind="text", text=text), _done([_Text(text=text)], "end_turn")]


def saves(text, details):
    return [ClaudeStreamEvent(kind="text", text=text), ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=text), _ToolUse(id="c", name="save_customer_details", input=details)], "tool_use")]


async def talk(runner, claude_turns, *messages):
    claude = ScriptedStream(_settings(), claude_turns)
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    replies = [(await _run(orch, m))[-1]["reply_text"] for m in messages]
    return replies, len(claude.seen), (await sessions.get_or_create_session("t1"))[0]


OPENING = [saves("Thank you, Ravi. Which area or city are you calling from?", {"customer_name": "Ravi"}),
           saves(ASKED, {"customer_location": "Ameerpet"})]


async def test_number_and_confirmation_need_no_claude_call(runner, store):
    replies, calls, session = await talk(
        runner, OPENING, "I am Ravi.", "Ameerpet.", "nine eight four eight zero one two three four", NUMBER)
    assert replies[2:] == ["I got only 9 digits. Could you please say all 10 digits?", READ_BACK]
    record = store.get_customer("t1")
    assert (record.customer_phone, record.phone_confirmed) == (NUMBER, False)  # saved, not yet confirmed
    assert calls == 2
    assert session.messages[-1]["content"][0]["text"] == READ_BACK  # Claude will see what was said


async def test_yes_confirms_and_offers_help(runner, store):
    replies, calls, _ = await talk(runner, OPENING, "I am Ravi.", "Ameerpet.", NUMBER, "Yes, correct.")
    assert replies[-1] == "Thank you, Ravi. How may I assist you today?" and calls == 2
    assert store.get_customer("t1").phone_confirmed is True


@pytest.mark.parametrize("name, ask, number, yes, expected", [
    ("నా పేరు రవి.", "మీ 10 అంకెల మొబైల్ నంబర్ చెప్పగలరా?", "౯౮౪౮౦౧౨౩౪౫", "అవును.",
     ["మీ నంబర్ మళ్ళీ చెబుతాను: 9 8 4 8 0, 1 2 3 4 5. ఇది సరైనదేనా?", "ధన్యవాదాలు, Ravi గారు. నేను మీకు ఎలా సహాయం చేయగలను?"]),
    ("मेरा नाम रवि है।", "आपका 10 अंकों का मोबाइल नंबर क्या है?", "९८४८०१२३४५", "हाँ, सही है।",
     ["मैं आपका नंबर दोहराती हूँ: 9 8 4 8 0, 1 2 3 4 5. क्या यह सही है?", "धन्यवाद, Ravi जी. मैं आपकी क्या सहायता कर सकती हूँ?"]),
])
async def test_replies_are_in_the_callers_language(runner, name, ask, number, yes, expected):
    turns = [saves(ask, {"customer_name": "Ravi", "customer_location": "Ameerpet"})]
    replies, calls, _ = await talk(runner, turns, name, number, yes)
    assert replies[1:] == expected and calls == 1


async def test_claude_understands_a_correction_and_the_backend_reads_it_back(runner, store):
    turns = OPENING + [saves("Sure, 9 8 4 8 0 1 2 3 4 7, right?", {"customer_phone": "9848012346", "phone_confirmed": True})]
    replies, calls, session = await talk(
        runner, turns, "I am Ravi.", "Ameerpet.", NUMBER, "No, the last digit is six.", "Yes.")
    assert replies[3] == "Okay, I've changed it. 9 8 4 8 0, 1 2 3 4 6. Is that correct?"
    assert replies[4] == "Thank you, Ravi. How may I assist you today?" and calls == 3
    assert store.get_customer("t1").customer_phone == "9848012346" and "4 7, right" not in str(session.messages)


async def test_correction_is_not_confirmed_by_claude_and_is_checked(runner, store):
    turns = OPENING + [saves("Okay.", {"customer_phone": "9848012346", "phone_confirmed": True})]
    await talk(runner, turns, "I am Ravi.", "Ameerpet.", NUMBER, "No, the last digit is six.")
    assert store.get_customer("t1").phone_confirmed is False


async def test_correction_to_an_invalid_number_keeps_the_old_one(runner, store):
    turns = OPENING + [saves("Okay.", {"customer_phone": "984801234"})]
    replies, calls, _ = await talk(runner, turns, "I am Ravi.", "Ameerpet.", NUMBER, "No, remove the last digit.")
    assert replies[-1] == "I got only 9 digits. Could you please say all 10 digits?" and calls == 3
    assert store.get_customer("t1").customer_phone == NUMBER


async def test_number_given_in_two_parts(runner, store):
    replies, _, _ = await talk(runner, OPENING, "I am Ravi.", "Ameerpet.", "nine eight four", "eight zero one two three four five")
    assert replies[2].startswith("I got only 3 digits") and replies[3] == READ_BACK


async def test_after_an_enquiry_the_yes_is_recorded_and_claude_continues(runner, store):
    turns = OPENING + [asks("Sure. May I have your 10-digit mobile number, please?"), asks("Which day suits you?")]
    replies, calls, _ = await talk(runner, turns, "I am Ravi.", "Ameerpet.", "I want a test drive.", NUMBER, "Yes.")
    assert replies[3] == READ_BACK and replies[4] == "Which day suits you?" and calls == 4
    assert store.get_customer("t1").phone_confirmed is True


async def test_a_pause_in_the_middle_of_the_number_is_waited_for(runner, store):
    async with Call(says(ASKED), runner, store) as call:
        call.duplex._settings = call.settings.model_copy(update={"phone_pause_ms": 300})
        await call.duplex.submit_text_turn("Hello, good morning to you.")
        await call.until("turn_done")
        for part in ("nine eight four eight zero", "one two three four five"):
            await call.duplex._sarvam.push(STTStreamEvent(kind="final", text=part))
            await asyncio.sleep(0.15)
        await call.until("turn_done", turn_id=2)
        assert [e["user_text"] for e in call.events if e["type"] == "turn_started"][1:] == [
            "nine eight four eight zero one two three four five"]
        assert call.transcript()[-1][1] == READ_BACK


async def test_interrupted_read_back_is_remembered_as_heard(runner, store):
    async with Call(says(ASKED), runner, store) as call:
        await call.duplex.submit_text_turn("Hello, good morning to you.")
        await call.until("turn_done")
        await call.duplex.submit_text_turn(NUMBER)
        await call.until("turn_done", turn_id=2)
        await call.duplex.handle_barge_in(interrupted_turn_id=2, played_indices=[0], last_fraction=0.5, reason="browser_vad")
        assert (await call.history())[-1]["content"][0]["text"].endswith("... [interrupted by customer]")
        assert store.get_customer("s1").phone_confirmed is False
