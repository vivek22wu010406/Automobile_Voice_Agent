"""A confirmed number is not read out again, and a cough does not leave a question unanswered."""

import asyncio
import json

import pytest

from backend.integrations.claude_client import ClaudeStreamEvent
from backend.integrations.sarvam_client import STTStreamEvent
from backend.tests.test_interruptions import Call, says
from backend.tests.test_realtime_duplex import FakeMessage, FakeTextBlock
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401

NUMBER = "9848012345"


@pytest.mark.parametrize("last_fraction, complete", [(None, True), (0.5, False)])
async def test_yes_over_the_question_keeps_the_read_back_complete(runner, store, last_fraction, complete):
    store.upsert_customer(session_id="s1", customer_name="Ravi", customer_location="Ameerpet")
    async with Call(says("unused"), runner, store) as call:
        await call.duplex.submit_text_turn(NUMBER)
        await call.until("turn_done")
        # The customer says "yes" while "Is that correct?" plays (or, second case, halfway through the number).
        await call.duplex.handle_barge_in(
            interrupted_turn_id=1, played_indices=[0], last_fraction=last_fraction, reason="browser_vad")
        agent = [m for m in await call.history() if m["role"] == "assistant"][-1]["content"][0]["text"]
        assert ("[interrupted by customer]" not in agent) is complete
        assert (call.transcript()[-1][2] is False) is complete
        if complete:
            assert agent == "Let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?"


async def test_test_drive_result_does_not_repeat_the_confirmed_number(runner, store):
    store.upsert_customer(session_id="s1", customer_name="Ravi", customer_phone=NUMBER, phone_confirmed=True)
    args = {"model_name": "Creta", "preferred_date": "Tomorrow", "preferred_time": "4 PM"}
    for _ in range(2):  # recorded, then the same request again
        result = await runner.execute("request_test_drive", args, "s1")
        assert json.loads(result)["success"] and "1 2 3 4 5" not in result and NUMBER not in result


def slow_answer(text="Sure, which date and time suit you?"):
    async def handler(_system, _messages):
        await asyncio.sleep(0.3)
        yield ClaudeStreamEvent(kind="text", text=text)
        yield ClaudeStreamEvent(
            kind="message_complete", message=FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text=text)]))
    return handler


async def said(call):
    return [m["content"] for m in await call.history() if m["role"] == "user" and isinstance(m["content"], str)]


@pytest.mark.parametrize("heard_at_the_end", ["", "Hmm."])
async def test_a_cough_while_the_answer_is_prepared_does_not_stop_it(runner, store, heard_at_the_end):
    async with Call(slow_answer(), runner, store) as call:
        await call.duplex.submit_text_turn("I need a Creta test drive today.")
        await asyncio.sleep(0.05)
        await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text="hmm what was that"))  # the cough
        await call.duplex._sarvam.push(STTStreamEvent(kind="final", text=heard_at_the_end))
        await call.until("turn_done", turn_id=1)
        assert "turn_cancelled" not in [e["type"] for e in call.events]
        assert len(call.claude.system_prompts_seen) == 1  # the answer was not thrown away and asked for again
        assert await said(call) == ["I need a Creta test drive today."]


async def test_real_words_while_the_answer_is_prepared_join_the_question(runner, store):
    async with Call(slow_answer(), runner, store) as call:
        await call.duplex.submit_text_turn("I need a Creta test drive today.")
        await asyncio.sleep(0.05)
        await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text="at eleven in the morning"))
        await call.duplex._sarvam.push(STTStreamEvent(kind="final", text="At eleven in the morning."))
        await call.until("turn_done", turn_id=3)
        assert await said(call) == ["I need a Creta test drive today. At eleven in the morning."]


async def test_a_question_cut_short_by_a_cough_is_still_answered(runner, store):
    """The question stopped mid-sentence, so the next sound looked like its rest; it was no words at all."""
    async with Call(slow_answer(), runner, store) as call:
        await call.duplex.submit_text_turn("I want to know about the")
        await asyncio.sleep(0.05)
        await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text="hmm"))
        await asyncio.sleep(0.05)
        await call.duplex._sarvam.push(STTStreamEvent(kind="final", text=""))
        await call.until("turn_done", turn_id=3)
        assert await said(call) == ["I want to know about the"]


@pytest.mark.state_note
async def test_claude_is_told_the_number_was_just_confirmed(runner, store):
    """The name is still missing, so Claude writes the reply after "yes": it must not doubt the number."""
    from backend.agent.orchestrator import AgentOrchestrator
    from backend.services.session_manager import InMemorySessionManager
    from backend.tests.test_voice_optimizations import ScriptedStream, _done, _run, _settings, _Text

    def reply(text):
        return [ClaudeStreamEvent(kind="text", text=text), _done([_Text(text=text)], "end_turn")]

    claude = ScriptedStream(_settings(), [reply("May I know your name, please?"), reply("Thank you.")])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    await _run(orch, NUMBER)  # read back by the backend
    await _run(orch, "Yes.")  # recorded by the backend; Claude asks for the missing name
    await _run(orch, "Ravi.")
    notes = [[m["content"] for m in seen if m["role"] == "system"] for seen in claude.seen]
    assert "MOBILE NUMBER: The customer just confirmed" in notes[0][-1]
    assert not any("MOBILE NUMBER:" in n for n in notes[1][len(notes[0]):])  # only on that one turn
    assert store.get_customer("t1").phone_confirmed


def _notes(seen):
    return [m["content"] for m in seen if m["role"] == "system"]


@pytest.mark.state_note
@pytest.mark.parametrize("saved_the_name", [False, True])
async def test_a_name_claude_forgot_to_save_is_saved_on_the_next_turn(runner, store, saved_the_name):
    from backend.agent.orchestrator import AgentOrchestrator
    from backend.services.session_manager import InMemorySessionManager
    from backend.tests.test_voice_optimizations import ScriptedStream, _done, _run, _settings, _Text, _ToolUse

    ask_area = "Thank you, Vivek. Which area or city are you calling from?"
    first = [ClaudeStreamEvent(kind="text", text=ask_area)]
    if saved_the_name:
        first += [ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
                  _done([_Text(text=ask_area), _ToolUse(id="a", name="save_customer_details",
                                                        input={"customer_name": "Vivek"})], "tool_use")]
    else:
        first += [_done([_Text(text=ask_area)], "end_turn")]  # said thank you, saved nothing
    ask_number = "Thank you. May I have your 10-digit mobile number, please?"
    second = [ClaudeStreamEvent(kind="text", text=ask_number), _done([_Text(text=ask_number)], "end_turn")]
    third = [ClaudeStreamEvent(kind="text", text="Okay."), _done([_Text(text="Okay.")], "end_turn")]
    claude = ScriptedStream(_settings(), [first, second, third])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner)
    await _run(orch, "Well, my name is Vivek.")
    await _run(orch, "I'm calling from Hyderabad.")
    await _run(orch, "I'd rather not say my number.")
    required = {"type": "tool", "name": "save_customer_details"}
    noted = [any("NOT SAVED:" in n for n in _notes(seen)) for seen in claude.seen]
    if saved_the_name:
        # Only the area is missing after turn 2: a note at turn 3, nothing forced.
        assert claude.tool_choices == [None, None, None] and noted[-1]
        assert "their area or city is not saved" in _notes(claude.seen[2])[-1]
    else:
        # Turn 2: a note only, so the turn keeps its speed. Turn 3: the name is still missing, so it must be saved.
        assert 'their name is not saved. They answered: "Well, my name is Vivek."' in _notes(claude.seen[1])[-1]
        assert claude.tool_choices == [None, None, required]


def _orch(runner, turns):
    from backend.agent.orchestrator import AgentOrchestrator
    from backend.services.session_manager import InMemorySessionManager
    from backend.tests.test_voice_optimizations import ScriptedStream, _settings

    claude = ScriptedStream(_settings(), turns)
    return AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner), claude


def _says(text):
    from backend.tests.test_voice_optimizations import _done, _Text
    return [ClaudeStreamEvent(kind="text", text=text), _done([_Text(text=text)], "end_turn")]


def _says_and_saves(text, details):
    from backend.tests.test_voice_optimizations import _done, _Text, _ToolUse
    return [ClaudeStreamEvent(kind="text", text=text),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
            _done([_Text(text=text), _ToolUse(id="s", name="save_customer_details", input=details)], "tool_use")]


async def test_yes_after_an_unsaved_corrected_read_back_confirms_it(runner, store):
    """Claude read back the corrected number but did not save it: "yes" confirms what the customer heard."""
    from backend.tests.test_voice_optimizations import _run
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet")
    orch, claude = _orch(runner, [_says("Thank you. Let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?")])
    await _run(orch, "nine eight four eight zero one two three four three")  # read back by the backend (...43)
    await _run(orch, "No, the last digit is not three, it is five.")  # Claude reads back ...45, saves nothing
    events = await _run(orch, "Yes.")
    assert len(claude.seen) == 1  # the "yes" needed no Claude call
    assert events[-1]["reply_text"] == "Thank you, Ravi. How may I assist you today?"
    c = store.get_customer("t1")
    assert (c.customer_phone, c.phone_confirmed) == ("9848012345", True)


async def test_yes_saved_by_claude_is_a_confirmation_not_a_change(runner, store):
    """Claude saved the read-back number with phone_confirmed: no "Okay, I've changed it" loop."""
    from backend.tests.test_voice_optimizations import _run
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet")
    orch, claude = _orch(runner, [
        _says("Thank you. Let me repeat that: 9 8 4 8 0, 1 2 3 4 5. Is that correct?"),
        _says_and_saves("Thank you, Ravi.", {"customer_phone": "9848012345", "phone_confirmed": True}),
        _says("Thank you, Ravi."),
    ])
    await _run(orch, "nine eight four eight zero one two three four three")
    await _run(orch, "No, the last digit is not three, it is five.")
    events = await _run(orch, "Yes, it is correct, and what is the Creta price?")  # goes to Claude
    assert "changed it" not in events[-1]["reply_text"]
    c = store.get_customer("t1")
    assert (c.customer_phone, c.phone_confirmed) == ("9848012345", True)


@pytest.mark.state_note
@pytest.mark.parametrize("first_answer", [
    "I don't want to tell my name.", "Hello.", "Yes.", "Creta.", "నా పేరు చెప్పను.", "नाम नहीं बताऊँगा।",
])
async def test_no_forced_save_when_nothing_was_given(runner, store, first_answer):
    from backend.tests.test_voice_optimizations import _run
    orch, claude = _orch(runner, [_says("Okay. Which area or city are you calling from?"), _says("Thank you.")])
    await _run(orch, first_answer)
    await _run(orch, "Hyderabad.")
    assert claude.tool_choices == [None, None]
    assert not any("NOT SAVED:" in n for seen in claude.seen for n in _notes(seen))


@pytest.mark.state_note
async def test_name_check_never_runs_while_a_number_waits_for_yes(runner, store):
    from backend.tests.test_voice_optimizations import _run
    store.upsert_customer(session_id="t1", customer_location="Ameerpet")  # name missing
    orch, claude = _orch(runner, [_says("May I have your 10-digit mobile number, please?"),
                                  _says("Sure. Which model?")])
    await _run(orch, "My name is Vivek and I want a test drive.")  # Claude moves on, name not saved
    await _run(orch, "nine eight four eight zero one two three four five")  # backend read-back: no Claude call
    await _run(orch, "Yes, and which models do you have?")  # number pending: no forced save here
    assert claude.tool_choices == [None, None]


@pytest.mark.state_note
async def test_a_claimed_save_in_telugu_is_still_noticed(runner, store):
    """Claude said "I've noted your name" without saving it; the note quotes the name, not the area."""
    from backend.tests.test_voice_optimizations import _run
    orch, claude = _orch(runner, [
        _says("సరే రవి గారు, మీ పేరు నమోదు చేశాను. మీరు ఏ ప్రాంతం లేదా నగరం నుండి కాల్ చేస్తున్నారు?"),
        _says("ధన్యవాదాలు."),
    ])
    await _run(orch, "నా పేరు రవి.")
    await _run(orch, "అమీర్‌పేట్.")
    assert 'their name is not saved. They answered: "నా పేరు రవి."' in _notes(claude.seen[1])[-1]


@pytest.mark.state_note
async def test_a_city_missed_before_the_number_is_saved_after_it(runner, store):
    from backend.tests.test_voice_optimizations import _run
    store.upsert_customer(session_id="t1", customer_name="Ravi")
    orch, claude = _orch(runner, [
        _says("Thank you, Ravi. Which area or city are you calling from?"),
        _says("Thank you. May I have your 10-digit mobile number, please?"),
        _says("Thank you. How may I assist you today?"),
    ])
    await _run(orch, "Ravi.")
    await _run(orch, "Ameerpet.")  # the area, not saved
    await _run(orch, "nine eight four eight zero one two three four five")  # backend
    await _run(orch, "Yes.")  # recorded by the backend; the area is still missing, so Claude continues
    assert 'their area or city is not saved. They answered: "Ameerpet."' in _notes(claude.seen[-1])[-1]
    assert claude.tool_choices[-1] == {"type": "tool", "name": "save_customer_details"}  # noticed late: forced
    assert store.get_customer("t1").phone_confirmed


@pytest.mark.state_note
async def test_a_real_name_after_a_car_name_is_still_noticed(runner, store):
    from backend.tests.test_voice_optimizations import _run
    orch, claude = _orch(runner, [
        _says("Creta is a great choice. May I know your name, please?"),
        _says("Thank you, Kiran. Which area or city are you calling from?"),  # forgot to save
        _says("Thank you."),
    ])
    await _run(orch, "Creta.")
    await _run(orch, "My name is Kiran.")
    await _run(orch, "Hyderabad.")
    assert not any("NOT SAVED:" in n for n in _notes(claude.seen[1]))
    assert 'their name is not saved. They answered: "My name is Kiran."' in _notes(claude.seen[2])[-1]
