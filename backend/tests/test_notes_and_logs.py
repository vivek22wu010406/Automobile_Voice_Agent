"""Claude's notes are never spoken, empty results verify nothing, and logs hide customer details."""

import logging

import pytest

from backend.agent.orchestrator import AgentOrchestrator, _is_note, _lookup_succeeded
from backend.config.logging_utils import mask_sensitive_text, sanitize_for_log
from backend.integrations.claude_client import ClaudeStreamEvent
from backend.services.session_manager import InMemorySessionManager
from backend.tests.test_voice_optimizations import (  # noqa: F401
    ScriptedStream, _done, _run, _settings, _Text, _ToolUse, runner, store,
)

NOTE = "The customer asked in Hindi-style wording but the system asks for Telugu."
FACT = "The Creta is a mid-size SUV."


def says(text):
    return [ClaudeStreamEvent(kind="text", text=text), _done([_Text(text=text)], "end_turn")]


LOOKUP = [ClaudeStreamEvent(kind="tool_use_start", tool_name="get_vehicle_price"),
          _done([_ToolUse(id="a", name="get_vehicle_price", input={"model_name": "Creta"})], "tool_use")]


async def reply_to(runner, said, turns):
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=ScriptedStream(_settings(), turns),
                             session_manager=sessions, tool_runner=runner)
    text = (await _run(orch, said))[-1]["reply_text"]
    history = (await sessions.get_or_create_session("t1"))[0].messages[-1]["content"]
    return text, " ".join(b["text"] for b in history)


@pytest.mark.parametrize("turns", [[LOOKUP, says(f"{NOTE} {FACT}")], [says(f"{NOTE} {FACT}")]])
async def test_a_note_is_not_spoken_before_or_after_a_lookup(runner, turns):
    assert await reply_to(runner, "Tell me something nice.", turns) == (FACT, FACT)


@pytest.mark.parametrize("said, reply, spoken", [
    ("నాకు క్రెటా గురించి చెప్పండి", "I'll read the number back before I confirm it.", "క్షమించండి, దయచేసి మళ్ళీ చెప్పగలరా?"),
    ("मुझे क्रेटा के बारे में बताइए", NOTE, "माफ़ कीजिए, क्या आप कृपया दोबारा कह सकते हैं?"),
    ("Tell me something nice.", NOTE, "I apologize, I could not generate a response just now. Could you please repeat that?"),
    # Still sensible for the customer, so better than silence.
    ("Hello there my friend", "I have noted your name.", "I have noted your name."),
    ("ధన్యవాదాలు", "You are welcome, have a great day ahead.", "You are welcome, have a great day ahead."),
])
async def test_the_backup_reply_never_speaks_a_rejected_note(runner, said, reply, spoken):
    assert await reply_to(runner, said, [says(reply)]) == (spoken, spoken)


@pytest.mark.parametrize("sentence, note", [
    ("The customer wants a test drive.", True), ("The system shows the name is still missing.", True),
    ("I should call request_test_drive now.", True),
    ("Our customer care team will help you.", False), ("The customer care team is open today.", False),
    ("The infotainment system has a 10-inch screen.", False), ("I need to confirm your mobile number first.", False),
    ("Our sales executive will call you shortly on the number you gave.", False),
])
def test_what_is_a_note(sentence, note):
    assert _is_note(sentence) is note


@pytest.mark.parametrize("content, ok", [
    ("{}", False), ("", False), (None, False), ("[]", False), ("null", False), ("not json", False),
    ('{"found": false}', False), ('{"success": false}', False), ('{"error": "x"}', False),
    ('{"found": true}', True), ('{"success": true}', True), ('{"price": 1}', True),
])
def test_an_empty_result_is_no_success(content, ok):
    assert _lookup_succeeded({"content": content}) is ok


async def test_a_rejected_number_is_not_written_to_the_log(runner, caplog):
    with caplog.at_level(logging.INFO):
        await runner.execute("save_customer_details", {"customer_phone": "984801234", "customer_name": "Asha Rao"}, "t1")
    assert "984801234" not in caplog.text and "Asha" not in caplog.text and "customer_phone" in caplog.text


@pytest.mark.parametrize("text, hidden", [
    ("Let me repeat that: 9 8 4 8 0, 1 2 3 4 5.", "9 8 4"), ("nine eight four eight zero one two three four five", "nine eight"),
    ("తొమ్మిది ఎనిమిది నాలుగు ఎనిమిది సున్నా ఒకటి రెండు", "తొమ్మిది ఎనిమిది"), ("My number is 9848012345", "9848012345"),
])
def test_numbers_are_hidden_however_they_are_said(text, hidden):
    assert hidden not in mask_sensitive_text(text)


def test_prices_and_ordinary_text_stay_readable_in_the_log():
    text = "12.74 lakh to 24.38 lakh, 5 seats, 22 December at 3 PM, two or three days"
    assert mask_sensitive_text(text) == text
    assert sanitize_for_log({"customer_name": "Vivek", "model_name": "Creta"}) == {"customer_name": "V***", "model_name": "Creta"}
