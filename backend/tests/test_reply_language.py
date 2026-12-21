"""The agent answers in the language the customer just spoke, not the one it used before."""

import pytest

from backend.agent.language import customer_language, is_english_aside, script_language, spoken_car_names
from backend.agent.orchestrator import _META_PATTERN, _SAVE_TALK_PATTERN, AgentOrchestrator
from backend.integrations.claude_client import ClaudeStreamEvent
from backend.services.session_manager import InMemorySessionManager
from backend.tests.test_voice_optimizations import ScriptedStream, _done, _run, _settings, _Text, _ToolUse, runner, store  # noqa: F401

TELUGU = "నాకు ఈ క్రెటా గురించి చెప్పు."
HINDI = "मैं मुंबई से बात कर रहा हूँ।"


@pytest.mark.parametrize("text, previous, expected", [
    (TELUGU, "hi", "te"),
    (HINDI, "te", "hi"),
    ("ఎక్స్టర్.", "hi", "te"),
    ("What is the price of the Creta?", "te", "en"),
    ("Yes.", "te", "te"),
    ("9848012345", "te", "te"),
    ("nine eight four eight zero one two three four five", "hi", "hi"),
    ("Yes.", None, "en"),
    ("9848012345", None, None),
])
def test_customer_language(text, previous, expected):
    assert customer_language(text, previous) == expected


def test_voice_language_follows_the_written_script():
    assert script_language("క్రెటా ధర 12.74 లక్షలు, petrol manual.") == "te"
    assert script_language("9 8 4 8 0, 1 2 3 4 5.") is None


@pytest.mark.state_note
async def test_reminder_on_each_switch_and_none_in_an_english_call(runner):
    def reply(text):
        return [ClaudeStreamEvent(kind="text", text=text), _done([_Text(text=text)], "end_turn")]

    said = ["Hello there, good morning.", HINDI, TELUGU, "Yes.", "What is the price of the Creta?", "And the Exter price?"]
    claude = ScriptedStream(_settings(), [reply("Okay.") for _ in said])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    for text in said:
        await _run(orch, text)
    session, _ = await sessions.get_or_create_session("t1")

    notes, current = [], None
    for m in session.messages:
        if m["role"] == "user" and isinstance(m["content"], str):
            current = ""
            notes.append(current)
        elif m["role"] == "system" and "REPLY LANGUAGE: " in m["content"]:
            notes[-1] = m["content"].split("REPLY LANGUAGE: ")[1].split()[0].strip(".")
    assert notes == ["", "Hindi", "Telugu", "Telugu", "English", ""]
    # The reminders do not cause an unchanged conversation state to be sent again.
    states = [m["content"].split("\nGREETING: ")[0] for m in session.messages
              if m["role"] == "system" and m["content"].startswith("CONVERSATION STATE")]
    assert len(states) == len(set(states)) == 2  # at the start, and when the Creta came into focus


def test_notes_to_self_and_save_talk_are_not_spoken():
    for note in ["Customer switched to Hindi.", "Reply in Hindi, save location.",
                 "Actually, let me correct that: I'll stay simple and ask for your area next."]:
        assert _META_PATTERN.search(note), note
    for talk in ["మీ పేరు సేవ్ చేసుకున్నాను.", "मुंबई नोट कर लिया है।"]:
        assert _SAVE_TALK_PATTERN.search(talk), talk
    for spoken in ["మీ టెస్ట్ డ్రైవ్ రిక్వెస్ట్ నోట్ చేసుకున్నాను.", "हमारी सेवा में आपका स्वागत है।"]:
        assert not _SAVE_TALK_PATTERN.search(spoken) and not _META_PATTERN.search(spoken), spoken


async def test_claude_receives_telugu_and_hindi_digits_as_english_digits(runner):
    claude = ScriptedStream(_settings(), [[ClaudeStreamEvent(kind="text", text="Sure."), _done([_Text(text="Sure.")], "end_turn")]])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(), tool_runner=runner)
    await _run(orch, "ధర ౬౫౦౦౦౦ లేదా १२३४५?")
    assert claude.seen[0][0]["content"] == "ధర 650000 లేదా 12345?"


def test_only_english_statements_in_a_telugu_or_hindi_reply_are_asides():
    for note in ["I'll read the number back before I confirm it.", "The number has only 9 digits, so I need all 10."]:
        assert is_english_aside(note, "te") and is_english_aside(note, "hi") and not is_english_aside(note, "en")
    for kept in ["రవి గారు, మీ నంబర్ ఇది.", "Bharath Hyundai Motors.", "Which area or city are you calling from?",
                 "Let me repeat that: 9 8 4 8 0, 1 2 3 4 5.", "Creta లో petrol, diesel and automatic options ఉన్నాయి."]:
        assert not is_english_aside(kept, "te"), kept


@pytest.mark.parametrize("reply, spoken", [
    ("I'll read the number back before I confirm it. క్రెటా మిడ్-సైజ్ SUV, రవి గారు.", "క్రెటా మిడ్-సైజ్ SUV, రవి గారు."),
    ("The Creta is our mid size SUV.", "The Creta is our mid size SUV."),  # wrong language, but never silence
    ("క్రెటా మిడ్-సైజ్ SUV, రవి గారు. A sales executive will confirm the exact price.",  # meant for the customer
     "క్రెటా మిడ్-సైజ్ SUV, రవి గారు. A sales executive will confirm the exact price."),
])
async def test_english_aside_is_not_spoken_and_leaves_history(runner, reply, spoken):
    claude = ScriptedStream(_settings(), [[ClaudeStreamEvent(kind="text", text=reply), _done([_Text(text=reply)], "end_turn")]])
    sessions = InMemorySessionManager()
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=sessions, tool_runner=runner)
    assert (await _run(orch, "క్రెటా గురించి చెప్పండి."))[-1]["reply_text"] == spoken
    assert (await sessions.get_or_create_session("t1"))[0].messages[-1]["content"][0]["text"] == spoken


@pytest.mark.parametrize("language, text, spoken", [
    ("te", "ఐ20 లో i20 N Line కూడా ఉంది.", "ఐ ట్వంటీ లో ఐ ట్వంటీ N Line కూడా ఉంది."),
    ("te", "Grand i10 Nios, IONIQ 5.", "Grand ఐ టెన్ Nios, అయోనిక్ ఫైవ్."),
    ("te-IN", "ఐ-20లో", "ఐ ట్వంటీలో"),
    ("hi", "i20 और आई 10", "आई ट्वेंटी और आई टेन"),
    ("en", "The i20 is a hatchback.", "The i20 is a hatchback."),
    # Prices, counts and phone numbers are untouched.
    ("te", "ధర 20 లక్షలు, 10 వేరియంట్లు, 9 8 4 8 0, 1 2 3 4 5.", "ధర 20 లక్షలు, 10 వేరియంట్లు, 9 8 4 8 0, 1 2 3 4 5."),
    ("te", "ఐ 2000", "ఐ 2000"),
])
def test_car_numbers_are_spoken_in_english(language, text, spoken):
    assert spoken_car_names(text, language) == spoken


@pytest.mark.parametrize("said, lead_in, language, heard", [
    ("అవును, ఇది సరైనదే, టెస్ట్ డ్రైవ్ బుక్ చేయండి.", "ధన్యవాదాలు. Now I'll note your request for tomorrow at 3:00 PM.", "Telugu", "ధన్యవాదాలు."),
    ("हाँ, यह सही है, टेस्ट ड्राइव बुक कीजिए।", "Now I'll note your request.", "Hindi", ""),
    ("Yes, that is correct, please book it.", "Thank you, Ravi.", None, "Thank you, Ravi."),
])
async def test_reply_keeps_its_language_after_tools(runner, store, said, lead_in, language, heard):
    """The reminder goes with the tool results: no extra Claude call, and nothing added in an English call."""
    store.upsert_customer(session_id="t1", customer_name="Ravi", customer_location="Ameerpet", customer_phone="9848012345")
    end = "Done."
    claude = ScriptedStream(_settings(), [
        [ClaudeStreamEvent(kind="text", text=lead_in),
         ClaudeStreamEvent(kind="tool_use_start", tool_name="save_customer_details"),
         _done([_Text(text=lead_in),
                _ToolUse(id="a", name="save_customer_details", input={"phone_confirmed": True}),
                _ToolUse(id="b", name="request_test_drive",
                         input={"model_name": "i20", "preferred_date": "Tomorrow", "preferred_time": "3:00 PM"})], "tool_use")],
        [ClaudeStreamEvent(kind="text", text=end), _done([_Text(text=end)], "end_turn")],
    ])
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(), tool_runner=runner)
    events = await _run(orch, said)
    assert events[-1]["reply_text"] == f"{heard} {end}".strip()
    assert len(claude.seen) == 2 and len(store.list_test_drive_requests()) == 1
    results = claude.seen[1][-1]["content"]
    assert [b["type"] for b in results[:2]] == ["tool_result", "tool_result"]
    reminders = [b["text"] for b in results if b.get("text", "").startswith("REPLY LANGUAGE: ")]
    assert [r.split()[2] for r in reminders] == ([language] if language else [])


@pytest.mark.parametrize("text, previous, expected", [
    ("Naaku i20 gurinchi cheppagalugutara?", "en", "te"), ("Naaku Telugulo cheppandi.", None, "te"),
    ("Creta dhara entha?", "en", "te"), ("Okka nimisham agandi.", "en", "te"), ("Avunu, idi sarainade.", None, "te"),
    ("Mujhe Hindi mein bataiye.", "en", "hi"), ("Creta ki price kya hai?", "te", "hi"),
    # English, with Indian names and places, stays English.
    ("Can you tell me about the i20, please?", None, "en"), ("I am calling from Hyderabad.", None, "en"),
    ("My name is Vivek Rao.", None, "en"), ("What is the main difference?", None, "en"),
    ("Book a Creta test drive tomorrow at 3 PM.", None, "en"), ("I'm Naga from Dilsukhnagar, near Ameerpet.", None, "en"),
    ("Yes.", None, "en"), ("Uday.", None, "en"), ("Haan.", "en", "en"), ("Avunu.", "te", "te"),
    ("O nine eight four eight zero one two three four five.", None, "en"),
])
def test_telugu_and_hindi_in_english_letters(text, previous, expected):
    assert customer_language(text, previous) == expected


def test_the_reminder_forbids_english_letters_only_when_the_customer_used_them():
    from backend.agent.language import reply_language_note
    assert "తెలుగు లిపిలోనే" in reply_language_note("te", "Creta dhara entha?")
    assert "లిపిలోనే" not in reply_language_note("te", "క్రెటా ధర ఎంత?") and reply_language_note("en", "Hi") == "English."


@pytest.mark.parametrize("text, expected", [
    # What speech recognition really wrote for spoken Telugu and Hindi.
    ("Itnalaku Creta gurinchi cheptava?", "te"), ("Venue dhara entha untundi?", "te"), ("Mileage entostundi?", "te"),
    ("Idi automatic-lo undaa?", "te"), ("Gurinchi choppu.", "te"), ("E car manchidi ma familyki?", "te"),
    ("Konchem nemmadiga cheppu.", "te"), ("Diesel-lo ememi unnaayi?", "te"),
    ("Ismein automatic milega?", "hi"), ("Nahi, maine Exter poocha tha.", "hi"), ("Thoda dheere boliye.", "hi"),
])
def test_real_transcripts_in_english_letters(text, expected):
    assert customer_language(text, "en") == expected and customer_language(text, None) == expected


def test_the_language_follows_every_message():
    """The previous language is context for unclear messages, never a lock."""
    call = [
        ("What is the price of the Creta?", "en"), ("Naaku Creta gurinchi cheptava?", "te"), ("Yes.", "te"),
        ("What is the mileage?", "en"), ("Diesel automatic?", "en"), ("వెన్యూ ధర ఎంత?", "te"), ("Okay, thank you.", "te"),
        ("9848012345", "te"), ("Tell me more.", "en"), ("Mujhe Venue ke baare mein batao.", "hi"), ("Exter.", "hi"),
        ("Venue automatic price ఎంత?", "te"), ("No, thank you.", "te"), ("How much is it?", "en"), ("Okay.", "en"),
        ("nine eight four eight zero one two three four five", "en"), ("వద్దు", "te"), ("I want a test drive.", "en"),
    ]
    language = None
    for text, expected in call:
        language = customer_language(text, language)
        assert language == expected, text


@pytest.mark.parametrize("sentence, note", [
    ("I need to save the confirmed number first, then get the Creta details.", True),
    ("REPLY LANGUAGE: Telugu (తెలుగు), in Telugu script.", True), ("I'll mark the number as confirmed.", True),
    ("Our sales executive will call you shortly on the number you gave.", False), ("The Creta is a mid-size SUV.", False),
])
def test_notes_about_the_number_or_the_language_are_never_spoken(sentence, note):
    assert bool(_META_PATTERN.search(sentence)) is note


@pytest.mark.state_note
async def test_claude_sees_which_language_the_english_letters_spell(runner):
    said = ["Naaku Creta gurinchi cheptava?", "Okay.", "What is the price?", "వెన్యూ ధర ఎంత?"]
    turn = [ClaudeStreamEvent(kind="text", text="సరే."), _done([_Text(text="సరే.")], "end_turn")]
    claude = ScriptedStream(_settings(), [turn] * len(said))
    transcript = []
    orch = AgentOrchestrator(settings=_settings(), claude_client=claude, session_manager=InMemorySessionManager(),
                             tool_runner=runner, transcript_sink=lambda s, customer, *rest: transcript.append(customer))
    for text in said:
        await _run(orch, text)
    seen = [[m["content"] for m in s if m["role"] == "user" and isinstance(m["content"], str)][-1] for s in claude.seen]
    assert seen == ["(తెలుగులో) " + said[0], "(తెలుగులో) Okay.", said[2], said[3]]
    assert transcript == said


@pytest.mark.parametrize("text, previous, expected", [
    ("Please explain it in Hindi.", "te", "hi"), ("Can you speak in Telugu please?", "en", "te"), ("Do you speak Telugu?", "en", "te"),
    ("Talk to me in Hindi.", "en", "hi"), ("Telugu please.", "en", "te"), ("Hindi.", "en", "hi"), ("Please tell me in English.", "te", "en"),
    ("No, English please.", "te", "en"), ("Sorry, can you repeat that in Telugu?", "en", "te"),
    ("నాకు తెలుగులో చెప్పండి.", "en", "te"), ("ఇంగ్లీష్‌లో చెప్పండి.", "te", "en"), ("హిందీలో మాట్లాడండి", "te", "hi"),
    ("Naaku Telugulo cheppandi.", "en", "te"), ("English lo cheppandi.", "te", "en"), ("Hindi mein bataiye.", "te", "hi"),
    ("मुझे अंग्रेज़ी में बताइए।", "hi", "en"), ("Don't speak in English, speak in Telugu.", "en", "te"),
    ("Not in Hindi, tell me in English.", "hi", "en"), ("తెలుగులో చెప్పు, హిందీలో కాదు.", "hi", "te"),
    ("Hindi mein nahi, English mein boliye.", "hi", "en"),
    # No wish to switch.
    ("Do you have a Telugu speaking executive?", "en", "en"), ("Can you send the brochure in Hindi?", "en", "en"),
    ("I don't speak Hindi.", "en", "en"), ("I don't understand Telugu.", "en", "en"), ("Is the manual in Telugu?", "en", "en"),
    ("What is the price of the Creta?", "te", "en"), ("My name is Hindi Prasad.", None, "en"),
])
def test_a_language_asked_for_by_name(text, previous, expected):
    assert customer_language(text, previous) == expected


def test_an_asked_language_stays_for_unclear_messages_only():
    language = customer_language("Please explain it in Hindi.", "en")
    assert [language := customer_language(t, language) for t in ("Okay.", "Venue?", "What is the mileage?")] == ["hi", "hi", "en"]
