"""Sounds around the customer must neither stop the agent nor become words the customer never said."""

import asyncio

import pytest

from backend.agent.vocabulary import TranscriptNormalizer
from backend.config.settings import Settings
from backend.integrations.sarvam_client import STTStreamEvent
from backend.main import create_app
from backend.services.realtime_session import _is_fragment, _is_substantive_interruption
from backend.tests.test_interruptions import REPLY, Call, says
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401


def kinds(call):
    return [e["type"] for e in call.events]


async def final(call, text):
    await call.duplex._sarvam.push(STTStreamEvent(kind="final", text=text))
    await asyncio.sleep(0.12)


async def answered(runner, store, tts_delay=0.01, until="turn_done"):
    call = await Call(says(REPLY), runner, store, tts_delay).__aenter__()
    await call.duplex.submit_text_turn("Tell me about the Venue.")
    await call.until(until)
    call.duplex.suspect_barge_in(1)
    return call


def test_no_word_list_is_sent_to_speech_recognition_by_default():
    app = create_app(settings=Settings(SARVAM_API_KEY="t", ACK_PREWARM_ON_STARTUP=False))
    assert app.state.sarvam_client._keyterms == () and "Exter" in app.state.sarvam_client._context_prompt
    assert TranscriptNormalizer().normalize("I'm calling from a marepet.")[0] == "I'm calling from Ameerpet."


@pytest.mark.parametrize("heard", ["Exter.", "Nandi.", "The", ".", "ఎక్స్టర్."])
async def test_a_sound_during_the_answer_lets_it_carry_on(runner, store, heard):
    call = await answered(runner, store)
    await final(call, heard)
    assert kinds(call)[-2:] == ["playback_resume", "stt_ignored"]
    assert sum(k == "turn_started" for k in kinds(call)) == 1
    assert call.transcript()[-1][2] is False  # not marked as interrupted
    # A one-word answer afterwards is a normal turn again.
    await final(call, "Vivek.")
    assert sum(k == "turn_started" for k in kinds(call)) == 2
    await call.duplex.close()


@pytest.mark.parametrize("until", ["turn_done", "audio"])
@pytest.mark.parametrize("said", ["Stop.", "ఆగండి.", "What about the diesel one?"])
async def test_real_words_stop_the_answer_and_only_the_heard_part_is_kept(runner, store, until, said):
    call = await answered(runner, store, tts_delay=0.15, until=until)
    await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text=said))
    await asyncio.sleep(0.02)
    assert kinds(call).count("barge_in_confirmed") == 1 and "turn_cancelled" not in kinds(call)
    await call.duplex._sarvam.push(STTStreamEvent(kind="final", text=said))
    await asyncio.sleep(0.08)  # the page's report arrives after the words: the new turn waits for it
    assert kinds(call).count("turn_started") == 1
    await call.duplex.handle_barge_in(interrupted_turn_id=1, played_indices=[0], reason="browser_vad")
    await asyncio.sleep(0.1)
    assert kinds(call).count("turn_started") == 2
    assert call.transcript()[1] == ("agent", "The Creta is a mid size SUV.", True)
    await call.duplex.close()


async def test_real_words_are_answered_even_if_the_page_never_reports(runner, store):
    call = await answered(runner, store)
    await final(call, "What about the diesel one?")
    await asyncio.sleep(0.6)
    assert kinds(call).count("turn_started") == 2
    await call.duplex.close()


@pytest.mark.parametrize("text, noise", [
    ("I", True), (".", True), ("ఈ.", True), ("That's.", True), ("The,", True),
    ("Yes.", False), ("Vivek.", False), ("Creta.", False), ("3 4.", False), ("No.", False), ("ఆగు", False),
])
async def test_lone_syllables_are_not_answered_while_idle(runner, store, text, noise):
    assert _is_fragment(text) is noise
    async with Call(says(REPLY), runner, store) as call:
        await final(call, text)
        await asyncio.sleep(0.1)  # "No" may be the start of a longer sentence, so it is given more time
        assert ("turn_started" in kinds(call)) is not noise


def test_telugu_and_hindi_words_are_counted_whole():
    assert not _is_substantive_interruption("ఎక్స్టర్", 3) and _is_substantive_interruption("ఆగు", 3)
    assert _is_substantive_interruption("క్రెటా ధర ఎంత?", 3) and _is_substantive_interruption("रुको", 3)
