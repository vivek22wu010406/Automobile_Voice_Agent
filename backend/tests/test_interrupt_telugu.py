"""Short Telugu and Hindi interruptions stop the agent; its own voice and stray sounds do not."""

import asyncio

import pytest

from backend.integrations.sarvam_client import STTStreamEvent
from backend.services.echo_guard import is_echo
from backend.services.realtime_session import _is_substantive_interruption
from backend.tests.test_office_noise import answered, final, kinds
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401

REPLY = ("i20 హ్యాచ్‌బ్యాక్ కారు. మాన్యువల్ పెట్రోల్ వేరియంట్లు సుమారు 6.63 లక్షల నుంచి 10.59 లక్షల వరకు ఉన్నాయి. "
         "ఖచ్చితమైన ధరను మా సేల్స్ ఎగ్జిక్యూటివ్ నిర్ధారిస్తారు.")


@pytest.mark.parametrize("text, stops", [
    ("తెలుగులో చెప్పండి", True), ("ధర చెప్పండి.", True), ("Naku Telugu", True), ("Okka nimisham", True), ("Agandi.", True),
    ("ఆగండి", True), ("मुझे बताइए", True), ("Mujhe Hindi", True), ("Stop, please", True), ("Tell me about the", True),
    ("Exter.", False), ("Nandi.", False), ("ఎక్స్టర్.", False), ("The car", False), ("hmm", False), ("Okani", False),
])
def test_what_counts_as_an_interruption(text, stops):
    assert _is_substantive_interruption(text, 3) is stops


@pytest.mark.parametrize("heard, echo", [
    ("మాన్యువల్ పెట్రోల్ వేరియంట్లు సుమారు", True), ("manual petrol variantlu sumaru", True), ("maa sales executive", True),
    ("నాకు తెలుగులో చెప్పండి", False), ("Naku Telugulo cheppandi", False), ("diesel lo undha", False), ("stop", False),
    ("What about the Creta?", False), ("ఆగండి", False), ("book a test drive tomorrow", False), ("", False),
])
def test_the_agents_own_voice_is_recognised(heard, echo):
    assert is_echo(heard, REPLY) is echo


@pytest.mark.parametrize("said", ["తెలుగులో చెప్పండి", "Naku Telugulo cheppandi"])
async def test_two_telugu_words_stop_the_answer(runner, store, said):
    call = await answered(runner, store)
    await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text=said))
    await asyncio.sleep(0.02)
    assert kinds(call).count("barge_in_confirmed") == 1
    await call.duplex.close()


def test_a_wish_that_shares_words_with_the_answer_is_no_echo():
    assert not is_echo("I want a test drive", "Would you like to know more about a variant or request a test drive?")


async def test_the_agents_echo_does_not_stop_it(runner, store):
    call = await answered(runner, store)  # it is saying "The Creta is a mid size SUV. It comes in petrol and diesel. ..."
    await call.duplex._sarvam.push(STTStreamEvent(kind="partial", text="it comes in petrol"))
    await final(call, "It comes in petrol and diesel.")
    assert "barge_in_confirmed" not in kinds(call) and kinds(call)[-2:] == ["playback_resume", "stt_ignored"]
    assert kinds(call).count("turn_started") == 1
    await call.duplex.close()


async def test_a_short_answer_after_the_agent_finished_is_a_turn(runner, store):
    """The customer began just before the last word: the page reports the end, so "Diesel." is answered."""
    call = await answered(runner, store)
    call.duplex.playback_done(1)
    await final(call, "Diesel.")
    assert kinds(call).count("turn_started") == 2
    await call.duplex.close()
