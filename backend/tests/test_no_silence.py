"""A caller always hears something, whichever provider fails or hangs."""

import asyncio
import base64

import pytest

from backend.integrations.cartesia_client import TTSServiceError
from backend.integrations.claude_client import ClaudeStreamEvent, LLMServiceError
from backend.services import realtime_session
from backend.services.spoken_fallbacks import PHRASES, SpokenFallbacks
from backend.tests.test_interruptions import REPLY, Call, says
from backend.tests.test_realtime_duplex import FakeStreamingTTS
from backend.tests.test_voice_optimizations import runner, store  # noqa: F401


class Recorded:
    """Stands in for SpokenFallbacks: the audio says which phrase it is."""

    async def get(self, kind, language):
        text = PHRASES[kind][language or "en"]
        return text, (f"{kind}:{language or 'en'}!".encode().ljust(12), 8000)


def make_call(handler, runner, store, tts=None, **limits):
    call = Call(handler, runner, store)
    call.duplex._fallbacks = Recorded()
    call.duplex._settings = call.settings.model_copy(update={"turn_notice_ms": 0, "turn_timeout_ms": 1000} | limits)
    if tts is not None:
        call.duplex._tts = tts
    return call


def heard(call, kind="audio"):
    return [base64.b64decode(e["pcm_b64"]).decode("latin1").strip() for e in call.events if e["type"] == kind]


async def failing(_system, _messages):
    raise LLMServiceError("Unable to reach Claude API right now.")
    yield  # noqa: unreachable - makes this an async generator


async def hanging(_system, _messages):
    await asyncio.sleep(60)
    yield


@pytest.mark.parametrize("handler", [failing, hanging])
@pytest.mark.parametrize("said, language", [
    ("What is the price of the Creta?", "en"), ("క్రెటా ధర ఎంత?", "te"), ("क्रेटा की कीमत क्या है?", "hi"),
])
async def test_claude_failure_is_spoken_in_the_callers_language(runner, store, handler, said, language):
    async with make_call(handler, runner, store, turn_timeout_ms=150) as call:
        await call.duplex.submit_text_turn(said)
        await call.until("turn_done")
        assert heard(call) == [f"retry:{language}!"]
        assert await call.history() == []  # nothing half-finished is left for the next turn
        call.claude._handler = says(REPLY)
        await call.duplex.submit_text_turn("Tell me about the Creta please.")
        await call.until("turn_done", turn_id=2)
        assert call.events[-1]["ok"] and (await call.history())[-1]["role"] == "assistant"


async def test_reply_that_stops_half_way_ends_with_the_apology(runner, store):
    async def stalls(_system, messages):
        yield ClaudeStreamEvent(kind="text", text="The Creta starts at 12.74 lakh on-road. It comes ")
        await asyncio.sleep(60)

    async with make_call(stalls, runner, store, turn_timeout_ms=200) as call:
        await call.duplex.submit_text_turn("What is the price of the Creta?")  # looked up first, so spoken live
        await call.until("turn_done")
        assert len(heard(call)) == 2 and heard(call)[-1] == "retry:en!"


async def test_slow_reply_is_announced_once_and_still_given(runner, store):
    async def slow(system, messages):
        await asyncio.sleep(0.3)
        async for event in says(REPLY)(system, messages):
            yield event

    async with make_call(slow, runner, store, turn_notice_ms=100) as call:
        await call.duplex.submit_text_turn("Tell me about the Creta.")
        await call.until("turn_done")
        assert heard(call, "notice") == ["wait:en!"] and len(heard(call)) == 3
        assert not any(e["type"] == "error" for e in call.events)


async def test_normal_reply_has_no_notice_or_apology(runner, store):
    async with make_call(says(REPLY), runner, store, turn_notice_ms=300) as call:
        await call.duplex.submit_text_turn("Tell me about the Creta.")
        await call.until("turn_done")
        await asyncio.sleep(0.35)
        assert heard(call, "notice") == [] and len(heard(call)) == 3


@pytest.mark.parametrize("hangs", [False, True])
async def test_lost_voice_is_replaced_by_the_recording_and_the_reply_forgotten(runner, store, hangs, monkeypatch):
    monkeypatch.setattr(realtime_session, "_TTS_STALL_S", 0.05)

    class Down(FakeStreamingTTS):
        async def stream_synthesize(self, text, **kwargs):
            if hangs:
                await asyncio.sleep(60)
            raise TTSServiceError("quota")
            yield

    call = make_call(says(REPLY), runner, store)
    call.duplex._tts = Down(call.settings)
    async with call:
        await call.duplex.submit_text_turn("Tell me about the Creta.")
        await call.until("turn_done")
        assert heard(call) == ["retry:en!"]
        assert await call.history() == [] and call.transcript() == []


async def test_recordings_play_while_the_speech_provider_is_down(tmp_path, monkeypatch):
    from backend.tests.test_realtime_duplex import FakeGreetingAudio, make_duplex_settings

    class Provider:
        calls, down = [], False

        async def synthesize(self, text, language):
            if self.down:
                raise TTSServiceError("quota")
            self.calls.append((text, language))
            return type("R", (), {"audio_bytes": await FakeGreetingAudio().get_audio()})()

    monkeypatch.setattr("backend.services.ack_audio.DEFAULT_CACHE_DIR", tmp_path)
    settings, provider = make_duplex_settings(), Provider()

    def fallbacks():
        made = SpokenFallbacks(settings, provider)
        for cache in made._caches.values():
            cache._cache_dir = tmp_path
        return made

    await fallbacks().prewarm()
    assert sorted(provider.calls) == sorted((t, lang) for texts in PHRASES.values() for lang, t in texts.items())
    provider.down = True
    text, audio = await fallbacks().get("retry", "te")  # a new process reads them from disk
    assert text == PHRASES["retry"]["te"] and audio[1] == 8000


@pytest.mark.parametrize("said, phrase", [
    ("Creta ధర ఎంత?", "check:te!"), ("Creta की कीमत क्या है?", "check:hi!"), ("What is the price of the Creta?", None),
])
async def test_let_me_check_is_said_in_the_callers_language(runner, store, said, phrase):
    async def slow(system, messages):
        await asyncio.sleep(0.3)
        async for event in says("The Creta is a mid size SUV.")(system, messages):
            yield event

    async with make_call(slow, runner, store, duplex_ack_delay_ms=50) as call:
        await call.duplex.submit_text_turn(said)  # the price is looked up first
        await call.until("turn_done")
        assert heard(call, "notice") == ([phrase] if phrase else [])
        assert sum(e["type"] == "ack" for e in call.events) == (0 if phrase else 1)
