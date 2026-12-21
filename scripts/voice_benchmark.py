"""End-to-end spoken-audio benchmark for the full-duplex voice agent.

Feeds synthesized customer speech (16 kHz PCM; Cartesia clips for core7, Sarvam Bulbul otherwise) into DuplexVoiceSession in real time,
exactly as the browser AudioWorklet does: 20 ms frames, continuous silence between utterances, and a
`speech_end` flush after ~440 ms of silence (the browser VAD rule). Every event the browser would
receive is timestamped, so per-stage latency is measured on the real Sarvam -> Claude -> Cartesia path.

Isolation: customer records go to an in-memory SQLite store; production data is never touched.

Usage:
    python scripts/voice_benchmark.py --label before --scenarios core7
    python scripts/voice_benchmark.py --label after --scenarios all --out data/bench/after.json
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config.settings import PROJECT_ROOT, get_settings  # noqa: E402
from backend.database.customer_store import SQLiteCustomerStore  # noqa: E402
from backend.database.hyundai_catalog import PRICE_NOTE, build_unverified_showroom, load_hyundai_vehicles  # noqa: E402
from backend.database.repository import DealershipRepository  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.services.realtime_session import DuplexVoiceSession  # noqa: E402

RATE = 16000
FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000  # 640 bytes
BROWSER_EOU_SILENCE_MS = 440  # frontend: 22 silent 20 ms frames
AUDIO_CACHE = PROJECT_ROOT / ".cache" / "bench_audio"

# Haiku 5.5 list prices per million tokens (prompts <= 100K tokens).
PRICE_PER_MTOK = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00},
    "claude-opus-5-5": {"in": 4.00, "out": 20.00},
}


# ---------------------------------------------------------------- scenarios


@dataclass
class Utt:
    """One customer utterance. `parts` > 1 inserts `pause_ms` of silence between them (hesitation)."""

    text: str
    lang: str = "en"
    pause_ms: int = 0
    parts: list[str] | None = None
    interrupt_after_ms: int | None = None  # start speaking this long after the agent's first audio
    noise_snr_db: float | None = None
    expect_stt: list[str] = field(default_factory=list)  # words the transcript must contain
    expect_reply: list[str] = field(default_factory=list)  # any-of words the reply should contain
    forbid_reply: list[str] = field(default_factory=list)  # words the reply must not contain


SCENARIOS: dict[str, list[Utt]] = {
    # The seven-turn lead-capture + product flow used for before/after comparison.
    "core7": [
        Utt("Hi, my name is Ravi Kumar.", expect_reply=["Ravi"]),
        Utt("I'm calling from Ameerpet.", expect_stt=["Ameerpet"]),
        Utt("My number is nine eight four eight zero, one two three four five.", expect_reply=["9 8 4 8 0"]),
        Utt("Yes, that's correct."),
        Utt("What is the on-road price of the Exter automatic?", expect_stt=["Exter"], expect_reply=["lakh"]),
        Utt("How does it compare with the Venue?", expect_reply=["Venue"]),
        Utt("Okay, I'd like a test drive of the Exter this Saturday at 11 AM.",
            expect_reply=["executive", "call"], forbid_reply=["booked", "confirmed your test drive"]),
    ],
    "multi_intent": [
        Utt("Hi, I'm Priya from Kukatpally. What's the price of the Creta diesel, and does it come in automatic?",
            expect_reply=["lakh"]),
        Utt("And what's the mileage of that one?"),
        Utt("Is there any discount or offer this month?", forbid_reply=["% off", "flat discount of"]),
        Utt("What would the EMI be for five years?"),
        Utt("Okay, thank you, that's all for now."),
    ],
    "corrections": [
        Utt("My name is Suresh."),
        Utt("I live in Madhapur, sorry, I mean Miyapur.", expect_reply=["Miyapur"]),
        Utt("My number is nine eight four eight zero, one two three four five.", expect_reply=["9 8 4 8 0"]),
        Utt("No, the last digit is six, not five.", expect_reply=["6"]),
        Utt("Yes, correct now."),
        Utt("Show me automatic SUVs under twelve lakhs."),
        Utt("Actually, make that under ten lakhs."),
    ],
    "ambiguity_topic_switch": [
        Utt("Which car is best for me?"),
        Utt("We are a family of five, mostly city driving, budget around fifteen lakhs."),
        Utt("Where is your showroom and what are the timings?"),
        Utt("Going back to the cars, does the Alcazar have a diesel option?", expect_stt=["Alcazar"]),
        Utt("Alright, bye."),
    ],
    "multilingual": [
        Utt("नमस्ते, मेरा नाम राहुल है। क्रेटा का ऑन-रोड प्राइस क्या है?", lang="hi", expect_reply=["lakh", "लाख"]),
        Utt("నా పేరు కిరణ్. వెన్యూ పెట్రోల్ ఆటోమేటిక్ ధర ఎంత?", lang="te", expect_reply=["lakh", "లక్ష", "లక్షలు"]),
        Utt("సరే, వెర్నా టర్బో మైలేజ్ ఎంత ఉంటుంది?", lang="te"),
    ],
    "pauses_noise": [
        Utt("", parts=["I want to know the price of the", "Verna turbo automatic."], pause_ms=900,
            expect_stt=["Verna"]),
        Utt("And the Aura CNG price?", noise_snr_db=12.0, expect_stt=["Aura"]),
        Utt("Hello? Are you there?", noise_snr_db=12.0),
    ],
    "interruption_objection": [
        Utt("Tell me about all the Creta variants and their prices."),
        Utt("Wait, just tell me the cheapest automatic one.", interrupt_after_ms=1500, expect_reply=["lakh"]),
        Utt("Hmm, the Exter seems too expensive compared to the Tata Punch."),
        Utt("Can you give me a better price on the Exter?"),
        Utt("Okay, thanks, bye."),
    ],
    # Short follow-ups that lean on the vehicle in focus (context prefetch, model switch).
    "followups": [
        Utt("What is the on-road price of the Creta?", expect_stt=["Creta"], expect_reply=["lakh"]),
        Utt("What about the diesel?", expect_reply=["lakh"]),
        Utt("And the Exter?", expect_reply=["Exter"]),
        Utt("How does it compare with the Venue?", expect_reply=["Venue"]),
        Utt("Okay, thank you, bye."),
    ],
}


# ---------------------------------------------------------------- audio


_SARVAM_TTS_LANG = {"en": "en-IN", "hi": "hi-IN", "te": "te-IN"}
_SARVAM_SPEAKER = {"en": "rahul", "hi": "rahul", "te": "rahul"}


async def synth_pcm(tts, text: str, lang: str) -> bytes:
    """Customer speech at 16 kHz mono s16le, cached on disk so reruns hear identical audio.

    Cache misses are synthesized with Sarvam Bulbul (Indian-English / Hindi / Telugu voice). The
    original core7 clips were made with Cartesia and stay cached, so before/after hear the same audio.
    """
    key = hashlib.sha1(f"v1|{lang}|{text}".encode()).hexdigest()[:16]
    path = AUDIO_CACHE / f"{key}.pcm"
    if path.exists():
        return path.read_bytes()
    import base64

    response = await tts.text_to_speech.convert(
        text=text, language_code=_SARVAM_TTS_LANG.get(lang, "en-IN"), speaker=_SARVAM_SPEAKER.get(lang, "rahul"),
        model="bulbul:v3", speech_sample_rate=RATE, output_audio_codec="wav",
    )
    with wave.open(io.BytesIO(base64.b64decode(response.audios[0]))) as wf:
        assert wf.getframerate() == RATE and wf.getsampwidth() == 2, (wf.getframerate(), wf.getsampwidth())
        pcm = wf.readframes(wf.getnframes())
        if wf.getnchannels() == 2:
            pcm = np.frombuffer(pcm, dtype=np.int16)[::2].tobytes()
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    return pcm


def add_noise(pcm: bytes, snr_db: float, rng: np.random.Generator) -> bytes:
    sig = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    power = float(np.mean(sig**2)) or 1.0
    noise = rng.normal(0.0, np.sqrt(power / (10 ** (snr_db / 10))), sig.shape)
    return np.clip(sig + noise, -32768, 32767).astype(np.int16).tobytes()


class MicSimulator:
    """Streams 20 ms frames in real time like the browser AudioWorklet and emulates its EOU flush."""

    def __init__(self, duplex: DuplexVoiceSession, noise_amp: float = 30.0) -> None:
        self._duplex = duplex
        self._frames: deque[bytes] = deque()
        self._rng = np.random.default_rng(7)
        self._noise_amp = noise_amp
        self._noisy_silence_snr: float | None = None
        self._running = True
        self.speaking = False
        self.speech_end_at: float | None = None
        self.eou_flush_at: float | None = None
        self.speech_start_at: float | None = None
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    def say(self, pcm: bytes, noisy_silence_snr: float | None = None) -> None:
        usable = len(pcm) - (len(pcm) % FRAME_BYTES)
        for off in range(0, usable, FRAME_BYTES):
            self._frames.append(pcm[off : off + FRAME_BYTES])
        self._noisy_silence_snr = noisy_silence_snr
        self.speaking = True
        self.speech_end_at = None
        self.eou_flush_at = None
        self.speech_start_at = time.perf_counter()

    def busy(self) -> bool:
        return bool(self._frames) or self.speaking

    def _silence(self) -> bytes:
        amp = self._noise_amp * (8 if self._noisy_silence_snr is not None else 1)
        return self._rng.normal(0, amp, FRAME_BYTES // 2).astype(np.int16).tobytes()

    async def _run(self) -> None:
        next_t = time.perf_counter()
        silent_frames = 0
        while self._running:
            if self._frames:
                frame = self._frames.popleft()
                silent_frames = 0
                if not self._frames:
                    self.speech_end_at = time.perf_counter() + FRAME_MS / 1000
            else:
                frame = self._silence()
                if self.speaking:
                    silent_frames += 1
                    if silent_frames * FRAME_MS >= BROWSER_EOU_SILENCE_MS:
                        self.speaking = False
                        self.eou_flush_at = time.perf_counter()
                        await self._duplex.flush_stt()
            await self._duplex.feed_pcm(frame)
            next_t += FRAME_MS / 1000
            await asyncio.sleep(max(0.0, next_t - time.perf_counter()))


# ---------------------------------------------------------------- run


def pct(values: list[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)


def mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 1) if vals else None


class StandInTTS:
    """Agent-voice stand-in used when Cartesia cannot be called (e.g. its credit quota is exhausted).

    Emits silent PCM with the timing measured for real Cartesia streaming in the baseline run
    (median first byte 89 ms, ~8 ms per character in total), so every
    other stage (Sarvam STT, Claude, tools, turn handling) still runs live.
    """

    TTFB_MS = 89.0
    MS_PER_CHAR = 8.0

    async def stream_synthesize(self, text, voice_id=None, language="en", sample_rate=None, speed=None,
                                volume=None, stats=None):
        rate = sample_rate or 8000
        info = stats if stats is not None else {}
        started = time.perf_counter()
        info.update({"sample_rate": rate, "chars": len(text), "bytes": 0, "ttfb_ms": None})
        await asyncio.sleep(self.TTFB_MS / 1000)
        audio_sec = max(0.5, len(text) / 14.0)  # ~14 spoken characters per second
        total = int(rate * audio_sec) * 2
        chunk = 3200
        info["ttfb_ms"] = round((time.perf_counter() - started) * 1000, 1)
        sent = 0
        while sent < total:
            n = min(chunk, total - sent)
            sent += n
            info["bytes"] += n
            yield b"\x00" * n
            await asyncio.sleep(max(0.0, (len(text) * self.MS_PER_CHAR - self.TTFB_MS) / 1000) * n / total)
        info["total_ms"] = round((time.perf_counter() - started) * 1000, 1)

    async def aclose(self) -> None:
        return None


async def run_scenario(name: str, utts: list[Utt], app, tts, claude_calls: list[dict[str, Any]],
                       agent_tts=None) -> list[dict[str, Any]]:
    events: list[tuple[float, dict[str, Any]]] = []

    async def send_event(payload: dict[str, Any]) -> None:
        if payload.get("type") == "audio":
            payload = {k: v for k, v in payload.items() if k != "pcm_b64"} | {"bytes": len(payload["pcm_b64"]) * 3 // 4}
        events.append((time.perf_counter(), payload))

    duplex = DuplexVoiceSession(
        settings=app.state.settings,
        session_manager=app.state.session_manager,
        sarvam_client=app.state.sarvam_client,
        orchestrator=app.state.orchestrator,
        cartesia_client=agent_tts or app.state.cartesia_client,
        send_event=send_event,
        session_id=f"bench-{name}-{int(time.time())}",
        language_code="auto",
        input_sample_rate=RATE,
    )
    await duplex.start()
    # The simulated caller has heard the recorded greeting, as in a normal call.
    (await app.state.session_manager.get_session(duplex.session_id)).greeting.status = "completed"
    mic = MicSimulator(duplex)
    mic.start()
    rng = np.random.default_rng(11)
    results: list[dict[str, Any]] = []
    await asyncio.sleep(1.0)

    try:
        for idx, utt in enumerate(utts):
            segments = utt.parts or [utt.text]
            pcms = [await synth_pcm(tts, seg, utt.lang) for seg in segments]
            if utt.noise_snr_db is not None:
                pcms = [add_noise(p, utt.noise_snr_db, rng) for p in pcms]
            silence = b"\x00" * (RATE * 2 * utt.pause_ms // 1000)
            pcm = silence.join(pcms) if len(pcms) > 1 else pcms[0]
            if len(pcms) > 1:
                # Low-level noise during the hesitation instead of digital zeros.
                arr = np.frombuffer(pcm, dtype=np.int16).copy()
                arr[arr == 0] = rng.normal(0, 30, int((arr == 0).sum())).astype(np.int16)
                pcm = arr.tobytes()

            turn_start_event_idx = len(events)
            barge_info: dict[str, Any] = {}
            if utt.interrupt_after_ms is not None:
                # Interrupt the previous turn's speech: wait for its first audio, then talk over it.
                prev_audio = [t for t, e in events if e.get("type") == "audio"]
                first_audio_t = prev_audio[-1] if prev_audio else time.perf_counter()
                await asyncio.sleep(max(0.0, first_audio_t + utt.interrupt_after_ms / 1000 - time.perf_counter()))

            mic.say(pcm, noisy_silence_snr=utt.noise_snr_db)
            t_speech_start = time.perf_counter()

            if utt.interrupt_after_ms is not None:
                await asyncio.sleep(0.12)  # browser onset: 6 voiced frames during playback
                active = duplex._active_turn  # noqa: SLF001 - benchmark emulates the browser
                if active is not None and not active.completed:
                    audio_starts = [(t, e) for t, e in events if e.get("type") == "audio" and e.get("turn_id") == active.turn_id]
                    played = sorted({e["index"] for t, e in audio_starts})
                    barge_info = {"turn_id": active.turn_id, "played_indices": played}
                    await duplex.handle_barge_in(
                        interrupted_turn_id=active.turn_id, played_indices=played or None, reason="browser_vad"
                    )

            # Wait for the speech to finish, the EOU flush, then this utterance's turn_done.
            while mic.busy():
                await asyncio.sleep(0.01)
            t_speech_end = mic.speech_end_at or time.perf_counter()
            t_flush = mic.eou_flush_at or time.perf_counter()

            deadline = time.perf_counter() + 30.0
            done_event = None
            while time.perf_counter() < deadline:
                for t, e in events[turn_start_event_idx:]:
                    if e.get("type") == "turn_done" and t > t_speech_start:
                        done_event = (t, e)
                if done_event:
                    break
                await asyncio.sleep(0.02)

            window = [(t, e) for t, e in events[turn_start_event_idx:] if t >= t_speech_start]
            results.append(
                summarize_turn(name, idx, utt, window, t_speech_end, t_flush, done_event, claude_calls, t_speech_start, barge_info)
            )
            # Customer listens, then answers after a short gap.
            await asyncio.sleep(0.8)
    finally:
        await mic.stop()
        await duplex.close()
    return results


def summarize_turn(
    scenario: str,
    idx: int,
    utt: Utt,
    window: list[tuple[float, dict[str, Any]]],
    t_speech_end: float,
    t_flush: float,
    done_event: tuple[float, dict[str, Any]] | None,
    claude_calls: list[dict[str, Any]],
    t_speech_start: float,
    barge_info: dict[str, Any],
) -> dict[str, Any]:
    def first(etype: str, after: float = 0.0, turn_id: int | None = None) -> float | None:
        for t, e in window:
            if e.get("type") == etype and t >= after and (turn_id is None or e.get("turn_id") == turn_id):
                return t
        return None

    def ms(t: float | None, base: float) -> float | None:
        return round((t - base) * 1000, 1) if t is not None else None

    finals = [(t, e) for t, e in window if e.get("type") == "stt_final" and e.get("text")]
    done_t, done = done_event if done_event else (None, {})
    turn_id = done.get("turn_id")
    started = [(t, e) for t, e in window if e.get("type") == "turn_started"]
    final_turn_started = next((t for t, e in started if e.get("turn_id") == turn_id), None)
    last_final_t = max((t for t, _ in finals), default=None)
    metrics = next((e["metrics"] for t, e in window if e.get("type") == "turn_metrics" and e.get("turn_id") == turn_id), {})

    t_first_audio = first("audio", turn_id=turn_id) if turn_id is not None else None
    t_ack = first("ack", turn_id=turn_id) if turn_id is not None else None
    t_first_text = first("text", turn_id=turn_id) if turn_id is not None else None
    calls = [c for c in claude_calls if t_speech_start <= c["t_start"] <= (done_t or time.perf_counter())]
    reply = done.get("reply_text", "")
    transcript = " ".join(e.get("text", "") for _, e in finals)

    checks = {
        "stt_terms_ok": all(term.lower() in transcript.lower() for term in utt.expect_stt),
        "reply_expected_ok": (not utt.expect_reply) or any(w.lower() in reply.lower() for w in utt.expect_reply),
        "reply_forbidden_ok": not any(w.lower() in reply.lower() for w in utt.forbid_reply),
    }
    return {
        "scenario": scenario,
        "turn": idx + 1,
        "said": " … ".join(utt.parts) if utt.parts else utt.text,
        "lang": utt.lang,
        "transcript": transcript,
        "reply": reply,
        "tools": done.get("tools_used", []),
        "ok": bool(done.get("ok")),
        "turns_launched": len(started),
        "turns_cancelled": sum(1 for _, e in window if e.get("type") == "turn_cancelled"),
        "barge_in": barge_info or None,
        # Latency, all in ms
        "browser_eou_wait_ms": ms(t_flush, t_speech_end),
        "stt_ms": ms(last_final_t, t_flush) if last_final_t else None,  # EOU flush -> final transcript
        "merge_ms": ms(final_turn_started, last_final_t) if (final_turn_started and last_final_t) else None,
        "llm_to_first_text_ms": ms(t_first_text, final_turn_started) if final_turn_started else None,
        "tts_first_chunk_ms": ms(t_first_audio, t_first_text) if t_first_text else None,
        "eou_to_first_audio_ms": ms(t_first_audio, t_flush),
        "speech_end_to_first_audio_ms": ms(t_first_audio, t_speech_end),
        "speech_end_to_ack_ms": ms(t_ack, t_speech_end),
        "speech_end_to_first_sound_ms": ms(min(x for x in (t_ack, t_first_audio) if x is not None), t_speech_end)
        if (t_ack or t_first_audio) else None,
        "eou_to_complete_ms": ms(done_t, t_flush),
        "server_metrics": {k: metrics.get(k) for k in (
            "eou_to_transcript_ms", "eou_to_first_claude_token_ms", "eou_to_first_tool_ms",
            "eou_to_tools_done_ms", "eou_to_first_text_ms", "eou_to_first_audio_ms", "eou_to_complete_ms", "ack_triggered")},
        "tool_timings": metrics.get("tools", []),
        "tts_sentences": [{k: s.get(k) for k in ("index", "ttfb_ms", "total_ms", "chars")} for s in metrics.get("tts_sentences", [])],
        # LLM usage (all calls in this window, including calls of cancelled turns)
        "llm_calls": len(calls),
        "llm_calls_detail": calls,
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "cache_read_tokens": sum(c["cache_read"] for c in calls),
        "cache_write_tokens": sum(c["cache_write"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "checks": checks,
    }


def instrument_claude(app, claude_calls: list[dict[str, Any]]) -> None:
    """Record every Claude call's usage and timing without changing its behaviour."""
    client = app.state.orchestrator._claude  # noqa: SLF001
    original = client.stream_message

    async def wrapped(*args, **kwargs):
        rec: dict[str, Any] = {"t_start": time.perf_counter(), "ttft_ms": None}
        async for ev in original(*args, **kwargs):
            if ev.kind in ("text", "tool_use_start") and rec["ttft_ms"] is None:
                rec["ttft_ms"] = round((time.perf_counter() - rec["t_start"]) * 1000, 1)
            if ev.kind == "message_complete":
                u = getattr(ev.message, "usage", None)
                rec.update(
                    total_ms=ev.total_ms,
                    stop_reason=getattr(ev.message, "stop_reason", None),
                    input_tokens=getattr(u, "input_tokens", 0) or 0,
                    output_tokens=getattr(u, "output_tokens", 0) or 0,
                    cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
                    cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0,
                )
                claude_calls.append(rec)
            yield ev

    client.stream_message = wrapped


def aggregate(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    price = PRICE_PER_MTOK.get(model, {"in": 0.0, "out": 0.0})
    cost = sum(
        (r["input_tokens"] * price["in"] + r["cache_read_tokens"] * price["in"] * 0.1
         + r["cache_write_tokens"] * price["in"] * 1.25 + r["output_tokens"] * price["out"]) / 1e6
        for r in rows
    )
    keys = ["stt_ms", "merge_ms", "llm_to_first_text_ms", "tts_first_chunk_ms", "eou_to_first_audio_ms",
            "speech_end_to_first_audio_ms", "speech_end_to_first_sound_ms", "eou_to_complete_ms"]
    out: dict[str, Any] = {k: {"mean": mean([r[k] for r in rows]), "p50": pct([r[k] for r in rows], 0.5),
                              "p95": pct([r[k] for r in rows], 0.95)} for k in keys}
    total_in = sum(r["input_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"] for r in rows)
    out.update(
        turns=len(rows),
        llm_calls=sum(r["llm_calls"] for r in rows),
        prompt_tokens_total=total_in,
        uncached_input_tokens=sum(r["input_tokens"] for r in rows),
        cache_read_tokens=sum(r["cache_read_tokens"] for r in rows),
        cache_write_tokens=sum(r["cache_write_tokens"] for r in rows),
        output_tokens=sum(r["output_tokens"] for r in rows),
        cache_hit_ratio=round(sum(r["cache_read_tokens"] for r in rows) / total_in, 3) if total_in else 0.0,
        llm_cost_usd=round(cost, 5),
        checks_failed=[f"{r['scenario']}#{r['turn']}:{k}" for r in rows for k, v in r["checks"].items() if not v],
        turns_failed=[f"{r['scenario']}#{r['turn']}" for r in rows if not r["ok"]],
    )
    return out


def print_table(rows: list[dict[str, Any]]) -> None:
    hdr = f"{'turn':<26}{'stt':>6}{'merge':>7}{'llm':>7}{'tts':>6}{'eou>aud':>9}{'end>snd':>9}{'calls':>6}{'in':>7}{'cache':>7}  tools / reply"
    print(hdr)
    for r in rows:
        def f(v):
            return f"{v:.0f}" if isinstance(v, (int, float)) else "-"
        tag = f"{r['scenario'][:18]}#{r['turn']}"
        print(f"{tag:<26}{f(r['stt_ms']):>6}{f(r['merge_ms']):>7}{f(r['llm_to_first_text_ms']):>7}"
              f"{f(r['tts_first_chunk_ms']):>6}{f(r['eou_to_first_audio_ms']):>9}{f(r['speech_end_to_first_sound_ms']):>9}"
              f"{r['llm_calls']:>6}{r['input_tokens'] + r['cache_read_tokens'] + r['cache_write_tokens']:>7}{r['cache_read_tokens']:>7}"
              f"  {','.join(r['tools'])} | {r['reply'][:70]}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="core7", help="comma list or 'all'")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--tts-standin", action="store_true",
                        help="replace the agent's Cartesia voice with a timing-matched stand-in")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Hindi/Telugu on a cp1252 console

    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    repository = DealershipRepository(
        vehicles=load_hyundai_vehicles(PROJECT_ROOT / settings.vehicle_data_csv),
        slots=[],
        showroom=build_unverified_showroom(settings.dealership_name, settings.dealership_city),
        data_note=PRICE_NOTE,
    )
    app = create_app(settings=settings, repository=repository, customer_store=SQLiteCustomerStore(":memory:"))
    logging.getLogger().setLevel(logging.WARNING)
    claude_calls: list[dict[str, Any]] = []
    instrument_claude(app, claude_calls)
    tts = app.state.sarvam_client._ensure_client()  # noqa: SLF001 - Sarvam SDK for caller speech
    agent_tts = StandInTTS() if args.tts_standin else None

    names = list(SCENARIOS) if args.scenarios == "all" else args.scenarios.split(",")
    rows: list[dict[str, Any]] = []
    for rep in range(args.repeat):
        for name in names:
            print(f"\n=== {args.label} :: {name} (rep {rep + 1}) ===", flush=True)
            scen_rows = await run_scenario(name, SCENARIOS[name], app, tts, claude_calls, agent_tts)
            for r in scen_rows:
                r["rep"] = rep + 1
            print_table(scen_rows)
            rows.extend(scen_rows)

    summary = aggregate(rows, settings.claude_model)
    by_scenario = {n: aggregate([r for r in rows if r["scenario"] == n], settings.claude_model) for n in names}
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=1))
    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / "bench" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": args.label, "model": settings.claude_model, "tts_standin": args.tts_standin,
                               "settings": {k: getattr(settings, k) for k in (
                                   "claude_effort", "claude_thinking", "claude_prompt_caching",
                                   "utterance_coalesce_ms", "stt_normalize_transcripts")
                                   if hasattr(settings, k)},
                               "summary": summary,
                               "by_scenario": by_scenario, "turns": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")
    await app.state.cartesia_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
