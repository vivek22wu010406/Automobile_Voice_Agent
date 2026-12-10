# PROJECT_ARCHITECTURE.md: Automobile Dealership AI Voice Agent

> Read-only review, 2026-12-09. Built from the code itself, not the README, which is out of date: it doesn't mention the WebSocket duplex mode. Test status at review time: **53 passed** (`python -m pytest -p no:cacheprovider`).
> Note: the project folder is **not a git repository**. There is no `.git` directory, so there is no history or branch.

---

## 1. Stack

| Layer | Technology | Where |
|---|---|---|
| Server | Python 3.11, FastAPI 0.111, Uvicorn, Pydantic v2, pydantic-settings | `backend/` |
| STT | **Sarvam AI** `saaras:v4`. Realtime WS (`speech_to_text_realtime_streaming`), falling back to the standard streaming WS. The batch REST API is used by the legacy path | `backend/integrations/sarvam_client.py` |
| LLM | **Anthropic Claude**. Default model `claude-sonnet-4-6`, streaming Messages API with tool use | `backend/integrations/claude_client.py` |
| TTS | **Cartesia** `sonic-3.6` over **HTTP** `POST /tts/bytes` (raw `pcm_s16le`, chunked read). No Cartesia WebSocket | `backend/integrations/cartesia_client.py` |
| Data | In-memory mock catalog, slots and bookings | `backend/database/{mock_data,models,repository}.py` |
| Sessions | In-memory dict plus per-session `asyncio.Lock` | `backend/services/session_manager.py` |
| Frontend | One vanilla HTML/JS page, an AudioWorklet for capture, Web Audio API for playback | `frontend/index.html`, `frontend/audio-capture-worklet.js` |
| Tests | pytest + pytest-asyncio, all providers faked (13 files) | `backend/tests/` |

Config lives in `backend/config/settings.py` and is loaded from `.env`, with keys stored as `SecretStr`. Defaults that matter: `CARTESIA_SAMPLE_RATE=8000`, `CARTESIA_SPEED=0.6`, `TTS_MAX_CONCURRENT_SENTENCES=2`, `STT_SILENCE_DURATION_MS=450`, `UTTERANCE_COALESCE_MS=200`, `UTTERANCE_CONTINUATION_MS=550`, `DUPLEX_ACK_DELAY_MS=550`, `max_conversation_messages=60`, `max_tool_iterations=5`.

---

## 2. Folder map (source only)

```
backend/
  main.py                      create_app(): composition root, DI via app.state, /, /health, /static mount
  config/settings.py           Settings (.env), configure_logging
  config/logging_utils.py      mask_sensitive_text / sanitize_for_log (PII redaction)
  api/routes/realtime_routes.py  WS /api/v1/voice/ws        -> DuplexVoiceSession   (PRIMARY live path)
  api/routes/voice_routes.py   /api/v1/voice/{transcribe,speak,ack,greeting,chat,chat/stream}  (legacy push-to-talk)
  api/routes/agent_routes.py   /api/v1/agent/sessions[...]  (text chat, session CRUD/history/end)
  services/realtime_session.py DuplexVoiceSession: STT supervisor, coalescing, barge-in, turn pipeline
  services/voice_pipeline.py   VoicePipeline (batch STT -> agent -> TTS, NDJSON stream); status_for_exception()
  services/audio_preprocessor.py  stdlib WAV validation, mono/16k resample (uses deprecated `audioop`), legacy path only
  services/ack_audio.py        AcknowledgementAudioCache: "Sure, let me check..." + greeting WAV, disk cache in .cache/
  services/session_manager.py  ConversationSession, InMemorySessionManager (trim, rollback)
  agent/orchestrator.py        AgentOrchestrator: tool loop, streaming, accuracy gate, barge-in commit, active context
  agent/tools.py               7 tool schemas + DealershipToolRunner (Pydantic validation, idempotent booking)
  agent/sentence_chunker.py    incremental sentence splitter for TTS (min 20 chars, decimal/abbrev aware)
  agent/prompts.py             system prompt (voice style, tool-first, no hallucination)
  integrations/                one module per provider (Sarvam / Claude / Cartesia), typed error classes
  database/                    models, mock catalog (Hyundai/Tata/Maruti), InMemoryDealershipRepository
  schemas/                     request/response models for agent + voice routes
frontend/
  index.html                   UI, SpeechPlayer, browser VAD, duplex WS client, legacy recorder (ScriptProcessor)
  audio-capture-worklet.js     48k/44.1k -> 16 kHz decimation, 20 ms Int16 frames + RMS dB + ZCR
```

---

## 3. Architecture

```
Browser (index.html)                                FastAPI process (single, all state in memory)
┌───────────────────────────┐   WS /api/v1/voice/ws  ┌─────────────────────────────────────────────┐
│ getUserMedia (AEC/NS/AGC) │  binary: PCM16 16k 20ms│ realtime_routes.realtime_voice_websocket     │
│ AudioWorklet → frames+dB  │ ─────────────────────▶ │   └─ DuplexVoiceSession (1 per socket)       │
│ Browser VAD + barge-in    │  JSON: barge_in,       │        ├─ STT supervisor ⇄ Sarvam realtime WS│
│ SpeechPlayer (Web Audio)  │  speech_end, text_input│        ├─ coalesce → _launch_turn            │
│                           │ ◀───────────────────── │        └─ turn pipeline:                     │
│                           │  JSON events incl.     │             AgentOrchestrator.process_message_stream
│                           │  audio (base64 PCM)    │               ├─ ClaudeClient.stream_message │
└───────────────────────────┘                        │               └─ DealershipToolRunner → Repo │
                                                     │             SentenceChunker → CartesiaTTSClient
                                                     │  SessionManager (shared by WS, REST, legacy) │
                                                     └─────────────────────────────────────────────┘
```

There are three entry paths, and all of them share one `AgentOrchestrator` and one `SessionManager`:
1. **Live duplex (primary):** WS `/api/v1/voice/ws`, through `DuplexVoiceSession`.
2. **Legacy push-to-talk:** `POST /api/v1/voice/chat/stream`, which returns NDJSON. The flow is `VoicePipeline.prepare_turn` (preprocess, then batch Sarvam STT) followed by `stream_turn`. The UI's "record" and "upload" buttons use it.
3. **Text and REST:** `/api/v1/agent/sessions/...` calls `process_message`, the non-streaming tool loop.

---

## 4. Customer audio journey (live duplex)

| # | Step | File : symbol |
|---|---|---|
| 1 | Mic opened with `echoCancellation`, `noiseSuppression` and `autoGainControl`. A separate capture `AudioContext` loads the worklet | `index.html: startLiveConversation` |
| 2 | Worklet box-averages down to 16 kHz and emits 320-sample (640 B) Int16 frames with `rmsDb` and `zcr` (transferable) | `audio-capture-worklet.js` |
| 3 | `onWorkletFrame` runs the browser VAD: adaptive noise floor, ZCR band 0.008–0.42, 3-frame onset (6 while AI audio plays), 22-frame (~440 ms) silence ends the turn and sends `{"type":"speech_end"}` | `index.html: onWorkletFrame` |
| 4 | While AI audio is playing and the user is silent, frames are **held in a 300 ms pre-roll**, not sent (anti-echo). Otherwise each frame is sent as a binary WS message | same |
| 5 | WS opens with `?language_code&input_sample_rate=16000&session_id`. The server checks the session isn't ended, builds a `DuplexVoiceSession` and calls `start()`, which creates or loads the session and waits up to 5 s for the STT handshake. Then it sends `session_ready` | `realtime_routes.py`, `realtime_session.start` |
| 6 | `feed_pcm` puts the frame into `_pcm_q` (max 400 frames ≈ 8 s, oldest dropped). `_stt_audio_sender` forwards it with `send_pcm`, which base64-encodes it and sends ≤6400 B per `RealtimeAudioInput`. A keepalive ping goes every 25 s | `realtime_session._stt_audio_sender`, `sarvam_client.SarvamStreamingSession.send_pcm` |
| 7 | Sarvam (endpointing `vad`, keyterms biasing dealership vocabulary) sends `vad.speech_start`, `transcript.partial`, `vad.speech_end` and `transcript.final`. These are normalized to `STTStreamEvent` | `sarvam_client._normalize_message` |
| 8 | `_on_stt_event` sends `stt_partial`/`stt_final`/`stt_vad` to the browser. A partial or final arriving during an active turn triggers a **server-side barge-in**. Finals are coalesced: 200 ms wait, or 550 ms if the text ends in a continuation word like "and", "under" or "wait", and longer while `_speech_active` is set | `realtime_session._on_stt_event`, `_coalesce_and_dispatch` |
| 9 | `_launch_turn` bumps `turn_id` and starts `_run_turn_pipeline` as a task. Four sub-tasks run: `delayed_ack`, `agent_producer`, `tts_scheduler` and `tts_emitter`, plus one TTS task per sentence | `realtime_session._run_turn_pipeline` |
| 10 | `process_message_stream` takes the **session lock**, appends the user message and loops up to 5 Claude iterations. **Accuracy gate:** text in an iteration that ends in `tool_use`, or before any tool has run, is held. It is discarded when tools are called and released only after `message_complete` when no tool is called. After tools have run, text streams live sentence by sentence | `orchestrator._run_streaming_loop` |
| 11 | Tools from one Claude response run **in parallel** (`asyncio.gather`), except `book_test_drive`, which runs sequentially and is idempotent per session and arguments. Results are appended in their original order | `orchestrator._execute_tool_batch`, `tools.DealershipToolRunner.execute` |
| 12 | Each sentence goes to `sentence_q`. The scheduler starts `stream_synthesize`, gated by a semaphore of 2. The emitter drains them **in order**, each chunk ≥1600 B, and sends `{"type":"audio", pcm_b64, turn_id, index, seq}` | `realtime_session` inner functions, `cartesia_client.stream_synthesize` |
| 13 | After 550 ms with no audio, if tools were triggered or no text exists yet, an `ack` event is sent. The browser plays the cached acknowledgement WAV from `/api/v1/voice/ack` | `delayed_ack`, `index.html: case "ack"` |
| 14 | The browser's `SpeechPlayer.playPcm16` schedules gapless `AudioBufferSourceNode`s on one context and records the `(turn, sentenceIndex, startAt, endAt)` of each | `index.html: SpeechPlayer` |
| 15 | At the end of the turn the server sends `turn_metrics` (latencies measured from end of utterance) and `turn_done`. The orchestrator commits history and updates `active_context` (model, fuel, budget, color…), which is injected into the next system prompt | `orchestrator._update_active_context`, `_build_turn_system_prompt` |

### Barge-in and turn fencing
- **Browser-initiated:** speech onset while `player.isPlaying()` calls `player.stopAll(turnId)`, which returns `heardIndices` (sentences whose start time has passed). The browser then sends `barge_in{turn_id, played_indices, preserve_unspoken_prefix: heard.length==0}` and flushes the pre-roll frames to the server.
- **Server-initiated:** an STT partial or final during an active turn, which sends **no** `played_indices`.
- `handle_barge_in` sets the handle to cancelled, **increments `_current_turn_id`** (the epoch fence: `_emit_for_turn` drops anything with an old id), and cancels the task. If no audio was sent yet, it saves the user text as `_unspoken_prefix` and merges it into the next utterance (self-correction).
- In the orchestrator, `CancelledError` with `tracker.commit_on_cancel` and heard sentences calls `_commit_interrupted_turn`. That keeps only complete `tool_use`/`tool_result` pairs plus the heard text with the suffix `[interrupted by customer]`. Otherwise it rolls back to the snapshot.
- On the browser side, `invalidatedTurns` and `currentDuplexTurnId` checks drop late `audio` and `text` events.

### Session management
- `InMemorySessionManager`: a dict of `ConversationSession` (messages in Anthropic format, `turn_count`, `status`, `metadata.active_context`) plus a lock per session. Messages are trimmed to 60, cutting forward to a plain-text user message. `rollback_to(len)` undoes a failed turn.
- The WS reuses the browser's `activeSessionId`, so stopping and starting the live conversation keeps its context. "End session" goes through REST `POST /agent/sessions/{id}/end`.

---

## 5. Implemented vs. not implemented

**Implemented and tested:** duplex WS, streaming STT with realtime→standard fallback, coalescing, browser and server barge-in, epoch fencing, the interrupted-turn commit, the accuracy gate, parallel tools, idempotent booking, ordered concurrent TTS, the cached ack and greeting, end-of-utterance latency telemetry, the legacy NDJSON path, the text REST API, and PII-masked logging.

**Not implemented (despite names or docs):** persistence (DB or Redis; there are only `Base*` interfaces), any authentication or authorization, session expiry or eviction, WS reconnect on the client, Cartesia WebSocket or continuation streaming, Claude prompt caching, telephony, multi-dealership support, per-vehicle slot inventory (slots are global), and stock decrement on booking. The README is out of date: it doesn't mention the WS or realtime files or the newer tests.

---

## 6. Outstanding issues

### Bugs (correctness)
1. **Server-side barge-in commits sentences the customer never heard.** `handle_barge_in(reason="stt_partial"|"stt_final"|"session_closed")` passes `played_indices=None`. `TurnInterruptionTracker.spoken_sentences()` then returns **every emitted sentence**, including ones not yet synthesized or played, and they're committed as "said" (`realtime_session.py:335,369,173` → `orchestrator.py:74-79`). Fix: track sentence indices actually sent as audio on the server, or treat `None` as "nothing heard".
2. **History trim breaks rollback and interrupted-commit snapshots.** `append_message` calls `_trim_if_needed`, which can delete leading messages *during* a turn. `snapshot_len` then points at the wrong index, so `rollback_to` and `_commit_interrupted_turn` (`messages[snapshot_len:]`) remove the wrong range or leave a failed turn behind (`session_manager.py:181-217`, `orchestrator.py:190,262,347`). This happens in long sessions: about 60 messages, and every tool iteration adds two.
3. **Browser discards agent audio permanently while `vadSpeaking`** (`index.html:1091`). A cough or noise that isn't a barge-in (the AI wasn't playing yet) drops chunks for good, and the reply plays with missing sentences. The server already marked `first_audio_sent`.
4. **Echo self-interruption window.** `isPlaying()` is false during inter-sentence gaps while waiting for the next TTS chunk. Mic frames then go straight to Sarvam at the lower threshold, and any partial from leaked TTS echo cancels the turn server-side (`realtime_session.py:334`).
5. **`connect_streaming` wraps `yield` in `try/except Exception`** (`sarvam_client.py:429-462`). Any exception raised inside the session body is re-raised as `STTServiceError`. If the text contains "4000" or "beta", it falls through to a *second* `yield`, which is invalid for `@asynccontextmanager` ("generator didn't stop after athrow").
6. `_speech_active` isn't reset when the STT socket reconnects. `_coalesce_and_dispatch` then spins (`while self._speech_active`) until the next speech event, and the turn stalls (`realtime_session.py:397`).
7. A malformed `played_indices` (non-int) raises `ValueError` in the WS loop, which hits the generic `except` and **closes the whole session** (`realtime_routes.py:89,105`).
8. Booking slot match is a loose substring match (`date_q in slot.date`, `time_q in slot.time_slot`), so "10" can match the wrong slot. Slots are shared across all vehicles (`repository.py:241-246`).
9. Standard-mode STT fallback sends raw PCM with `encoding="audio/wav"` while connecting with `input_audio_codec="pcm_s16le"`. This is inconsistent and untested against the live API (`sarvam_client.py:198`).

### Architectural weaknesses
- **All state is in process memory** (sessions, bookings, idempotency map, ack cache). It can't scale horizontally, it's lost on restart, and **sessions are never evicted** (memory leak).
- **No auth on WS or REST.** `GET /api/v1/agent/sessions/{id}` returns the full history, including customer names and phones, to anyone holding the id. The WS has no Origin check, so any site can spend your provider credits.
- No STT reconnect backoff: a fixed 0.5 s retry sends an error event to the UI each time, and the loop reconnects immediately after a normal close.
- On STT reconnect, the `_pcm_q` can deliver up to 8 s of stale audio.
- The duplex and legacy pipelines duplicate the turn/TTS orchestration logic (`realtime_session._run_turn_pipeline` vs `voice_pipeline.stream_turn`).
- `audio_preprocessor` depends on `audioop`, which is removed in Python 3.13. The legacy recorder uses the deprecated `ScriptProcessorNode`.
- The ack text "Sure, let me check that for you" fires on most turns, including small talk, because of the accuracy gate. The system prompt also tells Claude the customer already heard it.

### Performance and latency opportunities
1. **No-tool replies are fully buffered.** The accuracy gate holds all text until `message_complete`, so time to first audio equals the whole Claude generation. Consider letting Claude declare up front whether it needs tools, or releasing text after the first sentence when no `tool_use` has started.
2. **No prompt caching.** The system prompt is rebuilt with `active_context` appended, and there's no `cache_control`. Split it into a static cached block (prompt plus tools) and a small dynamic block.
3. **TTS over HTTP per sentence.** Each sentence pays a request TTFB and loses prosody between sentences. A Cartesia WebSocket with context continuations would be faster and smoother.
4. **Base64 audio in JSON** costs about 33% more bandwidth and JSON parsing per 100 ms chunk. Use binary WS frames with a small header.
5. Defaults `CARTESIA_SAMPLE_RATE=8000` (telephone quality) and `CARTESIA_SPEED=0.6` (noticeably slow speech, longer turns) look like experiments left in place.
6. The worklet resamples by box-averaging, a crude anti-alias filter at 44.1 kHz. Acceptable for STT, but a proper filter would help accuracy.
7. `max_retries=2` with a 30 s timeout on Claude means a stalled turn can block the session lock for a long time.

---

## 7. Where to change things

| Task | Start here |
|---|---|
| Barge-in / turn behaviour | `backend/services/realtime_session.py` (`handle_barge_in`, `_on_stt_event`), `index.html: onWorkletFrame` |
| Agent reasoning / gate / history | `backend/agent/orchestrator.py`, `backend/agent/prompts.py` |
| New dealership tool | `backend/agent/tools.py` (schema + `_schemas` + `_dispatch`) → `backend/database/repository.py` |
| STT / TTS provider settings | `backend/integrations/*_client.py`, `backend/config/settings.py` |
| Persistence | implement `BaseSessionManager` / `BaseDealershipRepository`, wire in `backend/main.py:create_app` |
| Duplex protocol | `backend/api/routes/realtime_routes.py` (inbound), `index.html: handleDuplexServerEvent` (outbound) |
