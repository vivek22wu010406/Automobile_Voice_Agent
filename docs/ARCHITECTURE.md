# Bharath Hyundai Motors Voice Agent: Architecture

Describes the code as of 2026-12-21.

## 1. In short

A customer talks to the agent through a web page. Their voice is streamed to the backend, turned into text by **Sarvam**, answered by **Claude** using the dealership's own data, and spoken back by **Cartesia**. The customer can interrupt at any time. Name, area, mobile number, test-drive requests and the transcript are saved in a local database.

| Part | Technology |
|---|---|
| Web page | One HTML page with plain JavaScript and an AudioWorklet |
| Backend | Python 3.11, FastAPI, Uvicorn, one process on port 8000 |
| Speech to text | Sarvam `saaras:v4`, streaming over WebSocket |
| Language model | Claude `claude-haiku-5-5`, streaming with tools |
| Text to speech | Cartesia `sonic-3.6`, streaming over HTTP |
| Vehicle data | CSV file: 264 variants of 14 Hyundai models |
| Customer data | SQLite file `data/customers.db` |

## 2. System diagram

```mermaid
flowchart TB
  subgraph Browser["Browser: frontend/"]
    Mic["Microphone<br/>echo cancellation, noise suppression, auto gain"]
    Worklet["AudioWorklet<br/>16 kHz mono PCM, 20 ms frames"]
    VAD["Speech detection<br/>start, end and interruption"]
    Player["Audio player"]
    Mic --> Worklet --> VAD
  end

  subgraph Backend["FastAPI backend: backend/"]
    WS["WebSocket /api/v1/voice/ws"]
    Duplex["DuplexVoiceSession<br/>turn-taking, interruptions, audio order"]
    Greeting["GreetingService<br/>once per session"]
    Orch["AgentOrchestrator<br/>Claude and tool loop, safety checks"]
    Tools["DealershipToolRunner<br/>8 tools"]
    Sessions["Session manager<br/>conversation memory, in RAM"]
  end

  subgraph Data["Local data"]
    CSV[("hyundai_variants.csv<br/>loaded into RAM")]
    DB[("customers.db<br/>SQLite")]
    Cache[(".cache/ack_audio<br/>recorded phrases")]
  end

  Sarvam["Sarvam<br/>speech to text"]
  Claude["Claude<br/>language model"]
  Cartesia["Cartesia<br/>text to speech"]

  VAD -->|"audio and events"| WS
  WS -->|"reply audio and text"| Player
  WS <--> Duplex
  Duplex <-->|"audio / transcript"| Sarvam
  Duplex -->|"customer text"| Orch
  Orch -->|"sentences"| Duplex
  Duplex <-->|"sentence / audio"| Cartesia
  Duplex --> Greeting
  Greeting --> Cache
  Orch <--> Claude
  Orch --> Tools
  Orch --> Sessions
  Orch -->|"transcript"| DB
  Tools --> CSV
  Tools --> DB
```

## 3. What happens in one live turn

```mermaid
sequenceDiagram
  participant C as Customer (browser)
  participant D as DuplexVoiceSession
  participant S as Sarvam
  participant O as AgentOrchestrator
  participant L as Claude
  participant T as Tools
  participant V as Cartesia

  C->>D: audio frames (20 ms each)
  D->>S: forward audio
  S-->>D: partial transcripts
  C->>D: speech_end (about 440 ms of silence)
  D->>S: flush
  S-->>D: final transcript
  Note over D: repair known mishearings,<br/>wait 60 ms for more speech
  D->>O: customer text
  Note over O: decide the reply language.<br/>A plain mobile number or "yes" is answered<br/>here, without Claude
  opt Clear price or comparison question
    O->>T: look up before asking Claude
  end
  O->>L: history, state note, tools
  opt Claude asks for data or a save
    L-->>O: tool call
    O->>T: run tool
    T-->>O: result
    O->>L: result (skipped when a save or a simple<br/>test-drive request already settled the turn)
  end
  L-->>O: reply text, streamed
  Note over O: split into sentences,<br/>check each one
  O-->>D: approved sentence
  D->>V: sentence, up to 2 at a time
  V-->>D: audio chunks
  D-->>C: audio, in order
```

**Measured speed:** in a real 6-turn call on 2026-12-21, the agent started speaking 1.7 s after the customer stopped, on average. Mobile number turns took 0.3 to 0.6 s, because they need no Claude call. Most of the rest is waiting for Claude's first words. A simple test-drive request now needs one Claude call instead of two.

**Filler phrase:** if a data lookup is running and nothing has been said after 550 ms, the browser plays a recorded "Certainly, let me check that for you." Not for saving details or a test-drive request.

**Interruptions:**
1. While the agent answers, the microphone audio keeps going to Sarvam, so a quiet voice is heard too.
2. When someone speaks, the agent carries on until real words are recognised: three words, two in Telugu or Hindi, or one such as "stop" or "ఆగండి". Coughs and other sounds do not stop it. If the sound lasts longer than 0.6 s, the agent speaks more softly meanwhile.
3. Its own voice coming back through the microphone is recognised (`echo_guard.py`) and ignored.
4. The browser then stops the voice and tells the server which sentences were heard. The server cancels the rest of that turn, and conversation memory keeps only what was heard.
5. Every turn has a number, so late audio from a cancelled turn is never sent.
6. A sound while Claude is still preparing the answer does not throw the answer away.

## 4. Audio handling

Live calls and uploaded recordings take **different paths**.

| | Live call | Push-to-talk or file upload |
|---|---|---|
| Entry point | WebSocket `/api/v1/voice/ws` | `POST /api/v1/voice/chat`, `/chat/stream`, `/transcribe` |
| Noise and echo | Browser's built-in echo cancellation, noise suppression and auto gain | No noise removal in the backend |
| Conversion | AudioWorklet: 16 kHz, mono, 16-bit | `AudioPreprocessor`, WAV only: 16-bit, mono, resampled to 16 kHz unless already 8 or 16 kHz |
| Checks | Loudness-based speech detection in the browser | Format, max 10 MB; for WAV also max 30 s and silence rejection |
| Backend preprocessing | **None**: frames go straight to Sarvam | **Yes**: `backend/services/audio_preprocessor.py` |

MP3, OGG, WebM, FLAC and M4A uploads are checked for format and size, then passed on unchanged. `AudioPreprocessor` has a slot for extra stages such as noise reduction, but none is installed.

During the greeting only, the browser keeps the microphone audio in a 300 ms buffer until the customer clearly speaks, so that the first syllable is kept.

## 5. The agent

### Customer information flow

```mermaid
flowchart LR
  G["Greeting<br/>asks for the name"] --> N["Name"]
  N --> A["Area or city"]
  A --> M["10-digit mobile number"]
  M --> R["Read back digit by digit"]
  R -->|"wrong"| M
  R -->|"correct"| H["How may I assist you today?"]
  H --> E["Enquiries and test-drive requests"]
```

This order is guidance in Claude's instructions, not a fixed script. A vehicle question is answered first, then the missing detail is asked for. A detail the customer declines is not asked for again.

### What the backend answers without Claude

| Case | Where |
|---|---|
| A mobile number: counting, checking, reading back, and the "yes" to it | `phone_turns.py` |
| A test-drive request that was just recorded, when the customer asked nothing else | `booking.py` |

Everything else, such as "no, the last digit is 5", goes to Claude. Numbers are always checked by code, also after Claude understood a correction. If Claude forgets to save a name or area, the backend notices and has it saved in one of the next turns.

### What Claude receives each turn

| Piece | Purpose |
|---|---|
| System prompt and tool definitions | Same on every request, so Claude's prompt cache can reuse them |
| Conversation history | Up to 60 messages |
| Conversation state | What is saved, what is missing, which vehicle is being discussed, today's date and the next seven days. Sent when it changes |
| Greeting note | First turn only: how much of the greeting the customer heard |
| Reply language | Telugu, Hindi or English, decided for every message from its script. For English letters, from letter patterns learned from `romanised_examples.json`. The previous language is used only for unclear messages ("yes", a number, a car name) |

### Tools

| Tool | What it does |
|---|---|
| `search_vehicles` | Find models by type, fuel, gearbox or budget |
| `get_vehicle_details` | Variants and specifications |
| `get_vehicle_price` | Prices |
| `check_vehicle_availability` | Stock. The current data has none, so the agent says it is not on record |
| `compare_vehicles` | Compare models |
| `get_showroom_information` | Showroom details. Address, phone and hours are not filled in yet |
| `save_customer_details` | Save name, area, mobile number and number confirmation |
| `request_test_drive` | Record a request with the real date, or change the earlier one of this call (another time, day or car). Needs a name and a confirmed number. Staff must call back to confirm |

### Checks before a sentence is spoken

| Check | Effect |
|---|---|
| Lookup first | Text Claude writes before a data lookup is not spoken |
| Number check | A price or specification that is not in the tool results or the customer's own words is blocked |
| Save first | A reply that goes with a save is spoken only after the save succeeds |
| No self-talk | Notes to itself and remarks like "I have noted your name" are removed |

The number check covers figures with a unit, such as lakh or kmpl. It does not check other statements, and it checks that a number exists in the results, not that it belongs to the right car.

## 6. Where data is stored

| Data | Place | After a restart |
|---|---|---|
| Customer details (`customers`) | `data/customers.db` | Kept |
| Test-drive requests (`test_drive_requests`) | `data/customers.db` | Kept |
| Transcript (`conversation_messages`) | `data/customers.db` | Kept |
| Conversation memory during a call | RAM | **Lost** |
| Vehicle catalog | CSV, loaded into RAM at startup | Reloaded |
| Greeting and filler audio | `.cache/ack_audio/` | Kept. Re-recorded if the text or voice settings change |
| API keys | `.env` | Kept |

`customers.db`, `.env` and `.cache/` are excluded from Git. Microphone audio is not saved by the backend. Sarvam receives the customer's audio, Claude receives the conversation text including customer details, and Cartesia receives the agent's replies.

To view saved customers, run `python scripts/show_customers.py`.

## 7. API

| Method | Path | Purpose |
|---|---|---|
| WebSocket | `/api/v1/voice/ws` | Live call |
| POST | `/api/v1/voice/chat`, `/api/v1/voice/chat/stream` | Push-to-talk turn |
| POST | `/api/v1/voice/transcribe`, `/api/v1/voice/speak` | Speech to text only, text to speech only |
| GET | `/api/v1/voice/greeting`, `/api/v1/voice/ack` | Recorded phrases |
| POST | `/api/v1/agent/sessions` | Start a session |
| GET | `/api/v1/agent/sessions/{id}` | Session history |
| POST | `/api/v1/agent/sessions/{id}/messages` | Text chat message |
| POST | `/api/v1/agent/sessions/{id}/end` | End a session |
| GET | `/`, `/health`, `/docs` | Web page, status, API documentation |

## 8. Code map

```
backend/
  main.py                      builds and connects everything
  config/settings.py           all settings, read from .env
  api/routes/
    realtime_routes.py         live call WebSocket
    voice_routes.py            push-to-talk, upload, recorded phrases
    agent_routes.py            sessions and text chat
  services/
    realtime_session.py        live call: turns, interruptions, audio order
    voice_pipeline.py          push-to-talk pipeline
    audio_preprocessor.py      uploaded audio checks and conversion
    greeting.py                greeting, once per session
    spoken_fallbacks.py        recorded "one moment" and "please repeat" phrases
    echo_guard.py              recognises the agent's own voice in the microphone
    ack_audio.py               recorded phrase cache
    session_manager.py         conversation memory
  agent/
    orchestrator.py            Claude and tool loop, checks
    prompts.py                 Claude's instructions and greeting text
    tools.py                   the 8 tools
    language.py                reply language
    romanised_examples.json    example sentences for Telugu and Hindi in English letters
    phone_turns.py             mobile number turns without Claude
    booking.py                 test-drive dates and the reply to a recorded request
    vocabulary.py              speech recognition hints, repairs, early lookups
    fact_check.py              number check
    sentence_chunker.py        splits replies into sentences
  integrations/                Sarvam, Claude and Cartesia clients
  database/                    vehicle catalog and customer store
  tests/                       550 tests, outside services faked
frontend/                      index.html, audio-capture-worklet.js
scripts/                       show customers, speed benchmark, data parser
data/                          vehicle CSV and JSON, customers.db (not in Git)
```

## 9. Current limits

| Limit | What it means |
|---|---|
| No login on the web page or API | Safe on your own PC only. Add access control before putting it online |
| One process, call memory in RAM | A restart during a call loses the conversation. Saved details remain |
| Customer records are per call | A returning customer is treated as new |
| Customer details are not encrypted | Anyone who can open `customers.db` can read names and numbers |
| Prices are New Delhi test data | Scraped from CarDekho, not the dealership's official quotes |
| No phone line | Calls work through the web page only |
| `/voice/chat` and text messages (`/agent/sessions/{id}/messages`) | Older reply path, not used by the web page: Claude writes the number and test-drive replies there too |
| Internet drop | Speech recognition reconnects by itself, but speech during the gap can be lost |
| Early lookup needs the model name in English letters | Questions in Telugu or Hindi script, such as "క్రెటా ధర ఎంత?", usually need a second Claude call, so they take longer |
| Hindi full stop (।) is not a sentence break | Hindi replies can reach the voice in larger pieces, which can delay the first audio |
