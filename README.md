# Automobile Dealership AI Voice Agent — MVP

A modular, voice-first AI customer-care agent for automobile dealerships built with **Python**, **FastAPI**, **Anthropic Claude**, **Sarvam AI (STT)**, and **Cartesia AI (TTS)**.

---

## Architecture & Strict Service Separation

```text
Customer Microphone / Upload (frontend/index.html)
   │  16-bit PCM WAV (or compressed audio upload)
   ▼
AudioPreprocessor  [backend/services/audio_preprocessor.py]  (Provider-independent)
   ├─ Empty / size / magic-byte format validation
   ├─ Stereo-to-mono downmixing & resampling to 16 kHz (8 kHz telephony preserved)
   └─ RMS dBFS volume check & 20 ms frame silence detection
   │
   ▼
SarvamSTTClient    [backend/integrations/sarvam_client.py]   (Sarvam AI — STT ONLY)
   └─ Transcribes English (en-IN), Telugu (te-IN), or auto-detected speech
   │
   ▼
AgentOrchestrator  [backend/agent/orchestrator.py]
   ├─ SessionManager [backend/services/session_manager.py]   (Per-session history & locks)
   ├─ ClaudeClient   [backend/integrations/claude_client.py] (Anthropic Claude — LLM ONLY)
   └─ DealershipToolRunner [backend/agent/tools.py]          (7 Pydantic-validated tools)
        └─ DealershipRepository [backend/database/repository.py] -> mock_data.py
   │
   ▼
CartesiaTTSClient  [backend/integrations/cartesia_client.py] (Cartesia AI — TTS ONLY)
   └─ Converts Claude's spoken-style reply into playable WAV audio
```

Each AI provider is isolated in its own integration module:
- **Sarvam AI**: Speech-to-Text only (`saaras:v4`).
- **Anthropic Claude**: Conversation reasoning, memory, and tool selection only (`claude-sonnet-4-6`).
- **Cartesia AI**: Text-to-Speech only (`sonic-3.6`, 8 kHz `pcm_s16le` WAV via `https://api.cartesia.ai/tts/bytes`).
- **AudioPreprocessor**: Zero-dependency Python stdlib audio normalizer independent of any speech provider.

---

## Folder Structure

```text
Automobile_Voice_Agent/
├── backend/
│   ├── main.py                      # FastAPI composition root, router registration, /health, UI route
│   ├── config/
│   │   ├── settings.py              # Pydantic Settings loading .env (SecretStr keys)
│   │   └── logging_utils.py         # PII/secret redaction helpers for safe logs
│   ├── schemas/
│   │   ├── agent.py                 # Session, message, history, and health schemas
│   │   └── voice.py                 # Transcribe, speak, and voice-chat schemas
│   ├── database/
│   │   ├── models.py                # VehicleModel, VehicleVariant, ShowroomInfo, TestDriveSlot, TestDriveBooking
│   │   ├── mock_data.py             # Temporary in-memory dealership catalog (non-persistent)
│   │   └── repository.py            # BaseDealershipRepository + InMemoryDealershipRepository
│   ├── integrations/
│   │   ├── claude_client.py         # Anthropic Claude async wrapper
│   │   ├── sarvam_client.py         # Sarvam AI STT async wrapper
│   │   └── cartesia_client.py       # Cartesia AI TTS async wrapper
│   ├── agent/
│   │   ├── prompts.py               # Voice-friendly dealership executive system prompt
│   │   ├── tools.py                 # 7 Pydantic-validated dealership tools + DealershipToolRunner
│   │   └── orchestrator.py          # Multi-turn & multi-tool AgentOrchestrator loop
│   ├── services/
│   │   ├── session_manager.py       # BaseSessionManager + InMemorySessionManager
│   │   ├── audio_preprocessor.py    # Provider-agnostic audio validation & normalization
│   │   └── voice_pipeline.py        # End-to-end Preprocess -> STT -> Agent -> TTS coordinator
│   ├── api/routes/
│   │   ├── agent_routes.py          # /api/v1/agent/* endpoints
│   │   └── voice_routes.py          # /api/v1/voice/* endpoints
│   └── tests/
│       ├── test_agent.py
│       ├── test_tools.py
│       ├── test_api_agent.py
│       ├── test_audio_preprocessor.py
│       ├── test_sarvam.py
│       ├── test_cartesia.py
│       └── test_voice_pipeline.py
├── frontend/
│   └── index.html                   # Minimal vanilla HTML/JS microphone recorder & speaker player
├── requirements.txt
├── pytest.ini
├── .gitignore
└── .env                             # Local API keys (ignored by Git)
```

---

## Dealership Agent Tools

1. `search_vehicles` — filter by brand, model, category, fuel type, transmission (`Automatic` matches `Automatic`, `IVT`, `DCT`, `AMT`, `e-CVT`), or max ex-showroom budget.
2. `get_vehicle_details` — full variant lineup, specs, mileage, colors, and features.
3. `get_vehicle_price` — official ex-showroom and on-road prices in INR.
4. `check_vehicle_availability` — live stock counts, stock status, and waiting weeks.
5. `get_test_drive_slots` — eligible models and open test-drive dates/times.
6. `book_test_drive` — validates customer name, phone (`>= 7` digits), model, and open slot before confirming a booking.
7. `get_showroom_information` — dealership address, working hours, test-drive hours, contact info, and departments.

> **Note on Persistence:** `backend/database/mock_data.py` (`InMemoryDealershipRepository`) and `InMemorySessionManager` store data in Python memory only. They are temporary for the MVP and reset when the application restarts.

---

## Setup & Running Locally

1. **Install dependencies** (Python 3.11+):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Configure API keys** in `.env` (never commit `.env` or expose keys in frontend/logs):
   ```env
   ANTHROPIC_API_KEY=your_anthropic_api_key
   SARVAM_API_KEY=your_sarvam_api_key
   CARTESIA_API_KEY=your_cartesia_api_key
   ```
3. **Start the FastAPI server**:
   ```powershell
   python -m uvicorn backend.main:app --reload --port 8000
   ```
4. **Open in your browser**:
   - **Microphone Voice UI:** http://127.0.0.1:8000/
   - **Swagger API Docs:** http://127.0.0.1:8000/docs
   - **Health Check:** http://127.0.0.1:8000/health

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness & boolean key configuration check |
| `POST` | `/api/v1/agent/sessions` | Start a new conversation session |
| `POST` | `/api/v1/agent/sessions/{session_id}/messages` | Send a text message to an existing session |
| `GET` | `/api/v1/agent/sessions/{session_id}` | Retrieve session metadata & full conversation history |
| `POST` | `/api/v1/agent/sessions/{session_id}/end` | End a session while preserving history |
| `POST` | `/api/v1/voice/transcribe` | Preprocess audio + transcribe with Sarvam STT |
| `POST` | `/api/v1/voice/speak` | Synthesize text into WAV audio with Cartesia TTS |
| `POST` | `/api/v1/voice/chat` | Full voice turn: Preprocess -> Sarvam -> Claude + Tools -> Cartesia |

---

## Running Tests

```powershell
python -m pytest -v
```

---

## Future Roadmap (Not Yet Implemented)
- PostgreSQL persistence via a `BaseDealershipRepository` implementation
- Redis-backed `BaseSessionManager` for distributed / concurrent multi-user sessions
- Telephony integration (Twilio incoming & outgoing calls)
- Multi-dealership support and authentication/authorization
