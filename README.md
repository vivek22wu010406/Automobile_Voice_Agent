# Bharath Hyundai Motors: AI Voice Agent (MVP)

A voice agent for a car dealership. Customers talk to it in **English, Telugu or Hindi**, and can switch language at any time. It answers questions about cars and prices, takes the customer's name, area and mobile number, and records test-drive requests for the sales team.

**Status:** MVP for demonstrations and supervised trials. See [Current limits](#current-limits) before using it with real customers.

## How it works

```text
Customer's microphone (web page)
        |  live audio over a WebSocket
        v
FastAPI backend --> Sarvam     speech to text
        |       --> Claude     understands and answers, using the dealership's own data
        |       --> Cartesia   text to speech
        v
Customer hears the reply, and can interrupt at any time
```

- **Claude** understands the customer and writes most replies.
- **The backend** does what must be exact or fast: counting and checking the mobile number, confirming it, confirming a simple test-drive request, choosing the reply language, and blocking prices that are not in our data.

Details and diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Main features

| Feature | How it behaves |
|---|---|
| Languages | Decided for every message, also when speech recognition writes Telugu or Hindi in English letters |
| Mobile number | Checked by code (10 digits, starts with 6 to 9), read back, saved as confirmed only after "yes" |
| Test drive | Saved with the real date ("tomorrow" becomes "22 December 2026"); the sales team calls back to confirm. Changing the time, day or car changes the same request |
| Interruptions | The agent stops when it hears real words, and carries on after a cough or other sound |
| Prices | Come from the vehicle data; a price that is not there is not spoken |

## Run it

Needs Python 3.11 or 3.12 and API keys for Anthropic, Sarvam and Cartesia.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in the keys and the voice ID in `.env` (never commit this file), then start the server:

```powershell
python -m uvicorn backend.main:app --port 8000
```

Open http://localhost:8000 and click **Start Live Conversation**. API documentation is at http://localhost:8000/docs.

## Test it

```powershell
python -m pytest
```

550 tests. Sarvam, Claude and Cartesia are replaced by stand-ins, so no keys are needed and nothing is charged.

`scripts/voice_benchmark.py` measures speed with the real services (this uses paid API calls).

## Saved customers

```powershell
python scripts/show_customers.py
```

Shows names, **full** phone numbers, test-drive requests and conversations from `data/customers.db`. This file holds personal data and is excluded from Git.

## Folders

| Folder | Contents |
|---|---|
| `backend/agent/` | The agent: Claude's instructions, tools, number and booking replies, language, price check |
| `backend/services/` | Live call, interruptions, greeting, recorded phrases, sessions |
| `backend/integrations/` | Sarvam, Claude and Cartesia clients |
| `backend/database/` | Vehicle catalog and customer store |
| `backend/api/` | Web routes |
| `backend/tests/` | Tests |
| `frontend/` | The web page |
| `data/` | Vehicle data ([about the data](data/README.md)) |
| `docs/` | Architecture |
| `scripts/` | Show saved customers, measure speed, rebuild the vehicle data |

## Current limits

- **No login or usage limits.** Run it only on a trusted computer until access control is added.
- **Customer details are stored unencrypted** in one SQLite file, and the server log contains what customers say.
- **Vehicle prices are test data** (New Delhi, from a public website), not the dealership's quotes.
- **A server restart ends calls in progress.** Saved details are kept.
- **No phone line yet.** Calls work through the web page.
- Not tested with many calls at the same time.

## Next steps

1. Access control and usage limits
2. Split the longest files (`orchestrator.py`, `realtime_session.py`, `tools.py`, `index.html`)
3. Run the tests automatically on GitHub
4. Phone line
