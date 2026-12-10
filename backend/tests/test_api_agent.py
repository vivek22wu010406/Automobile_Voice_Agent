"""Phase 4 integration tests for FastAPI agent routes, schemas, Swagger UI, and error handling."""

from dataclasses import dataclass, field
import json
from typing import Any

from fastapi.testclient import TestClient

from backend.config.settings import Settings
from backend.integrations.claude_client import ClaudeClient, LLMRateLimitError
from backend.main import create_app


@dataclass
class FakeTextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class FakeToolUseBlock:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeUsage:
    input_tokens: int = 110
    output_tokens: int = 45


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ScriptedClaudeClient(ClaudeClient):
    """Deterministic Claude test double for FastAPI endpoint testing."""

    def __init__(self, settings: Settings, handler) -> None:
        super().__init__(settings)
        self._handler = handler

    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> FakeMessage:
        return self._handler(messages)


def make_test_settings(api_key: str = "sk-ant-test-key") -> Settings:
    return Settings(
        ANTHROPIC_API_KEY=api_key,
        SARVAM_API_KEY="",
        CARTESIA_API_KEY="",
        DEALERSHIP_NAME="Apex Horizon Motors",
        DEALERSHIP_CITY="Bengaluru",
    )


def test_health_docs_and_openapi_paths() -> None:
    """Verify /health, Swagger /docs, and all 5 expected OpenAPI paths."""
    app = create_app(settings=make_test_settings(api_key=""))
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["phase"] == "phase-8-mvp"
    assert health["anthropic_configured"] is False
    assert health["sarvam_configured"] is False
    assert health["cartesia_configured"] is False

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "SwaggerUIBundle" in docs_resp.text

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = set(openapi_resp.json()["paths"].keys())
    assert paths == {
        "/api/v1/agent/sessions",
        "/api/v1/agent/sessions/{session_id}/messages",
        "/api/v1/agent/sessions/{session_id}",
        "/api/v1/agent/sessions/{session_id}/end",
        "/api/v1/voice/transcribe",
        "/api/v1/voice/speak",
        "/api/v1/voice/ack",
        "/api/v1/voice/greeting",
        "/api/v1/voice/chat",
        "/api/v1/voice/chat/stream",
        "/health",
    }


def test_http_multiturn_conversation_and_tool_calling() -> None:
    """Verify session start -> Turn 1 Creta availability -> Turn 2 SX price + showroom -> history -> end."""
    settings = make_test_settings()

    def handler(messages: list[dict[str, Any]]) -> FakeMessage:
        last = messages[-1]["content"]

        # Turn 1: availability check
        if isinstance(last, str) and "hyundai creta" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(
                        id="t1",
                        name="check_vehicle_availability",
                        input={"model_name": "Creta"},
                    )
                ],
            )
        if isinstance(last, list) and len(last) == 1 and last[0].get("tool_use_id") == "t1":
            payload = json.loads(last[0]["content"])
            assert payload["found"] is True
            return FakeMessage(
                stop_reason="end_turn",
                content=[
                    FakeTextBlock(
                        text="Yes, the Hyundai Creta is available in our showroom. Which variant would you like to check?"
                    )
                ],
            )

        # Turn 2: parallel price + showroom info
        if isinstance(last, str) and "creta sx" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(
                        id="t2a",
                        name="get_vehicle_price",
                        input={"model_name": "Creta", "variant_name": "SX", "fuel_type": "Petrol"},
                    ),
                    FakeToolUseBlock(
                        id="t2b",
                        name="get_showroom_information",
                        input={},
                    ),
                ],
            )
        if isinstance(last, list) and len(last) == 2:
            price_data = json.loads(last[0]["content"])
            showroom_data = json.loads(last[1]["content"])
            assert price_data["matches"][0]["variants"][0]["ex_showroom_price_inr"] == 1590000
            assert showroom_data["showroom"]["city"] == "Bengaluru"
            return FakeMessage(
                stop_reason="end_turn",
                content=[
                    FakeTextBlock(
                        text="The Creta SX Petrol is 15.90 lakh ex-showroom, and our Indiranagar showroom is open 9:30 AM to 8:00 PM."
                    )
                ],
            )

        raise AssertionError(f"Unexpected conversation state: {messages}")

    app = create_app(settings=settings, claude_client=ScriptedClaudeClient(settings, handler))
    client = TestClient(app)

    # Start session
    start_resp = client.post("/api/v1/agent/sessions", json={})
    assert start_resp.status_code == 201
    start_data = start_resp.json()
    session_id = start_data["session_id"]
    assert start_data["status"] == "active"
    assert "Apex Horizon Motors" in start_data["greeting"]

    # Turn 1
    turn1 = client.post(
        f"/api/v1/agent/sessions/{session_id}/messages",
        json={"message": "Do you have a Hyundai Creta?"},
    )
    assert turn1.status_code == 200
    assert turn1.json()["tools_used"] == ["check_vehicle_availability"]
    assert turn1.json()["turn_count"] == 1

    # Turn 2
    turn2 = client.post(
        f"/api/v1/agent/sessions/{session_id}/messages",
        json={"message": "What is the price of the Creta SX and where is your showroom?"},
    )
    assert turn2.status_code == 200
    assert turn2.json()["tools_used"] == ["get_vehicle_price", "get_showroom_information"]
    assert turn2.json()["turn_count"] == 2
    assert "15.90 lakh" in turn2.json()["reply_text"]

    # Inspect history
    hist_resp = client.get(f"/api/v1/agent/sessions/{session_id}")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["turn_count"] == 2
    assert len(hist["messages"]) == 8

    # End session & confirm further messages return 409
    end_resp = client.post(f"/api/v1/agent/sessions/{session_id}/end")
    assert end_resp.status_code == 200
    assert end_resp.json()["status"] == "ended"
    assert end_resp.json()["ended_at"] is not None

    after_end = client.post(
        f"/api/v1/agent/sessions/{session_id}/messages",
        json={"message": "One more question"},
    )
    assert after_end.status_code == 409


def test_http_validation_and_error_mapping() -> None:
    """Verify 422, 404, 409, 503, and 429 HTTP error responses."""
    # 1. Missing Anthropic key -> 503
    no_key_app = create_app(settings=make_test_settings(api_key=""))
    no_key_client = TestClient(no_key_app)

    sess_id = no_key_client.post("/api/v1/agent/sessions", json={"session_id": "custom-1"}).json()["session_id"]

    # Duplicate session ID -> 409
    dup_resp = no_key_client.post("/api/v1/agent/sessions", json={"session_id": "custom-1"})
    assert dup_resp.status_code == 409

    # Whitespace message -> 422
    blank_resp = no_key_client.post(
        f"/api/v1/agent/sessions/{sess_id}/messages",
        json={"message": "   "},
    )
    assert blank_resp.status_code == 422

    # Unknown session ID -> 404 across endpoints
    assert no_key_client.post("/api/v1/agent/sessions/missing/messages", json={"message": "Hi"}).status_code == 404
    assert no_key_client.get("/api/v1/agent/sessions/missing").status_code == 404
    assert no_key_client.post("/api/v1/agent/sessions/missing/end").status_code == 404

    # Missing key during message -> 503 and session history remains clean
    no_key_msg = no_key_client.post(
        f"/api/v1/agent/sessions/{sess_id}/messages",
        json={"message": "Hello"},
    )
    assert no_key_msg.status_code == 503
    assert no_key_client.get(f"/api/v1/agent/sessions/{sess_id}").json()["messages"] == []

    # 2. Rate limit error -> 429
    class RateLimitClaude(ClaudeClient):
        async def create_message(self, system_prompt, messages, tools=None):
            raise LLMRateLimitError("Rate limit hit")

    rl_settings = make_test_settings()
    rl_app = create_app(settings=rl_settings, claude_client=RateLimitClaude(rl_settings))
    rl_client = TestClient(rl_app)
    rl_sess = rl_client.post("/api/v1/agent/sessions", json={}).json()["session_id"]
    rl_resp = rl_client.post(f"/api/v1/agent/sessions/{rl_sess}/messages", json={"message": "Hello"})
    assert rl_resp.status_code == 429
