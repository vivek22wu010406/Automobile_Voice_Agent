"""Phase 2 unit tests for Settings, logging safety, ClaudeClient, SessionManager, and AgentOrchestrator."""

from dataclasses import dataclass, field
import json
import logging
from typing import Any

import pytest

from backend.agent.orchestrator import AgentOrchestrator
from backend.config.logging_utils import mask_sensitive_text, sanitize_for_log
from backend.config.settings import Settings
from backend.integrations.claude_client import (
    ClaudeClient,
    ConfigurationError,
    LLMRateLimitError,
)
from backend.services.session_manager import (
    SessionEndedError,
    SessionExistsError,
    SessionManager,
)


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
    input_tokens: int = 100
    output_tokens: int = 40


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ScriptedClaudeClient(ClaudeClient):
    """Deterministic test double replacing live Anthropic API calls."""

    def __init__(self, settings: Settings, handler) -> None:
        super().__init__(settings)
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> FakeMessage:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "message_count": len(messages),
                "tools": tools,
            }
        )
        return self._handler(messages)


class StubToolRunner:
    """In-memory ToolRunner double for Phase 2 orchestrator testing."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.executed: list[tuple[str, dict[str, Any], str]] = []
        self._definitions = [
            {
                "name": "search_vehicles",
                "description": "Search dealership vehicles.",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "name": "get_vehicle_price",
                "description": "Get vehicle price.",
                "input_schema": {"type": "object", "properties": {"model_name": {"type": "string"}}},
            },
            {
                "name": "check_vehicle_availability",
                "description": "Check vehicle stock.",
                "input_schema": {"type": "object", "properties": {"model_name": {"type": "string"}}},
            },
        ]

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        return self._definitions

    async def execute(self, tool_name: str, tool_input: dict[str, Any], session_id: str) -> str:
        self.executed.append((tool_name, tool_input, session_id))
        if self.fail_on == tool_name:
            raise RuntimeError("Simulated tool failure")
        if tool_name == "check_vehicle_availability":
            return json.dumps({"found": True, "model": tool_input.get("model_name"), "in_stock": True, "stock_count": 2})
        if tool_name == "get_vehicle_price":
            return json.dumps({"found": True, "ex_showroom_inr": 1590000, "on_road_inr": 1910000})
        return json.dumps({"found": True, "matches": [{"brand": "Hyundai", "model_name": "Creta"}]})


def make_settings(max_tool_iterations: int = 5, max_messages: int = 60) -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="sk-ant-test-secret-value",
        SARVAM_API_KEY="your_sarvam_api_key_here",
        CARTESIA_API_KEY="",
        DEALERSHIP_NAME="Apex Horizon Motors",
        DEALERSHIP_CITY="Bengaluru",
        max_tool_iterations=max_tool_iterations,
        max_conversation_messages=max_messages,
    )


def test_settings_secret_masking_and_placeholder_detection() -> None:
    settings = make_settings()
    assert settings.has_anthropic_key() is True
    assert settings.has_sarvam_key() is False
    assert settings.has_cartesia_key() is False
    assert "sk-ant-test-secret-value" not in repr(settings)


def test_logging_redaction_preserves_ids_and_dates() -> None:
    sample = (
        "Customer +919876543210 (buyer@example.com) key sk-ant-abc123XYZ "
        "booked on 2026-12-04 for session a56732b6-9d9b-401b-a16f-fd7f6a6bf27a"
    )
    masked = mask_sensitive_text(sample)
    assert "9876543210" not in masked
    assert "buyer@example.com" not in masked
    assert "sk-ant-abc123XYZ" not in masked
    assert "***3210" in masked
    assert "***@example.com" in masked
    assert "[REDACTED_SECRET]" in masked
    assert "2026-12-04" in masked
    assert "a56732b6-9d9b-401b-a16f-fd7f6a6bf27a" in masked

    sanitized = sanitize_for_log(
        {
            "session_id": "a56732b6-9d9b-401b-a16f-fd7f6a6bf27a",
            "created_at": "2026-12-04T11:30:00Z",
            "customer_phone": "+919876543210",
            "api_key": "sk-ant-abc",
        }
    )
    assert sanitized["session_id"] == "a56732b6-9d9b-401b-a16f-fd7f6a6bf27a"
    assert sanitized["created_at"] == "2026-12-04T11:30:00Z"
    assert sanitized["customer_phone"] == "***3210"
    assert sanitized["api_key"] == "[REDACTED]"


async def test_session_manager_lifecycle_isolation_and_trimming() -> None:
    manager = SessionManager(max_messages=4)

    s1 = await manager.create_session("sess-1")
    with pytest.raises(SessionExistsError):
        await manager.create_session("sess-1")

    s2 = await manager.create_session("sess-2")
    manager.append_message(s1, "user", "First message")
    manager.append_message(s1, "assistant", [{"type": "text", "text": "Reply 1"}])
    manager.append_message(s1, "user", "Second message")
    manager.append_message(s1, "assistant", [{"type": "tool_use", "id": "t1", "name": "search_vehicles", "input": {}}])
    manager.append_message(s1, "user", [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}])
    manager.append_message(s1, "user", "Third message")

    # Trimmed history must always start on a plain string user turn
    assert s1.messages[0]["role"] == "user"
    assert isinstance(s1.messages[0]["content"], str)
    assert len(s2.messages) == 0

    ended = await manager.end_session("sess-1")
    assert ended is not None and ended.status == "ended"
    assert await manager.delete_session("sess-2") is True
    assert await manager.get_session("sess-2") is None


async def test_claude_client_requires_api_key_and_serializes_blocks() -> None:
    import inspect
    import anthropic

    client = ClaudeClient(Settings(ANTHROPIC_API_KEY=""))
    with pytest.raises(ConfigurationError):
        await client.create_message("sys", [{"role": "user", "content": "hi"}])

    # Verify ClaudeClient passes only parameters accepted by installed anthropic SDK
    sdk_sig = inspect.signature(anthropic.AsyncAnthropic(api_key="test").messages.create)
    captured_kwargs: dict[str, Any] = {}

    class _FakeMessages:
        async def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            sdk_sig.bind(**kwargs)
            return FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="ok")])

    class _FakeSDK:
        messages = _FakeMessages()

    live_shape_client = ClaudeClient(make_settings())
    live_shape_client._client = _FakeSDK()  # type: ignore[assignment]
    await live_shape_client.create_message("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert "temperature" not in captured_kwargs

    serialized = ClaudeClient.serialize_content_blocks(
        [
            FakeTextBlock(text="Hello"),
            FakeToolUseBlock(id="tool_1", name="search_vehicles", input={"query": "Creta"}),
        ]
    )
    assert serialized == [
        {"type": "text", "text": "Hello"},
        {"type": "tool_use", "id": "tool_1", "name": "search_vehicles", "input": {"query": "Creta"}},
    ]


async def test_orchestrator_basic_and_multiturn_context() -> None:
    settings = make_settings()
    sessions = SessionManager()

    def handler(messages: list[dict[str, Any]]) -> FakeMessage:
        if len(messages) == 1:
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="Hello! Welcome to Apex Horizon Motors. How may I assist you?")],
            )
        assert messages[0]["content"] == "Hi, I want an SUV."
        return FakeMessage(
            stop_reason="end_turn",
            content=[FakeTextBlock(text="For an SUV, we have the Hyundai Creta and Tata Nexon.")],
        )

    claude = ScriptedClaudeClient(settings, handler)
    orchestrator = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions)

    r1 = await orchestrator.process_message("Hi, I want an SUV.")
    assert r1.turn_count == 1
    assert r1.tools_used == []

    r2 = await orchestrator.process_message("What models do you suggest?", session_id=r1.session_id)
    assert r2.session_id == r1.session_id
    assert r2.turn_count == 2
    assert "Hyundai Creta" in r2.reply_text


async def test_orchestrator_single_parallel_and_sequential_tool_calls() -> None:
    settings = make_settings()
    sessions = SessionManager()
    runner = StubToolRunner()

    def handler(messages: list[dict[str, Any]]) -> FakeMessage:
        last = messages[-1]["content"]

        # Turn 1: single tool call
        if isinstance(last, str) and "creta available" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta"})
                ],
            )
        if isinstance(last, list) and len(last) == 1 and last[0].get("tool_use_id") == "t1":
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="Yes, we have 2 units of the Hyundai Creta in stock.")],
            )

        # Turn 2: parallel tool calls followed by a sequential tool call
        if isinstance(last, str) and "price and details" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="p1", name="search_vehicles", input={"query": "Creta"}),
                    FakeToolUseBlock(id="p2", name="get_vehicle_price", input={"model_name": "Creta"}),
                ],
            )
        if isinstance(last, list) and len(last) == 2:
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="s3", name="check_vehicle_availability", input={"model_name": "Creta"})
                ],
            )
        if isinstance(last, list) and len(last) == 1 and last[0].get("tool_use_id") == "s3":
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="The Creta SX starts at 15.90 lakh ex-showroom and is in stock.")],
            )

        raise AssertionError(f"Unexpected message state: {messages}")

    orchestrator = AgentOrchestrator(
        settings=settings,
        claude_client=ScriptedClaudeClient(settings, handler),
        session_manager=sessions,
        tool_runner=runner,
    )

    t1 = await orchestrator.process_message("Is the Hyundai Creta available?", session_id="s-tools")
    assert t1.tools_used == ["check_vehicle_availability"]

    t2 = await orchestrator.process_message("Give me its price and details.", session_id="s-tools")
    assert t2.tools_used == ["search_vehicles", "get_vehicle_price", "check_vehicle_availability"]
    assert len(runner.executed) == 4


async def test_orchestrator_tool_failure_loop_cap_ended_session_and_rollback(caplog) -> None:
    settings = make_settings(max_tool_iterations=2)
    sessions = SessionManager()

    # 1. Tool exception is caught and fed back to Claude as a JSON error tool_result
    failing_runner = StubToolRunner(fail_on="check_vehicle_availability")

    def tool_fail_handler(messages: list[dict[str, Any]]) -> FakeMessage:
        last = messages[-1]["content"]
        if isinstance(last, str):
            return FakeMessage(
                stop_reason="tool_use",
                content=[FakeToolUseBlock(id="tf1", name="check_vehicle_availability", input={"model_name": "Creta"})],
            )
        err_payload = json.loads(last[0]["content"])
        assert err_payload["success"] is False
        assert "Simulated tool failure" in err_payload["error"]
        return FakeMessage(
            stop_reason="end_turn",
            content=[FakeTextBlock(text="Sorry, I could not check live stock right now.")],
        )

    orch = AgentOrchestrator(
        settings=settings,
        claude_client=ScriptedClaudeClient(settings, tool_fail_handler),
        session_manager=sessions,
        tool_runner=failing_runner,
    )
    with caplog.at_level(logging.INFO):
        res = await orch.process_message("Check stock for +919876543210", session_id="s-err")
    assert "could not check live stock" in res.reply_text
    assert "9876543210" not in caplog.text

    # 2. Blank message raises ValueError
    with pytest.raises(ValueError):
        await orch.process_message("   ", session_id="s-err")

    # 3. Ended session rejects further messages
    await sessions.end_session("s-err")
    with pytest.raises(SessionEndedError):
        await orch.process_message("Hello again", session_id="s-err")

    # 4. Infinite tool loop hits max_tool_iterations gracefully
    def infinite_handler(_messages: list[dict[str, Any]]) -> FakeMessage:
        return FakeMessage(
            stop_reason="tool_use",
            content=[FakeToolUseBlock(id="inf", name="search_vehicles", input={"query": "SUV"})],
        )

    loop_orch = AgentOrchestrator(
        settings=settings,
        claude_client=ScriptedClaudeClient(settings, infinite_handler),
        session_manager=sessions,
        tool_runner=StubToolRunner(),
    )
    loop_res = await loop_orch.process_message("Search forever", session_id="s-loop")
    assert len(loop_res.tools_used) == 2
    assert "rephrase" in loop_res.reply_text.lower()

    # 5. LLM error rolls back session messages cleanly
    class FailingClaude(ClaudeClient):
        async def create_message(self, system_prompt, messages, tools=None):
            raise LLMRateLimitError("Rate limit")

    rb_orch = AgentOrchestrator(
        settings=settings,
        claude_client=FailingClaude(settings),
        session_manager=sessions,
    )
    with pytest.raises(LLMRateLimitError):
        await rb_orch.process_message("Hi", session_id="s-rollback")

    rb_session = await sessions.get_session("s-rollback")
    assert rb_session is not None
    assert rb_session.messages == []
    assert rb_session.turn_count == 0
