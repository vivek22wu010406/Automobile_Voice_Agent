"""Stage 2 tests: parallel independent tools, sequential bookings, duplicate booking protection."""

import asyncio
from dataclasses import dataclass, field
import json
import time
from typing import Any

from backend.agent.orchestrator import AgentOrchestrator
from backend.agent.tools import DealershipToolRunner
from backend.config.settings import Settings
from backend.database.repository import DealershipRepository
from backend.integrations.claude_client import ClaudeClient
from backend.services.session_manager import SessionManager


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
class FakeMessage:
    content: list[Any]
    stop_reason: str


class ScriptedClaude(ClaudeClient):
    def __init__(self, settings: Settings, handler) -> None:
        super().__init__(settings)
        self._handler = handler

    async def create_message(self, system_prompt, messages, tools=None):
        return self._handler(messages)


class SlowToolRunner:
    """Read tools sleep 0.2 s; tracks concurrency so we can assert parallel vs sequential."""

    sequential_tools = frozenset({"book_test_drive"})

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.max_active_during_booking = 0
        self.order: list[str] = []

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        return [{"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}}
                for n in ("get_vehicle_price", "check_vehicle_availability", "get_showroom_information", "book_test_drive")]

    async def execute(self, tool_name: str, tool_input: dict[str, Any], session_id: str) -> str:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if tool_name == "book_test_drive":
            self.max_active_during_booking = max(self.max_active_during_booking, self.active)
        try:
            await asyncio.sleep(0.2)
            self.order.append(tool_name)
            return json.dumps({"tool": tool_name, "ok": True})
        finally:
            self.active -= 1


def make_settings() -> Settings:
    return Settings(ANTHROPIC_API_KEY="sk-ant-test", DEALERSHIP_NAME="Apex Horizon Motors", DEALERSHIP_CITY="Bengaluru")


async def test_independent_tools_run_in_parallel_and_results_keep_order() -> None:
    settings = make_settings()
    runner = SlowToolRunner()
    captured: dict[str, Any] = {}

    def handler(messages):
        last = messages[-1]["content"]
        if isinstance(last, str):
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="a", name="get_vehicle_price", input={"model_name": "Creta"}),
                    FakeToolUseBlock(id="b", name="check_vehicle_availability", input={"model_name": "Creta"}),
                    FakeToolUseBlock(id="c", name="get_showroom_information", input={}),
                ],
            )
        captured["results"] = last
        return FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Done.")])

    orch = AgentOrchestrator(settings, ScriptedClaude(settings, handler), SessionManager(), runner)
    started = time.perf_counter()
    result = await orch.process_message("Price, stock and showroom for Creta?")
    elapsed = time.perf_counter() - started

    assert runner.max_active == 3  # all three ran concurrently
    assert elapsed < 0.45  # ~0.2 s parallel instead of ~0.6 s sequential
    assert [r["tool_use_id"] for r in captured["results"]] == ["a", "b", "c"]
    assert result.tools_used == ["get_vehicle_price", "check_vehicle_availability", "get_showroom_information"]


async def test_booking_runs_alone_after_parallel_reads() -> None:
    settings = make_settings()
    runner = SlowToolRunner()

    def handler(messages):
        if isinstance(messages[-1]["content"], str):
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="b1", name="book_test_drive", input={}),
                    FakeToolUseBlock(id="r1", name="check_vehicle_availability", input={}),
                    FakeToolUseBlock(id="r2", name="get_showroom_information", input={}),
                ],
            )
        return FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Booked.")])

    orch = AgentOrchestrator(settings, ScriptedClaude(settings, handler), SessionManager(), runner)
    await orch.process_message("Book it")

    assert runner.max_active_during_booking == 1  # booking never overlapped with other tools
    assert runner.order[-1] == "book_test_drive"  # reads first, booking after


async def test_duplicate_booking_request_is_not_executed_twice() -> None:
    repo = DealershipRepository()
    runner = DealershipToolRunner(repository=repo)
    args = {
        "customer_name": "Kavya Reddy",
        "customer_phone": "+91 98450 12345",
        "model_name": "Creta",
        "variant_name": "SX",
        "preferred_date": "Tomorrow",
        "preferred_time": "10:30 AM",
    }

    first, second = await asyncio.gather(
        runner.execute("book_test_drive", args, session_id="s1"),
        runner.execute("book_test_drive", {**args, "customer_phone": "+919845012345"}, session_id="s1"),
    )
    r1, r2 = json.loads(first), json.loads(second)

    assert r1["success"] is True and r2["success"] is True
    assert r1["booking"]["booking_id"] == r2["booking"]["booking_id"]
    assert r2.get("duplicate_request") is True or r1.get("duplicate_request") is True
    assert len(repo.list_bookings()) == 1

    # A different customer for the same (now taken) slot still fails cleanly.
    other = json.loads(await runner.execute("book_test_drive", {**args, "customer_name": "Priya"}, session_id="s2"))
    assert other["success"] is False
    assert len(repo.list_bookings()) == 1
