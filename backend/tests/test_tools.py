"""Phase 3 tests for mock dealership data, repository, 7 validated tools, and orchestrator wiring."""

from dataclasses import dataclass, field
import json
import logging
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
class FakeUsage:
    input_tokens: int = 120
    output_tokens: int = 50


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class ScriptedClaudeClient(ClaudeClient):
    """Deterministic test double simulating Claude tool selection."""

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


def make_runner() -> tuple[DealershipRepository, DealershipToolRunner]:
    repo = DealershipRepository(dealership_name="Apex Horizon Motors", city="Bengaluru")
    return repo, DealershipToolRunner(repository=repo)


async def test_search_vehicles_tool_filters() -> None:
    _, runner = make_runner()

    # Diesel automatic vehicles across brands
    raw = await runner.execute(
        "search_vehicles",
        {"fuel_type": "Diesel", "transmission": "Automatic"},
        session_id="s-search",
    )
    data = json.loads(raw)
    assert data["found"] is True
    models = {f"{m['brand']} {m['model_name']}" for m in data["matches"]}
    assert "Hyundai Creta" in models
    assert "Tata Nexon" in models

    # Brand + max budget filter
    budget_raw = await runner.execute(
        "search_vehicles",
        {"brand": "Hyundai", "max_price_inr": 1200000},
        session_id="s-search",
    )
    budget_data = json.loads(budget_raw)
    assert budget_data["found"] is True
    for model in budget_data["matches"]:
        for variant in model["variants"]:
            assert variant["ex_showroom_price_inr"] <= 1200000

    # Unknown brand
    none_raw = await runner.execute("search_vehicles", {"brand": "Ferrari"}, session_id="s-search")
    none_data = json.loads(none_raw)
    assert none_data["found"] is False
    assert none_data["matches"] == []


async def test_get_vehicle_details_and_price_and_availability() -> None:
    _, runner = make_runner()

    # Details
    det = json.loads(await runner.execute("get_vehicle_details", {"model_name": "Creta"}, session_id="s-det"))
    assert det["found"] is True
    assert len(det["matches"][0]["variants"]) == 6

    unk_det = json.loads(await runner.execute("get_vehicle_details", {"model_name": "Cybertruck"}, session_id="s-det"))
    assert unk_det["found"] is False

    # Price for SX & SX(O)
    price = json.loads(
        await runner.execute("get_vehicle_price", {"model_name": "Creta", "variant_name": "SX"}, session_id="s-price")
    )
    assert price["found"] is True
    assert price["currency"] == "INR"
    variant_names = {v["variant_name"] for v in price["matches"][0]["variants"]}
    assert "SX" in variant_names
    assert "SX(O)" in variant_names

    unk_price = json.loads(
        await runner.execute("get_vehicle_price", {"model_name": "Creta", "variant_name": "Z99"}, session_id="s-price")
    )
    assert unk_price["found"] is False

    # Availability: Petrol SX(O) in stock vs Diesel SX(O) backorder
    avail_petrol = json.loads(
        await runner.execute(
            "check_vehicle_availability",
            {"model_name": "Creta", "variant_name": "SX(O)", "fuel_type": "Petrol"},
            session_id="s-avail",
        )
    )
    assert avail_petrol["matches"][0]["variants"][0]["availability_status"] == "in_stock"
    assert avail_petrol["matches"][0]["variants"][0]["stock_count"] == 2

    avail_diesel = json.loads(
        await runner.execute(
            "check_vehicle_availability",
            {"model_name": "Creta", "variant_name": "SX(O)", "fuel_type": "Diesel"},
            session_id="s-avail",
        )
    )
    assert avail_diesel["matches"][0]["variants"][0]["availability_status"] == "backorder"
    assert avail_diesel["matches"][0]["variants"][0]["estimated_wait_weeks"] == 4


async def test_test_drive_slots_booking_validation_and_showroom_info() -> None:
    repo, runner = make_runner()

    # Showroom info
    showroom = json.loads(await runner.execute("get_showroom_information", {}, session_id="s-td"))
    assert showroom["found"] is True
    assert showroom["showroom"]["city"] == "Bengaluru"
    assert "Indiranagar" in showroom["showroom"]["address"]

    # Slots for Creta Tomorrow
    slots = json.loads(
        await runner.execute(
            "get_test_drive_slots",
            {"model_name": "Creta", "preferred_date": "Tomorrow"},
            session_id="s-td",
        )
    )
    assert slots["found"] is True
    assert slots["test_drive_available"] is True
    assert len(slots["available_slots"]) == 3

    # Unknown model slots
    unk_slots = json.loads(await runner.execute("get_test_drive_slots", {"model_name": "MarsRover"}, session_id="s-td"))
    assert unk_slots["found"] is False

    # Invalid phone rejected by Pydantic validation
    bad_phone = json.loads(
        await runner.execute(
            "book_test_drive",
            {
                "customer_name": "Aarav",
                "customer_phone": "123",
                "model_name": "Creta",
                "preferred_date": "Tomorrow",
                "preferred_time": "10:30 AM",
            },
            session_id="s-td",
        )
    )
    assert bad_phone["success"] is False
    assert "Invalid tool arguments" in bad_phone["error"]

    # Unknown tool rejected cleanly
    unk_tool = json.loads(await runner.execute("drop_database", {}, session_id="s-td"))
    assert unk_tool["success"] is False
    assert "Unknown tool" in unk_tool["error"]

    # Valid booking succeeds and consumes slot
    booking = json.loads(
        await runner.execute(
            "book_test_drive",
            {
                "customer_name": "Aarav Mehta",
                "customer_phone": "+919876543210",
                "model_name": "Creta",
                "variant_name": "SX",
                "preferred_date": "Tomorrow",
                "preferred_time": "10:30 AM",
            },
            session_id="s-td",
        )
    )
    assert booking["success"] is True
    assert booking["booking"]["status"] == "confirmed"
    assert len(repo.list_bookings()) == 1

    # Double-booking same slot fails cleanly
    double_book = json.loads(
        await runner.execute(
            "book_test_drive",
            {
                "customer_name": "Priya Nair",
                "customer_phone": "+919111222333",
                "model_name": "Creta",
                "preferred_date": "Tomorrow",
                "preferred_time": "10:30 AM",
            },
            session_id="s-td-2",
        )
    )
    assert double_book["success"] is False
    assert "not available" in double_book["error"].lower()


async def test_orchestrator_with_real_tools_and_mock_repository(caplog) -> None:
    """End-to-end Phase 3 orchestration: Creta availability -> SX price + slots -> book test drive."""
    settings = Settings(ANTHROPIC_API_KEY="sk-ant-test-key", DEALERSHIP_NAME="Apex Horizon Motors", DEALERSHIP_CITY="Bengaluru")
    repo, runner = make_runner()
    sessions = SessionManager()

    def handler(messages: list[dict[str, Any]]) -> FakeMessage:
        last = messages[-1]["content"]

        # Turn 1: Do you have a Hyundai Creta?
        if isinstance(last, str) and "hyundai creta" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta"})],
            )
        if isinstance(last, list) and len(last) == 1 and last[0].get("tool_use_id") == "t1":
            payload = json.loads(last[0]["content"])
            assert payload["found"] is True
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="Yes, we have the Hyundai Creta available. Which variant are you looking for?")],
            )

        # Turn 2: What is the price of Creta SX and tomorrow's test-drive slots? (multi-tool)
        if isinstance(last, str) and "creta sx" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(id="t2a", name="get_vehicle_price", input={"model_name": "Creta", "variant_name": "SX", "fuel_type": "Petrol"}),
                    FakeToolUseBlock(id="t2b", name="get_test_drive_slots", input={"model_name": "Creta", "preferred_date": "Tomorrow"}),
                ],
            )
        if isinstance(last, list) and len(last) == 2:
            price_res = json.loads(last[0]["content"])
            slots_res = json.loads(last[1]["content"])
            assert price_res["matches"][0]["variants"][0]["ex_showroom_price_inr"] == 1590000
            assert len(slots_res["available_slots"]) == 3
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="The Creta SX Petrol is 15.90 lakh ex-showroom, and tomorrow at 10:30 AM is open. May I have your name and phone number to book?")],
            )

        # Turn 3: Book it
        if isinstance(last, str) and "kavya" in last.lower():
            return FakeMessage(
                stop_reason="tool_use",
                content=[
                    FakeToolUseBlock(
                        id="t3",
                        name="book_test_drive",
                        input={
                            "customer_name": "Kavya Reddy",
                            "customer_phone": "+919845012345",
                            "model_name": "Creta",
                            "variant_name": "SX",
                            "preferred_date": "Tomorrow",
                            "preferred_time": "10:30 AM",
                        },
                    )
                ],
            )
        if isinstance(last, list) and len(last) == 1 and last[0].get("tool_use_id") == "t3":
            book_res = json.loads(last[0]["content"])
            assert book_res["success"] is True
            return FakeMessage(
                stop_reason="end_turn",
                content=[FakeTextBlock(text="Your Creta SX test drive is confirmed for tomorrow at 10:30 AM.")],
            )

        raise AssertionError(f"Unexpected state: {messages}")

    orchestrator = AgentOrchestrator(
        settings=settings,
        claude_client=ScriptedClaudeClient(settings, handler),
        session_manager=sessions,
        tool_runner=runner,
    )

    with caplog.at_level(logging.INFO):
        r1 = await orchestrator.process_message("Do you have a Hyundai Creta?")
        r2 = await orchestrator.process_message("What is the price of the Creta SX and can I test drive tomorrow?", session_id=r1.session_id)
        r3 = await orchestrator.process_message("Sure, book 10:30 AM for Kavya Reddy, +919845012345.", session_id=r1.session_id)

    assert r1.tools_used == ["check_vehicle_availability"]
    assert r2.tools_used == ["get_vehicle_price", "get_test_drive_slots"]
    assert r3.tools_used == ["book_test_drive"]
    assert len(repo.list_bookings()) == 1
    assert repo.list_bookings()[0].customer_name == "Kavya Reddy"

    # Phone number must be redacted in execution logs
    assert "9845012345" not in caplog.text
    assert "***2345" in caplog.text
