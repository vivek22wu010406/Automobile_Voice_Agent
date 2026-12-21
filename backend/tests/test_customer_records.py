"""Tests for caller-detail capture, phone confirmation, test-drive requests and the Hyundai catalog."""

import json

import pytest

from backend.agent.prompts import build_dealership_system_prompt, build_greeting
from backend.agent.tools import DealershipToolRunner, normalize_indian_mobile
from backend.config.settings import PROJECT_ROOT
from backend.database.customer_store import SQLiteCustomerStore
from backend.database.hyundai_catalog import PRICE_NOTE, build_unverified_showroom, load_hyundai_vehicles
from backend.database.repository import DealershipRepository

CSV = PROJECT_ROOT / "data" / "hyundai_variants.csv"


@pytest.fixture()
def store():
    s = SQLiteCustomerStore(":memory:")
    yield s
    s.close()


@pytest.fixture()
def runner(store):
    repo = DealershipRepository(
        vehicles=load_hyundai_vehicles(CSV),
        slots=[],
        showroom=build_unverified_showroom("Bharat Hyundai", ""),
        data_note=PRICE_NOTE,
    )
    return DealershipToolRunner(repository=repo, customer_store=store)


async def call(runner, name, args, session="s1"):
    return json.loads(await runner.execute(name, args, session))


@pytest.mark.parametrize("raw,expected", [
    ("9876543210", "9876543210"), ("+91 98765 43210", "9876543210"), ("09876543210", "9876543210"),
    ("98765-43210", "9876543210"),
])
def test_phone_normalization_accepts_valid_numbers(raw, expected):
    assert normalize_indian_mobile(raw) == expected


@pytest.mark.parametrize("raw", ["98765432", "12345678901", "1234567890", "98765432101"])
def test_phone_normalization_rejects_invalid_numbers(raw):
    with pytest.raises(ValueError):
        normalize_indian_mobile(raw)


def test_tool_list_swaps_booking_for_customer_tools(runner):
    names = {d["name"] for d in runner.tool_definitions}
    assert {"save_customer_details", "request_test_drive"} <= names
    assert not {"book_test_drive", "get_test_drive_slots"} & names


async def test_details_saved_step_by_step_and_phone_needs_confirmation(runner, store):
    r = await call(runner, "save_customer_details", {"customer_name": "Ravi Kumar"})
    assert r["success"] and r["still_needed"] == ["customer_location", "customer_phone"]
    assert "area or city" in r["next_step"]

    r = await call(runner, "save_customer_details", {"customer_location": "Kukatpally"})
    assert r["still_needed"] == ["customer_phone"] and "mobile number" in r["next_step"]

    r = await call(runner, "save_customer_details", {"customer_phone": "+91 98765 43210"})
    assert r["still_needed"] == [] and r["saved"]["phone_confirmed"] is False
    assert "9 8 7 6 5, 4 3 2 1 0" in r["next_step"]

    r = await call(runner, "save_customer_details", {"phone_confirmed": True})
    assert r["saved"]["phone_confirmed"] is True and "how you may assist" in r["next_step"]

    record = store.get_customer("s1")
    assert (record.customer_name, record.customer_location, record.customer_phone, record.phone_confirmed) == (
        "Ravi Kumar", "Kukatpally", "9876543210", True)


async def test_a_detail_given_out_of_order_still_leads_to_the_first_missing_one(runner):
    r = await call(runner, "save_customer_details", {"customer_location": "Kukatpally"})
    assert "name" in r["next_step"]


def test_greeting_asks_for_the_name_only_when_details_are_collected():
    assert build_greeting("Zed Cars", True).endswith("May I know your name, please?")
    assert build_greeting("Zed Cars").endswith("How may I assist you today?")


async def test_corrected_number_resets_confirmation(runner, store):
    await call(runner, "save_customer_details", {"customer_phone": "9876543210", "phone_confirmed": True})
    r = await call(runner, "save_customer_details", {"customer_phone": "9876543211"})
    assert r["saved"]["phone_confirmed"] is False
    assert store.get_customer("s1").customer_phone == "9876543211"


async def test_invalid_phone_is_rejected_and_not_saved(runner, store):
    r = await call(runner, "save_customer_details", {"customer_phone": "98765"})
    assert r["success"] is False and "10 digits" in r["error"]
    assert store.get_customer("s1") is None


async def test_records_survive_reopening_the_database(tmp_path):
    path = tmp_path / "customers.db"
    first = SQLiteCustomerStore(path)
    first.upsert_customer("s9", customer_name="Anita", customer_phone="9000000001", phone_confirmed=True)
    first.close()
    second = SQLiteCustomerStore(path)
    assert second.get_customer("s9").customer_name == "Anita"
    second.close()


async def test_test_drive_request_needs_confirmed_phone_and_is_not_a_booking(runner, store):
    args = {"model_name": "Creta", "preferred_date": "Saturday", "preferred_time": "11 AM"}
    assert (await call(runner, "request_test_drive", args))["success"] is False

    await call(runner, "save_customer_details", {"customer_name": "Ravi", "customer_phone": "9876543210"})
    r = await call(runner, "request_test_drive", args)
    assert r["success"] is False and "not confirmed" in r["error"]

    await call(runner, "save_customer_details", {"phone_confirmed": True})
    r = await call(runner, "request_test_drive", args)
    assert r["success"] and r["request"]["status"] == "pending_callback"
    assert "NOT a confirmed booking" in r["message"]
    assert len(store.list_test_drive_requests()) == 1

    r = await call(runner, "request_test_drive", {**args, "model_name": "Fortuner"})
    assert r["success"] is False


async def test_catalog_answers_come_from_real_data_without_invented_fields(runner):
    r = await call(runner, "get_vehicle_price", {"model_name": "Exter", "variant_name": "HX2 CNG"})
    variant = r["matches"][0]["variants"][0]
    assert variant["on_road_price_inr"] == 797000 and variant["fuel_type"] == "CNG"
    assert "ex_showroom_price_inr" not in variant and r["data_note"] == PRICE_NOTE

    r = await call(runner, "check_vehicle_availability", {"model_name": "Verna"})
    assert r["stock_on_record"] is False and "sales executive" in r["message"]
    # No stock on record and many variants: summarised, with no per-variant stock fields to misquote.
    verna = r["matches"][0]
    assert "variants" not in verna and verna["variant_count"] == len(verna["variant_names"]) > 12
    assert "stock_count" not in json.dumps(r) and "estimated_wait_weeks" not in json.dumps(r)

    r = await call(runner, "get_vehicle_details", {"model_name": "IONIQ 5"})
    v = r["matches"][0]["variants"][0]
    assert v["battery_kwh"] == 84.0 and v["range_km"] == 690
    assert "colors_available" not in v and "key_features" not in v

    assert (await call(runner, "get_vehicle_price", {"model_name": "Fortuner"}))["found"] is False


async def test_broad_search_returns_model_summary_and_filters_work(runner):
    r = await call(runner, "search_vehicles", {})
    assert r["summary_only"] and r["count"] == 14 and "variants" not in r["matches"][0]

    r = await call(runner, "search_vehicles", {"fuel_type": "Diesel", "transmission": "Automatic", "max_price_inr": 2000000})
    models = {m["model_name"]: len(m["variants"]) for m in r["matches"]}
    assert models == {"Venue": 7, "Creta": 1}

    r = await call(runner, "search_vehicles", {"model_name": "Bayon", "transmission": "Automatic"})
    assert {v["transmission"] for v in r["matches"][0]["variants"]} == {"CVT"}


async def test_showroom_details_are_not_invented(runner):
    r = await call(runner, "get_showroom_information", {})
    assert r["showroom"]["name"] == "Bharat Hyundai" and r["showroom"]["address"] == "not on record"


def test_prompt_and_greeting_follow_the_customer_store_mode():
    prompt = build_dealership_system_prompt("Bharat Hyundai", "", collects_customer_details=True)
    assert build_greeting("Bharath Hyundai Motors", True) == "Hello! Thank you for contacting Bharath Hyundai Motors. May I know your name, please?"
    assert "save_customer_details" in prompt and "one digit at a time" in prompt
    assert "book_test_drive" not in prompt and "multi-brand" not in prompt and " in ." not in prompt

    legacy = build_dealership_system_prompt("Apex Horizon Motors", "Bengaluru")
    assert "book_test_drive" in legacy and "save_customer_details" not in legacy


async def test_compare_vehicles_gives_code_computed_facts(runner):
    r = await call(runner, "compare_vehicles", {"model_names": ["Venue", "Exter"], "max_price_inr": 1000000})
    venue, exter = r["models"]
    assert (venue["model_name"], exter["model_name"]) == ("Venue", "Exter")
    # Cheapest Venue automatic is the petrol DCT, not the diesel "AT".
    assert venue["cheapest_automatic"] == {
        "variant_name": "HX 5 Turbo DCT", "fuel_type": "Petrol", "transmission": "DCT", "on_road_price_inr": 1269000}
    assert exter["cheapest_automatic"]["variant_name"] == "HX3 AMT"
    assert exter["variants_within_budget"] > venue["variants_within_budget"] > 0
    assert r["data_note"] == PRICE_NOTE

    r = await call(runner, "compare_vehicles", {"model_names": ["Creta", "Fortuner"]})
    assert [m["model_name"] for m in r["models"]] == ["Creta"] and r["not_found"] == ["Fortuner"]


async def test_price_tool_states_cheapest_and_costliest_variant(runner):
    r = await call(runner, "get_vehicle_price", {"model_name": "Verna"})
    verna = r["matches"][0]
    assert verna["matching_variants"] == 22
    assert verna["cheapest"]["on_road_price_inr"] == 1278000
    assert verna["costliest"]["on_road_price_inr"] == 2137000


def test_prompt_has_a_call_ending_rule():
    prompt = build_dealership_system_prompt("Bharat Hyundai", "", collects_customer_details=True)
    assert "ENDING THE CALL" in prompt and "thank them for contacting Bharat Hyundai" in prompt


def test_transcript_lines_are_saved_in_order(store):
    store.add_message("s1", "agent", "Namaskaram! Welcome to Bharat Hyundai. May I know your name, please?")
    store.record_turn("s1", "I am Ravi", "Thank you, Ravi.")
    store.record_turn("s1", "Price of Creta?", "The Creta starts at", interrupted=True)
    store.record_turn("s2", "Hello", "   ")  # an empty agent line is not stored
    lines = store.list_messages("s1")
    assert [(l["speaker"], l["interrupted"]) for l in lines] == [
        ("agent", False), ("customer", False), ("agent", False), ("customer", False), ("agent", True)]
    assert lines[1]["text"] == "I am Ravi" and len(store.list_messages("s2")) == 1
    assert store.list_conversation_sessions() == ["s1", "s2"]


def test_text_api_saves_greeting_and_turns(store):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.tests.test_api_agent import FakeMessage, FakeTextBlock, ScriptedClaudeClient, make_test_settings

    settings = make_test_settings()
    claude = ScriptedClaudeClient(
        settings, lambda messages: FakeMessage(stop_reason="end_turn", content=[FakeTextBlock(text="Thank you, Ravi.")])
    )
    app = create_app(settings=settings, claude_client=claude, customer_store=store)
    with TestClient(app) as client:
        session_id = client.post("/api/v1/agent/sessions").json()["session_id"]
        client.post(f"/api/v1/agent/sessions/{session_id}/messages", json={"message": "I am Ravi"})
    lines = store.list_messages(session_id)
    assert [l["speaker"] for l in lines] == ["agent", "customer", "agent"]
    assert lines[0]["text"].startswith("Hello! Thank you for contacting") and lines[2]["text"] == "Thank you, Ravi."


@pytest.mark.parametrize("said", [
    "౯౮౪౮౦౧౨౩౪౫", "९८४८०१२३४५", "9౮౪౮౦౧౨౩౪౫", "98480 १२३४५", "+౯౧ ౯౮౪౮౦ ౧౨౩౪౫", "9848012345",
])
async def test_telugu_and_hindi_digits_are_saved_as_english_digits(runner, store, said):
    assert (await call(runner, "save_customer_details", {"customer_phone": said}))["success"]
    assert store.get_customer("s1").customer_phone == "9848012345"


@pytest.mark.parametrize("said", ["౯౮౪౮౦౧౨౩౪", "౧౮౪౮౦౧౨౩౪౫", "९८४८०१२३४५६", "٩٨٤٨٠١٢٣٤٥"])
async def test_converted_digits_still_have_to_be_a_valid_number(runner, store, said):
    assert not (await call(runner, "save_customer_details", {"customer_phone": said}))["success"]
    assert store.get_customer("s1") is None


async def test_invalid_number_does_not_lose_the_name_and_area(runner, store):
    r = await call(runner, "save_customer_details", {
        "customer_name": "Ravi", "customer_location": "Ameerpet", "customer_phone": "98480 1234", "phone_confirmed": True})
    record = store.get_customer("s1")
    assert (record.customer_name, record.customer_location, record.customer_phone) == ("Ravi", "Ameerpet", None)
    assert record.phone_confirmed is False
    assert r["success"] is False and "9 digits" in r["error"] and "only for the mobile number" in r["next_step"]
    assert (await call(runner, "save_customer_details", {"customer_phone": "9848012345"}))["still_needed"] == []


async def test_invalid_correction_keeps_the_confirmed_number(runner, store):
    await call(runner, "save_customer_details", {"customer_phone": "9848012345"})
    await call(runner, "save_customer_details", {"phone_confirmed": True})
    await call(runner, "save_customer_details", {"customer_name": "Ravi", "customer_phone": "12345"})
    record = store.get_customer("s1")
    assert (record.customer_name, record.customer_phone, record.phone_confirmed) == ("Ravi", "9848012345", True)


async def test_other_invalid_arguments_still_save_nothing(runner, store):
    r = await call(runner, "save_customer_details", {"customer_name": "Ravi", "customer_phone": "123", "age": 30})
    assert not r["success"] and "saved" not in r and store.get_customer("s1") is None
    r = await call(runner, "save_customer_details", {"customer_phone": "123"})
    assert not r["success"] and "saved" not in r and store.get_customer("s1") is None
