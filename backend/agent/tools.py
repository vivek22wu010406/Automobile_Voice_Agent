"""Validated dealership tools and ToolRunner implementation for Claude tool calling."""

import asyncio
import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from backend.agent import booking
from backend.agent.language import to_english_digits
from backend.agent.vocabulary import plan_prefetch, resolve_model_name
from backend.config.logging_utils import sanitize_for_log
from backend.database.customer_store import SQLiteCustomerStore
from backend.database.repository import BaseDealershipRepository

logger = logging.getLogger(__name__)


def _strip_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _strip_required(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank")
    return cleaned


class SearchVehiclesInput(BaseModel):
    """Validated input schema for `search_vehicles`."""

    model_config = ConfigDict(extra="forbid")

    brand: str | None = Field(default=None, description="Optional vehicle brand, e.g. 'Hyundai'.")
    model_name: str | None = Field(default=None, description="Optional model name, e.g. 'Creta'.")
    category: str | None = Field(default=None, description="Optional body category, e.g. 'Mid-Size SUV'.")
    fuel_type: str | None = Field(default=None, description="Optional fuel type: 'Petrol', 'Diesel', 'Hybrid'.")
    transmission: str | None = Field(
        default=None,
        description="Optional transmission: 'Manual', 'Automatic', 'IVT', 'DCT', 'AMT', 'e-CVT'.",
    )
    max_price_inr: int | None = Field(
        default=None,
        gt=0,
        description="Optional maximum ex-showroom price budget in INR.",
    )

    @field_validator("brand", "model_name", "category", "fuel_type", "transmission", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class GetVehicleDetailsInput(BaseModel):
    """Validated input schema for `get_vehicle_details`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Vehicle model name, e.g. 'Creta'.")
    brand: str | None = Field(default=None, description="Optional vehicle brand name.")
    variant_name: str | None = Field(default=None, description="Optional variant/trim filter.")

    @field_validator("model_name")
    @classmethod
    def _clean_model(cls, value: str) -> str:
        return _strip_required(value, "model_name")

    @field_validator("brand", "variant_name", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class GetVehiclePriceInput(BaseModel):
    """Validated input schema for `get_vehicle_price`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Vehicle model name, e.g. 'Creta'.")
    brand: str | None = Field(default=None, description="Optional vehicle brand name.")
    variant_name: str | None = Field(default=None, description="Optional variant/trim name, e.g. 'SX'.")
    fuel_type: str | None = Field(default=None, description="Optional fuel type filter.")

    @field_validator("model_name")
    @classmethod
    def _clean_model(cls, value: str) -> str:
        return _strip_required(value, "model_name")

    @field_validator("brand", "variant_name", "fuel_type", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class CheckVehicleAvailabilityInput(BaseModel):
    """Validated input schema for `check_vehicle_availability`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Vehicle model name, e.g. 'Creta'.")
    brand: str | None = Field(default=None, description="Optional vehicle brand name.")
    variant_name: str | None = Field(default=None, description="Optional variant/trim name, e.g. 'SX(O)'.")
    fuel_type: str | None = Field(default=None, description="Optional fuel type filter.")

    @field_validator("model_name")
    @classmethod
    def _clean_model(cls, value: str) -> str:
        return _strip_required(value, "model_name")

    @field_validator("brand", "variant_name", "fuel_type", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class GetTestDriveSlotsInput(BaseModel):
    """Validated input schema for `get_test_drive_slots`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Vehicle model name to test drive.")
    preferred_date: str | None = Field(default=None, description="Optional day filter such as 'Tomorrow'.")

    @field_validator("model_name")
    @classmethod
    def _clean_model(cls, value: str) -> str:
        return _strip_required(value, "model_name")

    @field_validator("preferred_date", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class BookTestDriveInput(BaseModel):
    """Validated input schema for `book_test_drive`."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(..., min_length=2, description="Customer's full name.")
    customer_phone: str = Field(..., min_length=7, description="Customer's contact phone number.")
    model_name: str = Field(..., min_length=1, description="Vehicle model name, e.g. 'Creta'.")
    variant_name: str | None = Field(default=None, description="Optional variant name, e.g. 'SX'.")
    preferred_date: str = Field(..., min_length=1, description="Selected available date, e.g. 'Tomorrow'.")
    preferred_time: str = Field(..., min_length=1, description="Selected available time slot, e.g. '10:30 AM'.")

    @field_validator("customer_name", "model_name", "preferred_date", "preferred_time")
    @classmethod
    def _clean_req(cls, value: str, info) -> str:
        return _strip_required(value, info.field_name)

    @field_validator("customer_phone")
    @classmethod
    def _validate_phone(cls, value: str) -> str:
        cleaned = _strip_required(value, "customer_phone")
        digits = re.sub(r"\D", "", cleaned)
        if len(digits) < 7:
            raise ValueError("customer_phone must contain at least 7 digits")
        return cleaned

    @field_validator("variant_name", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


def normalize_indian_mobile(value: str) -> str:
    """Return the 10-digit mobile number, or raise ValueError if it is not a valid Indian mobile."""
    digits = re.sub(r"[^0-9]", "", to_english_digits(value))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) != 10 or digits[0] not in "6789":
        raise ValueError(
            f"'{value}' has {len(digits)} digits; an Indian mobile number has exactly 10 digits "
            "starting with 6, 7, 8 or 9. Ask the customer to repeat the number slowly."
        )
    return digits


class SaveCustomerDetailsInput(BaseModel):
    """Validated input schema for `save_customer_details`."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = Field(default=None, description="Customer's name as they said it.")
    customer_phone: str | None = Field(default=None, description="Customer's 10-digit mobile number, digits only.")
    phone_confirmed: bool | None = Field(
        default=None,
        description="True only after you read the number back digit by digit and the customer said it is correct.",
    )
    customer_location: str | None = Field(default=None, description="Customer's area or city.")
    interested_model: str | None = Field(default=None, description="Vehicle model the customer is asking about.")

    @field_validator("customer_name", "customer_location", "interested_model", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value

    @field_validator("customer_phone", mode="before")
    @classmethod
    def _clean_phone(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return normalize_indian_mobile(str(value))


class RequestTestDriveInput(BaseModel):
    """Validated input schema for `request_test_drive`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Vehicle model name, e.g. 'Creta'.")
    variant_name: str | None = Field(default=None, description="Optional variant name.")
    preferred_date: str = Field(..., min_length=1, description="Customer's preferred date, e.g. 'Saturday 14 December'.")
    preferred_time: str = Field(..., min_length=1, description="Customer's preferred time, e.g. '11 AM'.")
    # Not stored: whether Claude still has something else to answer in this turn.
    customer_said_more: bool | None = None
    changes_earlier_request: bool | None = None

    @field_validator("model_name", "preferred_date", "preferred_time")
    @classmethod
    def _clean_req(cls, value: str, info) -> str:
        return _strip_required(value, info.field_name)

    @field_validator("variant_name", mode="before")
    @classmethod
    def _clean_opt(cls, value: Any) -> Any:
        return _strip_optional(value) if isinstance(value, str) else value


class CompareVehiclesInput(BaseModel):
    """Validated input schema for `compare_vehicles`."""

    model_config = ConfigDict(extra="forbid")

    model_names: list[str] = Field(..., min_length=2, max_length=3, description="Two or three model names.")
    max_price_inr: int | None = Field(default=None, gt=0, description="Optional budget in INR.")

    @field_validator("model_names")
    @classmethod
    def _clean_names(cls, value: list[str]) -> list[str]:
        return [_strip_required(name, "model_names") for name in value]


class GetShowroomInformationInput(BaseModel):
    """Validated input schema for `get_showroom_information`."""

    model_config = ConfigDict(extra="forbid")


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_vehicles",
        "description": (
            "Search dealership vehicles by optional brand, model, category, fuel type, "
            "transmission (use 'Automatic' to find all automatic/IVT/DCT/AMT/e-CVT vehicles), "
            "or maximum ex-showroom price in INR."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "brand": {"type": "string", "description": "Optional brand, e.g. 'Hyundai', 'Tata', 'Maruti Suzuki'."},
                "model_name": {"type": "string", "description": "Optional model name, e.g. 'Creta', 'Nexon'."},
                "category": {"type": "string", "description": "Optional category, e.g. 'Mid-Size SUV', 'Compact SUV'."},
                "fuel_type": {"type": "string", "description": "Optional fuel type: 'Petrol', 'Diesel', 'Hybrid', 'Electric', 'CNG'."},
                "transmission": {"type": "string", "description": "Optional transmission: 'Manual', 'Automatic', 'IVT', 'DCT', 'AMT', 'e-CVT'."},
                "max_price_inr": {"type": "integer", "description": "Optional maximum ex-showroom budget in INR."},
            },
            "required": [],
        },
    },
    {
        "name": "get_vehicle_details",
        "description": (
            "Retrieve full variant lineup, engine specs, mileage, seating capacity, "
            "available colors, and key features for a specific vehicle model."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "brand": {"type": "string", "description": "Optional brand filter."},
                "variant_name": {"type": "string", "description": "Optional variant filter, e.g. 'SX'."},
            },
            "required": ["model_name"],
        },
    },
    {
        "name": "get_vehicle_price",
        "description": (
            "Retrieve official ex-showroom and on-road prices in INR for a vehicle model "
            "and optional variant or fuel type. Always call this before quoting any price."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "brand": {"type": "string", "description": "Optional brand name."},
                "variant_name": {"type": "string", "description": "Optional variant name, e.g. 'SX', 'SX(O)'."},
                "fuel_type": {"type": "string", "description": "Optional fuel type filter, e.g. 'Petrol', 'Diesel'."},
            },
            "required": ["model_name"],
        },
    },
    {
        "name": "check_vehicle_availability",
        "description": (
            "Check live dealership stock availability, stock count, availability status, "
            "and estimated waiting weeks for a vehicle model or variant."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "brand": {"type": "string", "description": "Optional brand name."},
                "variant_name": {"type": "string", "description": "Optional variant name, e.g. 'SX(O)'."},
                "fuel_type": {"type": "string", "description": "Optional fuel type filter."},
            },
            "required": ["model_name"],
        },
    },
    {
        "name": "get_test_drive_slots",
        "description": (
            "Check whether a vehicle model is eligible for a test drive and retrieve "
            "available test-drive dates and time slots."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "preferred_date": {"type": "string", "description": "Optional preferred day such as 'Tomorrow', 'Saturday', 'Sunday'."},
            },
            "required": ["model_name"],
        },
    },
    {
        "name": "book_test_drive",
        "description": (
            "Confirm and create a test-drive booking after collecting customer_name, "
            "customer_phone, model_name, preferred_date, and preferred_time."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_name": {"type": "string", "description": "Customer's full name."},
                "customer_phone": {"type": "string", "description": "Customer's phone number."},
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "variant_name": {"type": "string", "description": "Optional variant name, e.g. 'SX'."},
                "preferred_date": {"type": "string", "description": "Available date from get_test_drive_slots."},
                "preferred_time": {"type": "string", "description": "Available time slot from get_test_drive_slots."},
            },
            "required": [
                "customer_name",
                "customer_phone",
                "model_name",
                "preferred_date",
                "preferred_time",
            ],
        },
    },
    {
        "name": "get_showroom_information",
        "description": (
            "Retrieve dealership showroom location, address, working timings, "
            "test-drive hours, contact phone, email, and departments."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]


COMPARE_TOOL_DEFINITION: dict[str, Any] = {
    "name": "compare_vehicles",
    "description": (
        "Compare two or three vehicle models side by side. Returns, for each model, the price range and the "
        "cheapest variant for every fuel and gearbox combination, with mileage, power and EV range where on "
        "record. Use this single call for any comparison or 'which one should I buy' question instead of "
        "calling other vehicle tools once per model."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "model_names": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 2,
                "maxItems": 3,
                "description": "Model names to compare, e.g. ['Venue', 'Exter'].",
            },
            "max_price_inr": {"type": "integer", "description": "Optional budget in INR; marks what fits."},
        },
        "required": ["model_names"],
    },
}

CUSTOMER_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "save_customer_details",
        "description": (
            "Save the caller's details to the dealership records. Call it every time the customer gives or "
            "corrects their name, mobile number or location, passing only the fields you learned in this turn. "
            "Pass phone_confirmed=true only after you have read the number back digit by digit and the customer "
            "confirmed it. The result lists which details are still missing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_name": {"type": "string", "description": "Customer's name as they said it."},
                "customer_phone": {"type": "string", "description": "10-digit mobile number, digits only, e.g. '9876543210'."},
                "phone_confirmed": {"type": "boolean", "description": "True only after the customer confirmed your digit-by-digit read-back."},
                "customer_location": {"type": "string", "description": "Customer's area or city."},
                "interested_model": {"type": "string", "description": "Vehicle model the customer is asking about."},
            },
            "required": [],
        },
    },
    {
        "name": "request_test_drive",
        "description": (
            "Record the customer's test-drive request with their preferred date and time. This does NOT confirm "
            "a booking: our sales executive will call the customer shortly to confirm. Requires the customer's name and a "
            "confirmed mobile number on record. If the conversation state already shows them, call this directly, "
            "without save_customer_details."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_name": {"type": "string", "description": "Vehicle model name, e.g. 'Creta'."},
                "variant_name": {"type": "string", "description": "Optional variant name."},
                "preferred_date": {
                    "type": "string",
                    "description": "The preferred day as '22 December', looked up in `calendar` in the conversation state "
                    "('tomorrow', 'Saturday'). Only if the customer was vague ('next week'): their own words.",
                },
                "preferred_time": {
                    "type": "string",
                    "description": "The preferred time as '3:00 PM' when the customer gave a clock time; otherwise their "
                    "own words.",
                },
                "customer_said_more": {
                    "type": "boolean",
                    "description": "true if the customer also asked or said something else that you have not answered "
                    "yet (a price, another car, any question); false if it is only about this test drive.",
                },
                "changes_earlier_request": {
                    "type": "boolean",
                    "description": "true if the customer is changing a test drive already noted in this call (another "
                    "time, day, variant or car instead of it): give all details as they are now. false for the first "
                    "one, or for one more test drive in addition (also of the same car).",
                },
            },
            "required": [
                "model_name", "preferred_date", "preferred_time", "customer_said_more", "changes_earlier_request",
            ],
        },
    },
]

# With a customer store, test drives are recorded as requests, so the mock slot/booking tools are hidden.
_SLOT_TOOLS = frozenset({"get_test_drive_slots", "book_test_drive"})
_VARIANT_UNKNOWN = (None, [], "unknown")


def _variant_view(variant: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    """Project a variant onto `keys`, dropping anything not on record so the model cannot quote it."""
    stock_known = variant.availability_status != "unknown"
    view: dict[str, Any] = {}
    for key in keys:
        value = getattr(variant, key)
        if value in _VARIANT_UNKNOWN:
            continue
        if key in ("stock_count", "estimated_wait_weeks") and not stock_known:
            continue
        view[key] = value
    if "transmission" in view:
        # Spell it out: models otherwise miss that DCT/IVT/CVT/AMT gearboxes are automatics.
        view["is_automatic"] = view["transmission"] != "Manual"
    return view


def spoken_digits(phone: str) -> str:
    """'9876543210' -> '9 8 7 6 5, 4 3 2 1 0' so text-to-speech reads one digit at a time."""
    return " ".join(phone[:5]) + ", " + " ".join(phone[5:])


def _model_summary(vehicle: Any, max_price_inr: int | None = None) -> dict[str, Any]:
    """Facts about one model computed in code, so the LLM never has to scan a long variant list."""
    groups: dict[tuple[str, str], list[Any]] = {}
    for variant in vehicle.variants:
        groups.setdefault((variant.fuel_type, variant.transmission), []).append(variant)

    options = []
    for (fuel, gearbox), variants in sorted(groups.items(), key=lambda kv: min(v.on_road_price_inr for v in kv[1])):
        cheapest = min(variants, key=lambda v: v.on_road_price_inr)
        option: dict[str, Any] = {
            "fuel_type": fuel,
            "transmission": gearbox,
            "is_automatic": gearbox != "Manual",
            "variant_count": len(variants),
            "cheapest_variant": cheapest.variant_name,
            "cheapest_on_road_price_inr": cheapest.on_road_price_inr,
            "costliest_on_road_price_inr": max(v.on_road_price_inr for v in variants),
        }
        for key in ("mileage_kmpl", "power_bhp", "battery_kwh", "range_km"):
            values = sorted({getattr(v, key) for v in variants if getattr(v, key) is not None})
            if values:
                option[key] = values[0] if len(values) == 1 else {"min": values[0], "max": values[-1]}
        if max_price_inr is not None:
            option["variants_within_budget"] = sum(1 for v in variants if v.on_road_price_inr <= max_price_inr)
        options.append(option)

    prices = [v.on_road_price_inr for v in vehicle.variants]
    summary: dict[str, Any] = {
        "brand": vehicle.brand,
        "model_name": vehicle.model_name,
        "category": vehicle.category,
        "variant_count": len(vehicle.variants),
        "on_road_price_from_inr": min(prices),
        "on_road_price_to_inr": max(prices),
        "options_by_fuel_and_gearbox": options,
    }
    automatics = [v for v in vehicle.variants if v.transmission != "Manual"]
    if automatics:
        cheapest_auto = min(automatics, key=lambda v: v.on_road_price_inr)
        summary["cheapest_automatic"] = {
            "variant_name": cheapest_auto.variant_name,
            "fuel_type": cheapest_auto.fuel_type,
            "transmission": cheapest_auto.transmission,
            "on_road_price_inr": cheapest_auto.on_road_price_inr,
        }
    else:
        summary["cheapest_automatic"] = None
    if max_price_inr is not None:
        summary["budget_inr"] = max_price_inr
        summary["variants_within_budget"] = sum(1 for p in prices if p <= max_price_inr)
    return summary


_COLOURS_NOT_ON_RECORD = (
    "Colour options are not on record for this model. Do not say a colour is unavailable or out of stock: "
    "say the colour options are not in our records and a sales executive will confirm them."
)


def _note_missing_colours(result: dict[str, Any], matches: list[Any]) -> None:
    """Missing colour data means 'not on record', never 'not available': say so in the result."""
    if not any(var.colors_available for v in matches for var in v.variants):
        result["colors_on_record"] = False
        result["colors_note"] = _COLOURS_NOT_ON_RECORD


def _prefer_exact_model(matches: list[Any], query: str) -> tuple[list[Any], list[str]]:
    """'Creta' also substring-matches 'Creta N Line' and 'Creta Electric': keep only the exact model.

    Returns (models to describe, names of the other related models) so the agent can still mention them.
    """
    q = re.sub(r"[^a-z0-9]", "", query.lower())
    exact = [v for v in matches if re.sub(r"[^a-z0-9]", "", v.model_name.lower()) == q]
    if exact and len(exact) < len(matches):
        return exact, [v.model_name for v in matches if v not in exact]
    return matches, []


_SEARCH_KEYS = ("variant_name", "fuel_type", "transmission", "ex_showroom_price_inr", "on_road_price_inr",
                "availability_status", "stock_count")
# Above this many variants (and with no variant filter), list each variant in this compact form and
# let `summary` carry the per-fuel/gearbox facts; a follow-up call with variant_name gets the details.
_COMPACT_VARIANT_THRESHOLD = 12
_COMPACT_KEYS = ("variant_name", "fuel_type", "transmission", "on_road_price_inr")
_PRICE_KEYS = ("variant_name", "fuel_type", "transmission", "ex_showroom_price_inr", "on_road_price_inr")
_AVAILABILITY_KEYS = ("variant_name", "fuel_type", "transmission", "availability_status", "stock_count",
                      "estimated_wait_weeks", "colors_available")
_DETAIL_KEYS = ("variant_name", "fuel_type", "transmission", "engine_cc", "mileage_kmpl", "power_bhp",
                "battery_kwh", "range_km", "seating_capacity", "ex_showroom_price_inr", "on_road_price_inr",
                "availability_status", "stock_count", "estimated_wait_weeks", "colors_available", "key_features")
# Above this many matching variants, search returns one summary line per model instead of every variant.
_SEARCH_SUMMARY_THRESHOLD = 30


class DealershipToolRunner:
    """Validates tool inputs with Pydantic and executes them against BaseDealershipRepository."""

    # State-changing tools: never run concurrently with other tools.
    sequential_tools: frozenset[str] = frozenset({"book_test_drive", "save_customer_details", "request_test_drive"})
    # Record-keeping tools: the "let me check that for you" filler must not play for these.
    silent_tools: frozenset[str] = frozenset({"save_customer_details"})

    def __init__(
        self,
        repository: BaseDealershipRepository,
        customer_store: SQLiteCustomerStore | None = None,
    ) -> None:
        self._repo = repository
        self._customers = customer_store
        self._model_names: list[str] | None = None
        self._booking_lock = asyncio.Lock()
        self._confirmed_bookings: dict[str, dict[str, Any]] = {}
        self._schemas: dict[str, type[BaseModel]] = {
            "search_vehicles": SearchVehiclesInput,
            "get_vehicle_details": GetVehicleDetailsInput,
            "get_vehicle_price": GetVehiclePriceInput,
            "check_vehicle_availability": CheckVehicleAvailabilityInput,
            "get_test_drive_slots": GetTestDriveSlotsInput,
            "book_test_drive": BookTestDriveInput,
            "get_showroom_information": GetShowroomInformationInput,
            "compare_vehicles": CompareVehiclesInput,
        }
        self._definitions = TOOL_DEFINITIONS + [COMPARE_TOOL_DEFINITION]
        if customer_store is not None:
            for name in _SLOT_TOOLS:
                del self._schemas[name]
            self._schemas["save_customer_details"] = SaveCustomerDetailsInput
            self._schemas["request_test_drive"] = RequestTestDriveInput
            self._definitions = [
                d for d in self._definitions if d["name"] not in _SLOT_TOOLS
            ] + CUSTOMER_TOOL_DEFINITIONS

    @property
    def collects_customer_details(self) -> bool:
        """True when caller details and test-drive requests are saved to a customer store."""
        return self._customers is not None

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return Anthropic tool schema definitions."""
        return self._definitions

    async def execute(self, tool_name: str, tool_input: dict[str, Any], session_id: str) -> str:
        """Validate arguments, run the requested dealership tool, and return JSON output."""
        started = time.perf_counter()
        logger.info(
            "[TOOL_EXEC] session=%s tool=%s input=%s",
            session_id,
            tool_name,
            json.dumps(sanitize_for_log(tool_input), ensure_ascii=False),
        )

        schema_cls = self._schemas.get(tool_name)
        if schema_cls is None:
            result: dict[str, Any] = {"success": False, "error": f"Unknown tool: {tool_name}"}
            return json.dumps(result, ensure_ascii=False)

        try:
            validated = schema_cls.model_validate(tool_input or {})
        except ValidationError as exc:
            logger.warning(
                "[TOOL_VALIDATION_ERROR] session=%s tool=%s errors=%s",
                session_id,
                tool_name,
                # Without the rejected values: they can be a customer's number.
                [{"field": ".".join(map(str, e["loc"])), "type": e["type"]} for e in exc.errors(include_url=False)],
            )
            result = {
                "success": False,
                "error": f"Invalid tool arguments for {tool_name}: {exc.errors(include_url=False)}",
            }
            if tool_name == "save_customer_details":
                result |= self._save_without_invalid_phone(tool_input, exc, session_id)
            return json.dumps(result, ensure_ascii=False)

        try:
            if isinstance(validated, BookTestDriveInput):
                result = await self._book_test_drive_once(validated, session_id)
            else:
                result = self._dispatch(tool_name, validated, session_id)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.exception(
                "[TOOL_ERROR] session=%s tool=%s elapsed_ms=%.1f error=%s",
                session_id,
                tool_name,
                elapsed_ms,
                exc,
            )
            result = {"success": False, "error": f"Tool execution error: {exc}"}
            return json.dumps(result, ensure_ascii=False)

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "[TOOL_RESULT] session=%s tool=%s elapsed_ms=%.1f result=%s",
            session_id,
            tool_name,
            elapsed_ms,
            json.dumps(sanitize_for_log(result), ensure_ascii=False),
        )
        return json.dumps(result, ensure_ascii=False)

    def _save_without_invalid_phone(
        self, tool_input: dict[str, Any], exc: ValidationError, session_id: str
    ) -> dict[str, Any]:
        """When only the mobile number is invalid, save the other details given with it.

        The call still counts as failed, so the agent's reply about the number is not spoken and it
        asks for the number again.
        """
        if {error["loc"][0] for error in exc.errors() if error["loc"]} != {"customer_phone"}:
            return {}
        rest = {k: v for k, v in tool_input.items() if k not in ("customer_phone", "phone_confirmed")}
        try:
            saved = self._run_save_customer_details(SaveCustomerDetailsInput.model_validate(rest), session_id)
        except Exception:  # noqa: BLE001 - the number is reported as invalid either way
            logger.exception("[TOOL_ERROR] session=%s tool=save_customer_details partial save failed", session_id)
            return {}
        if not saved["success"]:
            return {}  # nothing but the number was given
        logger.info("[TOOL_PARTIAL_SAVE] session=%s fields=%s", session_id, sorted(rest))
        return {
            "saved": saved["saved"],
            "next_step": "The details under `saved` ARE saved: do not ask for them again. Only the mobile number was "
            "invalid and was not saved: ask only for the mobile number again, all 10 digits.",
        }

    @staticmethod
    def _booking_key(args: "BookTestDriveInput", session_id: str) -> str:
        digits = re.sub(r"\D", "", args.customer_phone)
        parts = [
            session_id,
            args.customer_name.strip().lower(),
            digits,
            args.model_name.strip().lower(),
            (args.variant_name or "").strip().lower(),
            args.preferred_date.strip().lower(),
            args.preferred_time.strip().lower(),
        ]
        return "|".join(parts)

    async def _book_test_drive_once(self, args: "BookTestDriveInput", session_id: str) -> dict[str, Any]:
        """Idempotent booking: an identical request in the same session never books twice."""
        key = self._booking_key(args, session_id)
        async with self._booking_lock:
            previous = self._confirmed_bookings.get(key)
            if previous is not None:
                logger.warning("[BOOKING_DUPLICATE_BLOCKED] session=%s booking_id=%s", session_id, previous["booking"]["booking_id"])
                return {**previous, "duplicate_request": True}

            result = self._dispatch("book_test_drive", args, session_id)
            if result.get("success"):
                self._confirmed_bookings[key] = result
            return result

    def _dispatch(self, tool_name: str, args: BaseModel, session_id: str) -> dict[str, Any]:
        if isinstance(args, SearchVehiclesInput):
            return self._run_search_vehicles(args)
        if isinstance(args, GetVehicleDetailsInput):
            return self._run_get_vehicle_details(args)
        if isinstance(args, GetVehiclePriceInput):
            return self._run_get_vehicle_price(args)
        if isinstance(args, CheckVehicleAvailabilityInput):
            return self._run_check_availability(args)
        if isinstance(args, GetTestDriveSlotsInput):
            return self._repo.get_test_drive_slots(
                model_name=args.model_name,
                preferred_date=args.preferred_date,
            )
        if isinstance(args, BookTestDriveInput):
            return self._repo.book_test_drive(
                session_id=session_id,
                customer_name=args.customer_name,
                customer_phone=args.customer_phone,
                model_name=args.model_name,
                variant_name=args.variant_name,
                preferred_date=args.preferred_date,
                preferred_time=args.preferred_time,
            )
        if isinstance(args, GetShowroomInformationInput):
            return {"found": True, "showroom": self._repo.get_showroom_info().model_dump()}
        if isinstance(args, CompareVehiclesInput):
            return self._run_compare_vehicles(args)
        if isinstance(args, SaveCustomerDetailsInput):
            return self._run_save_customer_details(args, session_id)
        if isinstance(args, RequestTestDriveInput):
            return self._run_request_test_drive(args, session_id)
        return {"success": False, "error": f"Unhandled tool: {tool_name}"}

    def _with_note(self, result: dict[str, Any]) -> dict[str, Any]:
        if self._repo.data_note:
            result["data_note"] = self._repo.data_note
        return result

    def catalog_model_names(self) -> list[str]:
        if self._model_names is None:
            self._model_names = [v.model_name for v in self._repo.search_vehicles()]
        return self._model_names

    def _resolve_model(self, model_name: str) -> tuple[str, str | None]:
        """Return (name to look up, note) for a model name that may be misheard ('Xtra' -> 'Exter').

        Names that already match the catalog are returned unchanged; a near miss is mapped to the
        closest catalog model and the note tells the agent which model it is answering about.
        """
        if self._repo.get_vehicle_details(model_name=model_name):
            return model_name, None
        resolved = resolve_model_name(model_name, self.catalog_model_names())
        if resolved is None or resolved.lower() == model_name.lower():
            return model_name, None
        logger.info("[TOOL_MODEL_RESOLVED] heard=%r resolved=%r", model_name, resolved)
        return resolved, (
            f"There is no model called '{model_name}'; it was matched to the {resolved}, which is probably "
            f"what the customer said. Answer about the {resolved} and name it clearly so the customer can correct you."
        )

    def plan_prefetch(
        self, customer_text: str, context: dict[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        """Lookups this utterance unambiguously needs (see vocabulary.plan_prefetch), for tools offered.

        `context` is the vehicle in focus plus `last_lookup`, for short follow-ups.
        """
        offered = {d["name"] for d in self._definitions}
        planned = plan_prefetch(customer_text, self.catalog_model_names(), context)
        return [(n, a) for n, a in planned if n in offered]

    def phone_on_record(self, session_id: str) -> tuple[str | None, bool]:
        """(mobile number, confirmed) for this caller."""
        record = self._customers.get_customer(session_id) if self._customers is not None else None
        return (record.customer_phone, record.phone_confirmed) if record else (None, False)

    def customer_snapshot(self, session_id: str) -> dict[str, Any] | None:
        """What the dealership has on record for this caller (for the agent's conversation state)."""
        if self._customers is None:
            return None
        record = self._customers.get_customer(session_id)
        requests = [r for r in self._customers.list_test_drive_requests() if r.session_id == session_id]
        snapshot: dict[str, Any] = {
            "name": record.customer_name if record else None,
            "location": record.customer_location if record else None,
            "mobile": (
                "missing"
                if not record or not record.customer_phone
                else ("saved and confirmed" if record.phone_confirmed else "saved, NOT yet confirmed by read-back")
            ),
            "interested_model": record.interested_model if record else None,
        }
        snapshot["still_needed"] = [
            label
            for label, missing in (
                ("name", not snapshot["name"]),
                ("location", not snapshot["location"]),
                ("mobile", snapshot["mobile"] == "missing"),
            )
            if missing
        ]
        if requests:
            snapshot["test_drive_requests"] = [
                f"{r.model_name} on {r.preferred_date} at {r.preferred_time} (our sales executive will call shortly to confirm)"
                for r in requests
            ]
        return snapshot

    def _run_compare_vehicles(self, args: CompareVehiclesInput) -> dict[str, Any]:
        models, not_found, notes = [], [], []
        for raw_name in args.model_names:
            name, note = self._resolve_model(raw_name)
            if note:
                notes.append(note)
            matched = self._repo.get_vehicle_details(model_name=name)
            # "Creta" also matches "Creta N Line" and "Creta Electric": prefer the exact model name.
            exact = [v for v in matched if v.model_name.lower() == name.lower()]
            chosen = exact or matched[:1]
            if chosen:
                models.append(_model_summary(chosen[0], args.max_price_inr))
            else:
                not_found.append(name)
        result: dict[str, Any] = {"found": bool(models), "models": models}
        if not_found:
            result["not_found"] = not_found
            result["message"] = f"Not in our catalog: {', '.join(not_found)}. Do not describe these models."
        if notes:
            result["model_name_note"] = " ".join(notes)
        return self._with_note(result)

    def _run_save_customer_details(self, args: SaveCustomerDetailsInput, session_id: str) -> dict[str, Any]:
        assert self._customers is not None
        if not any([args.customer_name, args.customer_phone, args.customer_location, args.interested_model,
                    args.phone_confirmed is not None]):
            return {"success": False, "error": "No customer details were provided to save."}
        record = self._customers.upsert_customer(
            session_id=session_id,
            customer_name=args.customer_name,
            customer_phone=args.customer_phone,
            phone_confirmed=args.phone_confirmed,
            customer_location=args.customer_location,
            interested_model=args.interested_model,
        )
        still_needed = [
            label
            for label, missing in (
                ("customer_name", not record.customer_name),
                ("customer_location", not record.customer_location),
                ("customer_phone", not record.customer_phone),
            )
            if missing
        ]
        result: dict[str, Any] = {
            "success": True,
            "saved": record.model_dump(mode="json", exclude={"session_id", "created_at", "updated_at"}),
            "still_needed": still_needed,
        }
        if not record.customer_name:
            result["next_step"] = "Ask for their name."
        elif not record.customer_location:
            result["next_step"] = "Ask which area or city they are calling from."
        elif not record.customer_phone:
            result["next_step"] = "Ask for their 10-digit mobile number."
        elif record.phone_confirmed:
            result["next_step"] = "All details are on record. Help with what they asked for, or ask how you may assist them."
        if record.customer_phone and not record.phone_confirmed:
            result["next_step"] = (
                "Read this number back to the customer one digit at a time and ask if it is correct: "
                + spoken_digits(record.customer_phone)
                + ". After they confirm, call save_customer_details with phone_confirmed=true."
            )
        return result

    def _run_request_test_drive(self, args: RequestTestDriveInput, session_id: str) -> dict[str, Any]:
        assert self._customers is not None
        model_query, model_note = self._resolve_model(args.model_name)
        matched, _related = _prefer_exact_model(self._repo.get_vehicle_details(model_name=model_query), model_query)
        if not matched:
            return {"success": False, "error": f"Model '{args.model_name}' was not found in our catalog."}
        customer = self._customers.get_customer(session_id)
        if customer is None or not customer.customer_name or not customer.customer_phone:
            return {
                "success": False,
                "error": "The customer's name and mobile number must be saved with save_customer_details first.",
            }
        if not customer.phone_confirmed:
            return {
                "success": False,
                "error": "The mobile number is not confirmed. Read it back digit by digit: "
                + spoken_digits(customer.customer_phone)
                + ", get the customer's confirmation, save it with phone_confirmed=true, then retry.",
            }
        today = booking.india_today()
        day = booking.resolve_date(args.preferred_date, today)
        if day is not None and day < today:
            return {
                "success": False,
                "error": f"{args.preferred_date} is in the past. Today is {booking.written_date(today)}. Use the right date.",
            }
        preferred_date = booking.written_date(day) if day is not None else args.preferred_date
        vehicle = matched[0]
        full_model = f"{vehicle.brand} {vehicle.model_name}"
        # Idempotent: a retried or re-run turn (e.g. after a barge-in) must not record the same request twice.
        for existing in self._customers.list_test_drive_requests():
            if (
                existing.session_id == session_id
                and existing.model_name == full_model
                and existing.preferred_date.strip().lower() == preferred_date.strip().lower()
                and existing.preferred_time.strip().lower() == args.preferred_time.strip().lower()
                and (args.variant_name or existing.variant_name or "").lower() == (existing.variant_name or "").lower()
            ):
                logger.info("[TEST_DRIVE_DUPLICATE_BLOCKED] session=%s request_id=%s", session_id, existing.request_id)
                return {
                    "success": True,
                    "duplicate_request": True,
                    "request": existing.model_dump(
                        mode="json", include={"model_name", "variant_name", "preferred_date", "preferred_time", "status"}
                    ),
                    "message": "This request was already recorded earlier in this call. It is NOT a confirmed "
                    "booking: our sales executive will call the customer shortly on the number they gave, to confirm. "
                    "Say \"the number you gave\", never the digits: they already confirmed it.",
                }
        # A changed mind (another slot, variant or car) changes the request; one more test drive is kept separately.
        earlier = [r for r in self._customers.list_test_drive_requests()
                   if r.session_id == session_id and r.status == "pending_callback"]
        same_car = [r for r in earlier if r.model_name == full_model]
        same_slot = [r for r in same_car if r.preferred_date == preferred_date]
        replaced = None
        if args.changes_earlier_request is not False:
            replaced = (same_slot or same_car or (earlier if args.changes_earlier_request else []) or [None])[-1]
        if replaced is not None:
            variant = args.variant_name or (replaced.variant_name if same_car else None)
            request = self._customers.change_test_drive_request(
                replaced, full_model, preferred_date, args.preferred_time, variant
            )
            logger.info("[TEST_DRIVE_CHANGED] session=%s request_id=%s", session_id, request.request_id)
        else:
            request = self._customers.add_test_drive_request(
                session_id=session_id,
                customer_name=customer.customer_name,
                customer_phone=customer.customer_phone,
                model_name=full_model,
                variant_name=args.variant_name,
                preferred_date=preferred_date,
                preferred_time=args.preferred_time,
            )
        self._customers.upsert_customer(session_id=session_id, interested_model=request.model_name)
        result: dict[str, Any] = {} if model_note is None else {"model_name_note": model_note}
        return result | {
            "success": True,
            "changed_request": replaced is not None,
            "request": request.model_dump(
                mode="json", include={"model_name", "variant_name", "preferred_date", "preferred_time", "status"}
            ),
            "message": ("The earlier request was changed. " if replaced is not None else "Request recorded. ")
            + "It is NOT a confirmed booking: tell the customer our sales executive "
            "will call them shortly on the number they gave, to confirm the date and time. Say \"the number you "
            "gave\", never the digits: they already confirmed it.",
        }

    def _run_search_vehicles(self, args: SearchVehiclesInput) -> dict[str, Any]:
        matches = self._repo.search_vehicles(
            brand=args.brand,
            model_name=args.model_name,
            category=args.category,
            fuel_type=args.fuel_type,
            transmission=args.transmission,
            max_price_inr=args.max_price_inr,
        )
        if not matches:
            return {
                "found": False,
                "message": "No vehicles matched the requested criteria in dealership inventory.",
                "matches": [],
            }
        if sum(len(v.variants) for v in matches) > _SEARCH_SUMMARY_THRESHOLD:
            return self._with_note({
                "found": True,
                "count": len(matches),
                "summary_only": True,
                "hint": "Too many variants to list. Narrow by model, fuel type, transmission or budget, "
                "or call get_vehicle_details for one model.",
                "matches": [
                    {
                        "brand": v.brand,
                        "model_name": v.model_name,
                        "category": v.category,
                        "matching_variants": len(v.variants),
                        "fuel_types": sorted({var.fuel_type for var in v.variants}),
                        "transmissions": sorted({var.transmission for var in v.variants}),
                        "on_road_price_from_inr": min(var.on_road_price_inr for var in v.variants),
                        "on_road_price_to_inr": max(var.on_road_price_inr for var in v.variants),
                    }
                    for v in matches
                ],
            })
        return self._with_note({
            "found": True,
            "count": len(matches),
            "matches": [
                {
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "category": v.category,
                    "test_drive_available": v.test_drive_available,
                    "variants": [_variant_view(var, _SEARCH_KEYS) for var in v.variants],
                }
                for v in matches
            ],
        })

    def _lookup_finish(
        self, result: dict[str, Any], related: list[str], note: str | None
    ) -> dict[str, Any]:
        if related:
            result["related_models"] = related
            result["related_models_note"] = (
                "Other models share this name; ask the customer if they meant one of them only if it matters."
            )
        if note:
            result["model_name_note"] = note
        return self._with_note(result)

    def _run_get_vehicle_details(self, args: GetVehicleDetailsInput) -> dict[str, Any]:
        model_query, note = self._resolve_model(args.model_name)
        matches, related = _prefer_exact_model(
            self._repo.get_vehicle_details(model_name=model_query, brand=args.brand, variant_name=args.variant_name),
            model_query,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No vehicle details found for '{args.model_name}'.",
                "matches": [],
            }
        compact = any(not args.variant_name and len(v.variants) > _COMPACT_VARIANT_THRESHOLD for v in matches)
        result: dict[str, Any] = {
            "found": True,
            "count": len(matches),
            "matches": [
                {
                    "model_id": v.model_id,
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "category": v.category,
                    "test_drive_available": v.test_drive_available,
                    "summary": _model_summary(v),
                    "variants": [
                        _variant_view(var, _COMPACT_KEYS if compact else _DETAIL_KEYS) for var in v.variants
                    ],
                }
                for v in matches
            ],
        }
        _note_missing_colours(result, matches)
        if compact:
            result["variants_listed_compactly"] = (
                "Variants are listed with price only. Specs, colours and features for a variant are NOT in this "
                "result: call get_vehicle_details again with variant_name before stating them."
            )
        return self._lookup_finish(result, related, note)

    def _run_get_vehicle_price(self, args: GetVehiclePriceInput) -> dict[str, Any]:
        model_query, note = self._resolve_model(args.model_name)
        matches, related = _prefer_exact_model(
            self._repo.get_vehicle_prices(
                model_name=model_query,
                brand=args.brand,
                variant_name=args.variant_name,
                fuel_type=args.fuel_type,
            ),
            model_query,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No pricing found for '{args.model_name}'.",
                "matches": [],
            }
        result: dict[str, Any] = {
            "found": True,
            "count": len(matches),
            "currency": "INR",
            "matches": [],
        }
        for v in matches:
            entry: dict[str, Any] = {
                "brand": v.brand,
                "model_name": v.model_name,
                # Computed in code so the cheapest/costliest are never misread from a long list.
                "matching_variants": len(v.variants),
                "cheapest": _variant_view(min(v.variants, key=lambda x: x.on_road_price_inr), _PRICE_KEYS),
                "costliest": _variant_view(max(v.variants, key=lambda x: x.on_road_price_inr), _PRICE_KEYS),
            }
            if len(v.variants) > _COMPACT_VARIANT_THRESHOLD and not args.variant_name:
                # Long lists: one line per fuel + gearbox combination instead of every variant.
                entry["options_by_fuel_and_gearbox"] = _model_summary(v)["options_by_fuel_and_gearbox"]
                entry["variants"] = [_variant_view(var, _COMPACT_KEYS) for var in v.variants]
            else:
                entry["variants"] = [_variant_view(var, _PRICE_KEYS) for var in v.variants]
            result["matches"].append(entry)
        return self._lookup_finish(result, related, note)

    def _run_check_availability(self, args: CheckVehicleAvailabilityInput) -> dict[str, Any]:
        model_query, note = self._resolve_model(args.model_name)
        matches, related = _prefer_exact_model(
            self._repo.check_vehicle_availability(
                model_name=model_query,
                brand=args.brand,
                variant_name=args.variant_name,
                fuel_type=args.fuel_type,
            ),
            model_query,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No availability records found for '{args.model_name}'.",
                "matches": [],
            }
        stock_known = any(var.availability_status != "unknown" for v in matches for var in v.variants)

        def entry(v: Any) -> dict[str, Any]:
            if stock_known or len(v.variants) <= _COMPACT_VARIANT_THRESHOLD:
                return {
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "variants": [_variant_view(var, _AVAILABILITY_KEYS) for var in v.variants],
                }
            # No stock data: the per-variant list would only repeat names, so summarise instead.
            colours = sorted({c for var in v.variants for c in (var.colors_available or [])})
            return {
                "brand": v.brand,
                "model_name": v.model_name,
                "variant_count": len(v.variants),
                "variant_names": [var.variant_name for var in v.variants],
                **({"colors_available": colours} if colours else {}),
            }

        result: dict[str, Any] = {
            "found": True,
            "count": len(matches),
            "stock_on_record": stock_known,
            "matches": [entry(v) for v in matches],
        }
        if not stock_known:
            result["message"] = (
                "These variants are in the catalog, but live stock and waiting period are not on record. "
                "Do not state any stock or waiting time, and never say the car is unavailable or out of stock: "
                "say a sales executive will confirm availability."
            )
        _note_missing_colours(result, matches)
        return self._lookup_finish(result, related, note)
