"""Validated dealership tools and ToolRunner implementation for Claude tool calling."""

import asyncio
import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from backend.config.logging_utils import sanitize_for_log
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


class DealershipToolRunner:
    """Validates tool inputs with Pydantic and executes them against BaseDealershipRepository."""

    # State-changing tools: never run concurrently with other tools.
    sequential_tools: frozenset[str] = frozenset({"book_test_drive"})

    def __init__(self, repository: BaseDealershipRepository) -> None:
        self._repo = repository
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
        }

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return Anthropic tool schema definitions."""
        return TOOL_DEFINITIONS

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
                exc.errors(include_url=False),
            )
            result = {
                "success": False,
                "error": f"Invalid tool arguments for {tool_name}: {exc.errors(include_url=False)}",
            }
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
        return {"success": False, "error": f"Unhandled tool: {tool_name}"}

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
        return {
            "found": True,
            "count": len(matches),
            "matches": [
                {
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "category": v.category,
                    "test_drive_available": v.test_drive_available,
                    "variants": [
                        {
                            "variant_name": var.variant_name,
                            "fuel_type": var.fuel_type,
                            "transmission": var.transmission,
                            "ex_showroom_price_inr": var.ex_showroom_price_inr,
                            "on_road_price_inr": var.on_road_price_inr,
                            "availability_status": var.availability_status,
                            "stock_count": var.stock_count,
                        }
                        for var in v.variants
                    ],
                }
                for v in matches
            ],
        }

    def _run_get_vehicle_details(self, args: GetVehicleDetailsInput) -> dict[str, Any]:
        matches = self._repo.get_vehicle_details(
            model_name=args.model_name,
            brand=args.brand,
            variant_name=args.variant_name,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No vehicle details found for '{args.model_name}'.",
                "matches": [],
            }
        return {
            "found": True,
            "count": len(matches),
            "matches": [v.model_dump() for v in matches],
        }

    def _run_get_vehicle_price(self, args: GetVehiclePriceInput) -> dict[str, Any]:
        matches = self._repo.get_vehicle_prices(
            model_name=args.model_name,
            brand=args.brand,
            variant_name=args.variant_name,
            fuel_type=args.fuel_type,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No pricing found for '{args.model_name}'.",
                "matches": [],
            }
        return {
            "found": True,
            "count": len(matches),
            "currency": "INR",
            "matches": [
                {
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "variants": [
                        {
                            "variant_name": var.variant_name,
                            "fuel_type": var.fuel_type,
                            "transmission": var.transmission,
                            "ex_showroom_price_inr": var.ex_showroom_price_inr,
                            "on_road_price_inr": var.on_road_price_inr,
                        }
                        for var in v.variants
                    ],
                }
                for v in matches
            ],
        }

    def _run_check_availability(self, args: CheckVehicleAvailabilityInput) -> dict[str, Any]:
        matches = self._repo.check_vehicle_availability(
            model_name=args.model_name,
            brand=args.brand,
            variant_name=args.variant_name,
            fuel_type=args.fuel_type,
        )
        if not matches:
            return {
                "found": False,
                "message": f"No availability records found for '{args.model_name}'.",
                "matches": [],
            }
        return {
            "found": True,
            "count": len(matches),
            "matches": [
                {
                    "brand": v.brand,
                    "model_name": v.model_name,
                    "variants": [
                        {
                            "variant_name": var.variant_name,
                            "fuel_type": var.fuel_type,
                            "transmission": var.transmission,
                            "availability_status": var.availability_status,
                            "stock_count": var.stock_count,
                            "estimated_wait_weeks": var.estimated_wait_weeks,
                            "colors_available": var.colors_available,
                        }
                        for var in v.variants
                    ],
                }
                for v in matches
            ],
        }
