"""Storage-agnostic dealership data access layer.

Agent tools depend solely on `BaseDealershipRepository`, allowing the MVP
`InMemoryDealershipRepository` (backed by temporary mock data) to be swapped
for PostgreSQL later without modifying tool definitions or orchestrator logic.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any
import uuid

from backend.config.settings import DEFAULT_DEALERSHIP_NAME
from backend.database.mock_data import (
    build_default_showroom,
    build_default_test_drive_slots,
    build_default_vehicles,
)
from backend.database.models import (
    ShowroomInfo,
    TestDriveBooking,
    TestDriveSlot,
    VehicleModel,
)

_AUTOMATIC_TRANSMISSIONS = {"automatic", "ivt", "cvt", "dct", "amt", "e-cvt"}


class BaseDealershipRepository(ABC):
    """Abstract repository interface for dealership inventory, showroom, and bookings."""

    # Caveat about the data that tools must pass to the model with every vehicle answer (or None).
    data_note: str | None = None

    @abstractmethod
    def search_vehicles(
        self,
        brand: str | None = None,
        model_name: str | None = None,
        category: str | None = None,
        fuel_type: str | None = None,
        transmission: str | None = None,
        max_price_inr: int | None = None,
    ) -> list[VehicleModel]:
        """Search vehicles matching optional filters, returning models with matching variants."""

    @abstractmethod
    def get_vehicle_details(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
    ) -> list[VehicleModel]:
        """Retrieve detailed specifications and features for a vehicle model."""

    @abstractmethod
    def get_vehicle_prices(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
        fuel_type: str | None = None,
    ) -> list[VehicleModel]:
        """Retrieve pricing details for a vehicle model and optional variant/fuel filter."""

    @abstractmethod
    def check_vehicle_availability(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
        fuel_type: str | None = None,
    ) -> list[VehicleModel]:
        """Check stock availability and waiting periods for a vehicle model."""

    @abstractmethod
    def get_showroom_info(self) -> ShowroomInfo:
        """Return dealership showroom location, timings, and departments."""

    @abstractmethod
    def get_test_drive_slots(
        self,
        model_name: str,
        preferred_date: str | None = None,
    ) -> dict[str, Any]:
        """Return test-drive eligibility for a model and available time slots."""

    @abstractmethod
    def book_test_drive(
        self,
        session_id: str,
        customer_name: str,
        customer_phone: str,
        model_name: str,
        preferred_date: str,
        preferred_time: str,
        variant_name: str | None = None,
    ) -> dict[str, Any]:
        """Validate model & slot availability, consume the slot, and create a booking."""

    @abstractmethod
    def list_bookings(self) -> list[TestDriveBooking]:
        """Return recorded test-drive bookings."""


class InMemoryDealershipRepository(BaseDealershipRepository):
    """Temporary in-memory implementation of BaseDealershipRepository (non-persistent)."""

    def __init__(
        self,
        dealership_name: str = DEFAULT_DEALERSHIP_NAME,
        city: str = "Bengaluru",
        vehicles: list[VehicleModel] | None = None,
        slots: list[TestDriveSlot] | None = None,
        showroom: ShowroomInfo | None = None,
        data_note: str | None = None,
    ) -> None:
        self.data_note = data_note
        self._showroom = showroom or build_default_showroom(dealership_name=dealership_name, city=city)
        self._vehicles = vehicles if vehicles is not None else build_default_vehicles()
        self._slots = slots if slots is not None else build_default_test_drive_slots()
        self._bookings: list[TestDriveBooking] = []

    def search_vehicles(
        self,
        brand: str | None = None,
        model_name: str | None = None,
        category: str | None = None,
        fuel_type: str | None = None,
        transmission: str | None = None,
        max_price_inr: int | None = None,
    ) -> list[VehicleModel]:
        return self._filter_vehicles(
            brand=brand,
            model_name=model_name,
            category=category,
            fuel_type=fuel_type,
            transmission=transmission,
            max_price_inr=max_price_inr,
        )

    def get_vehicle_details(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
    ) -> list[VehicleModel]:
        return self._filter_vehicles(brand=brand, model_name=model_name, variant_name=variant_name)

    def get_vehicle_prices(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
        fuel_type: str | None = None,
    ) -> list[VehicleModel]:
        return self._filter_vehicles(
            brand=brand,
            model_name=model_name,
            variant_name=variant_name,
            fuel_type=fuel_type,
        )

    def check_vehicle_availability(
        self,
        model_name: str,
        brand: str | None = None,
        variant_name: str | None = None,
        fuel_type: str | None = None,
    ) -> list[VehicleModel]:
        return self._filter_vehicles(
            brand=brand,
            model_name=model_name,
            variant_name=variant_name,
            fuel_type=fuel_type,
        )

    def get_showroom_info(self) -> ShowroomInfo:
        return self._showroom.model_copy(deep=True)

    def get_test_drive_slots(
        self,
        model_name: str,
        preferred_date: str | None = None,
    ) -> dict[str, Any]:
        matched = self._filter_vehicles(model_name=model_name)
        if not matched:
            return {
                "found": False,
                "test_drive_available": False,
                "message": f"Model '{model_name}' was not found in our dealership catalog.",
                "available_slots": [],
            }

        vehicle = matched[0]
        if not vehicle.test_drive_available:
            return {
                "found": True,
                "test_drive_available": False,
                "vehicle": f"{vehicle.brand} {vehicle.model_name}",
                "message": f"Test drives are currently unavailable for {vehicle.brand} {vehicle.model_name}.",
                "available_slots": [],
            }

        date_q = preferred_date.strip().lower() if preferred_date else None
        open_slots = [
            slot.model_dump()
            for slot in self._slots
            if slot.available and (not date_q or date_q in slot.date.lower())
        ]
        return {
            "found": True,
            "test_drive_available": True,
            "vehicle": f"{vehicle.brand} {vehicle.model_name}",
            "test_drive_hours": self._showroom.test_drive_hours,
            "available_slots": open_slots,
        }

    def book_test_drive(
        self,
        session_id: str,
        customer_name: str,
        customer_phone: str,
        model_name: str,
        preferred_date: str,
        preferred_time: str,
        variant_name: str | None = None,
    ) -> dict[str, Any]:
        matched = self._filter_vehicles(model_name=model_name, variant_name=variant_name)
        if not matched:
            suffix = f" ({variant_name})" if variant_name else ""
            return {
                "success": False,
                "error": f"Could not find '{model_name}{suffix}' in dealership inventory.",
            }

        vehicle = matched[0]
        if not vehicle.test_drive_available:
            return {
                "success": False,
                "error": f"Test drives are currently unavailable for {vehicle.brand} {vehicle.model_name}.",
            }

        date_q = preferred_date.strip().lower()
        time_q = preferred_time.strip().lower()
        chosen_slot: TestDriveSlot | None = None
        for slot in self._slots:
            if not slot.available:
                continue
            if date_q in slot.date.lower() and time_q in slot.time_slot.lower():
                chosen_slot = slot
                break

        if chosen_slot is None:
            open_slots = [slot.model_dump() for slot in self._slots if slot.available]
            return {
                "success": False,
                "error": f"Requested slot '{preferred_date} at {preferred_time}' is not available.",
                "available_slots": open_slots,
            }

        chosen_slot.available = False
        resolved_variant = matched[0].variants[0].variant_name if variant_name else None
        booking = TestDriveBooking(
            booking_id=f"BK-{uuid.uuid4().hex[:8].upper()}",
            session_id=session_id,
            customer_name=customer_name.strip(),
            customer_phone=customer_phone.strip(),
            brand=vehicle.brand,
            model_name=vehicle.model_name,
            variant_name=resolved_variant,
            preferred_date=chosen_slot.date,
            preferred_time=chosen_slot.time_slot,
            status="confirmed",
            created_at=datetime.now(timezone.utc),
        )
        self._bookings.append(booking)

        return {
            "success": True,
            "booking": booking.model_dump(mode="json"),
            "showroom_address": self._showroom.address,
        }

    def list_bookings(self) -> list[TestDriveBooking]:
        return [booking.model_copy(deep=True) for booking in self._bookings]

    def _filter_vehicles(
        self,
        brand: str | None = None,
        model_name: str | None = None,
        variant_name: str | None = None,
        category: str | None = None,
        fuel_type: str | None = None,
        transmission: str | None = None,
        max_price_inr: int | None = None,
    ) -> list[VehicleModel]:
        brand_q = brand.strip().lower() if brand else None
        model_q = model_name.strip().lower() if model_name else None
        variant_q = variant_name.strip().lower() if variant_name else None
        category_q = category.strip().lower() if category else None
        fuel_q = fuel_type.strip().lower() if fuel_type else None
        trans_q = transmission.strip().lower() if transmission else None

        results: list[VehicleModel] = []
        for vehicle in self._vehicles:
            if brand_q and brand_q not in vehicle.brand.lower():
                continue
            full_name = f"{vehicle.brand} {vehicle.model_name}".lower()
            if model_q and model_q not in vehicle.model_name.lower() and model_q not in full_name:
                continue
            if category_q and category_q not in vehicle.category.lower():
                continue

            matched_variants = []
            for variant in vehicle.variants:
                if variant_q and variant_q not in variant.variant_name.lower():
                    continue
                if fuel_q and fuel_q != variant.fuel_type.lower():
                    continue
                if trans_q:
                    var_trans = variant.transmission.lower()
                    if trans_q == "automatic":
                        if var_trans not in _AUTOMATIC_TRANSMISSIONS:
                            continue
                    elif trans_q != var_trans:
                        continue
                price = variant.ex_showroom_price_inr or variant.on_road_price_inr
                if max_price_inr is not None and price > max_price_inr:
                    continue
                matched_variants.append(variant.model_copy(deep=True))

            if matched_variants:
                results.append(
                    VehicleModel(
                        model_id=vehicle.model_id,
                        brand=vehicle.brand,
                        model_name=vehicle.model_name,
                        category=vehicle.category,
                        test_drive_available=vehicle.test_drive_available,
                        variants=matched_variants,
                    )
                )

        return results


DealershipRepository = InMemoryDealershipRepository
