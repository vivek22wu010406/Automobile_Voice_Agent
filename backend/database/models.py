"""Pydantic domain models for dealership vehicles, showroom info, and bookings."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class VehicleVariant(BaseModel):
    """Represents a specific trim/variant of a vehicle model."""

    variant_name: str
    fuel_type: Literal["Petrol", "Diesel", "Hybrid", "Electric", "CNG"]
    transmission: Literal["Manual", "Automatic", "IVT", "CVT", "DCT", "AMT", "e-CVT"]
    engine_cc: int | None = None
    mileage_kmpl: float | None = None
    power_bhp: float | None = None
    battery_kwh: float | None = None
    range_km: int | None = None
    seating_capacity: int | None = 5
    # None / "unknown" mean "not on record": tools must omit them instead of guessing.
    ex_showroom_price_inr: int | None = None
    on_road_price_inr: int
    availability_status: Literal["in_stock", "limited_stock", "backorder", "unknown"] = "unknown"
    stock_count: int = Field(default=0, ge=0)
    estimated_wait_weeks: int = Field(default=0, ge=0)
    colors_available: list[str] = Field(default_factory=list)
    key_features: list[str] = Field(default_factory=list)


class VehicleModel(BaseModel):
    """Represents a vehicle model with its available variants."""

    model_id: str
    brand: str
    model_name: str
    category: str
    test_drive_available: bool = True
    variants: list[VehicleVariant]


class ShowroomInfo(BaseModel):
    """Dealership showroom and contact details."""

    name: str
    address: str
    city: str
    phone: str
    email: str
    working_hours: str
    test_drive_hours: str
    departments: list[str]


class TestDriveSlot(BaseModel):
    """Available time slot for a test drive."""

    slot_id: str
    date: str
    time_slot: str
    available: bool = True


class TestDriveBooking(BaseModel):
    """Confirmed test-drive appointment record."""

    booking_id: str
    session_id: str
    customer_name: str
    customer_phone: str
    brand: str
    model_name: str
    variant_name: str | None = None
    preferred_date: str
    preferred_time: str
    status: Literal["confirmed", "cancelled"] = "confirmed"
    created_at: datetime


class CustomerRecord(BaseModel):
    """Caller details collected by the agent during one call (one record per session)."""

    session_id: str
    customer_name: str | None = None
    customer_phone: str | None = None
    phone_confirmed: bool = False
    customer_location: str | None = None
    interested_model: str | None = None
    created_at: datetime
    updated_at: datetime


class TestDriveRequest(BaseModel):
    """Test-drive preference recorded for a call executive to confirm (not a booking)."""

    request_id: str
    session_id: str
    customer_name: str
    customer_phone: str
    model_name: str
    variant_name: str | None = None
    preferred_date: str
    preferred_time: str
    status: Literal["pending_callback", "confirmed", "cancelled"] = "pending_callback"
    created_at: datetime
