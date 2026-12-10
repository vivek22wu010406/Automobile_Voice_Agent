"""Pydantic domain models for dealership vehicles, showroom info, and bookings."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class VehicleVariant(BaseModel):
    """Represents a specific trim/variant of a vehicle model."""

    variant_name: str
    fuel_type: Literal["Petrol", "Diesel", "Hybrid", "Electric", "CNG"]
    transmission: Literal["Manual", "Automatic", "IVT", "DCT", "AMT", "e-CVT"]
    engine_cc: int | None = None
    mileage_kmpl: float | None = None
    seating_capacity: int = 5
    ex_showroom_price_inr: int
    on_road_price_inr: int
    availability_status: Literal["in_stock", "limited_stock", "backorder"]
    stock_count: int = Field(ge=0)
    estimated_wait_weeks: int = Field(ge=0)
    colors_available: list[str]
    key_features: list[str]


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
