"""Loads the scraped Hyundai India variant dataset (data/hyundai_variants.csv) as vehicle models.

The dataset is TEST DATA: on-road New Delhi prices scraped from CarDekho. It has no ex-showroom
prices, stock, colours or feature lists, so those fields stay empty/"unknown" and are never invented.
"""

from __future__ import annotations

import csv
from pathlib import Path

from backend.database.models import ShowroomInfo, VehicleModel, VehicleVariant

PRICE_NOTE = (
    "Prices are indicative on-road prices for New Delhi from test data, not this showroom's official "
    "quote. Ex-showroom price, exact on-road price for the customer's city, offers, colours, features "
    "and live stock are not on record: say a sales executive will confirm them."
)
NOT_ON_RECORD = "not on record"

_TRANSMISSION = {"MT": "Manual", "AT": "Automatic", "Single-speed": "Automatic"}


def _num(value: str, cast):
    return cast(float(value)) if value not in ("", None) else None


def load_hyundai_vehicles(csv_path: Path) -> list[VehicleModel]:
    """Group CSV rows into one VehicleModel per model, cheapest variant first."""
    grouped: dict[str, list[VehicleVariant]] = {}
    categories: dict[str, str] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            kind = row["transmission_type"]
            variant = VehicleVariant(
                variant_name=row["variant"],
                fuel_type=row["fuel_type"],
                transmission=_TRANSMISSION.get(kind, kind),
                mileage_kmpl=_num(row["mileage_kmpl"], float),
                power_bhp=_num(row["power_bhp"], float),
                battery_kwh=_num(row["battery_kwh"], float),
                range_km=_num(row["range_km"], int),
                seating_capacity=None,
                on_road_price_inr=int(row["on_road_price_delhi_inr"]),
            )
            grouped.setdefault(row["model"], []).append(variant)
            categories[row["model"]] = row["category"]

    vehicles = []
    for model_name, variants in grouped.items():
        variants.sort(key=lambda v: v.on_road_price_inr)
        vehicles.append(
            VehicleModel(
                model_id="hyundai-" + model_name.lower().replace(" ", "-"),
                brand="Hyundai",
                model_name=model_name,
                category=categories[model_name],
                test_drive_available=True,
                variants=variants,
            )
        )
    return vehicles


def build_unverified_showroom(dealership_name: str, city: str) -> ShowroomInfo:
    """Showroom record with no invented contact details until the dealership supplies them."""
    return ShowroomInfo(
        name=dealership_name,
        address=NOT_ON_RECORD,
        city=city or NOT_ON_RECORD,
        phone=NOT_ON_RECORD,
        email=NOT_ON_RECORD,
        working_hours=NOT_ON_RECORD,
        test_drive_hours=NOT_ON_RECORD,
        departments=[],
    )
