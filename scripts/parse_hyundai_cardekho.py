"""Parse scraped CarDekho Hyundai pages (data/raw/hyundai/cardekho/*.md) into one variants dataset.

TEST DATA ONLY: prices are CarDekho on-road prices for New Delhi as scraped on 2026-12-09.
They are not dealership-verified and must be replaced with the dealership's own price list.

Usage:  python scripts/parse_hyundai_cardekho.py
Output: data/hyundai_variants.csv and data/hyundai_variants.json
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "hyundai" / "cardekho"
OUT_CSV = ROOT / "data" / "hyundai_variants.csv"
OUT_JSON = ROOT / "data" / "hyundai_variants.json"
SCRAPED_ON = "2026-12-09"

# file stem -> display model name
MODELS = {
    "grand-i10-nios-price-delhi": "Grand i10 Nios",
    "i20-price-delhi": "i20",
    "i20-n-line": "i20 N Line",
    "aura-price-delhi": "Aura",
    "exter-price-delhi": "Exter",
    "verna": "Verna",
    "bayon-price-delhi": "Bayon",
    "venue": "Venue",
    "venue-n-line": "Venue N Line",
    "creta": "Creta",
    "creta-n-line": "Creta N Line",
    "creta-electric": "Creta Electric",
    "alcazar": "Alcazar",
}
CATEGORY = {
    "Grand i10 Nios": "Hatchback", "i20": "Hatchback", "i20 N Line": "Hatchback",
    "Aura": "Sedan", "Verna": "Sedan",
    "Exter": "Micro SUV", "Venue": "Compact SUV", "Venue N Line": "Compact SUV",
    "Bayon": "Compact SUV", "Creta": "Mid-Size SUV", "Creta N Line": "Mid-Size SUV",
    "Creta Electric": "Electric SUV", "Alcazar": "3-Row SUV", "IONIQ 5": "Electric SUV",
}

# Format A (variants page): [Name](overview url ...)\n\n₹X Lakh[*]\n ... spec line
ENTRY_A = re.compile(
    r"\[(?P<name>[^\]]+)\]\(https://www\.cardekho\.com/overview/\S+?\.htm(?:\s+\"[^\"]*\")?\)\s*\n\s*\n"
    r"₹(?P<price>[\d.]+)\s*(?P<unit>Lakh|Crore)(?P<star>\\?\*)?"
    r"(?P<rest>.*?)(?=\n\[[^\]]+\]\(https://www\.cardekho\.com/overview/|\Z)",
    re.S,
)
# Format B (city price table): | [Hyundai X Name](overview url ...) | Rs.X Lakh\* |
ENTRY_B = re.compile(
    r"\|\s*\[(?P<name>[^\]]+)\]\(https://www\.cardekho\.com/overview/\S+?\.htm(?:\s+\"[^\"]*\")?\)\s*\|\s*"
    r"Rs\.?\s*(?P<price>[\d.]+)\s*(?P<unit>Lakh|Crore)(?P<star>\\?\*)?\s*\|"
)
SPEC_ICE = re.compile(
    r"(?P<fuel>Petrol|Diesel|CNG|Electric)(?P<trans>Manual|Automatic)"
    r"(?:(?P<mileage>[\d.]+)\s*km(?:pl|/kg))?(?:(?P<power>[\d.]+)\s*bhp)?"
)
SPEC_EV = re.compile(r"(?P<kwh>[\d.]+)\s*kWh(?P<range>\d+)\s*km(?P<power>[\d.]+)\s*bhp")


def to_inr(value: str, unit: str) -> int:
    return round(float(value) * (100_000 if unit == "Lakh" else 10_000_000))


def strip_model_prefix(name: str, model: str) -> str:
    variant = re.sub(r"^Hyundai\s+", "", name).strip()
    for prefix in (model, model.replace(" Line", "-Line"), model.replace(" N Line", " N-Line")):
        if variant.lower().startswith(prefix.lower() + " "):
            return variant[len(prefix) + 1 :].strip()
    return variant


def transmission_type(variant: str, fallback: str | None) -> str | None:
    for token, kind in (("DCT", "DCT"), ("IVT", "IVT"), ("CVT", "CVT"), ("AMT", "AMT"), ("AT", "AT")):
        if re.search(rf"\b{token}\b", variant, re.I):
            return kind
    if fallback == "Manual":
        return "MT"
    return None


def parse_file(path: Path, model: str) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    source = re.search(r"source: (\S+)", text).group(1)
    rows: list[dict] = []
    seen: set[str] = set()

    entries = list(ENTRY_A.finditer(text)) or list(ENTRY_B.finditer(text))
    for m in entries:
        variant = strip_model_prefix(m.group("name"), model)
        if variant in seen:
            continue  # "Best Pick For You" repeats one variant
        seen.add(variant)

        rest = m.groupdict().get("rest") or ""
        row = {
            "brand": "Hyundai",
            "model": model,
            "category": CATEGORY[model],
            "variant": variant,
            "fuel_type": None,
            "transmission": None,
            "transmission_type": None,
            "mileage_kmpl": None,
            "power_bhp": None,
            "battery_kwh": None,
            "range_km": None,
            "on_road_price_delhi_inr": to_inr(m.group("price"), m.group("unit")),
            # On the variants page an asterisk marks a price without an on-road breakup (basis unclear).
            "price_flag": "price_basis_unclear" if (m.re is ENTRY_A and m.group("star")) else "",
            "spec_source": "cardekho_listing",
            "source_url": source,
            "scraped_on": SCRAPED_ON,
            "data_status": "TEST - scraped, not dealership-verified",
        }

        ev = SPEC_EV.search(rest[:300])
        ice = SPEC_ICE.search(rest[:300])
        if ev:
            row.update(fuel_type="Electric", transmission="Automatic", transmission_type="Single-speed",
                       battery_kwh=float(ev.group("kwh")), range_km=int(ev.group("range")),
                       power_bhp=float(ev.group("power")))
        elif ice:
            row.update(fuel_type=ice.group("fuel"), transmission=ice.group("trans"),
                       mileage_kmpl=float(ice.group("mileage")) if ice.group("mileage") else None,
                       power_bhp=float(ice.group("power")) if ice.group("power") else None)
        else:
            # City price table has no spec columns: derive only what the variant name states.
            row["spec_source"] = "derived_from_variant_name"
            row["fuel_type"] = "CNG" if re.search(r"\bCNG\b", variant) else (
                "Diesel" if re.search(r"\bDiesel\b", variant) else "Petrol")
            row["transmission"] = "Automatic" if re.search(r"\b(AMT|IVT|CVT|DCT|AT)\b", variant, re.I) else "Manual"
        row["transmission_type"] = row["transmission_type"] or transmission_type(variant, row["transmission"])
        rows.append(row)
    return rows


def main() -> None:
    rows: list[dict] = []
    for stem, model in MODELS.items():
        parsed = parse_file(RAW / f"{stem}.md", model)
        print(f"{model:16s} {len(parsed):3d} variants")
        rows.extend(parsed)

    # IONIQ 5 page has a single variant described in prose, not a list (source: cardekho ioniq-5 page).
    rows.append({
        "brand": "Hyundai", "model": "IONIQ 5", "category": CATEGORY["IONIQ 5"], "variant": "Long Range RWD",
        "fuel_type": "Electric", "transmission": "Automatic", "transmission_type": "Single-speed",
        "mileage_kmpl": None, "power_bhp": None, "battery_kwh": 84.0, "range_km": 690,
        "on_road_price_delhi_inr": 5863906, "price_flag": "ex_showroom_5570000_stated_on_page",
        "spec_source": "cardekho_overview_text", "source_url": "https://www.cardekho.com/hyundai/ioniq-5/variants.htm",
        "scraped_on": SCRAPED_ON, "data_status": "TEST - scraped, not dealership-verified",
    })
    print(f"{'IONIQ 5':16s}   1 variants")

    fields = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TOTAL {len(rows)} variants -> {OUT_CSV.relative_to(ROOT)}, {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
