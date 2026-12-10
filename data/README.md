# Dealership data

## `hyundai_variants.csv` / `hyundai_variants.json` (TEST DATA)

**Status: test data scraped from public websites on 2026-12-09. Not dealership-verified.**
Replace it with the dealership's own price list before going live.

- **264 variants across 14 Hyundai models** currently sold in India. The model list matches Hyundai India's own website (hyundai.com/in), except the Prime taxi range, which is not included.
- Built by `scripts/parse_hyundai_cardekho.py` from the raw pages in `raw/hyundai/cardekho/`. Re-run it to regenerate the files.

| Model | Variants | On-road Delhi (₹ lakh) | Fuel | Gearbox |
|---|---|---|---|---|
| Grand i10 Nios | 20 | 6.20 – 9.15 | Petrol, CNG | MT, AMT |
| i20 | 15 | 6.63 – 12.44 | Petrol | MT, IVT |
| i20 N Line | 8 | 10.43 – 13.68 | Petrol | MT, DCT |
| Aura | 11 | 6.64 – 9.79 | Petrol, CNG | MT, AMT |
| Exter | 23 | 6.43 – 10.88 | Petrol, CNG | MT, AMT |
| Verna | 22 | 12.78 – 21.37 | Petrol | MT, IVT, DCT |
| Bayon | 19 | 11.24 – 20.99 | Petrol | MT, CVT |
| Venue | 37 | 9.03 – 18.97 | Petrol, Diesel | MT, AT, DCT |
| Venue N Line | 6 | 12.36 – 18.10 | Petrol | MT, DCT |
| Creta | 38 | 12.74 – 24.38 | Petrol, Diesel | MT, IVT, AT, DCT |
| Creta N Line | 4 | 22.00 – 23.23 | Petrol | MT, DCT |
| Creta Electric | 29 | 19.01 – 26.53 | Electric (42 / 51.4 kWh) | Single-speed |
| Alcazar | 31 | 16.84 – 26.15 | Petrol, Diesel | MT, AT, DCT |
| IONIQ 5 | 1 | 58.64 | Electric (84 kWh, 690 km) | Single-speed |

### Columns
`brand, model, category, variant, fuel_type, transmission, transmission_type, mileage_kmpl, power_bhp, battery_kwh, range_km, on_road_price_delhi_inr, price_flag, spec_source, source_url, scraped_on, data_status`

### Limitations (read before using)
1. **Prices are on-road prices in New Delhi** (CarDekho), not ex-showroom. They include RTO and insurance, so other cities differ.
2. **`spec_source = derived_from_variant_name`** (88 rows: Grand i10 Nios, i20, Aura, Exter, Bayon). For these, the source page had no spec columns. Fuel and gearbox come from the variant name (for example "CNG" or "AMT"); mileage and power are empty.
3. **`price_flag = price_basis_unclear`** (2 rows: Venue HX 5 Plus, Creta Electric Executive (O) LR). The source marked these prices with an asterisk and gave no on-road breakup.
4. Category labels (Hatchback, Compact SUV, …) were assigned by us, not taken from the source.
5. Colours, features, stock, and test-drive slots are **not** included yet.

## `raw/hyundai/creta.txt` (official, ex-showroom)
All 38 Creta variants with **official ex-showroom prices** from hyundai.com/in. This was the only model page Hyundai's site served with prices; the other model pages load their prices with JavaScript and came back empty when scraped. Kept separately, because Hyundai's variant names don't match CarDekho's one-to-one.

## Sources
- Hyundai India model list and Creta prices: https://www.hyundai.com/in/en/click-to-buy/prices, https://www.hyundai.com/in/en/find-a-car/creta/price
- Variant lists and on-road prices: `https://www.cardekho.com/hyundai/<model>/variants.htm` and `https://www.cardekho.com/hyundai/<model>/price-in-new-delhi` (exact URL per row in `source_url`)
- About 30 Firecrawl credits used.
