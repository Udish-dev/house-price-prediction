"""Generate a realistic Indian residential housing dataset for ML regression.

Creates ``data/housing_data.csv`` (~2,450 rows) across 8 major Indian cities
with realistic pricing drivers (city tier, area, BHK, bathrooms, property age,
floor height, metro proximity, furnishing, parking, and amenities) plus
intentionally injected real-world data issues (missing values, duplicates,
inconsistent casing, and impossible outliers) for cleaning verification.
"""

import csv
import random
from pathlib import Path

OUT_PATH = Path(__file__).parent / "data" / "housing_data.csv"

# City: (base_price_per_sqft_inr, sampling_weight)
CITY_PARAMS = {
    "Mumbai": (16500, 17),
    "Bengaluru": (10200, 19),
    "Delhi": (11800, 15),
    "Hyderabad": (7800, 13),
    "Pune": (8400, 12),
    "Chennai": (8200, 10),
    "Kolkata": (6100, 8),
    "Jaipur": (5200, 6),
}

FURNISHING_MULT = {
    "Unfurnished": 1.00,
    "Semi-Furnished": 1.07,
    "Furnished": 1.15,
}

FIELDNAMES = [
    "listing_id",
    "city",
    "area_sqft",
    "bhk",
    "bathrooms",
    "property_age_years",
    "floor_number",
    "total_floors",
    "metro_distance_km",
    "furnishing_status",
    "parking_spaces",
    "has_balcony",
    "has_lift",
    "has_security",
    "price_lakhs",
]


def generate_dataset(n_rows: int = 2400, seed: int = 42) -> int:
    """Generate and save ``data/housing_data.csv``."""
    rng = random.Random(seed)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cities = list(CITY_PARAMS.keys())
    city_weights = [CITY_PARAMS[c][1] for c in cities]
    furnishings = list(FURNISHING_MULT.keys())

    rows: list[dict] = []
    for i in range(1, n_rows + 1):
        city = rng.choices(cities, weights=city_weights, k=1)[0]
        base_ppsf = CITY_PARAMS[city][0]

        bhk = rng.choices([1, 2, 3, 4, 5], weights=[14, 38, 32, 12, 4], k=1)[0]
        area_base = {1: 540, 2: 980, 3: 1480, 4: 2150, 5: 2950}[bhk]
        area_sqft = int(max(360, round(rng.gauss(area_base, area_base * 0.16))))

        bathrooms = min(bhk + 1, max(1, bhk - rng.choices([0, 1, -1], weights=[68, 17, 15], k=1)[0]))
        age = max(0, min(35, int(round(rng.expovariate(1 / 7.5)))))
        total_floors = rng.choices([4, 6, 10, 14, 18, 24, 30], weights=[12, 14, 22, 20, 16, 10, 6], k=1)[0]
        floor_number = rng.randint(1, total_floors)
        metro_dist = round(max(0.2, min(14.0, rng.expovariate(1 / 2.8))), 2)
        furnishing = rng.choices(furnishings, weights=[30, 46, 24], k=1)[0]
        parking = rng.choices([0, 1, 2], weights=[22, 58, 20], k=1)[0]
        has_balcony = rng.choices([0, 1], weights=[18, 82], k=1)[0]
        has_lift = 1 if total_floors >= 6 or rng.random() < 0.35 else 0
        has_security = rng.choices([0, 1], weights=[25, 75], k=1)[0]

        # Realistic pricing equation + slight nonlinearities + market noise
        metro_factor = 1.14 * (2.71828 ** (-0.12 * metro_dist)) + 0.90
        age_factor = max(0.72, 1.0 - 0.0085 * age)
        floor_factor = 1.0 + 0.035 * (floor_number / total_floors)
        amenities_bonus = (
            1.0
            + 0.025 * has_balcony
            + 0.030 * has_lift
            + 0.032 * has_security
            + 0.028 * parking
        )
        size_premium = 1.0 + 0.000045 * max(0, area_sqft - 1200)
        furn_factor = FURNISHING_MULT[furnishing]
        market_noise = rng.gauss(1.0, 0.075)

        price_inr = (
            area_sqft
            * base_ppsf
            * metro_factor
            * age_factor
            * floor_factor
            * amenities_bonus
            * size_premium
            * furn_factor
            * market_noise
            + (bhk * 165000)
            + (bathrooms * 115000)
        )
        price_lakhs = round(max(14.0, price_inr / 1e5), 2)

        rows.append(
            {
                "listing_id": f"PROP-{i:05d}",
                "city": city,
                "area_sqft": area_sqft,
                "bhk": bhk,
                "bathrooms": bathrooms,
                "property_age_years": age,
                "floor_number": floor_number,
                "total_floors": total_floors,
                "metro_distance_km": metro_dist,
                "furnishing_status": furnishing,
                "parking_spaces": parking,
                "has_balcony": has_balcony,
                "has_lift": has_lift,
                "has_security": has_security,
                "price_lakhs": price_lakhs,
            }
        )

    # Inject realistic dirty data for the cleaning pipeline
    for idx in rng.sample(range(len(rows)), k=28):
        rows[idx] = {**rows[idx], "metro_distance_km": ""}
    for idx in rng.sample(range(len(rows)), k=20):
        rows[idx] = {**rows[idx], "furnishing_status": ""}
    for idx in rng.sample(range(len(rows)), k=15):
        rows[idx] = {**rows[idx], "bathrooms": ""}
    for idx in rng.sample(range(len(rows)), k=24):
        c = rows[idx]["city"]
        rows[idx] = {**rows[idx], "city": f"  {c.lower()}  "}
    # Impossible outliers (typos)
    for idx in rng.sample(range(len(rows)), k=6):
        rows[idx] = {**rows[idx], "area_sqft": 50}
    for idx in rng.sample(range(len(rows)), k=5):
        rows[idx] = {**rows[idx], "price_lakhs": round(rows[idx]["price_lakhs"] * 9.5, 2)}
    # Exact duplicates
    for idx in rng.sample(range(len(rows)), k=26):
        rows.append(dict(rows[idx]))

    rng.shuffle(rows)

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


if __name__ == "__main__":
    total = generate_dataset()
    print(f"Generated {total} housing listings at {OUT_PATH}")
