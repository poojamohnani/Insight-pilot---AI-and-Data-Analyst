"""Generate the two demo datasets used by InsightPilot.

The data is synthetic, deterministic (fixed seeds) and deliberately a little
messy, so the app has something interesting to profile: missing values,
a couple of duplicate rows, bulk-order outliers, a strong correlation and a
time trend.

Run from the project root:  python scripts/generate_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def ecommerce_sales(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-05", "2026-11-27", periods=n)
    region = rng.choice(["North", "South", "East", "West"], size=n, p=[0.32, 0.26, 0.22, 0.20])
    channel = rng.choice(["Website", "Mobile App", "Marketplace"], size=n, p=[0.45, 0.32, 0.23])
    category = rng.choice(
        ["Electronics", "Home & Kitchen", "Fashion", "Books", "Beauty"],
        size=n,
        p=[0.26, 0.22, 0.22, 0.16, 0.14],
    )
    base_price = {"Electronics": 240.0, "Home & Kitchen": 85.0, "Fashion": 60.0, "Books": 22.0, "Beauty": 38.0}
    price = np.array([base_price[c] for c in category]) * rng.uniform(0.65, 1.45, n)

    # Gentle growth through the year plus a festive-season boost in Oct-Nov.
    month = dates.month.to_numpy()
    trend = 1 + 0.04 * np.arange(n) / 12 + np.where(np.isin(month, [10, 11]), 0.35, 0.0)
    units = rng.integers(1, 5, n) * trend + rng.integers(0, 2, n)
    units = np.clip(np.round(units), 1, None).astype(int)

    revenue = np.round(units * price, 2)
    rating = np.round(np.clip(rng.normal(4.0, 0.6, n), 1, 5), 1)
    delivery_days = rng.integers(2, 11, n)
    returned = (rng.random(n) < 0.08).astype(int)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{1000 + i}" for i in range(n)],
            "order_date": dates.strftime("%Y-%m-%d"),
            "region": region,
            "channel": channel,
            "product_category": category,
            "units": units,
            "unit_price": np.round(price, 2),
            "revenue": revenue,
            "rating": rating,
            "delivery_days": delivery_days,
            "returned": returned,
        }
    )

    # Realistic messiness to profile.
    df.loc[rng.choice(n, size=14, replace=False), "rating"] = np.nan
    df.loc[rng.choice(n, size=3, replace=False), "region"] = None
    for idx, multiplier in ((37, 22), (151, 15)):  # bulk orders -> outliers
        df.loc[idx, "units"] = int(df.loc[idx, "units"]) * multiplier
        df.loc[idx, "revenue"] = round(float(df.loc[idx, "units"]) * float(df.loc[idx, "unit_price"]), 2)
    df = pd.concat([df, df.iloc[[10, 88]]], ignore_index=True)
    return df


def student_performance(n: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subject = rng.choice(["Mathematics", "Science", "English", "History"], size=n, p=[0.32, 0.28, 0.22, 0.18])
    city = rng.choice(
        ["Delhi", "Mumbai", "Pune", "Chennai", "Bengaluru", "Kolkata"],
        size=n,
        p=[0.24, 0.20, 0.16, 0.14, 0.16, 0.10],
    )
    study_hours = np.clip(rng.gamma(3.2, 1.3, n), 0.5, 9.5).round(1)
    attendance = np.clip(rng.normal(84, 9, n), 55, 100).round(1)
    previous = np.clip(rng.normal(68, 11, n), 35, 98).round(1)
    final = np.clip(
        0.35 * previous + 4.6 * study_hours + 0.22 * attendance + 14 + rng.normal(0, 5, n), 20, 100
    ).round(1)

    df = pd.DataFrame(
        {
            "student_id": [f"STU-{200 + i}" for i in range(n)],
            "subject": subject,
            "city": city,
            "study_hours": study_hours,
            "attendance_pct": attendance,
            "previous_score": previous,
            "final_score": final,
        }
    )
    df.loc[rng.choice(n, size=7, replace=False), "attendance_pct"] = np.nan
    df.loc[rng.choice(n, size=4, replace=False), "previous_score"] = np.nan
    return df


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    ecommerce_sales().to_csv(DATA / "ecommerce_sales.csv", index=False)
    student_performance().to_csv(DATA / "student_performance.csv", index=False)
    for name in ("ecommerce_sales.csv", "student_performance.csv"):
        size = (DATA / name).stat().st_size
        print(f"wrote data/{name} ({size:,} bytes)")


if __name__ == "__main__":
    main()
