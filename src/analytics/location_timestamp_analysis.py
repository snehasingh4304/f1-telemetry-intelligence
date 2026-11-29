import pandas as pd
from pathlib import Path
from datetime import timedelta

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.ingestion.location_loader import get_location_data


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw" / "bahrain_2024"


def analyze_driver(driver, driver_number):

    telemetry = pd.read_csv(
        RAW_DIR / f"{driver}_telemetry.csv"
    )

    telemetry["date"] = pd.to_datetime(
        telemetry["date"], utc=True
    )

    start_time = (
        telemetry["date"].min()
        - timedelta(seconds=1)
    )

    end_time = (
        telemetry["date"].max()
        + timedelta(seconds=1)
    )

    print(f"\nRetrieving location data for {driver}...")

    location = get_location_data(
        driver_number,
        start_time,
        end_time
    )

    # Preserve original location timestamps
    location = location.rename(
        columns={"date": "location_date"}
    )

    telemetry = telemetry.sort_values("date")
    location = location.sort_values("location_date")

    # Reproduce the existing nearest matching
    matched = pd.merge_asof(
        telemetry,
        location[
            ["location_date", "x", "y", "z"]
        ],
        left_on="date",
        right_on="location_date",
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=500)
    )

    # Calculate timestamp difference
    matched["time_offset_ms"] = (
        matched["location_date"] - matched["date"]
    ).dt.total_seconds() * 1000

    print("\n" + "=" * 55)
    print(f"TIMESTAMP MATCHING ANALYSIS: {driver}")
    print("=" * 55)

    print("\n1. Matching coverage")

    print(
        "Matched observations:",
        matched["location_date"].notna().sum()
    )

    print(
        "Unmatched observations:",
        matched["location_date"].isna().sum()
    )

    print("\n2. Timestamp offset statistics (milliseconds)")

    print(matched["time_offset_ms"].describe())

    print("\n3. Location observation reuse")

    reused = matched[
        "location_date"
    ].value_counts()

    print(
        "Unique location observations reused:",
        (reused > 1).sum()
    )

    print(
        "Maximum reuse count:",
        reused.max()
    )

    print("\n4. Matched timestamp ordering")

    location_time_change = (
        matched["location_date"].diff().dt.total_seconds()
    )

    print(
        "Backward timestamp movements:",
        (location_time_change < 0).sum()
    )

    print(
        "Repeated matched timestamps:",
        (location_time_change == 0).sum()
    )

    print("\n5. Sample matched observations")

    print(
        matched[
            [
                "date",
                "location_date",
                "time_offset_ms",
                "speed",
                "x",
                "y"
            ]
        ].head(20).to_string(index=False)
    )


def main():

    drivers = {
        "VER": 1,
        "LEC": 16
    }

    for driver, number in drivers.items():
        analyze_driver(driver, number)


if __name__ == "__main__":
    main()