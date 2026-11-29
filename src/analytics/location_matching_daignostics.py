import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw" / "bahrain_2024"

PROCESSED_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
)


def analyze_driver(driver):

    telemetry = pd.read_csv(
        RAW_DIR / f"{driver}_telemetry.csv"
    )

    enriched = pd.read_csv(
        PROCESSED_DIR / f"{driver}_telemetry_with_location.csv"
    )

    telemetry["date"] = pd.to_datetime(
        telemetry["date"], utc=True
    )

    enriched["date"] = pd.to_datetime(
        enriched["date"], utc=True
    )

    print("\n" + "=" * 55)
    print(f"LOCATION MATCHING DIAGNOSTICS: {driver}")
    print("=" * 55)

    print("\n1. Record counts")

    print("Raw telemetry:", len(telemetry))
    print("Enriched telemetry:", len(enriched))

    print(
        "Missing coordinates:",
        enriched["x"].isna().sum()
    )

    # Repeated coordinates
    repeated = (
        enriched[["x", "y", "z"]]
        .eq(enriched[["x", "y", "z"]].shift())
        .all(axis=1)
    )

    print("\n2. Consecutive repeated coordinates")

    print("Repeated coordinate observations:", repeated.sum())

    # Coordinate timestamp order cannot be checked from
    # the enriched file because the original location
    # timestamps were not retained.

    print("\n3. Coordinate movement")

    dx = enriched["x"].diff()
    dy = enriched["y"].diff()

    displacement = np.sqrt(dx**2 + dy**2)

    print(displacement.describe())

    # Check track progress
    progress_change = enriched["track_progress_pct"].diff()

    print("\n4. Track progress")

    print("Negative progress changes:", (progress_change < 0).sum())
    print("Zero progress changes:", (progress_change == 0).sum())

    print("\n5. Sample observations")

    print(
        enriched[
            [
                "date",
                "speed",
                "x",
                "y",
                "distance_increment",
                "track_progress_pct"
            ]
        ].head(20).to_string(index=False)
    )


def main():

    for driver in ["VER", "LEC"]:
        analyze_driver(driver)


if __name__ == "__main__":
    main()