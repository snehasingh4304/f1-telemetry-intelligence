import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)


def validate_coordinates(driver):

    file_path = FEATURE_DIR / f"{driver}_features.csv"

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    # Calculate time difference
    df["time_gap"] = df["date"].diff().dt.total_seconds()

    # Calculate coordinate displacement
    df["dx"] = df["x"].diff()
    df["dy"] = df["y"].diff()

    df["coordinate_jump"] = np.sqrt(
        df["dx"] ** 2 + df["dy"] ** 2
    )

    # Calculate coordinate movement rate
    df["coordinate_speed"] = (
        df["coordinate_jump"] / df["time_gap"]
    )

    print(f"\n{'=' * 55}")
    print(f"TIME-NORMALIZED COORDINATE VALIDATION: {driver}")
    print(f"{'=' * 55}")

    print("\nTime gap statistics:")
    print(df["time_gap"].describe())

    print("\nCoordinate movement rate statistics:")
    print(df["coordinate_speed"].describe())

    print("\nLargest 10 coordinate movement rates:")

    largest = df.nlargest(
        10,
        "coordinate_speed"
    )[
        [
            "date",
            "time_gap",
            "coordinate_jump",
            "coordinate_speed",
            "speed"
        ]
    ]

    print(largest.to_string(index=False))


def main():

    for driver in ["VER", "LEC"]:
        validate_coordinates(driver)


if __name__ == "__main__":
    main()