import pandas as pd
import numpy as np

from pathlib import Path


DATA_DIR = Path("data/processed/bahrain_2024")

DRIVERS = ["VER", "LEC"]


def validate_driver(driver):

    print("\n" + "=" * 60)
    print(f"LOCATION VALIDATION: {driver}")
    print("=" * 60)

    file_path = DATA_DIR / f"{driver}_telemetry_with_location.csv"

    df = pd.read_csv(file_path)

    print("\nDataset shape:")
    print(df.shape)

    print("\nMissing coordinates:")

    print(
        df[["x", "y", "z"]].isnull().sum()
    )

    print("\nTrack progress statistics:")

    print(
        df["track_progress_pct"].describe()
    )

    print("\nDistance proxy statistics:")

    print(
        df["distance_proxy"].describe()
    )

    # Check monotonicity
    progress = df["track_progress_pct"].dropna()

    print(
        "\nTrack progress monotonically increasing:",
        progress.is_monotonic_increasing
    )

    # Coordinate jumps
    dx = df["x"].diff()
    dy = df["y"].diff()

    displacement = np.sqrt(dx**2 + dy**2)
    # Identify abnormal coordinate jumps

    df["coordinate_displacement"] = displacement

    print("\nTop 10 coordinate displacements:")

    print(
        df.nlargest(
            10,
            "coordinate_displacement"
        )[
            [
                "date",
                "x",
                "y",
                "coordinate_displacement",
                "speed"
            ]
        ].to_string(index=False)
    )

    # Calculate time difference

    df["time_difference"] = (
        pd.to_datetime(df["date"], utc=True)
        .diff()
        .dt.total_seconds()
    )

    # Estimate coordinate movement speed
    # Coordinate units must be verified before interpreting as m/s.

    df["coordinate_velocity_proxy"] = (
        df["coordinate_displacement"] /
        df["time_difference"]
    )

    print("\nHighest coordinate velocity proxies:")

    print(
        df.nlargest(
            10,
            "coordinate_velocity_proxy"
        )[
            [
                "date",
                "coordinate_displacement",
                "time_difference",
                "coordinate_velocity_proxy"
            ]
        ].to_string(index=False)
    )

    print(
        "\nMaximum coordinate displacement:",
        displacement.max()
    )

    print(
        "\nLocation matching percentage:",
        round(
            df["x"].notna().mean() * 100,
            2
        ),
        "%"
    )
    # Timestamp consistency checks

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True
    )

    df = df.sort_values("date").reset_index(drop=True)

    time_gaps = df["date"].diff().dt.total_seconds()
    # Identify unusually large telemetry gaps

    print("\nTOP 10 LARGEST TIME GAPS")

    gap_analysis = df.copy()

    gap_analysis["time_gap"] = time_gaps

    print(
        gap_analysis.nlargest(
            10,
            "time_gap"
        )[
            [
                "date",
                "time_gap",
                "speed",
                "throttle",
                "brake"
            ]
        ].to_string(index=False)
    )

    print("\nTIMESTAMP VALIDATION")

    print("Minimum time gap:", time_gaps.min())
    print("Median time gap:", time_gaps.median())
    print("Maximum time gap:", time_gaps.max())

    print("Duplicate timestamps:", df["date"].duplicated().sum())

    print("Non-positive time gaps:", (time_gaps <= 0).sum())

    print("\nTimestamp validation completed.")


def main():

    for driver in DRIVERS:

        validate_driver(driver)

    print("\nLOCATION VALIDATION COMPLETED!")


if __name__ == "__main__":

    main()