from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/spatial_alignment_v2"
    / "aligned_braking_events.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/driver_consistency"
)

OUTPUT_FILE = OUTPUT_DIR / "driver_zone_consistency.csv"

SUPPORTED_ZONES = [1, 2, 3, 4, 6, 7, 9, 10]

METRICS = [
    "entry_speed",
    "exit_speed",
    "observed_speed_reduction",
    "active_duration_seconds",
    "mean_deceleration",
]


def load_data():
    print("Loading aligned braking events...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded {len(df)} braking events.")

    return df


def validate_data(df):

    required_columns = [
        "driver",
        "lap_number",
        "spatial_zone_id",
        *METRICS,
        "event_review_required",
        "sampling_gap_flag",
        "boundary_complete",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


def calculate_cv(series):

    mean_value = series.mean()
    std_value = series.std()

    if pd.isna(mean_value) or mean_value == 0:
        return np.nan

    return (std_value / abs(mean_value)) * 100


def calculate_zone_consistency(df):

    print("\nCalculating driver-zone consistency...")

    primary_df = df[
        df["spatial_zone_id"].isin(SUPPORTED_ZONES)
    ].copy()

    results = []

    grouped = primary_df.groupby(
        ["driver", "spatial_zone_id"]
    )

    for (driver, zone), group in grouped:

        row = {
            "driver": driver,
            "spatial_zone_id": zone,
            "event_count": len(group),
            "unique_laps": group["lap_number"].nunique(),
            "review_event_count": int(
                group["event_review_required"].sum()
            ),
            "sampling_warning_count": int(
                group["sampling_gap_flag"].sum()
            ),
            "incomplete_boundary_count": int(
                (~group["boundary_complete"]).sum()
            ),
        }

        for metric in METRICS:

            row[f"{metric}_mean"] = group[metric].mean()

            row[f"{metric}_std"] = group[metric].std()

            row[f"{metric}_min"] = group[metric].min()

            row[f"{metric}_max"] = group[metric].max()

            row[f"{metric}_cv_pct"] = calculate_cv(
                group[metric]
            )

        results.append(row)

    return pd.DataFrame(results)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    df = validate_data(df)

    results = calculate_zone_consistency(df)

    results = results.sort_values(
        ["spatial_zone_id", "driver"]
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDRIVER BRAKING CONSISTENCY ANALYSIS")

    print("-" * 60)

    print(f"Total driver-zone groups: {len(results)}")

    print(f"Output saved to: {OUTPUT_FILE}")

    print("\nConsistency results:")

    display_columns = [
        "driver",
        "spatial_zone_id",
        "event_count",
        "unique_laps",
        "entry_speed_mean",
        "entry_speed_std",
        "active_duration_seconds_mean",
        "active_duration_seconds_std",
        "observed_speed_reduction_mean",
        "observed_speed_reduction_std",
    ]

    print(
        results[display_columns]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()