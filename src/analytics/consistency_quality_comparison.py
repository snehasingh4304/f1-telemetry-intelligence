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

OUTPUT_FILE = OUTPUT_DIR / "consistency_quality_comparison.csv"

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
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded events: {len(df)}")

    return df


def validate_data(df):

    required_columns = [
        "driver",
        "lap_number",
        "spatial_zone_id",
        "event_review_required",
        "sampling_gap_flag",
        "boundary_complete",
        *METRICS,
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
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


def calculate_metrics(df, dataset_type):

    results = []

    grouped = df.groupby(
        ["driver", "spatial_zone_id"]
    )

    for (driver, zone), group in grouped:

        row = {
            "dataset_type": dataset_type,
            "driver": driver,
            "spatial_zone_id": zone,
            "event_count": len(group),
            "unique_laps": group["lap_number"].nunique(),
        }

        for metric in METRICS:

            row[f"{metric}_mean"] = group[metric].mean()

            row[f"{metric}_std"] = group[metric].std()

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

    df = df[
        df["spatial_zone_id"].isin(SUPPORTED_ZONES)
    ].copy()

    print("\nEvents in supported zones:", len(df))

    # Dataset 1: All events
    all_events = df.copy()

    # Dataset 2: Quality-filtered events
    quality_filtered = df[
        (~df["event_review_required"])
        & (~df["sampling_gap_flag"])
        & (df["boundary_complete"])
    ].copy()

    print(
        "Events after quality filtering:",
        len(quality_filtered)
    )

    print(
        "Events excluded:",
        len(all_events) - len(quality_filtered)
    )

    all_results = calculate_metrics(
        all_events,
        "all_events"
    )

    filtered_results = calculate_metrics(
        quality_filtered,
        "quality_filtered"
    )

    comparison = pd.concat(
        [all_results, filtered_results],
        ignore_index=True
    )

    comparison = comparison.sort_values(
        ["spatial_zone_id", "driver", "dataset_type"]
    )

    comparison.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nQUALITY SENSITIVITY ANALYSIS")
    print("-" * 60)

    print("All-event driver-zone groups:", len(all_results))
    print("Filtered driver-zone groups:", len(filtered_results))

    print("\nComparison results:")

    display_columns = [
        "dataset_type",
        "driver",
        "spatial_zone_id",
        "event_count",
        "unique_laps",
        "entry_speed_std",
        "observed_speed_reduction_std",
        "active_duration_seconds_std",
    ]

    print(
        comparison[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()