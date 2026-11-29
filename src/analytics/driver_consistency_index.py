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

OUTPUT_FILE = OUTPUT_DIR / "driver_consistency_index.csv"

SUPPORTED_ZONES = [1, 2, 3, 4, 6, 7, 9, 10]

METRICS = {
    "entry_speed": "entry_consistency",
    "exit_speed": "exit_consistency",
    "active_duration_seconds": "duration_consistency",
    "observed_speed_reduction": "braking_response_consistency",
}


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
        *METRICS.keys(),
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

    return std_value / abs(mean_value)


def calculate_consistency_score(cv):

    if pd.isna(cv):
        return np.nan

    return 100 / (1 + cv)


def calculate_index(df):

    print("\nCalculating consistency dimensions...")

    # Restrict analysis to supported spatial zones.
    df = df[
        df["spatial_zone_id"].isin(SUPPORTED_ZONES)
    ].copy()

    # Primary quality-screened dataset.
    df = df[
        (~df["event_review_required"])
        & (~df["sampling_gap_flag"])
        & (df["boundary_complete"])
    ].copy()

    print(f"Events used: {len(df)}")

    results = []

    grouped = df.groupby(
        ["driver", "spatial_zone_id"]
    )

    for (driver, zone), group in grouped:

        row = {
            "driver": driver,
            "spatial_zone_id": zone,
            "event_count": len(group),
            "unique_laps": group["lap_number"].nunique(),
        }

        dimension_scores = []

        for metric, dimension in METRICS.items():

            cv = calculate_cv(group[metric])

            score = calculate_consistency_score(cv)

            row[f"{dimension}_cv"] = cv
            row[f"{dimension}_score"] = score

            if not pd.isna(score):
                dimension_scores.append(score)

        row["overall_consistency_index"] = (
            np.mean(dimension_scores)
            if dimension_scores
            else np.nan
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

    results = calculate_index(df)

    results = results.sort_values(
        ["spatial_zone_id", "driver"]
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDRIVER BRAKING CONSISTENCY INDEX")
    print("-" * 60)

    print(f"Driver-zone combinations: {len(results)}")

    display_columns = [
        "driver",
        "spatial_zone_id",
        "event_count",
        "unique_laps",
        "entry_consistency_score",
        "exit_consistency_score",
        "duration_consistency_score",
        "braking_response_consistency_score",
        "overall_consistency_index",
    ]

    print(
        results[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()