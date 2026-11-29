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
    / "braking_analysis/braking_style"
)

FEATURE_FILE = OUTPUT_DIR / "braking_style_features.csv"
SUMMARY_FILE = OUTPUT_DIR / "braking_style_summary.csv"

SUPPORTED_ZONES = [1, 2, 3, 4, 6, 7, 9, 10]


def load_data():

    print("Loading braking events...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Total braking events: {len(df)}")

    return df


def validate_data(df):

    required_columns = [
        "driver",
        "lap_number",
        "event_id",
        "spatial_zone_id",
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "full_phase_duration_seconds",
        "mean_deceleration",
        "maximum_deceleration",
        "event_review_required",
        "sampling_gap_flag",
        "boundary_complete",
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


def prepare_features(df):

    print("\nPreparing braking behaviour features...")

    # Retain only the eight supported spatial zones.
    df = df[
        df["spatial_zone_id"].isin(SUPPORTED_ZONES)
    ].copy()

    # Apply the previously established quality screen.
    df = df[
        (~df["event_review_required"])
        & (~df["sampling_gap_flag"])
        & (df["boundary_complete"])
    ].copy()

    print(f"Quality-screened events: {len(df)}")

    # Relative speed reduction.
    df["speed_reduction_pct"] = np.where(
        df["entry_speed"] > 0,
        (
            df["observed_speed_reduction"]
            / df["entry_speed"]
        ) * 100,
        np.nan
    )

    # Average observed speed reduction per second.
    df["speed_reduction_rate_kmh_s"] = np.where(
        df["active_duration_seconds"] > 0,
        (
            df["observed_speed_reduction"]
            / df["active_duration_seconds"]
        ),
        np.nan
    )

    # Proportion of the full observed phase spent braking.
    df["braking_phase_ratio"] = np.where(
        df["full_phase_duration_seconds"] > 0,
        (
            df["active_duration_seconds"]
            / df["full_phase_duration_seconds"]
        ),
        np.nan
    )

    # Select features and retain metadata.
    feature_columns = [
        "driver",
        "lap_number",
        "event_id",
        "spatial_zone_id",
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "speed_reduction_pct",
        "active_duration_seconds",
        "full_phase_duration_seconds",
        "speed_reduction_rate_kmh_s",
        "mean_deceleration",
        "maximum_deceleration",
        "braking_phase_ratio",
    ]

    features = df[feature_columns].copy()

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    print("Feature engineering completed.")

    return features


def generate_summary(features):

    print("\nGenerating feature summary...")

    numeric_features = [
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "speed_reduction_pct",
        "active_duration_seconds",
        "full_phase_duration_seconds",
        "speed_reduction_rate_kmh_s",
        "mean_deceleration",
        "maximum_deceleration",
        "braking_phase_ratio",
    ]

    summary = features[numeric_features].describe().T

    summary["missing_values"] = (
        features[numeric_features].isna().sum()
    )

    return summary.reset_index(
        names="feature"
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    df = validate_data(df)

    features = prepare_features(df)

    summary = generate_summary(features)

    features.to_csv(
        FEATURE_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nBRAKING STYLE FEATURE ENGINEERING")
    print("-" * 60)

    print(f"Total observations: {len(features)}")

    print(
        f"Unique spatial zones: "
        f"{features['spatial_zone_id'].nunique()}"
    )

    print(
        f"Unique drivers: "
        f"{features['driver'].nunique()}"
    )

    print("\nFeature summary:")

    print(
        summary.round(3).to_string(index=False)
    )

    print("\nGenerated files:")
    print(FEATURE_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()