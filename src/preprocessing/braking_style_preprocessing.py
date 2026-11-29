from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/braking_style/braking_style_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/braking_style/preprocessing"
)

RAW_FILE = OUTPUT_DIR / "braking_style_raw_features.csv"

SCALED_FILE = OUTPUT_DIR / "braking_style_scaled_features.csv"

ZONE_NORMALIZED_FILE = (
    OUTPUT_DIR / "braking_style_zone_normalized.csv"
)

METADATA_FILE = OUTPUT_DIR / "preprocessing_metadata.csv"


FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "braking_phase_ratio",
]

METADATA_COLUMNS = [
    "driver",
    "lap_number",
    "event_id",
    "spatial_zone_id",
]


def load_data():

    print("Loading braking style dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded observations: {len(df)}")

    return df


def validate_data(df):

    required_columns = FEATURES + METADATA_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


def prepare_raw_features(df):

    print("\nPreparing raw features...")

    raw_df = df[
        METADATA_COLUMNS + FEATURES
    ].copy()

    raw_df = raw_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    initial_count = len(raw_df)

    raw_df = raw_df.dropna(
        subset=FEATURES
    )

    print(
        f"Observations removed due to missing values: "
        f"{initial_count - len(raw_df)}"
    )

    raw_df.to_csv(
        RAW_FILE,
        index=False
    )

    return raw_df


def scale_features(raw_df):

    print("\nApplying StandardScaler...")

    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(
        raw_df[FEATURES]
    )

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=FEATURES,
        index=raw_df.index
    )

    scaled_df = pd.concat(
        [
            raw_df[METADATA_COLUMNS],
            scaled_df
        ],
        axis=1
    )

    scaled_df.to_csv(
        SCALED_FILE,
        index=False
    )

    return scaled_df


def normalize_within_zone(raw_df):

    print("\nApplying within-zone normalization...")

    normalized_df = raw_df.copy()

    for feature in FEATURES:

        zone_mean = normalized_df.groupby(
            "spatial_zone_id"
        )[feature].transform("mean")

        zone_std = normalized_df.groupby(
            "spatial_zone_id"
        )[feature].transform("std")

        zone_std = zone_std.replace(
            0,
            np.nan
        )

        normalized_df[feature] = (
            normalized_df[feature] - zone_mean
        ) / zone_std

    normalized_df = normalized_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    normalized_df[FEATURES] = (
        normalized_df[FEATURES].fillna(0)
    )

    normalized_df.to_csv(
        ZONE_NORMALIZED_FILE,
        index=False
    )

    return normalized_df


def generate_metadata(raw_df, scaled_df):

    metadata = []

    for feature in FEATURES:

        metadata.append({
            "feature": feature,
            "raw_mean": raw_df[feature].mean(),
            "raw_std": raw_df[feature].std(),
            "scaled_mean": scaled_df[feature].mean(),
            "scaled_std": scaled_df[feature].std(),
            "missing_values": raw_df[feature].isna().sum(),
        })

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        METADATA_FILE,
        index=False
    )

    return metadata_df


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    df = validate_data(df)

    raw_df = prepare_raw_features(df)

    scaled_df = scale_features(raw_df)

    zone_df = normalize_within_zone(raw_df)

    metadata_df = generate_metadata(
        raw_df,
        scaled_df
    )

    print("\nBRAKING STYLE PREPROCESSING")
    print("-" * 60)

    print(f"Raw observations: {len(raw_df)}")
    print(f"Standardized observations: {len(scaled_df)}")
    print(f"Zone-normalized observations: {len(zone_df)}")

    print("\nFeature metadata:")

    print(
        metadata_df.round(4).to_string(index=False)
    )

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.glob("*.csv")):
        print(file.name)

    print(f"\nSaved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()