from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
)

PREPROCESSING_DIR = DATA_DIR / "preprocessing"
OUTPUT_DIR = DATA_DIR / "interpretation"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "braking_phase_ratio",
]

METADATA_COLUMNS = [
    "driver",
    "lap_number",
    "event_id",
    "spatial_zone_id",
]

K = 3
RANDOM_STATE = 42
N_INIT = 50


def load_data():

    scaled_path = (
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    original_path = (
        PREPROCESSING_DIR
        / "braking_style_raw_features.csv"
    )

    scaled_df = pd.read_csv(scaled_path)
    original_df = pd.read_csv(original_path)

    return scaled_df, original_df


def train_model(scaled_df):

    X = scaled_df[FEATURES]

    model = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    labels = model.fit_predict(X)

    return labels


def create_cluster_assignments(
    scaled_df,
    original_df,
    labels,
):

    metadata = scaled_df[METADATA_COLUMNS].copy()

    original_features = original_df[FEATURES].copy()

    assignments = pd.concat(
        [
            metadata.reset_index(drop=True),
            original_features.reset_index(drop=True),
        ],
        axis=1,
    )

    assignments["cluster"] = labels

    return assignments


def create_cluster_profiles(assignments):

    profiles = (
        assignments
        .groupby("cluster")[FEATURES]
        .agg(["count", "mean", "std", "min", "max"])
    )

    return profiles


def create_driver_distribution(assignments):

    return pd.crosstab(
        assignments["cluster"],
        assignments["driver"],
    )


def create_zone_distribution(assignments):

    return pd.crosstab(
        assignments["cluster"],
        assignments["spatial_zone_id"],
    )


def create_cluster_summary(assignments):

    summary = (
        assignments
        .groupby("cluster")
        .agg(
            event_count=("cluster", "size"),
            unique_drivers=("driver", "nunique"),
            unique_laps=("lap_number", "nunique"),
            unique_zones=("spatial_zone_id", "nunique"),
            mean_entry_speed=("entry_speed", "mean"),
            mean_speed_reduction_pct=(
                "speed_reduction_pct",
                "mean",
            ),
            mean_reduction_rate=(
                "speed_reduction_rate_kmh_s",
                "mean",
            ),
            mean_braking_phase_ratio=(
                "braking_phase_ratio",
                "mean",
            ),
        )
        .reset_index()
    )

    return summary


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("BRAKING CLUSTER INTERPRETATION")
    print("=" * 70)

    scaled_df, original_df = load_data()

    labels = train_model(scaled_df)

    assignments = create_cluster_assignments(
        scaled_df,
        original_df,
        labels,
    )

    profiles = create_cluster_profiles(assignments)

    driver_distribution = create_driver_distribution(
        assignments
    )

    zone_distribution = create_zone_distribution(
        assignments
    )

    summary = create_cluster_summary(assignments)

    assignments.to_csv(
        OUTPUT_DIR / "braking_cluster_assignments.csv",
        index=False,
    )

    profiles.to_csv(
        OUTPUT_DIR / "braking_cluster_profiles.csv"
    )

    driver_distribution.to_csv(
        OUTPUT_DIR / "cluster_driver_distribution.csv"
    )

    zone_distribution.to_csv(
        OUTPUT_DIR / "cluster_zone_distribution.csv"
    )

    summary.to_csv(
        OUTPUT_DIR / "braking_cluster_summary.csv",
        index=False,
    )

    print("\n1. CLUSTER SUMMARY")
    print(summary.round(3).to_string(index=False))

    print("\n2. DRIVER DISTRIBUTION")
    print(driver_distribution.to_string())

    print("\n3. SPATIAL ZONE DISTRIBUTION")
    print(zone_distribution.to_string())

    print("\n4. ORIGINAL-UNIT FEATURE PROFILES")
    print(profiles.round(3).to_string())

    print("\nTotal events:", len(assignments))
    print("Total clusters:", assignments["cluster"].nunique())

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()