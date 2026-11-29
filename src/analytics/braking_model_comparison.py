from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)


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

CLUSTERING_DIR = DATA_DIR / "clustering"
GMM_DIR = DATA_DIR / "gmm"
OUTPUT_DIR = DATA_DIR / "model_comparison"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "braking_phase_ratio",
]

JOIN_COLUMNS = [
    "driver",
    "lap_number",
    "event_id",
    "spatial_zone_id",
]


def load_and_merge():

    raw = pd.read_csv(
        DATA_DIR / "braking_style_features.csv"
    )

    kmeans = pd.read_csv(
        CLUSTERING_DIR / "zone_normalized_k3_assignments.csv"
    )

    gmm = pd.read_csv(
        GMM_DIR / "gmm_k2_assignments.csv"
    )

    kmeans = kmeans[
        JOIN_COLUMNS + ["cluster"]
    ].rename(columns={
        "cluster": "kmeans_cluster"
    })

    gmm = gmm[
        JOIN_COLUMNS
        + ["cluster", "membership_confidence"]
    ].rename(columns={
        "cluster": "gmm_cluster"
    })

    df = raw.merge(
        kmeans,
        on=JOIN_COLUMNS,
        validate="one_to_one",
    )

    df = df.merge(
        gmm,
        on=JOIN_COLUMNS,
        validate="one_to_one",
    )

    print("Merged observations:", len(df))

    return df


def calculate_agreement(df):

    kmeans_labels = df["kmeans_cluster"]
    gmm_labels = df["gmm_cluster"]

    ari = adjusted_rand_score(
        kmeans_labels,
        gmm_labels,
    )

    nmi = normalized_mutual_info_score(
        kmeans_labels,
        gmm_labels,
    )

    results = pd.DataFrame([{
        "adjusted_rand_index": ari,
        "normalized_mutual_information": nmi,
    }])

    results.to_csv(
        OUTPUT_DIR / "model_agreement.csv",
        index=False,
    )

    print("\nMODEL AGREEMENT")
    print("-" * 60)
    print(results.round(4).to_string(index=False))

    return results


def compare_cluster_assignments(df):

    comparison = pd.crosstab(
        df["kmeans_cluster"],
        df["gmm_cluster"],
    )

    comparison.to_csv(
        OUTPUT_DIR / "cluster_cross_tabulation.csv"
    )

    print("\nCLUSTER CROSS-TABULATION")
    print("-" * 60)
    print(comparison.to_string())


def compare_feature_profiles(df):

    print("\nK-MEANS FEATURE PROFILES")
    print("-" * 60)

    kmeans_profiles = (
        df.groupby("kmeans_cluster")[FEATURES]
        .mean()
        .round(2)
    )

    print(kmeans_profiles.to_string())

    print("\nGMM FEATURE PROFILES")
    print("-" * 60)

    gmm_profiles = (
        df.groupby("gmm_cluster")[FEATURES]
        .mean()
        .round(2)
    )

    print(gmm_profiles.to_string())

    kmeans_profiles.to_csv(
        OUTPUT_DIR / "kmeans_original_unit_profiles.csv"
    )

    gmm_profiles.to_csv(
        OUTPUT_DIR / "gmm_original_unit_profiles.csv"
    )


def analyze_membership_confidence(df):

    uncertain = df[
        df["membership_confidence"] < 0.80
    ].copy()

    uncertain.to_csv(
        OUTPUT_DIR / "gmm_low_confidence_events.csv",
        index=False,
    )

    print("\nGMM MEMBERSHIP CONFIDENCE")
    print("-" * 60)

    print(
        df["membership_confidence"]
        .describe()
        .round(4)
        .to_string()
    )

    print(
        "\nEvents with confidence below 0.80:",
        len(uncertain),
    )

    if not uncertain.empty:

        print(
            uncertain[
                JOIN_COLUMNS
                + ["gmm_cluster", "membership_confidence"]
            ].to_string(index=False)
        )


def analyze_driver_and_zone_distribution(df):

    print("\nK-MEANS DRIVER DISTRIBUTION")
    print("-" * 60)

    print(
        pd.crosstab(
            df["kmeans_cluster"],
            df["driver"],
        ).to_string()
    )

    print("\nGMM DRIVER DISTRIBUTION")
    print("-" * 60)

    print(
        pd.crosstab(
            df["gmm_cluster"],
            df["driver"],
        ).to_string()
    )

    print("\nK-MEANS SPATIAL ZONE DISTRIBUTION")
    print("-" * 60)

    print(
        pd.crosstab(
            df["kmeans_cluster"],
            df["spatial_zone_id"],
        ).to_string()
    )

    print("\nGMM SPATIAL ZONE DISTRIBUTION")
    print("-" * 60)

    print(
        pd.crosstab(
            df["gmm_cluster"],
            df["spatial_zone_id"],
        ).to_string()
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("K-MEANS VS GMM MODEL COMPARISON")
    print("=" * 65)

    df = load_and_merge()

    calculate_agreement(df)

    compare_cluster_assignments(df)

    compare_feature_profiles(df)

    analyze_membership_confidence(df)

    analyze_driver_and_zone_distribution(df)

    df.to_csv(
        OUTPUT_DIR / "combined_model_assignments.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()