from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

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
OUTPUT_DIR = DATA_DIR / "dbscan"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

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

EPS_VALUES = np.round(
    np.arange(0.3, 2.01, 0.1),
    2,
)

MIN_SAMPLES_VALUES = [4, 5, 6]

KMEANS_CLUSTERS = 3


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    scaled_filepath = (
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    original_filepath = (
        PREPROCESSING_DIR
        / "braking_style_raw_features.csv"
    )

    scaled_df = pd.read_csv(scaled_filepath)

    original_df = pd.read_csv(original_filepath)

    if len(scaled_df) != len(original_df):
        raise ValueError(
            "Scaled and original datasets have different row counts."
        )

    if not scaled_df[FEATURES].notna().all().all():
        raise ValueError(
            "Missing values detected in scaled features."
        )

    if not original_df[FEATURES].notna().all().all():
        raise ValueError(
            "Missing values detected in original features."
        )

    return scaled_df, original_df


# ============================================================
# DBSCAN EVALUATION
# ============================================================

def evaluate_dbscan(X, eps, min_samples):

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="euclidean",
    )

    labels = model.fit_predict(X)

    unique_labels = set(labels)

    clusters = unique_labels - {-1}

    cluster_count = len(clusters)

    noise_count = int(
        np.sum(labels == -1)
    )

    non_noise_mask = labels != -1

    non_noise_count = int(
        non_noise_mask.sum()
    )

    cluster_sizes = (
        pd.Series(labels[non_noise_mask])
        .value_counts()
    )

    result = {
        "eps": eps,
        "min_samples": min_samples,
        "cluster_count": cluster_count,
        "noise_count": noise_count,
        "noise_percentage": (
            noise_count / len(labels) * 100
        ),
        "non_noise_count": non_noise_count,
        "silhouette_score": np.nan,
        "davies_bouldin_score": np.nan,
        "smallest_cluster": (
            int(cluster_sizes.min())
            if not cluster_sizes.empty else 0
        ),
        "largest_cluster": (
            int(cluster_sizes.max())
            if not cluster_sizes.empty else 0
        ),
    }

    # Silhouette and DB scores require at least
    # two clusters and fewer clusters than observations.

    if (
        cluster_count >= 2
        and non_noise_count > cluster_count
    ):

        non_noise_X = X[non_noise_mask]

        non_noise_labels = labels[non_noise_mask]

        result["silhouette_score"] = silhouette_score(
            non_noise_X,
            non_noise_labels,
        )

        result["davies_bouldin_score"] = (
            davies_bouldin_score(
                non_noise_X,
                non_noise_labels,
            )
        )

    return model, labels, result


# ============================================================
# K-MEANS REFERENCE MODEL
# ============================================================

def train_kmeans_reference(X):

    model = KMeans(
        n_clusters=KMEANS_CLUSTERS,
        random_state=42,
        n_init=50,
    )

    labels = model.fit_predict(X)

    return model, labels


# ============================================================
# PARAMETER SEARCH
# ============================================================

def run_parameter_search(X, kmeans_labels):

    results = []

    viable_models = []

    for eps in EPS_VALUES:

        for min_samples in MIN_SAMPLES_VALUES:

            model, labels, result = evaluate_dbscan(
                X,
                eps,
                min_samples,
            )

            non_noise_mask = labels != -1

            if result["cluster_count"] >= 2:

                result["ari_vs_kmeans"] = (
                    adjusted_rand_score(
                        kmeans_labels[non_noise_mask],
                        labels[non_noise_mask],
                    )
                )

                viable_models.append({
                    "eps": eps,
                    "min_samples": min_samples,
                    "labels": labels,
                    "result": result,
                })

            else:

                result["ari_vs_kmeans"] = np.nan

            results.append(result)

    results_df = pd.DataFrame(results)

    return results_df, viable_models


# ============================================================
# SELECT BEST CANDIDATE
# ============================================================

def select_best_candidate(viable_models):

    if not viable_models:
        return None

    valid_models = [
        item
        for item in viable_models
        if pd.notna(
            item["result"]["silhouette_score"]
        )
    ]

    if not valid_models:
        return None

    best = max(
        valid_models,
        key=lambda item: (
            item["result"]["silhouette_score"]
        ),
    )

    return best


# ============================================================
# CREATE ASSIGNMENTS
# ============================================================

def create_assignments(
    scaled_df,
    original_df,
    dbscan_labels,
    kmeans_labels,
):

    metadata = (
        scaled_df[METADATA_COLUMNS]
        .reset_index(drop=True)
    )

    original_features = (
        original_df[FEATURES]
        .reset_index(drop=True)
    )

    assignments = pd.concat(
        [
            metadata,
            original_features,
        ],
        axis=1,
    )

    assignments["dbscan_cluster"] = dbscan_labels

    assignments["kmeans_cluster"] = kmeans_labels

    assignments["is_noise"] = (
        assignments["dbscan_cluster"] == -1
    )

    return assignments


# ============================================================
# CLUSTER SUMMARY
# ============================================================

def create_cluster_summary(assignments):

    summary = (
        assignments
        .groupby("dbscan_cluster")
        .agg(
            event_count=("dbscan_cluster", "size"),

            unique_drivers=("driver", "nunique"),

            unique_laps=("lap_number", "nunique"),

            unique_zones=("spatial_zone_id", "nunique"),

            mean_entry_speed=(
                "entry_speed",
                "mean",
            ),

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


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("BRAKING STYLE DBSCAN ANALYSIS")
    print("=" * 70)

    # Load datasets

    scaled_df, original_df = load_data()

    X = scaled_df[FEATURES].to_numpy()

    print("\nDATASET INFORMATION")
    print("-" * 70)

    print("Total observations:", len(X))

    print("Total features:", len(FEATURES))

    print("Features:", FEATURES)

    # Train K-Means reference model

    _, kmeans_labels = train_kmeans_reference(X)

    # Run DBSCAN parameter search

    results_df, viable_models = run_parameter_search(
        X,
        kmeans_labels,
    )

    # Save complete evaluation

    results_df.to_csv(
        OUTPUT_DIR / "dbscan_parameter_evaluation.csv",
        index=False,
    )

    print("\nPARAMETER EVALUATION")
    print("-" * 70)

    print(
        results_df[
            [
                "eps",
                "min_samples",
                "cluster_count",
                "noise_percentage",
                "silhouette_score",
                "davies_bouldin_score",
                "ari_vs_kmeans",
            ]
        ].round(4).to_string(index=False)
    )

    # Select candidate

    best = select_best_candidate(
        viable_models
    )

    if best is None:

        print(
            "\nNo parameter combination produced "
            "at least two valid clusters with "
            "a calculable silhouette score."
        )

        print(
            "\nReview the parameter evaluation CSV "
            "before changing the search range."
        )

        return

    # Display candidate metrics

    best_labels = best["labels"]

    best_result = best["result"]

    print("\nBEST SILHOUETTE CANDIDATE")
    print("-" * 70)

    print("Epsilon:", best["eps"])

    print("Minimum samples:", best["min_samples"])

    print("Number of clusters:", best_result["cluster_count"])

    print(
        "Noise observations:",
        best_result["noise_count"],
    )

    print(
        "Noise percentage:",
        round(
            best_result["noise_percentage"],
            2,
        ),
        "%",
    )

    print(
        "Silhouette score:",
        round(
            best_result["silhouette_score"],
            4,
        ),
    )

    print(
        "Davies-Bouldin score:",
        round(
            best_result["davies_bouldin_score"],
            4,
        ),
    )

    print(
        "ARI vs K-Means:",
        round(
            best_result["ari_vs_kmeans"],
            4,
        ),
    )

    # Create assignments

    assignments = create_assignments(
        scaled_df,
        original_df,
        best_labels,
        kmeans_labels,
    )

    assignments.to_csv(
        OUTPUT_DIR / "dbscan_best_candidate_assignments.csv",
        index=False,
    )

    # Create cluster summary

    cluster_summary = create_cluster_summary(
        assignments
    )

    cluster_summary.to_csv(
        OUTPUT_DIR / "dbscan_cluster_summary.csv",
        index=False,
    )

    # Driver distribution

    driver_distribution = pd.crosstab(
        assignments["dbscan_cluster"],
        assignments["driver"],
    )

    driver_distribution.to_csv(
        OUTPUT_DIR / "dbscan_driver_distribution.csv"
    )

    # Spatial zone distribution

    zone_distribution = pd.crosstab(
        assignments["dbscan_cluster"],
        assignments["spatial_zone_id"],
    )

    zone_distribution.to_csv(
        OUTPUT_DIR / "dbscan_zone_distribution.csv"
    )

    # Print summaries

    print("\nCLUSTER SUMMARY")
    print("-" * 70)

    print(
        cluster_summary.round(3).to_string(index=False)
    )

    print("\nDRIVER DISTRIBUTION")
    print("-" * 70)

    print(driver_distribution.to_string())

    print("\nSPATIAL ZONE DISTRIBUTION")
    print("-" * 70)

    print(zone_distribution.to_string())

    print("\nCLUSTER SIZES")
    print("-" * 70)

    print(
        assignments["dbscan_cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    print("\nOUTPUT FILES")
    print("-" * 70)

    print("dbscan_parameter_evaluation.csv")
    print("dbscan_best_candidate_assignments.csv")
    print("dbscan_cluster_summary.csv")
    print("dbscan_driver_distribution.csv")
    print("dbscan_zone_distribution.csv")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nDBSCAN analysis completed.")


if __name__ == "__main__":
    main()