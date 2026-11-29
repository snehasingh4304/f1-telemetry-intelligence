from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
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
OUTPUT_DIR = DATA_DIR / "dbscan_sensitivity"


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
    np.arange(0.4, 1.21, 0.05),
    2,
)

MIN_SAMPLES_VALUES = [4, 5, 6]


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
            "Missing values found in scaled features."
        )

    return scaled_df, original_df


# ============================================================
# CLUSTER SIZE DISTRIBUTION
# ============================================================

def get_cluster_sizes(labels):

    counts = pd.Series(labels).value_counts()

    counts = counts.drop(
        index=-1,
        errors="ignore",
    )

    return sorted(
        counts.astype(int).tolist()
    )


# ============================================================
# EVALUATE ONE DBSCAN CONFIGURATION
# ============================================================

def evaluate_configuration(X, eps, min_samples):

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

    noise_percentage = (
        noise_count / len(labels) * 100
    )

    non_noise_mask = labels != -1

    non_noise_X = X[non_noise_mask]

    non_noise_labels = labels[non_noise_mask]

    non_noise_count = len(non_noise_labels)

    silhouette = np.nan
    davies_bouldin = np.nan

    if (
        cluster_count >= 2
        and non_noise_count > cluster_count
    ):

        silhouette = silhouette_score(
            non_noise_X,
            non_noise_labels,
        )

        davies_bouldin = davies_bouldin_score(
            non_noise_X,
            non_noise_labels,
        )

    result = {
        "eps": eps,
        "min_samples": min_samples,
        "cluster_count": cluster_count,
        "noise_count": noise_count,
        "noise_percentage": noise_percentage,
        "assigned_events": non_noise_count,
        "silhouette_score": silhouette,
        "davies_bouldin_score": davies_bouldin,
        "cluster_sizes": get_cluster_sizes(labels),
    }

    return labels, result


# ============================================================
# RUN PARAMETER GRID
# ============================================================

def run_parameter_grid(X):

    results = []
    assignments = {}

    configuration_number = 0

    for eps in EPS_VALUES:

        for min_samples in MIN_SAMPLES_VALUES:

            configuration_number += 1

            labels, result = evaluate_configuration(
                X,
                eps,
                min_samples,
            )

            config_id = f"config_{configuration_number:02d}"

            result["config_id"] = config_id

            results.append(result)

            assignments[config_id] = labels

    return pd.DataFrame(results), assignments


# ============================================================
# PAIRWISE CONFIGURATION STABILITY
# ============================================================

def calculate_pairwise_stability(assignments, results_df):

    stability_results = []

    config_ids = list(assignments.keys())

    result_lookup = results_df.set_index("config_id")

    for config_a, config_b in combinations(
        config_ids,
        2,
    ):

        labels_a = assignments[config_a]
        labels_b = assignments[config_b]

        ari = adjusted_rand_score(
            labels_a,
            labels_b,
        )

        stability_results.append({
            "config_a": config_a,
            "config_b": config_b,
            "eps_a": result_lookup.loc[config_a, "eps"],
            "min_samples_a": result_lookup.loc[
                config_a, "min_samples"
            ],
            "eps_b": result_lookup.loc[config_b, "eps"],
            "min_samples_b": result_lookup.loc[
                config_b, "min_samples"
            ],
            "ari": ari,
        })

    return pd.DataFrame(stability_results)


# ============================================================
# EVENT-LEVEL ASSIGNMENT CONSISTENCY
# ============================================================

def calculate_event_consistency(assignments, results_df):

    assignment_df = pd.DataFrame(assignments)

    total_configurations = len(assignments)

    records = []

    for event_index in range(
        assignment_df.shape[0]
    ):

        labels = assignment_df.iloc[event_index]

        cluster_assignments = labels[labels != -1]

        non_noise_count = len(cluster_assignments)

        noise_count = total_configurations - non_noise_count

        if non_noise_count > 0:

            most_common_cluster_count = (
                cluster_assignments.value_counts().max()
            )

            consistency = (
                most_common_cluster_count
                / non_noise_count
            )

        else:

            consistency = np.nan

        records.append({
            "event_index": event_index,
            "non_noise_assignments": non_noise_count,
            "noise_assignments": noise_count,
            "assignment_consistency": consistency,
        })

    return pd.DataFrame(records)


# ============================================================
# SAVE EVENT ASSIGNMENTS
# ============================================================

def create_assignment_dataset(
    scaled_df,
    original_df,
    assignments,
):

    metadata = (
        scaled_df[METADATA_COLUMNS]
        .reset_index(drop=True)
    )

    original_features = (
        original_df[FEATURES]
        .reset_index(drop=True)
    )

    output = pd.concat(
        [
            metadata,
            original_features,
        ],
        axis=1,
    )

    for config_id, labels in assignments.items():

        output[config_id] = labels

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("DBSCAN PARAMETER SENSITIVITY ANALYSIS")
    print("=" * 75)

    scaled_df, original_df = load_data()

    X = scaled_df[FEATURES].to_numpy()

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Observations:", len(X))
    print("Features:", FEATURES)
    print("Epsilon values:", EPS_VALUES.tolist())
    print("Minimum samples:", MIN_SAMPLES_VALUES)

    # Run parameter grid

    results_df, assignments = run_parameter_grid(X)

    # Save parameter evaluation

    results_df.to_csv(
        OUTPUT_DIR / "dbscan_sensitivity_results.csv",
        index=False,
    )

    # Pairwise stability

    stability_df = calculate_pairwise_stability(
        assignments,
        results_df,
    )

    stability_df.to_csv(
        OUTPUT_DIR / "dbscan_pairwise_stability.csv",
        index=False,
    )

    # Event-level consistency

    consistency_df = calculate_event_consistency(
        assignments,
        results_df,
    )

    # Add original event metadata

    event_metadata = (
        scaled_df[METADATA_COLUMNS]
        .reset_index(drop=True)
    )

    consistency_df = pd.concat(
        [
            event_metadata,
            consistency_df,
        ],
        axis=1,
    )

    consistency_df.to_csv(
        OUTPUT_DIR / "dbscan_event_consistency.csv",
        index=False,
    )

    # Save all parameter assignments

    assignment_df = create_assignment_dataset(
        scaled_df,
        original_df,
        assignments,
    )

    assignment_df.to_csv(
        OUTPUT_DIR / "dbscan_all_parameter_assignments.csv",
        index=False,
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n1. PARAMETER SENSITIVITY RESULTS")
    print("-" * 75)

    print(
        results_df[
            [
                "eps",
                "min_samples",
                "cluster_count",
                "noise_percentage",
                "assigned_events",
                "silhouette_score",
                "davies_bouldin_score",
                "cluster_sizes",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n2. PAIRWISE STABILITY")
    print("-" * 75)

    print(
        "Mean ARI:",
        round(stability_df["ari"].mean(), 4),
    )

    print(
        "Median ARI:",
        round(stability_df["ari"].median(), 4),
    )

    print(
        "Minimum ARI:",
        round(stability_df["ari"].min(), 4),
    )

    print(
        "Maximum ARI:",
        round(stability_df["ari"].max(), 4),
    )

    print("\n3. EVENT-LEVEL CONSISTENCY")
    print("-" * 75)

    print(
        "Events with no cluster assignment:",
        int(
            consistency_df["non_noise_assignments"]
            .eq(0)
            .sum()
        ),
    )

    print(
        "Mean assignment consistency:",
        round(
            consistency_df[
                "assignment_consistency"
            ].mean(),
            4,
        ),
    )

    print(
        "Events with consistency >= 80%:",
        int(
            (
                consistency_df[
                    "assignment_consistency"
                ] >= 0.80
            ).sum()
        ),
    )

    # ========================================================
    # SUMMARY OF CANDIDATE CONFIGURATIONS
    # ========================================================

    valid_results = results_df[
        results_df["silhouette_score"].notna()
    ]

    if not valid_results.empty:

        best = valid_results.loc[
            valid_results["silhouette_score"].idxmax()
        ]

        print("\n4. HIGHEST SILHOUETTE CONFIGURATION")
        print("-" * 75)

        print("Epsilon:", best["eps"])
        print("Minimum samples:", best["min_samples"])
        print("Clusters:", best["cluster_count"])
        print(
            "Noise percentage:",
            round(best["noise_percentage"], 2),
        )
        print(
            "Silhouette:",
            round(best["silhouette_score"], 4),
        )

    print("\n5. OUTPUT FILES")
    print("-" * 75)

    print("dbscan_sensitivity_results.csv")
    print("dbscan_pairwise_stability.csv")
    print("dbscan_event_consistency.csv")
    print("dbscan_all_parameter_assignments.csv")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nDBSCAN sensitivity analysis completed.")


if __name__ == "__main__":
    main()