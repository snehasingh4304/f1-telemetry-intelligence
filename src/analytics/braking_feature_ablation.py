from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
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

PREPROCESSING_DIR = DATA_DIR / "preprocessing"
CLUSTERING_DIR = DATA_DIR / "clustering"
OUTPUT_DIR = DATA_DIR / "feature_ablation"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "braking_phase_ratio",
]

N_CLUSTERS = 3
RANDOM_STATE = 42
N_INIT = 50


def load_data():

    df = pd.read_csv(
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    original_assignments = pd.read_csv(
        CLUSTERING_DIR
        / "zone_normalized_k3_assignments.csv"
    )

    X = df[FEATURES].to_numpy()

    original_labels = original_assignments["cluster"].to_numpy()

    return df, X, original_labels


def run_kmeans(X):

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    labels = model.fit_predict(X)

    return model, labels


def evaluate_experiment(
    experiment_name,
    selected_features,
    df,
    original_labels,
):

    X = df[selected_features].to_numpy()

    model, labels = run_kmeans(X)

    silhouette = silhouette_score(
        X,
        labels,
    )

    ari = adjusted_rand_score(
        original_labels,
        labels,
    )

    cluster_counts = pd.Series(labels).value_counts()

    return {
        "experiment": experiment_name,
        "features_used": len(selected_features),
        "silhouette_score": silhouette,
        "ari_vs_original": ari,
        "inertia": model.inertia_,
        "smallest_cluster": cluster_counts.min(),
        "largest_cluster": cluster_counts.max(),
        "cluster_distribution": str(
            cluster_counts.sort_index().to_dict()
        ),
    }, labels


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("BRAKING FEATURE ABLATION ANALYSIS")
    print("=" * 65)

    df, X, original_labels = load_data()

    experiments = {
        "all_features": FEATURES,
    }

    for feature in FEATURES:

        remaining_features = [
            item for item in FEATURES
            if item != feature
        ]

        experiments[
            f"without_{feature}"
        ] = remaining_features

    results = []
    assignment_outputs = []

    for experiment_name, selected_features in experiments.items():

        print(f"\nExperiment: {experiment_name}")
        print("Features:", selected_features)

        result, labels = evaluate_experiment(
            experiment_name,
            selected_features,
            df,
            original_labels,
        )

        results.append(result)

        assignment_outputs.append(
            pd.DataFrame({
                "observation_index": range(len(df)),
                "cluster": labels,
            }).assign(
                experiment=experiment_name
            )
        )

        print(
            f"Silhouette: {result['silhouette_score']:.4f}"
        )

        print(
            f"ARI vs original: {result['ari_vs_original']:.4f}"
        )

        print(
            "Cluster sizes:",
            result["cluster_distribution"],
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "feature_ablation_results.csv",
        index=False,
    )

    assignments_df = pd.concat(
        assignment_outputs,
        ignore_index=True,
    )

    assignments_df.to_csv(
        OUTPUT_DIR / "feature_ablation_assignments.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FEATURE ABLATION SUMMARY")
    print("=" * 65)

    print(
        results_df[
            [
                "experiment",
                "features_used",
                "silhouette_score",
                "ari_vs_original",
                "smallest_cluster",
                "largest_cluster",
                "cluster_distribution",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()