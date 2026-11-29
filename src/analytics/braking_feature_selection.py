from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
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
OUTPUT_DIR = DATA_DIR / "feature_selection"

FEATURE_CONFIGURATIONS = {
    "all_five_features": [
        "entry_speed",
        "speed_reduction_pct",
        "speed_reduction_rate_kmh_s",
        "mean_deceleration",
        "braking_phase_ratio",
    ],

    "without_mean_deceleration": [
        "entry_speed",
        "speed_reduction_pct",
        "speed_reduction_rate_kmh_s",
        "braking_phase_ratio",
    ],

    "without_braking_phase_ratio": [
        "entry_speed",
        "speed_reduction_pct",
        "speed_reduction_rate_kmh_s",
        "mean_deceleration",
    ],
}

K_VALUES = range(2, 7)

RANDOM_STATE = 42
N_INIT = 50
N_STABILITY_RUNS = 30


def load_data():

    filepath = (
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    df = pd.read_csv(filepath)

    return df


def evaluate_configuration(df, name, features):

    X = df[features].to_numpy()

    print(f"\nConfiguration: {name}")
    print("Features:", features)
    print("-" * 65)

    results = []

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        silhouette = silhouette_score(X, labels)

        davies_bouldin = davies_bouldin_score(
            X, labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X, labels
        )

        cluster_counts = pd.Series(labels).value_counts()

        results.append({
            "configuration": name,
            "features_used": len(features),
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
            "smallest_cluster": cluster_counts.min(),
            "largest_cluster": cluster_counts.max(),
        })

        print(
            f"K={k} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={davies_bouldin:.4f} | "
            f"CH={calinski_harabasz:.2f} | "
            f"Sizes={cluster_counts.sort_index().to_dict()}"
        )

    return pd.DataFrame(results)


def evaluate_stability(df, name, features, k):

    X = df[features].to_numpy()

    reference_model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    reference_labels = reference_model.fit_predict(X)

    ari_scores = []
    silhouette_scores = []

    for seed in range(N_STABILITY_RUNS):

        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        ari_scores.append(
            adjusted_rand_score(
                reference_labels,
                labels,
            )
        )

        silhouette_scores.append(
            silhouette_score(X, labels)
        )

    return {
        "configuration": name,
        "k": k,
        "ari_mean": np.mean(ari_scores),
        "ari_std": np.std(ari_scores),
        "ari_min": np.min(ari_scores),
        "silhouette_mean": np.mean(silhouette_scores),
        "silhouette_std": np.std(silhouette_scores),
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("BRAKING FEATURE SELECTION")
    print("=" * 70)

    df = load_data()

    all_results = []
    stability_results = []

    for name, features in FEATURE_CONFIGURATIONS.items():

        results = evaluate_configuration(
            df,
            name,
            features,
        )

        all_results.append(results)

        # Evaluate stability for every tested K.
        for k in K_VALUES:

            stability = evaluate_stability(
                df,
                name,
                features,
                k,
            )

            stability_results.append(stability)

    combined_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    combined_stability = pd.DataFrame(
        stability_results
    )

    combined_results.to_csv(
        OUTPUT_DIR / "feature_selection_evaluation.csv",
        index=False,
    )

    combined_stability.to_csv(
        OUTPUT_DIR / "feature_selection_stability.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("FEATURE SELECTION SUMMARY")
    print("=" * 70)

    print(
        combined_results[
            [
                "configuration",
                "k",
                "silhouette_score",
                "davies_bouldin_score",
                "calinski_harabasz_score",
                "smallest_cluster",
                "largest_cluster",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSTABILITY SUMMARY")

    print(
        combined_stability.round(4).to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()