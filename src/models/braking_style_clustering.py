from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSING_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
    / "preprocessing"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
    / "clustering"
)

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

K_VALUES = range(2, 7)
RANDOM_STATE = 42
N_INIT = 50


def load_dataset(filename):

    filepath = PREPROCESSING_DIR / filename

    print(f"\nLoading: {filename}")

    df = pd.read_csv(filepath)

    missing_features = [
        col for col in FEATURES if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {missing_features}"
        )

    if df[FEATURES].isnull().any().any():
        raise ValueError("Missing values found in feature dataset.")

    print("Observations:", len(df))
    print("Features:", len(FEATURES))

    return df


def evaluate_clustering(X, experiment_name):

    results = []
    fitted_models = {}

    print(f"\nEvaluating {experiment_name}")
    print("-" * 60)

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        unique_clusters = np.unique(labels)

        if len(unique_clusters) < 2:
            continue

        silhouette = silhouette_score(X, labels)

        davies_bouldin = davies_bouldin_score(
            X, labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X, labels
        )

        cluster_counts = pd.Series(labels).value_counts()

        results.append({
            "experiment": experiment_name,
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
            "smallest_cluster": cluster_counts.min(),
            "largest_cluster": cluster_counts.max(),
        })

        fitted_models[k] = model

        print(
            f"K={k} | "
            f"Inertia={model.inertia_:.2f} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={davies_bouldin:.4f} | "
            f"CH={calinski_harabasz:.2f}"
        )

    return pd.DataFrame(results), fitted_models


def check_cluster_stability(X, k):

    scores = []

    for seed in range(10):

        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        scores.append(
            silhouette_score(X, labels)
        )

    return {
        "k": k,
        "silhouette_mean": np.mean(scores),
        "silhouette_std": np.std(scores),
        "silhouette_min": np.min(scores),
        "silhouette_max": np.max(scores),
    }


def save_cluster_assignments(
    original_df,
    X,
    model,
    experiment_name,
    k,
):

    output_df = original_df.copy()

    labels = model.predict(X)

    output_df["cluster"] = labels

    output_path = (
        OUTPUT_DIR
        / f"{experiment_name}_k{k}_assignments.csv"
    )

    output_df.to_csv(output_path, index=False)

    print(f"Saved cluster assignments: {output_path.name}")

    return output_df


def save_cluster_profiles(clustered_df, experiment_name):

    profile = (
        clustered_df
        .groupby("cluster")[FEATURES]
        .agg(["mean", "std", "min", "max"])
        .round(3)
    )

    profile_path = (
        OUTPUT_DIR
        / f"{experiment_name}_cluster_profiles.csv"
    )

    profile.to_csv(profile_path)

    print(f"Saved cluster profiles: {profile_path.name}")


def run_experiment(filename, experiment_name):

    df = load_dataset(filename)

    X = df[FEATURES].to_numpy()

    results, models = evaluate_clustering(
        X,
        experiment_name,
    )

    results_path = (
        OUTPUT_DIR
        / f"{experiment_name}_evaluation.csv"
    )

    results.to_csv(results_path, index=False)

    print(f"\nSaved evaluation: {results_path.name}")

    stability_results = []

    for k in K_VALUES:

        stability = check_cluster_stability(X, k)

        stability["experiment"] = experiment_name

        stability_results.append(stability)

    stability_df = pd.DataFrame(stability_results)

    stability_path = (
        OUTPUT_DIR
        / f"{experiment_name}_stability.csv"
    )

    stability_df.to_csv(stability_path, index=False)

    print(f"Saved stability results: {stability_path.name}")

    # Select the model with the highest silhouette score.
    best_k = int(
        results.loc[
            results["silhouette_score"].idxmax(),
            "k"
        ]
    )

    print(f"\nBest silhouette-based K: {best_k}")

    best_model = models[best_k]

    clustered_df = save_cluster_assignments(
        df,
        X,
        best_model,
        experiment_name,
        best_k,
    )

    save_cluster_profiles(
        clustered_df,
        experiment_name,
    )

    return results, stability_df


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("F1 BRAKING STYLE - K-MEANS CLUSTERING")
    print("=" * 65)

    raw_results, raw_stability = run_experiment(
        "braking_style_scaled_features.csv",
        "raw_features",
    )

    zone_results, zone_stability = run_experiment(
        "braking_style_zone_normalized.csv",
        "zone_normalized",
    )

    combined_results = pd.concat(
        [raw_results, zone_results],
        ignore_index=True,
    )

    combined_stability = pd.concat(
        [raw_stability, zone_stability],
        ignore_index=True,
    )

    combined_results.to_csv(
        OUTPUT_DIR / "combined_clustering_evaluation.csv",
        index=False,
    )

    combined_stability.to_csv(
        OUTPUT_DIR / "combined_stability_results.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("CLUSTERING EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nEvaluation results:")
    print(
        combined_results[
            [
                "experiment",
                "k",
                "silhouette_score",
                "davies_bouldin_score",
                "calinski_harabasz_score",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nStability results:")
    print(
        combined_stability.round(4).to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()