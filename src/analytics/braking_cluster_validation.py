from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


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

OUTPUT_DIR = DATA_DIR / "validation"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "braking_phase_ratio",
]

RANDOM_STATE = 42
N_RUNS = 30
N_CLUSTERS = 3


def load_data():

    feature_path = (
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    assignment_path = (
        CLUSTERING_DIR
        / "zone_normalized_k3_assignments.csv"
    )

    features_df = pd.read_csv(feature_path)
    assignments_df = pd.read_csv(assignment_path)

    X = features_df[FEATURES].to_numpy()

    return features_df, assignments_df, X


def evaluate_stability(X):

    print("\nEvaluating cluster stability...")
    print("-" * 60)

    reference_model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=50,
    )

    reference_labels = reference_model.fit_predict(X)

    ari_scores = []
    silhouette_scores = []

    assignment_runs = []

    for seed in range(N_RUNS):

        model = KMeans(
            n_clusters=N_CLUSTERS,
            random_state=seed,
            n_init=50,
        )

        labels = model.fit_predict(X)

        ari = adjusted_rand_score(
            reference_labels,
            labels,
        )

        silhouette = silhouette_score(
            X,
            labels,
        )

        ari_scores.append(ari)
        silhouette_scores.append(silhouette)

        assignment_runs.append(labels)

    stability_df = pd.DataFrame({
        "run": range(N_RUNS),
        "adjusted_rand_index": ari_scores,
        "silhouette_score": silhouette_scores,
    })

    print(
        "Mean ARI:",
        round(np.mean(ari_scores), 4),
    )

    print(
        "Minimum ARI:",
        round(np.min(ari_scores), 4),
    )

    print(
        "Maximum ARI:",
        round(np.max(ari_scores), 4),
    )

    print(
        "Mean silhouette:",
        round(np.mean(silhouette_scores), 4),
    )

    stability_df.to_csv(
        OUTPUT_DIR / "cluster_stability_ari.csv",
        index=False,
    )

    return reference_labels, assignment_runs, stability_df


def evaluate_pca(X, labels):

    print("\nPerforming PCA...")
    print("-" * 60)

    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    components = pca.fit_transform(X)

    explained_variance = pca.explained_variance_ratio_

    print(
        "PC1 explained variance:",
        round(explained_variance[0] * 100, 2),
        "%",
    )

    print(
        "PC2 explained variance:",
        round(explained_variance[1] * 100, 2),
        "%",
    )

    print(
        "Total explained variance:",
        round(explained_variance.sum() * 100, 2),
        "%",
    )

    pca_df = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "cluster": labels,
    })

    pca_df.to_csv(
        OUTPUT_DIR / "pca_cluster_coordinates.csv",
        index=False,
    )

    plt.figure(figsize=(10, 7))

    for cluster in sorted(np.unique(labels)):

        mask = labels == cluster

        plt.scatter(
            components[mask, 0],
            components[mask, 1],
            label=f"Cluster {cluster}",
            alpha=0.75,
            s=65,
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.title(
        "Braking Behaviour Clusters - PCA"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "braking_clusters_pca.png",
        dpi=300,
    )

    plt.close()

    print("PCA visualization saved.")


def evaluate_cluster_distribution(assignments_df):

    print("\nCluster distribution:")
    print("-" * 60)

    print(
        assignments_df["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nDriver distribution:")

    print(
        pd.crosstab(
            assignments_df["cluster"],
            assignments_df["driver"],
        ).to_string()
    )

    print("\nSpatial zone distribution:")

    print(
        pd.crosstab(
            assignments_df["cluster"],
            assignments_df["spatial_zone_id"],
        ).to_string()
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("BRAKING CLUSTER VALIDATION")
    print("=" * 65)

    features_df, assignments_df, X = load_data()

    reference_labels, assignment_runs, stability_df = (
        evaluate_stability(X)
    )

    evaluate_pca(X, reference_labels)

    evaluate_cluster_distribution(assignments_df)

    print("\n" + "=" * 65)
    print("VALIDATION COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()