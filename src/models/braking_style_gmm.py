from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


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
OUTPUT_DIR = DATA_DIR / "gmm"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "braking_phase_ratio",
]

COMPONENTS = range(2, 7)

RANDOM_STATE = 42
N_INIT = 10


def load_data():

    filepath = (
        PREPROCESSING_DIR
        / "braking_style_zone_normalized.csv"
    )

    df = pd.read_csv(filepath)

    X = df[FEATURES].to_numpy()

    print("Observations:", len(df))
    print("Features:", len(FEATURES))

    return df, X


def evaluate_gmm(X):

    results = []
    models = {}

    print("\nEvaluating Gaussian Mixture Models")
    print("-" * 65)

    for k in COMPONENTS:

        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=RANDOM_STATE,
            n_init=N_INIT,
            reg_covar=1e-5,
            max_iter=500,
        )

        model.fit(X)

        labels = model.predict(X)

        probabilities = model.predict_proba(X)

        unique_clusters = np.unique(labels)

        if len(unique_clusters) < 2:
            continue

        silhouette = silhouette_score(X, labels)

        bic = model.bic(X)
        aic = model.aic(X)

        cluster_counts = pd.Series(labels).value_counts()

        results.append({
            "components": k,
            "bic": bic,
            "aic": aic,
            "silhouette_score": silhouette,
            "smallest_cluster": cluster_counts.min(),
            "largest_cluster": cluster_counts.max(),
            "converged": model.converged_,
            "iterations": model.n_iter_,
        })

        models[k] = model

        print(
            f"Components={k} | "
            f"BIC={bic:.2f} | "
            f"AIC={aic:.2f} | "
            f"Silhouette={silhouette:.4f} | "
            f"Converged={model.converged_}"
        )

    return pd.DataFrame(results), models


def save_assignments(df, X, model, k):

    output_df = df.copy()

    probabilities = model.predict_proba(X)

    output_df["cluster"] = model.predict(X)

    output_df["membership_confidence"] = (
        probabilities.max(axis=1)
    )

    for component in range(k):

        output_df[f"probability_cluster_{component}"] = (
            probabilities[:, component]
        )

    filepath = (
        OUTPUT_DIR
        / f"gmm_k{k}_assignments.csv"
    )

    output_df.to_csv(filepath, index=False)

    print("\nSaved assignments:", filepath.name)

    return output_df


def save_cluster_profiles(clustered_df):

    profile = (
        clustered_df
        .groupby("cluster")[FEATURES]
        .agg(["mean", "std", "min", "max"])
        .round(3)
    )

    filepath = OUTPUT_DIR / "gmm_cluster_profiles.csv"

    profile.to_csv(filepath)

    print("Saved cluster profiles:", filepath.name)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("F1 BRAKING STYLE - GAUSSIAN MIXTURE MODEL")
    print("=" * 65)

    df, X = load_data()

    results, models = evaluate_gmm(X)

    results.to_csv(
        OUTPUT_DIR / "gmm_evaluation.csv",
        index=False,
    )

    print("\nModel evaluation saved.")

    # Select the model with the lowest BIC.
    best_k = int(
        results.loc[
            results["bic"].idxmin(),
            "components"
        ]
    )

    print("\nBest BIC-based component count:", best_k)

    best_model = models[best_k]

    clustered_df = save_assignments(
        df,
        X,
        best_model,
        best_k,
    )

    save_cluster_profiles(clustered_df)

    print("\nCluster distribution:")
    print(
        clustered_df["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nMembership confidence:")
    print(
        clustered_df["membership_confidence"]
        .describe()
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 65)
    print("GMM EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()