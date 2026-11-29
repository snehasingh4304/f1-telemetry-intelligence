from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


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

INPUT_DIR = DATA_DIR / "interpretation"
OUTPUT_DIR = DATA_DIR / "visualizations"

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "braking_phase_ratio",
]

FEATURE_LABELS = {
    "entry_speed": "Entry Speed (km/h)",
    "speed_reduction_pct": "Speed Reduction (%)",
    "speed_reduction_rate_kmh_s": "Speed Reduction Rate (km/h/s)",
    "braking_phase_ratio": "Braking Phase Ratio",
}

CLUSTER_LABELS = {
    0: "Sustained Braking",
    1: "Lower Entry Speed",
    2: "Higher Reduction Rate",
}


def load_data():

    filepath = (
        INPUT_DIR
        / "braking_cluster_assignments.csv"
    )

    return pd.read_csv(filepath)


def plot_pca_clusters(df):

    X = df[FEATURES]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)

    coordinates = pca.fit_transform(X_scaled)

    plot_df = pd.DataFrame({
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
        "cluster": df["cluster"].values,
    })

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette="Set2",
        s=90,
        alpha=0.8,
    )

    plt.title(
        "Braking Behaviour Clusters - PCA Projection"
    )

    plt.xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
    )

    plt.ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
    )

    plt.legend(title="Cluster")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "pca_cluster_visualization.png",
        dpi=300,
    )

    plt.close()

    print(
        "PCA explained variance:",
        round(
            pca.explained_variance_ratio_.sum() * 100,
            2,
        ),
        "%",
    )


def plot_feature_distributions(df):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    axes = axes.flatten()

    for ax, feature in zip(axes, FEATURES):

        sns.boxplot(
            data=df,
            x="cluster",
            y=feature,
            hue="cluster",
            palette="Set2",
            legend=False,
            ax=ax,
        )

        ax.set_title(
            FEATURE_LABELS[feature]
        )

        ax.set_xlabel("Cluster")

        ax.set_ylabel(
            FEATURE_LABELS[feature]
        )

    fig.suptitle(
        "Braking Feature Distributions by Cluster",
        fontsize=15,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_feature_distributions.png",
        dpi=300,
    )

    plt.close()


def plot_driver_distribution(df):

    driver_counts = pd.crosstab(
        df["cluster"],
        df["driver"],
    )

    ax = driver_counts.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set_title(
        "Driver Distribution Across Braking Clusters"
    )

    ax.set_xlabel("Cluster")

    ax.set_ylabel("Number of Braking Events")

    ax.legend(title="Driver")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_driver_distribution.png",
        dpi=300,
    )

    plt.close()


def plot_spatial_distribution(df):

    zone_counts = pd.crosstab(
        df["cluster"],
        df["spatial_zone_id"],
    )

    plt.figure(figsize=(12, 6))

    sns.heatmap(
        zone_counts,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        linewidths=0.5,
    )

    plt.title(
        "Braking Cluster Distribution Across Spatial Zones"
    )

    plt.xlabel("Spatial Zone")

    plt.ylabel("Cluster")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_spatial_distribution.png",
        dpi=300,
    )

    plt.close()


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("BRAKING CLUSTER VISUALIZATION")
    print("=" * 65)

    df = load_data()

    print("Loaded observations:", len(df))

    plot_pca_clusters(df)

    plot_feature_distributions(df)

    plot_driver_distribution(df)

    plot_spatial_distribution(df)

    print("\nAll visualizations generated successfully.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()