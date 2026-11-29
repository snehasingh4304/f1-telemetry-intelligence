from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/braking_style/braking_style_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/braking_style/eda"
)

NUMERIC_FEATURES = [
    "entry_speed",
    "exit_speed",
    "observed_speed_reduction",
    "speed_reduction_pct",
    "active_duration_seconds",
    "full_phase_duration_seconds",
    "speed_reduction_rate_kmh_s",
    "mean_deceleration",
    "maximum_deceleration",
    "braking_phase_ratio",
]


def load_data():

    print("Loading braking style features...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Observations loaded: {len(df)}")

    return df


def validate_data(df):

    required_columns = [
        "driver",
        "spatial_zone_id",
        *NUMERIC_FEATURES,
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


def correlation_analysis(df):

    print("\n1. Performing correlation analysis...")

    correlation = df[NUMERIC_FEATURES].corr(
        method="spearman"
    )

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5
    )

    plt.title("Braking Feature Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("Correlation analysis completed.")

    return correlation


def distribution_analysis(df):

    print("\n2. Generating feature distributions...")

    fig, axes = plt.subplots(
        5, 2,
        figsize=(15, 20)
    )

    for ax, feature in zip(
        axes.flatten(),
        NUMERIC_FEATURES
    ):

        sns.histplot(
            data=df,
            x=feature,
            kde=True,
            ax=ax
        )

        ax.set_title(feature.replace("_", " ").title())

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_distributions.png",
        dpi=300
    )

    plt.close()

    print("Feature distributions generated.")


def driver_comparison(df):

    print("\n3. Comparing drivers...")

    summary = df.groupby("driver")[
        NUMERIC_FEATURES
    ].agg(["mean", "std"])

    summary.to_csv(
        OUTPUT_DIR / "driver_comparison.csv"
    )

    plot_df = df.melt(
        id_vars="driver",
        value_vars=[
            "entry_speed",
            "exit_speed",
            "active_duration_seconds",
            "speed_reduction_rate_kmh_s",
        ],
        var_name="feature",
        value_name="value"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    for ax, feature in zip(
        axes.flatten(),
        plot_df["feature"].unique()
    ):

        sns.boxplot(
            data=plot_df[
                plot_df["feature"] == feature
            ],
            x="driver",
            y="value",
            ax=ax
        )

        ax.set_title(feature.replace("_", " ").title())

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "driver_comparison.png",
        dpi=300
    )

    plt.close()

    print("Driver comparison completed.")


def zone_comparison(df):

    print("\n4. Comparing braking zones...")

    summary = df.groupby("spatial_zone_id")[
        NUMERIC_FEATURES
    ].mean()

    summary.to_csv(
        OUTPUT_DIR / "zone_comparison.csv"
    )

    plt.figure(figsize=(14, 7))

    sns.heatmap(
        summary.T,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        linewidths=0.5
    )

    plt.title("Average Braking Behaviour Across Spatial Zones")

    plt.xlabel("Spatial Braking Zone")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "zone_comparison.png",
        dpi=300
    )

    plt.close()

    print("Zone comparison completed.")


def outlier_analysis(df):

    print("\n5. Performing outlier analysis...")

    results = []

    for feature in NUMERIC_FEATURES:

        q1 = df[feature].quantile(0.25)
        q3 = df[feature].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (
            (df[feature] < lower)
            | (df[feature] > upper)
        )

        results.append({
            "feature": feature,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(mask.sum()),
            "outlier_percentage": mask.mean() * 100,
        })

    outlier_df = pd.DataFrame(results)

    outlier_df.to_csv(
        OUTPUT_DIR / "outlier_analysis.csv",
        index=False
    )

    print(
        outlier_df.round(3).to_string(index=False)
    )

    return outlier_df


def feature_selection_analysis(correlation):

    print("\n6. Identifying highly correlated features...")

    pairs = []

    for i in range(len(NUMERIC_FEATURES)):

        for j in range(i + 1, len(NUMERIC_FEATURES)):

            feature_1 = NUMERIC_FEATURES[i]
            feature_2 = NUMERIC_FEATURES[j]

            corr = correlation.loc[
                feature_1,
                feature_2
            ]

            if abs(corr) >= 0.85:

                pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "spearman_correlation": corr,
                })

    pairs_df = pd.DataFrame(
        pairs,
        columns=[
            "feature_1",
            "feature_2",
            "spearman_correlation",
        ]
    )

    pairs_df.to_csv(
        OUTPUT_DIR / "high_correlation_pairs.csv",
        index=False
    )

    if pairs_df.empty:
        print("No feature pairs exceeded the 0.85 threshold.")
    else:
        print(
            pairs_df.round(3).to_string(index=False)
        )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    df = load_data()

    df = validate_data(df)

    correlation = correlation_analysis(df)

    distribution_analysis(df)

    driver_comparison(df)

    zone_comparison(df)

    outlier_analysis(df)

    feature_selection_analysis(correlation)

    print("\nBRAKING STYLE EDA COMPLETED")
    print("-" * 60)

    for file in sorted(OUTPUT_DIR.iterdir()):
        if file.is_file():
            print(file.name)

    print(f"\nResults saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()