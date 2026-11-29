from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "data/processed/bahrain_2024/features"
    / "braking_analysis/intelligence_dataset"
    / "braking_intelligence_dataset.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/bahrain_2024/features"
    / "braking_analysis/feature_intelligence"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading braking intelligence dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 3. SELECT ANALYTICAL FEATURES
# ============================================================

def select_features(df):

    features = [
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_deceleration",
        "maximum_deceleration",
        "post_braking_mean_throttle",
        "average_speed_reduction_rate",
        "braking_boundary_overhead",
        "pre_braking_speed_change_abs"
    ]

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing analytical features: {missing}"
        )

    return df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )


# ============================================================
# 4. DESCRIPTIVE STATISTICS
# ============================================================

def calculate_statistics(df, features):

    print("\nCalculating descriptive statistics...")

    statistics = features.describe().T

    statistics.to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv"
    )

    print(statistics)

    return statistics


# ============================================================
# 5. CORRELATION ANALYSIS
# ============================================================

def calculate_correlations(features):

    print("\nCalculating Pearson correlation...")

    pearson = features.corr(
        method="pearson",
        min_periods=5
    )

    pearson.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv"
    )

    print("\nCalculating Spearman correlation...")

    spearman = features.corr(
        method="spearman",
        min_periods=5
    )

    spearman.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    return pearson, spearman


# ============================================================
# 6. DRIVER COMPARISON
# ============================================================

def driver_comparison(df):

    columns = [
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_deceleration",
        "average_speed_reduction_rate"
    ]

    comparison = df.groupby("driver")[columns].mean()

    comparison.to_csv(
        OUTPUT_DIR / "driver_feature_comparison.csv"
    )

    print("\nDriver feature comparison:")

    print(comparison)

    return comparison


# ============================================================
# 7. QUALITY-PASSING EVENT ANALYSIS
# ============================================================

def quality_pass_analysis(df):

    passed = df[
        df["data_quality_flag"] == False
    ].copy()

    print(
        "\nQuality-passing events:",
        len(passed)
    )

    if len(passed) < 3:
        print("Insufficient events for further analysis.")
        return

    columns = [
        "entry_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_deceleration",
        "average_speed_reduction_rate"
    ]

    passed[columns].describe().to_csv(
        OUTPUT_DIR / "quality_pass_statistics.csv"
    )

    passed.groupby("driver")[columns].mean().to_csv(
        OUTPUT_DIR / "quality_pass_driver_comparison.csv"
    )


# ============================================================
# 8. CORRELATION VISUALIZATION
# ============================================================

def plot_correlation(correlation, filename, title):

    fig, ax = plt.subplots(figsize=(12, 9))

    image = ax.imshow(
        correlation,
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.index)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(correlation.index)

    for i in range(len(correlation.index)):
        for j in range(len(correlation.columns)):

            value = correlation.iloc[i, j]

            if pd.notna(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation coefficient"
    )

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BRAKING FEATURE INTELLIGENCE")
    print("BAHRAIN 2024 QUALIFYING")
    print("=" * 65)

    df = load_data()

    features = select_features(df)

    calculate_statistics(
        df,
        features
    )

    pearson, spearman = calculate_correlations(
        features
    )

    driver_comparison(df)

    quality_pass_analysis(df)

    plot_correlation(
        pearson,
        "pearson_correlation.png",
        "Pearson Feature Correlation"
    )

    plot_correlation(
        spearman,
        "spearman_correlation.png",
        "Spearman Feature Correlation"
    )

    print("\nFeature intelligence analysis completed!")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()