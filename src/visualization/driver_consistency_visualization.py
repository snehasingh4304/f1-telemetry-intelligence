from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis"
)

INDEX_FILE = (
    DATA_DIR
    / "driver_consistency/driver_consistency_index.csv"
)

COMPARISON_FILE = (
    DATA_DIR
    / "driver_comparison/driver_behaviour_comparison.csv"
)

OUTPUT_DIR = (
    DATA_DIR
    / "visualizations/driver_consistency"
)

DIMENSIONS = {
    "entry_consistency_score": "Entry",
    "exit_consistency_score": "Exit",
    "duration_consistency_score": "Duration",
    "braking_response_consistency_score": "Braking Response",
}


def load_data():

    print("Loading consistency datasets...")

    if not INDEX_FILE.exists():
        raise FileNotFoundError(INDEX_FILE)

    if not COMPARISON_FILE.exists():
        raise FileNotFoundError(COMPARISON_FILE)

    index_df = pd.read_csv(INDEX_FILE)
    comparison_df = pd.read_csv(COMPARISON_FILE)

    print(f"Consistency records: {len(index_df)}")
    print(f"Comparison records: {len(comparison_df)}")

    return index_df, comparison_df


def setup_visualization():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(
        style="whitegrid",
        context="talk"
    )


def create_consistency_heatmap(index_df):

    print("\nGenerating consistency heatmap...")

    pivot = index_df.pivot(
        index="driver",
        columns="spatial_zone_id",
        values="overall_consistency_index"
    )

    plt.figure(figsize=(12, 5))

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        vmin=70,
        vmax=100,
        cbar_kws={"label": "Consistency Index"}
    )

    plt.title("Driver Braking Consistency Across Spatial Zones")
    plt.xlabel("Spatial Braking Zone")
    plt.ylabel("Driver")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "consistency_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def create_overall_comparison(comparison_df):

    print("Generating overall comparison chart...")

    plot_df = comparison_df.melt(
        id_vars="spatial_zone_id",
        value_vars=[
            "lec_overall_index",
            "ver_overall_index"
        ],
        var_name="driver",
        value_name="consistency_index"
    )

    plot_df["driver"] = plot_df["driver"].map({
        "lec_overall_index": "LEC",
        "ver_overall_index": "VER",
    })

    plt.figure(figsize=(13, 6))

    sns.barplot(
        data=plot_df,
        x="spatial_zone_id",
        y="consistency_index",
        hue="driver"
    )

    plt.title("LEC vs VER: Overall Braking Consistency")
    plt.xlabel("Spatial Braking Zone")
    plt.ylabel("Consistency Index")

    plt.ylim(70, 105)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "overall_consistency_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def create_dimension_heatmap(index_df):

    print("Generating dimension comparison heatmap...")

    for driver in ["LEC", "VER"]:

        driver_df = index_df[
            index_df["driver"] == driver
        ]

        pivot = driver_df.set_index(
            "spatial_zone_id"
        )[
            list(DIMENSIONS.keys())
        ]

        pivot = pivot.rename(columns=DIMENSIONS)

        plt.figure(figsize=(11, 7))

        sns.heatmap(
            pivot.T,
            annot=True,
            fmt=".2f",
            vmin=70,
            vmax=100,
            linewidths=0.5,
            cbar_kws={"label": "Consistency Score"}
        )

        plt.title(
            f"{driver}: Four-Dimensional Braking Consistency"
        )

        plt.xlabel("Spatial Braking Zone")
        plt.ylabel("Consistency Dimension")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{driver.lower()}_dimension_heatmap.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


def create_dimension_comparison(comparison_df):

    print("Generating dimension comparison chart...")

    plot_frames = []

    for dimension, label in [
        ("entry_consistency", "Entry"),
        ("exit_consistency", "Exit"),
        ("duration_consistency", "Duration"),
        ("braking_response_consistency", "Braking Response"),
    ]:

        temp = comparison_df[
            ["spatial_zone_id"]
        ].copy()

        temp["dimension"] = label

        temp["LEC"] = comparison_df[
            f"lec_{dimension}_score"
        ]

        temp["VER"] = comparison_df[
            f"ver_{dimension}_score"
        ]

        plot_frames.append(temp)

    plot_df = pd.concat(
        plot_frames,
        ignore_index=True
    )

    melted = plot_df.melt(
        id_vars=["spatial_zone_id", "dimension"],
        value_vars=["LEC", "VER"],
        var_name="driver",
        value_name="score"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 11)
    )

    for ax, dimension in zip(
        axes.flatten(),
        ["Entry", "Exit", "Duration", "Braking Response"]
    ):

        subset = melted[
            melted["dimension"] == dimension
        ]

        sns.lineplot(
            data=subset,
            x="spatial_zone_id",
            y="score",
            hue="driver",
            marker="o",
            ax=ax
        )

        ax.set_title(f"{dimension} Consistency")
        ax.set_xlabel("Spatial Zone")
        ax.set_ylabel("Consistency Score")
        ax.set_xticks([1, 2, 3, 4, 6, 7, 9, 10])

    fig.suptitle(
        "Driver Comparison Across Consistency Dimensions",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "dimension_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():

    setup_visualization()

    index_df, comparison_df = load_data()

    create_consistency_heatmap(index_df)

    create_overall_comparison(comparison_df)

    create_dimension_heatmap(index_df)

    create_dimension_comparison(comparison_df)

    print("\nVISUALIZATION GENERATION COMPLETED")
    print("-" * 60)

    for file in sorted(OUTPUT_DIR.glob("*.png")):
        print(file.name)

    print(f"\nVisualizations saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()