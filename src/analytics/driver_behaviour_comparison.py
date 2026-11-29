from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/driver_consistency"
    / "driver_consistency_index.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/driver_comparison"
)

OUTPUT_FILE = OUTPUT_DIR / "driver_behaviour_comparison.csv"

DIMENSIONS = [
    "entry_consistency",
    "exit_consistency",
    "duration_consistency",
    "braking_response_consistency",
]

SUPPORTED_ZONES = [1, 2, 3, 4, 6, 7, 9, 10]


def load_data():

    print("Loading driver consistency index...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded driver-zone records: {len(df)}")

    return df


def validate_data(df):

    required_columns = [
        "driver",
        "spatial_zone_id",
        "event_count",
        "unique_laps",
        "overall_consistency_index",
    ]

    for dimension in DIMENSIONS:
        required_columns.extend([
            f"{dimension}_score",
            f"{dimension}_cv",
        ])

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


def compare_drivers(df):

    print("\nComparing drivers zone by zone...")

    results = []

    for zone in SUPPORTED_ZONES:

        zone_df = df[
            df["spatial_zone_id"] == zone
        ]

        lec = zone_df[
            zone_df["driver"] == "LEC"
        ]

        ver = zone_df[
            zone_df["driver"] == "VER"
        ]

        if lec.empty or ver.empty:
            continue

        lec = lec.iloc[0]
        ver = ver.iloc[0]

        row = {
            "spatial_zone_id": zone,
            "lec_event_count": lec["event_count"],
            "ver_event_count": ver["event_count"],
            "lec_unique_laps": lec["unique_laps"],
            "ver_unique_laps": ver["unique_laps"],
        }

        for dimension in DIMENSIONS:

            lec_score = lec[f"{dimension}_score"]
            ver_score = ver[f"{dimension}_score"]

            row[f"lec_{dimension}_score"] = lec_score
            row[f"ver_{dimension}_score"] = ver_score

            row[f"{dimension}_difference"] = (
                ver_score - lec_score
            )

            row[f"{dimension}_lower_variability_driver"] = (
                "VER" if ver_score > lec_score
                else "LEC" if lec_score > ver_score
                else "Equal"
            )

        lec_index = lec["overall_consistency_index"]
        ver_index = ver["overall_consistency_index"]

        row["lec_overall_index"] = lec_index
        row["ver_overall_index"] = ver_index

        row["overall_index_difference"] = (
            ver_index - lec_index
        )

        row["higher_overall_index"] = (
            "VER" if ver_index > lec_index
            else "LEC" if lec_index > ver_index
            else "Equal"
        )

        # Mark comparisons with fewer than four observations.
        row["small_sample_warning"] = (
            min(
                lec["unique_laps"],
                ver["unique_laps"]
            ) < 4
        )

        results.append(row)

    return pd.DataFrame(results)


def generate_summary(comparison):

    print("\nDRIVER COMPARISON SUMMARY")
    print("-" * 60)

    print("\nOverall index wins:")

    print(
        comparison["higher_overall_index"]
        .value_counts()
        .to_string()
    )

    print("\nDimension-wise comparison:")

    for dimension in DIMENSIONS:

        column = f"{dimension}_lower_variability_driver"

        print(f"\n{dimension.replace('_', ' ').title()}:")

        print(
            comparison[column]
            .value_counts()
            .to_string()
        )

    print("\nZones requiring sample-size caution:")

    print(
        comparison.loc[
            comparison["small_sample_warning"],
            ["spatial_zone_id", "lec_unique_laps", "ver_unique_laps"]
        ].to_string(index=False)
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    df = validate_data(df)

    comparison = compare_drivers(df)

    comparison.to_csv(
        OUTPUT_FILE,
        index=False
    )

    generate_summary(comparison)

    print("\nZONE-WISE COMPARISON")
    print("-" * 60)

    display_columns = [
        "spatial_zone_id",
        "lec_overall_index",
        "ver_overall_index",
        "overall_index_difference",
        "higher_overall_index",
        "small_sample_warning",
    ]

    print(
        comparison[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()