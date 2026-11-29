import numpy as np
import pandas as pd

from pathlib import Path

from src.preprocessing.feature_engineering import (
    calculate_time_features,
    calculate_speed_features,
    calculate_throttle_features,
    calculate_braking_features,
    calculate_gear_features,
    calculate_cornering_features
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = (
    BASE_DIR
    / "data"
    / "raw"
    / "bahrain_2024"
    / "multi_lap"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
)

DRIVERS = ["VER", "LEC"]


# ============================================================
# 1. LOAD TELEMETRY
# ============================================================

def load_lap_data(file_path):

    print(f"\nLoading: {file_path}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            f"Empty telemetry file: {file_path}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=["date"]
    )

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 2. VALIDATE RAW TELEMETRY
# ============================================================

def validate_lap_data(df):

    required_columns = [
        "date",
        "speed",
        "throttle",
        "brake",
        "rpm",
        "n_gear",
        "drs",
        "lap_number",
        "driver_acronym"
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing telemetry columns: {missing}"
        )

    if df.empty:

        raise ValueError(
            "No valid telemetry observations."
        )

    print("Telemetry validation successful.")


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def engineer_lap_features(df):

    df = df.copy()

    df = calculate_time_features(df)

    df = calculate_speed_features(df)

    df = calculate_throttle_features(df)

    df = calculate_braking_features(df)

    df = calculate_gear_features(df)

    df = calculate_cornering_features(df)

    return df


# ============================================================
# 4. LAP-LEVEL SUMMARY
# ============================================================

def create_multi_lap_summary(df):

    summary = (

        df.groupby(
            ["driver_acronym", "lap_number"]
        )

        .agg(

            telemetry_samples=(
                "speed",
                "count"
            ),

            mean_speed=(
                "speed",
                "mean"
            ),

            maximum_speed=(
                "speed",
                "max"
            ),

            minimum_speed=(
                "speed",
                "min"
            ),

            mean_throttle=(
                "throttle",
                "mean"
            ),

            mean_brake=(
                "brake",
                "mean"
            ),

            maximum_rpm=(
                "rpm",
                "max"
            ),

            mean_acceleration=(
                "acceleration",
                "mean"
            ),

            mean_deceleration=(
                "deceleration",
                "mean"
            ),

            maximum_deceleration=(
                "deceleration",
                "max"
            ),

            braking_samples=(
                "brake_active",
                "sum"
            ),

            heavy_braking_samples=(
                "heavy_braking",
                "sum"
            ),

            gear_changes=(
                "gear_shift",
                "sum"
            ),

            drs_samples=(
                "drs_active",
                "sum"
            ),

            mean_throttle_rate=(
                "throttle_rate",
                "mean"
            ),

            cornering_candidates=(
                "cornering_candidate",
                "sum"
            )

        )

        .reset_index()

    )

    return summary


# ============================================================
# 5. PROCESS DRIVER LAPS
# ============================================================

def process_driver(acronym):

    print("\n" + "=" * 65)

    print(f"MULTI-LAP FEATURE ENGINEERING: {acronym}")

    print("=" * 65)

    driver_dir = RAW_DIR / acronym

    output_dir = OUTPUT_DIR / acronym

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    lap_files = sorted(
        driver_dir.glob("lap_*.csv")
    )

    if not lap_files:

        raise FileNotFoundError(
            f"No telemetry files found for {acronym}"
        )

    all_laps = []

    lap_summaries = []

    for file_path in lap_files:

        print("\n" + "-" * 55)

        print(f"Processing {file_path.name}")

        df = load_lap_data(file_path)

        validate_lap_data(df)

        lap_number = int(
            df["lap_number"].iloc[0]
        )

        df = engineer_lap_features(df)

        # Save individual engineered lap

        output_path = (
            output_dir
            / f"lap_{lap_number:02d}_features.csv"
        )

        df.to_csv(
            output_path,
            index=False
        )

        print("Saved:", output_path)

        print("Engineered shape:", df.shape)

        all_laps.append(df)

    # Combine all laps for this driver

    combined = pd.concat(
        all_laps,
        ignore_index=True
    )

    combined_path = (
        output_dir
        / f"{acronym}_multi_lap_features.csv"
    )

    combined.to_csv(
        combined_path,
        index=False
    )

    # Create lap-level summary

    summary = create_multi_lap_summary(
        combined
    )

    summary_path = (
        output_dir
        / f"{acronym}_lap_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nDriver processing completed.")

    print("Total laps:", len(lap_files))

    print("Combined dataset:", combined.shape)

    print("\nLap summary:")

    print(
        summary[
            [
                "lap_number",
                "mean_speed",
                "maximum_speed",
                "braking_samples",
                "maximum_deceleration"
            ]
        ].to_string(index=False)
    )

    return combined, summary


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("F1 MULTI-LAP FEATURE ENGINEERING")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 65)

    all_driver_data = []

    all_summaries = []

    for acronym in DRIVERS:

        combined, summary = process_driver(
            acronym
        )

        all_driver_data.append(combined)

        all_summaries.append(summary)

    # Combined driver dataset

    combined_all = pd.concat(
        all_driver_data,
        ignore_index=True
    )

    combined_all.to_csv(
        OUTPUT_DIR / "combined_multi_lap_features.csv",
        index=False
    )

    # Combined lap summary

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    combined_summary.to_csv(
        OUTPUT_DIR / "combined_lap_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print("MULTI-LAP FEATURE ENGINEERING COMPLETED!")

    print("=" * 65)

    print("\nCombined dataset shape:")

    print(combined_all.shape)

    print("\nTotal laps processed:")

    print(
        combined_summary.groupby(
            "driver_acronym"
        )["lap_number"].nunique()
    )

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()