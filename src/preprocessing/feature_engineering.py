import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed" / "bahrain_2024"

OUTPUT_DIR = DATA_DIR / "features"

DRIVERS = {
    "VER": "VER_telemetry_with_location.csv",
    "LEC": "LEC_telemetry_with_location.csv"
}


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data(file_path):

    print(f"\nLoading: {file_path.name}")

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True
    )

    df = df.sort_values(
        ["lap_number", "date"]
    ).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 2. BASIC DATA VALIDATION
# ============================================================

def validate_data(df):

    required_columns = [
        "date",
        "speed",
        "throttle",
        "brake",
        "rpm",
        "n_gear",
        "x",
        "y",
        "z",
        "lap_number",
        "distance_proxy"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Required columns validated.")


# ============================================================
# 3. TIME DIFFERENCE
# ============================================================

def calculate_time_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    df["time_gap"] = (
        df.groupby(group_cols)["date"]
        .diff()
        .dt.total_seconds()
    )

    df["time_gap"] = df["time_gap"].replace(
        0,
        np.nan
    )

    return df


# ============================================================
# 4. SPEED AND ACCELERATION
# ============================================================

def calculate_speed_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    grouped = df.groupby(group_cols)

    # Speed conversion: km/h to m/s

    df["speed_mps"] = df["speed"] / 3.6

    # Change in speed

    df["speed_change"] = grouped[
        "speed"
    ].diff()

    # Acceleration in m/s²

    df["acceleration"] = (
        grouped["speed_mps"].diff()
        / df["time_gap"]
    )

    # Positive acceleration

    df["positive_acceleration"] = (
        df["acceleration"].clip(lower=0)
    )

    # Deceleration magnitude

    df["deceleration"] = (
        -df["acceleration"].clip(upper=0)
    )

    # Smooth acceleration

    df["acceleration_smoothed"] = (
        df.groupby(group_cols)["acceleration"]
        .transform(
            lambda s: s.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    return df


# ============================================================
# 5. THROTTLE FEATURES
# ============================================================

def calculate_throttle_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    grouped = df.groupby(group_cols)

    df["throttle_change"] = grouped[
        "throttle"
    ].diff()

    df["throttle_rate"] = (
        df["throttle_change"] / df["time_gap"]
    )

    df["full_throttle"] = (
        df["throttle"] >= 95
    ).astype(int)

    df["partial_throttle"] = (
        (df["throttle"] > 0)
        & (df["throttle"] < 95)
    ).astype(int)

    df["no_throttle"] = (
        df["throttle"] == 0
    ).astype(int)

    return df


# ============================================================
# 6. BRAKING FEATURES
# ============================================================

def calculate_braking_features(df):

    group_cols = [

        "driver_acronym",

        "lap_number"

    ]

    grouped = df.groupby(group_cols)

    # Change in brake signal

    df["brake_change"] = grouped["brake"].diff()

    # Binary braking indicator

    df["brake_active"] = (

        df["brake"] > 0

    ).astype(int)

    # Deceleration while braking

    df["braking_acceleration"] = np.where(

        df["brake_active"] == 1,

        df["deceleration"],

        0

    )

    # Strong braking: provisional threshold of 5 m/s²

    df["heavy_braking"] = (

        (df["brake_active"] == 1) &

        (df["deceleration"] >= 5)

    ).astype(int)

    # Braking severity classification

    conditions = [

        (

            (df["brake_active"] == 1) &

            (df["deceleration"] < 2)

        ),

        (

            (df["brake_active"] == 1) &

            (df["deceleration"] >= 2) &

            (df["deceleration"] < 5)

        ),

        (

            (df["brake_active"] == 1) &

            (df["deceleration"] >= 5)

        )

    ]

    choices = [

        "mild",

        "moderate",

        "strong"

    ]

    df["braking_severity"] = np.select(

        conditions,

        choices,

        default="not_braking"

    )

    # Heuristic indicator, not physical braking force

    df["braking_intensity"] = (

        (df["brake"] / 100) *

        df["deceleration"]

    )

    return df
# ============================================================
# 7. GEAR AND RPM FEATURES
# ============================================================

def calculate_gear_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    grouped = df.groupby(group_cols)

    df["gear_change"] = grouped[
        "n_gear"
    ].diff()

    df["gear_shift"] = (
        df["gear_change"].fillna(0) != 0
    ).astype(int)

    df["rpm_change"] = grouped[
        "rpm"
    ].diff()

    df["drs_eligible"] = (
        df["drs"] == 8
    ).astype(int)
    df["drs_active"] = (
        df["drs"].isin([10, 12, 14])
    ).astype(int)

    return df


# ============================================================
# 8. TRACK POSITION FEATURES
# ============================================================

def calculate_position_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    grouped = df.groupby(group_cols)

    # Coordinate displacement

    dx = grouped["x"].diff()
    dy = grouped["y"].diff()
    dz = grouped["z"].diff()

    df["coordinate_displacement"] = np.sqrt(
        dx ** 2 + dy ** 2 + dz ** 2
    )

    # Coordinate velocity proxy

    df["coordinate_velocity_proxy"] = (
        df["coordinate_displacement"]
        / df["time_gap"]
    )

    # Track progress change

    if "track_progress_pct" in df.columns:

        df["track_progress_change"] = (
            grouped["track_progress_pct"].diff()
        )

    # Distance change

    df["distance_change"] = grouped[
        "distance_proxy"
    ].diff()

    return df


# ============================================================
# 9. CORNERING PROXIES
# ============================================================

def calculate_cornering_features(df):

    group_cols = [
        "driver_acronym",
        "lap_number"
    ]

    grouped = df.groupby(group_cols)

    # Smoothed speed

    df["speed_smoothed"] = (
        grouped["speed"]
        .transform(
            lambda s: s.rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )

    # Local speed variation

    df["speed_variation"] = (
        grouped["speed_smoothed"]
        .transform(
            lambda s: s.rolling(
                window=9,
                min_periods=3
            ).std()
        )
    )

    # Low-speed observations relative to the lap

    df["lap_speed_percentile"] = (
        grouped["speed"]
        .rank(pct=True)
    )

    # Potential cornering region

    df["cornering_candidate"] = (
        df["lap_speed_percentile"] <= 0.20
    ).astype(int)

    return df


# ============================================================
# 10. LAP-LEVEL SUMMARY
# ============================================================

def create_lap_summary(df):

    summary = (
        df.groupby(
            ["driver_acronym", "lap_number"]
        )
        .agg(

            mean_speed=("speed", "mean"),

            maximum_speed=("speed", "max"),

            minimum_speed=("speed", "min"),

            mean_throttle=("throttle", "mean"),

            mean_brake=("brake", "mean"),

            maximum_rpm=("rpm", "max"),

            mean_acceleration=(
                "acceleration",
                "mean"
            ),

            maximum_acceleration=(
                "positive_acceleration",
                "max"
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

            mean_coordinate_velocity=(
                "coordinate_velocity_proxy",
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
# 11. DRIVER FEATURE PIPELINE
# ============================================================

def engineer_features(acronym, filename):

    print("\n" + "=" * 60)

    print(f"FEATURE ENGINEERING: {acronym}")

    print("=" * 60)

    file_path = DATA_DIR / filename

    df = load_data(file_path)

    validate_data(df)

    df = calculate_time_features(df)

    df = calculate_speed_features(df)

    df = calculate_throttle_features(df)

    df = calculate_braking_features(df)

    df = calculate_gear_features(df)

    df = calculate_position_features(df)

    df = calculate_cornering_features(df)

    # Save engineered dataset

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / f"{acronym}_features.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nFeature dataset saved:")
    print(output_path)

    print("\nEngineered dataset shape:")
    print(df.shape)

    print("\nNew features:")

    original_features = {
        "time_gap",
        "speed_mps",
        "speed_change",
        "acceleration",
        "positive_acceleration",
        "deceleration",
        "acceleration_smoothed",
        "throttle_change",
        "throttle_rate",
        "full_throttle",
        "partial_throttle",
        "no_throttle",
        "brake_change",
        "brake_active",
        "heavy_braking",
        "braking_acceleration",
        "braking_intensity",
        "gear_change",
        "gear_shift",
        "rpm_change",
        "drs_active",
        "coordinate_displacement",
        "coordinate_velocity_proxy",
        "track_progress_change",
        "distance_change",
        "speed_smoothed",
        "speed_variation",
        "lap_speed_percentile",
        "cornering_candidate"
    }

    print(
        sorted(
            original_features.intersection(df.columns)
        )
    )

    return df


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("F1 TELEMETRY FEATURE ENGINEERING")

    print("2024 BAHRAIN GRAND PRIX - QUALIFYING")

    print("=" * 60)

    all_data = []

    lap_summaries = []

    for acronym, filename in DRIVERS.items():

        df = engineer_features(
            acronym,
            filename
        )

        all_data.append(df)

        lap_summary = create_lap_summary(df)

        lap_summaries.append(lap_summary)

    # Combine drivers

    combined = pd.concat(
        all_data,
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT_DIR / "combined_features.csv",
        index=False
    )

    # Combined lap summary

    lap_summary = pd.concat(
        lap_summaries,
        ignore_index=True
    )

    lap_summary.to_csv(
        OUTPUT_DIR / "lap_feature_summary.csv",
        index=False
    )

    # Driver-level summary

    driver_summary = (
        lap_summary.groupby("driver_acronym")
        .agg(
            total_laps=("lap_number", "nunique"),

            average_speed=("mean_speed", "mean"),

            maximum_speed=("maximum_speed", "max"),

            average_braking_samples=(
                "braking_samples",
                "mean"
            ),

            average_gear_changes=(
                "gear_changes",
                "mean"
            ),

            average_acceleration=(
                "mean_acceleration",
                "mean"
            )
        )
        .reset_index()
    )

    driver_summary.to_csv(
        OUTPUT_DIR / "driver_feature_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")

    print("=" * 60)

    print("\nCombined dataset:", combined.shape)

    print("\nDriver summary:")

    print(driver_summary.to_string(index=False))

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()