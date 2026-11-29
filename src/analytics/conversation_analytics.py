from pathlib import Path
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
    / "ai_explanations"
    / "braking_event_explanations.csv"
)

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "braking_phase_ratio",
]


# ==================================================
# 2. LOAD DATA
# ==================================================

def load_analytics_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = FEATURES + [
        "driver",
        "lap_number",
        "event_id",
        "spatial_zone_id",
        "cluster",
        "cluster_label",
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


# ==================================================
# 3. COMMON STATISTICS
# ==================================================

def calculate_statistics(df):

    result = {}

    result["event_count"] = int(len(df))

    for feature in FEATURES:

        result[feature] = {
            "mean": round(float(df[feature].mean()), 3),

            "std": round(float(df[feature].std()), 3)
            if len(df) > 1 else None,

            "min": round(float(df[feature].min()), 3),

            "max": round(float(df[feature].max()), 3),
        }

    return result


# ==================================================
# 4. EVENT-LEVEL ANALYSIS
# ==================================================

def analyze_event(df, driver, lap_number, event_id):

    result = df[
        (df["driver"] == driver.upper())
        & (df["lap_number"] == lap_number)
        & (df["event_id"] == event_id)
    ]

    if result.empty:
        raise ValueError("Braking event not found.")

    if len(result) > 1:
        raise ValueError("Multiple matching events found.")

    row = result.iloc[0]

    return {
        "driver": row["driver"],
        "lap": int(row["lap_number"]),
        "event": int(row["event_id"]),
        "zone": int(row["spatial_zone_id"]),
        "cluster": int(row["cluster"]),
        "cluster_label": row["cluster_label"],

        "metrics": {
            feature: round(float(row[feature]), 3)
            for feature in FEATURES
        },
    }


# ==================================================
# 5. LAP-LEVEL ANALYSIS
# ==================================================

def analyze_lap(df, driver, lap_number):

    result = df[
        (df["driver"] == driver.upper())
        & (df["lap_number"] == lap_number)
    ]

    if result.empty:
        raise ValueError("No braking events found.")

    return {
        "driver": driver.upper(),
        "lap": lap_number,

        "statistics": calculate_statistics(result),

        "events": result[
            [
                "event_id",
                "spatial_zone_id",
                "cluster",
                "cluster_label",
                *FEATURES,
            ]
        ].round(3).to_dict(orient="records"),
    }


# ==================================================
# 6. ZONE-LEVEL ANALYSIS
# ==================================================

def analyze_zone(df, zone_id):

    result = df[
        df["spatial_zone_id"] == zone_id
    ]

    if result.empty:
        raise ValueError("No events found in this zone.")

    driver_statistics = {}

    for driver, group in result.groupby("driver"):

        driver_statistics[driver] = (
            calculate_statistics(group)
        )

    return {
        "zone": zone_id,
        "total_events": int(len(result)),

        "driver_distribution": {
            str(key): int(value)
            for key, value in
            result["driver"].value_counts().items()
        },

        "driver_statistics": driver_statistics,
    }


# ==================================================
# 7. CLUSTER-LEVEL ANALYSIS
# ==================================================

def analyze_cluster(df, cluster_id):

    result = df[
        df["cluster"] == cluster_id
    ]

    if result.empty:
        raise ValueError("Cluster not found.")

    driver_statistics = {}

    for driver, group in result.groupby("driver"):

        driver_statistics[driver] = (
            calculate_statistics(group)
        )

    return {
        "cluster": cluster_id,

        "cluster_label": result[
            "cluster_label"
        ].iloc[0],

        "total_events": int(len(result)),

        "driver_distribution": {
            str(key): int(value)
            for key, value in
            result["driver"].value_counts().items()
        },

        "overall_statistics": calculate_statistics(result),

        "driver_statistics": driver_statistics,
    }


# ==================================================
# 8. DRIVER-LEVEL ANALYSIS
# ==================================================

def analyze_driver(df, driver):

    result = df[
        df["driver"] == driver.upper()
    ]

    if result.empty:
        raise ValueError("Driver not found.")

    return {
        "driver": driver.upper(),

        "total_events": int(len(result)),

        "lap_count": int(
            result["lap_number"].nunique()
        ),

        "cluster_distribution": {
            str(key): int(value)
            for key, value in
            result["cluster"].value_counts().items()
        },

        "statistics": calculate_statistics(result),
    }


# ==================================================
# 9. MAIN TEST
# ==================================================

def main():

    print("\nLoading conversational analytics data...")

    df = load_analytics_data()

    print(f"Loaded {len(df)} events.")

    print("\nCLUSTER 2 ANALYSIS")

    result = analyze_cluster(df, 2)

    print("\nCluster:", result["cluster_label"])

    print("Total events:", result["total_events"])

    print("\nDriver distribution:")

    print(result["driver_distribution"])

    print("\nOverall statistics:")

    print(result["overall_statistics"])

    print("\nDriver-wise statistics:")

    for driver, statistics in (
        result["driver_statistics"].items()
    ):

        print(f"\n{driver}")

        print(statistics)


if __name__ == "__main__":
    main()