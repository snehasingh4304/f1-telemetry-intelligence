from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
    / "braking_analysis"
)

LOCATION_FILE = BASE_DIR / "braking_location_events.csv"

REFINED_FILE = (
    BASE_DIR
    / "refined"
    / "braking_event_refinement.csv"
)

OUTPUT_DIR = BASE_DIR / "corner_comparison"

OUTPUT_CSV = OUTPUT_DIR / "corner_braking_comparison.csv"

OUTPUT_PLOT = OUTPUT_DIR / "active_speed_reduction.png"


# Maximum allowed timestamp difference when matching
# a location event to its refined braking event.
MAX_TIMESTAMP_DIFFERENCE_SECONDS = 1.0

# Exploratory spatial matching tolerance.
# This is not an official F1 corner-identification threshold.
MAX_PROGRESS_DIFFERENCE = 0.5


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading braking analysis data...")

    if not LOCATION_FILE.exists():
        raise FileNotFoundError(
            f"Location file not found: {LOCATION_FILE}"
        )

    if not REFINED_FILE.exists():
        raise FileNotFoundError(
            f"Refined event file not found: {REFINED_FILE}"
        )

    location_df = pd.read_csv(LOCATION_FILE)

    refined_df = pd.read_csv(REFINED_FILE)

    print("\nLocation data shape:", location_df.shape)
    print("Refined data shape:", refined_df.shape)

    print("\nLocation columns:")
    print(location_df.columns.tolist())

    print("\nRefined columns:")
    print(refined_df.columns.tolist())

    return location_df, refined_df


# ============================================================
# 3. STANDARDIZE COLUMN NAMES
# ============================================================

def standardize_columns(location_df, refined_df):

    # Support either driver or driver_acronym.
    if "driver" not in location_df.columns:
        if "driver_acronym" in location_df.columns:
            location_df = location_df.rename(
                columns={"driver_acronym": "driver"}
            )

    if "driver" not in refined_df.columns:
        if "driver_acronym" in refined_df.columns:
            refined_df = refined_df.rename(
                columns={"driver_acronym": "driver"}
            )

    required_location = [
        "driver",
        "start_time",
        "start_track_progress_pct",
        "start_x",
        "start_y",
    ]

    required_refined = [
        "driver",
        "braking_start_time",
        "active_braking_speed_reduction",
        "active_braking_duration",
        "full_braking_phase_duration",
        "pre_braking_anomaly",
    ]

    for column in required_location:
        if column not in location_df.columns:
            raise ValueError(
                f"Missing location column: {column}"
            )

    for column in required_refined:
        if column not in refined_df.columns:
            raise ValueError(
                f"Missing refined column: {column}"
            )

    return location_df, refined_df


# ============================================================
# 4. MATCH LOCATION EVENTS WITH REFINED EVENTS
# ============================================================

def prepare_driver_data(location_df, refined_df, driver):

    print(f"\nPreparing data for {driver}...")

    location = location_df[
        location_df["driver"] == driver
    ].copy()

    refined = refined_df[
        refined_df["driver"] == driver
    ].copy()

    if location.empty:
        raise ValueError(
            f"No location events found for {driver}"
        )

    if refined.empty:
        raise ValueError(
            f"No refined events found for {driver}"
        )

    # Convert timestamps.
    location["start_time"] = pd.to_datetime(
        location["start_time"],
        utc=True,
        errors="coerce"
    )

    refined["braking_start_time"] = pd.to_datetime(
        refined["braking_start_time"],
        utc=True,
        errors="coerce"
    )

    location = location.dropna(
        subset=["start_time"]
    )

    refined = refined.dropna(
        subset=["braking_start_time"]
    )

    # Sort before merge_asof.
    location = location.sort_values("start_time")

    refined = refined.sort_values("braking_start_time")

    # Match the location event to its corresponding
    # refined braking event using timestamps.
    matched = pd.merge_asof(
        location,
        refined,
        left_on="start_time",
        right_on="braking_start_time",
        direction="nearest",
        tolerance=pd.Timedelta(
            seconds=MAX_TIMESTAMP_DIFFERENCE_SECONDS
        ),
        suffixes=("_location", "_refined")
    )

    # Remove unmatched records.
    matched = matched.dropna(
        subset=["active_braking_speed_reduction"]
    ).copy()

    if matched.empty:
        raise ValueError(
            f"No timestamp matches found for {driver}. "
            "Check the location and refined event timestamps."
        )

    matched["timestamp_difference_seconds"] = (
        matched["start_time"]
        - matched["braking_start_time"]
    ).abs().dt.total_seconds()

    # Order events by track progress.
    matched = matched.sort_values(
        "start_track_progress_pct"
    ).reset_index(drop=True)

    # Assign spatially ordered zone IDs.
    matched["zone_id"] = range(
        1,
        len(matched) + 1
    )

    print(f"{driver}: {len(matched)} matched braking events")

    return matched


# ============================================================
# 5. CREATE VER VS LEC COMPARISON
# ============================================================

def create_comparison(ver, lec):

    print("\nCreating VER vs LEC comparison...")

    # Select only the columns needed for comparison.
    ver_data = ver[
        [
            "zone_id",
            "start_track_progress_pct",
            "active_braking_speed_reduction",
            "active_braking_duration",
            "full_braking_phase_duration",
            "pre_braking_anomaly",
            "timestamp_difference_seconds",
        ]
    ].copy()

    lec_data = lec[
        [
            "zone_id",
            "start_track_progress_pct",
            "active_braking_speed_reduction",
            "active_braking_duration",
            "full_braking_phase_duration",
            "pre_braking_anomaly",
            "timestamp_difference_seconds",
        ]
    ].copy()

    # Rename explicitly BEFORE merging.
    # This prevents ambiguous Pandas column names.
    ver_data = ver_data.rename(
        columns={
            "start_track_progress_pct": "VER_track_progress_pct",
            "active_braking_speed_reduction": "VER_active_speed_reduction",
            "active_braking_duration": "VER_active_duration",
            "full_braking_phase_duration": "VER_full_phase_duration",
            "pre_braking_anomaly": "VER_anomaly",
            "timestamp_difference_seconds": "VER_timestamp_difference",
        }
    )

    lec_data = lec_data.rename(
        columns={
            "start_track_progress_pct": "LEC_track_progress_pct",
            "active_braking_speed_reduction": "LEC_active_speed_reduction",
            "active_braking_duration": "LEC_active_duration",
            "full_braking_phase_duration": "LEC_full_phase_duration",
            "pre_braking_anomaly": "LEC_anomaly",
            "timestamp_difference_seconds": "LEC_timestamp_difference",
        }
    )

    # Merge spatially ordered zones.
    comparison = pd.merge(
        ver_data,
        lec_data,
        on="zone_id",
        how="outer",
        indicator=True
    )

    # Calculate spatial difference.
    comparison["progress_difference_pct"] = (
        comparison["VER_track_progress_pct"]
        - comparison["LEC_track_progress_pct"]
    ).abs()

    comparison["spatially_matched"] = (
        comparison["progress_difference_pct"]
        <= MAX_PROGRESS_DIFFERENCE
    )

    # Calculate difference in active braking speed reduction.
    comparison["speed_reduction_difference"] = (
        comparison["VER_active_speed_reduction"]
        - comparison["LEC_active_speed_reduction"]
    )

    # Positive value means VER has a greater measured
    # speed reduction over the detected active braking phase.
    comparison["VER_greater_speed_reduction"] = (
        comparison["speed_reduction_difference"] > 0
    )

    # Sort by zone.
    comparison = comparison.sort_values(
        "zone_id"
    ).reset_index(drop=True)

    return comparison


# ============================================================
# 6. SAVE COMPARISON RESULTS
# ============================================================

def save_results(comparison):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\nComparison CSV saved:")
    print(OUTPUT_CSV)


# ============================================================
# 7. VISUALIZE ACTIVE BRAKING SPEED REDUCTION
# ============================================================

def plot_speed_reduction(comparison):

    print("\nGenerating comparison visualization...")

    plot_df = comparison.dropna(
        subset=[
            "VER_active_speed_reduction",
            "LEC_active_speed_reduction"
        ]
    )

    if plot_df.empty:
        print("No comparable speed-reduction data to plot.")
        return

    zones = plot_df["zone_id"].astype(str)

    x = range(len(plot_df))

    width = 0.35

    plt.figure(figsize=(12, 6))

    plt.bar(
        [i - width / 2 for i in x],
        plot_df["VER_active_speed_reduction"],
        width=width,
        label="VER"
    )

    plt.bar(
        [i + width / 2 for i in x],
        plot_df["LEC_active_speed_reduction"],
        width=width,
        label="LEC"
    )

    plt.xticks(
        list(x),
        zones
    )

    plt.xlabel("Spatially Ordered Braking Zone")

    plt.ylabel(
        "Active Braking Speed Reduction (km/h)"
    )

    plt.title(
        "VER vs LEC — Active Braking Speed Reduction"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Visualization saved:")
    print(OUTPUT_PLOT)


# ============================================================
# 8. VALIDATE COMPARISON
# ============================================================

def validate_comparison(comparison):

    print("\n" + "=" * 60)
    print("COMPARISON VALIDATION")
    print("=" * 60)

    print(
        "\nTotal spatially ordered zones:",
        len(comparison)
    )

    print(
        "Zones present for both drivers:",
        (comparison["_merge"] == "both").sum()
    )

    print(
        "Spatially matched zones:",
        comparison["spatially_matched"].sum()
    )

    print(
        "Spatially unmatched zones:",
        (~comparison["spatially_matched"]).sum()
    )

    print(
        "\nVER anomaly count:",
        comparison["VER_anomaly"].fillna(False).sum()
    )

    print(
        "LEC anomaly count:",
        comparison["LEC_anomaly"].fillna(False).sum()
    )

    print("\nZone-level results:")

    display_columns = [
        "zone_id",
        "VER_track_progress_pct",
        "LEC_track_progress_pct",
        "progress_difference_pct",
        "VER_active_speed_reduction",
        "LEC_active_speed_reduction",
        "VER_anomaly",
        "LEC_anomaly",
        "spatially_matched",
    ]

    print(
        comparison[display_columns].round(3).to_string(
            index=False
        )
    )

    print("\n" + "=" * 60)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CORNER BRAKING COMPARISON")
    print("Bahrain 2024 Qualifying")
    print("=" * 60)

    location_df, refined_df = load_data()

    location_df, refined_df = standardize_columns(
        location_df,
        refined_df
    )

    ver = prepare_driver_data(
        location_df,
        refined_df,
        "VER"
    )

    lec = prepare_driver_data(
        location_df,
        refined_df,
        "LEC"
    )

    comparison = create_comparison(
        ver,
        lec
    )

    save_results(comparison)

    plot_speed_reduction(comparison)

    validate_comparison(comparison)

    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    main()