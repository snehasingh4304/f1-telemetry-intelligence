from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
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

OUTPUT_DIR = BASE_DIR / "braking_behaviour"

EVENT_OUTPUT = OUTPUT_DIR / "braking_behaviour_events.csv"

COMPARISON_OUTPUT = (
    OUTPUT_DIR / "braking_behaviour_comparison.csv"
)

SPEED_PLOT = OUTPUT_DIR / "speed_reduction_comparison.png"

DURATION_PLOT = OUTPUT_DIR / "braking_duration_comparison.png"

INTENSITY_PLOT = OUTPUT_DIR / "average_braking_rate_comparison.png"

MAX_TIMESTAMP_DIFFERENCE_SECONDS = 1.0

MAX_PROGRESS_DIFFERENCE = 0.5


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading braking behaviour datasets...")

    if not LOCATION_FILE.exists():
        raise FileNotFoundError(LOCATION_FILE)

    if not REFINED_FILE.exists():
        raise FileNotFoundError(REFINED_FILE)

    location_df = pd.read_csv(LOCATION_FILE)

    refined_df = pd.read_csv(REFINED_FILE)

    print("Location dataset:", location_df.shape)

    print("Refined dataset:", refined_df.shape)

    return location_df, refined_df


# ============================================================
# 3. VALIDATE AND STANDARDIZE DATA
# ============================================================

def validate_data(location_df, refined_df):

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

    location_required = [
        "driver",
        "start_time",
        "start_track_progress_pct"
    ]

    refined_required = [
        "driver",
        "braking_start_time",
        "pre_braking_time",
        "pre_braking_speed",
        "brake_entry_speed",
        "brake_exit_speed",
        "post_braking_speed",
        "active_braking_duration",
        "full_braking_phase_duration",
        "active_braking_speed_reduction",
        "total_speed_reduction",
        "pre_braking_speed_change",
        "post_braking_speed_change",
        "pre_braking_anomaly"
    ]

    for column in location_required:
        if column not in location_df.columns:
            raise ValueError(
                f"Missing location column: {column}"
            )

    for column in refined_required:
        if column not in refined_df.columns:
            raise ValueError(
                f"Missing refined column: {column}"
            )

    return location_df, refined_df


# ============================================================
# 4. MATCH LOCATION AND REFINED EVENTS
# ============================================================

def match_events(location_df, refined_df):

    all_events = []

    for driver in ["VER", "LEC"]:

        print(f"\nMatching events for {driver}...")

        location = location_df[
            location_df["driver"] == driver
        ].copy()

        refined = refined_df[
            refined_df["driver"] == driver
        ].copy()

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
        ).sort_values("start_time")

        refined = refined.dropna(
            subset=["braking_start_time"]
        ).sort_values("braking_start_time")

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
        # Restore driver identifier after merging
        matched["driver"] = driver

        matched = matched.dropna(
            subset=["active_braking_speed_reduction"]
        ).copy()

        matched["timestamp_difference_seconds"] = (
            matched["start_time"]
            - matched["braking_start_time"]
        ).abs().dt.total_seconds()

        matched = matched.sort_values(
            "start_track_progress_pct"
        ).reset_index(drop=True)

        matched["braking_zone_id"] = range(
            1,
            len(matched) + 1
        )

        print(
            f"{driver}: {len(matched)} events matched"
        )

        all_events.append(matched)

    return pd.concat(
        all_events,
        ignore_index=True
    )


# ============================================================
# 5. ENGINEER BRAKING BEHAVIOUR METRICS
# ============================================================

def calculate_behaviour_metrics(events):

    print("\nCalculating braking behaviour metrics...")

    df = events.copy()

    # --------------------------------------------------------
    # A. Speed reduction rate
    # --------------------------------------------------------

    df["average_speed_reduction_rate"] = np.where(
        df["active_braking_duration"] > 0,
        df["active_braking_speed_reduction"]
        / df["active_braking_duration"],
        np.nan
    )

    # This is a descriptive rate in km/h per second.
    # It is NOT physical braking force or validated efficiency.

    # --------------------------------------------------------
    # B. Braking phase overhead
    # --------------------------------------------------------

    df["boundary_overhead_seconds"] = (
        df["full_braking_phase_duration"]
        - df["active_braking_duration"]
    )

    # --------------------------------------------------------
    # C. Pre-braking speed change
    # --------------------------------------------------------

    df["pre_braking_speed_change_abs"] = (
        df["pre_braking_speed_change"].abs()
    )

    # --------------------------------------------------------
    # D. Post-braking speed change
    # --------------------------------------------------------

    df["post_braking_speed_change_abs"] = (
        df["post_braking_speed_change"].abs()
    )

    # --------------------------------------------------------
    # E. Speed reduction consistency within event
    # --------------------------------------------------------

    df["active_speed_reduction_fraction"] = np.where(
        df["total_speed_reduction"] != 0,
        df["active_braking_speed_reduction"]
        / df["total_speed_reduction"],
        np.nan
    )

    # --------------------------------------------------------
    # F. Preserve anomaly flags
    # --------------------------------------------------------

    df["pre_braking_anomaly"] = (
        df["pre_braking_anomaly"]
        .astype(str)
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    return df


# ============================================================
# 6. CREATE DRIVER COMPARISON
# ============================================================

def create_driver_comparison(events):

    print("\nCreating driver comparison...")

    ver = events[
        events["driver"] == "VER"
    ].copy()

    lec = events[
        events["driver"] == "LEC"
    ].copy()

    metrics = [
        "start_track_progress_pct",
        "brake_entry_speed",
        "brake_exit_speed",
        "active_braking_speed_reduction",
        "active_braking_duration",
        "average_speed_reduction_rate",
        "full_braking_phase_duration",
        "boundary_overhead_seconds",
        "maximum_deceleration",
        "pre_braking_speed_change",
        "post_braking_speed_change",
        "pre_braking_anomaly"
    ]

    if "maximum_deceleration" not in events.columns:
        metrics.remove("maximum_deceleration")

    ver = ver[
        ["braking_zone_id"] + metrics
    ]

    lec = lec[
        ["braking_zone_id"] + metrics
    ]

    ver = ver.rename(
        columns={
            column: f"VER_{column}"
            for column in metrics
        }
    )

    lec = lec.rename(
        columns={
            column: f"LEC_{column}"
            for column in metrics
        }
    )

    comparison = pd.merge(
        ver,
        lec,
        on="braking_zone_id",
        how="outer"
    )

    comparison["progress_difference"] = (
        comparison["VER_start_track_progress_pct"]
        - comparison["LEC_start_track_progress_pct"]
    ).abs()

    comparison["spatially_matched"] = (
        comparison["progress_difference"]
        <= MAX_PROGRESS_DIFFERENCE
    )

    comparison["speed_reduction_difference"] = (
        comparison["VER_active_braking_speed_reduction"]
        - comparison["LEC_active_braking_speed_reduction"]
    )

    comparison["duration_difference"] = (
        comparison["VER_active_braking_duration"]
        - comparison["LEC_active_braking_duration"]
    )

    comparison["average_rate_difference"] = (
        comparison["VER_average_speed_reduction_rate"]
        - comparison["LEC_average_speed_reduction_rate"]
    )

    return comparison.sort_values(
        "braking_zone_id"
    ).reset_index(drop=True)


# ============================================================
# 7. GENERATE VISUALIZATIONS
# ============================================================

def plot_metric(comparison, ver_column, lec_column,
                ylabel, title, output_file):

    plt.figure(figsize=(11, 6))

    zones = comparison["braking_zone_id"].astype(str)

    plt.plot(
        zones,
        comparison[ver_column],
        marker="o",
        linewidth=2,
        label="VER"
    )

    plt.plot(
        zones,
        comparison[lec_column],
        marker="o",
        linewidth=2,
        label="LEC"
    )

    plt.xlabel("Spatially Ordered Braking Zone")

    plt.ylabel(ylabel)

    plt.title(title)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_file)


def generate_visualizations(comparison):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_metric(
        comparison,
        "VER_active_braking_speed_reduction",
        "LEC_active_braking_speed_reduction",
        "Speed Reduction (km/h)",
        "Braking Speed Reduction by Zone",
        SPEED_PLOT
    )

    plot_metric(
        comparison,
        "VER_active_braking_duration",
        "LEC_active_braking_duration",
        "Duration (seconds)",
        "Active Braking Duration by Zone",
        DURATION_PLOT
    )

    plot_metric(
        comparison,
        "VER_average_speed_reduction_rate",
        "LEC_average_speed_reduction_rate",
        "Speed Reduction Rate (km/h/s)",
        "Average Braking Speed Reduction Rate",
        INTENSITY_PLOT
    )


# ============================================================
# 8. PRINT ANALYTICAL SUMMARY
# ============================================================

def print_summary(events, comparison):

    print("\n" + "=" * 65)

    print("BRAKING BEHAVIOUR INTELLIGENCE REPORT")

    print("=" * 65)

    for driver in ["VER", "LEC"]:

        data = events[
            events["driver"] == driver
        ]

        print(f"\n{driver} SUMMARY")

        print("-" * 40)

        print(
            "Braking events:",
            len(data)
        )

        print(
            "Average active braking duration:",
            round(
                data["active_braking_duration"].mean(),
                3
            ),
            "seconds"
        )

        print(
            "Average speed reduction:",
            round(
                data["active_braking_speed_reduction"].mean(),
                2
            ),
            "km/h"
        )

        print(
            "Average speed reduction rate:",
            round(
                data["average_speed_reduction_rate"].mean(),
                2
            ),
            "km/h/s"
        )

        print(
            "Anomaly events:",
            int(
                data["pre_braking_anomaly"]
                .fillna(False)
                .sum()
            )
        )

    print("\nZONE-LEVEL COMPARISON")

    print("-" * 65)

    columns = [
        "braking_zone_id",
        "VER_active_braking_speed_reduction",
        "LEC_active_braking_speed_reduction",
        "VER_active_braking_duration",
        "LEC_active_braking_duration",
        "VER_average_speed_reduction_rate",
        "LEC_average_speed_reduction_rate",
        "VER_pre_braking_anomaly",
        "LEC_pre_braking_anomaly",
        "spatially_matched"
    ]

    print(
        comparison[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 65)

    print("CORNER-LEVEL BRAKING BEHAVIOUR INTELLIGENCE")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 65)

    location_df, refined_df = load_data()

    location_df, refined_df = validate_data(
        location_df,
        refined_df
    )

    events = match_events(
        location_df,
        refined_df
    )

    events = calculate_behaviour_metrics(
        events
    )

    comparison = create_driver_comparison(
        events
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    events.to_csv(
        EVENT_OUTPUT,
        index=False
    )

    comparison.to_csv(
        COMPARISON_OUTPUT,
        index=False
    )

    generate_visualizations(
        comparison
    )

    print_summary(
        events,
        comparison
    )

    print("\nAnalysis completed successfully!")

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()