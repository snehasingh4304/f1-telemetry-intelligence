from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "multi_lap_braking_events.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "spatial_alignment"
)

SPATIAL_TOLERANCE = 0.5


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_events():

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "driver",
        "lap_number",
        "event_id",
        "entry_progress_pct",
        "exit_progress_pct",
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_deceleration",
        "maximum_deceleration",
        "post_braking_throttle",
        "boundary_complete",
        "sampling_gap_flag",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.dropna(
        subset=["entry_progress_pct"]
    ).copy()

    df["entry_progress_pct"] = (
        pd.to_numeric(
            df["entry_progress_pct"],
            errors="coerce"
        )
    )

    df = df.dropna(
        subset=["entry_progress_pct"]
    ).reset_index(drop=True)

    if not df["entry_progress_pct"].between(0, 100).all():
        raise ValueError(
            "Track progress values must be between 0 and 100."
        )

    return df


# --------------------------------------------------
# CIRCULAR DISTANCE
# --------------------------------------------------

def circular_distance(a, b):

    difference = abs(a - b)

    return min(
        difference,
        100 - difference
    )


# --------------------------------------------------
# SPATIAL CLUSTERING
# --------------------------------------------------

def assign_spatial_zones(df):

    df = df.copy()

    df["spatial_zone_id"] = -1

    # Start from the largest empty gap around the circuit.
    positions = sorted(
        df["entry_progress_pct"].tolist()
    )

    if not positions:
        return df

    circular_gaps = []

    for i in range(len(positions)):

        current = positions[i]

        next_position = (
            positions[i + 1]
            if i < len(positions) - 1
            else positions[0] + 100
        )

        circular_gaps.append(
            next_position - current
        )

    largest_gap_index = int(
        np.argmax(circular_gaps)
    )

    # Rotate positions so clustering begins after the largest gap.
    start_position = (
        largest_gap_index + 1
    ) % len(positions)

    rotated_positions = (
        positions[start_position:]
        + positions[:start_position]
    )

    # Greedy complete-span clustering.
    # A cluster cannot exceed the configured total spatial width.
    clusters = []

    current_cluster = [
        rotated_positions[0]
    ]

    cluster_start = rotated_positions[0]

    for position in rotated_positions[1:]:

        if (
            position - cluster_start
            <= SPATIAL_TOLERANCE
        ):

            current_cluster.append(position)

        else:

            clusters.append(current_cluster)

            current_cluster = [position]

            cluster_start = position

    clusters.append(current_cluster)

    # Assign each original event to its spatial cluster.
    zone_id = 1

    for cluster in clusters:

        for position in cluster:

            matching_indices = df.index[
                np.isclose(
                    df["entry_progress_pct"],
                    position,
                    atol=1e-9
                )
            ].tolist()

            for idx in matching_indices:

                df.loc[
                    idx,
                    "spatial_zone_id"
                ] = zone_id

        zone_id += 1

    return df


# --------------------------------------------------
# SPATIAL ZONE SUMMARY
# --------------------------------------------------

def create_zone_summary(df):

    summary = (
        df.groupby("spatial_zone_id")
        .agg(
            event_count=("event_id", "count"),

            mean_entry_progress=(
                "entry_progress_pct", "mean"
            ),

            min_entry_progress=(
                "entry_progress_pct", "min"
            ),

            max_entry_progress=(
                "entry_progress_pct", "max"
            ),

            mean_entry_speed=(
                "entry_speed", "mean"
            ),

            std_entry_speed=(
                "entry_speed", "std"
            ),

            mean_exit_speed=(
                "exit_speed", "mean"
            ),

            std_exit_speed=(
                "exit_speed", "std"
            ),

            mean_speed_reduction=(
                "observed_speed_reduction", "mean"
            ),

            std_speed_reduction=(
                "observed_speed_reduction", "std"
            ),

            mean_braking_duration=(
                "active_duration_seconds", "mean"
            ),

            std_braking_duration=(
                "active_duration_seconds", "std"
            ),

            mean_deceleration=(
                "mean_deceleration", "mean"
            ),

            mean_maximum_deceleration=(
                "maximum_deceleration", "mean"
            ),

            mean_post_braking_throttle=(
                "post_braking_throttle", "mean"
            ),

            unique_laps=(
                "lap_number", "nunique"
            ),

            unique_drivers=(
                "driver", "nunique"
            ),

            complete_boundary_events=(
                "boundary_complete", "sum"
            ),

            sampling_gap_events=(
                "sampling_gap_flag", "sum"
            )
        )
        .reset_index()
    )

    # Number of distinct driver-lap combinations represented.
    lap_coverage = (
        df.groupby("spatial_zone_id")
        .apply(
            lambda group: group[
                ["driver", "lap_number"]
            ].drop_duplicates().shape[0],
            include_groups=False
        )
    )

    summary["driver_lap_coverage"] = (
        summary["spatial_zone_id"]
        .map(lap_coverage)
    )

    summary["spatial_span_pct"] = (
        summary["max_entry_progress"]
        - summary["min_entry_progress"]
    )

    summary["zone_confidence"] = np.select(
        [
            (
                (summary["driver_lap_coverage"] >= 4)
                & (summary["unique_drivers"] == 2)
            ),

            summary["driver_lap_coverage"] >= 3,

            summary["driver_lap_coverage"] >= 2
        ],
        [
            "strong",
            "moderate",
            "limited"
        ],
        default="single_observation"
    )

    return summary


# --------------------------------------------------
# LAP-TO-LAP CONSISTENCY METRICS
# --------------------------------------------------

def create_consistency_metrics(df):

    metrics = (
        df.groupby(["driver", "spatial_zone_id"])
        .agg(
            observations=("event_id", "count"),

            unique_laps=("lap_number", "nunique"),

            mean_entry_speed=("entry_speed", "mean"),

            entry_speed_std=("entry_speed", "std"),

            mean_exit_speed=("exit_speed", "mean"),

            exit_speed_std=("exit_speed", "std"),

            mean_speed_reduction=(
                "observed_speed_reduction", "mean"
            ),

            speed_reduction_std=(
                "observed_speed_reduction", "std"
            ),

            mean_braking_duration=(
                "active_duration_seconds", "mean"
            ),

            braking_duration_std=(
                "active_duration_seconds", "std"
            ),

            mean_deceleration=(
                "mean_deceleration", "mean"
            ),

            mean_entry_progress=(
                "entry_progress_pct", "mean"
            )
        )
        .reset_index()
    )

    # Coefficient of variation: relative variability.
    metrics["entry_speed_cv_pct"] = (
        metrics["entry_speed_std"]
        / metrics["mean_entry_speed"]
        * 100
    )

    metrics["braking_duration_cv_pct"] = (
        metrics["braking_duration_std"]
        / metrics["mean_braking_duration"]
        * 100
    )

    # Do not calculate consistency scores from one observation.
    metrics["entry_speed_consistency_score"] = np.where(
        metrics["observations"] >= 2,
        100 / (1 + metrics["entry_speed_cv_pct"]),
        np.nan
    )

    metrics["duration_consistency_score"] = np.where(
        metrics["observations"] >= 2,
        100 / (1 + metrics["braking_duration_cv_pct"]),
        np.nan
    )

    return metrics


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSPATIAL BRAKING ZONE ALIGNMENT")
    print("=" * 55)

    events = load_events()

    print(
        f"Loaded braking events: {len(events)}"
    )

    aligned = assign_spatial_zones(events)

    zone_summary = create_zone_summary(
        aligned
    )

    consistency = create_consistency_metrics(
        aligned
    )

    aligned_path = (
        OUTPUT_DIR / "spatially_aligned_events.csv"
    )

    summary_path = (
        OUTPUT_DIR / "braking_zone_summary.csv"
    )

    consistency_path = (
        OUTPUT_DIR / "braking_consistency_metrics.csv"
    )

    aligned.to_csv(
        aligned_path,
        index=False
    )

    zone_summary.to_csv(
        summary_path,
        index=False
    )

    consistency.to_csv(
        consistency_path,
        index=False
    )

    print("\nALIGNMENT RESULTS")
    print("=" * 55)

    print(
        f"Total events: {len(aligned)}"
    )

    print(
        f"Spatial zones identified: "
        f"{aligned['spatial_zone_id'].nunique()}"
    )

    print("\nEvents per spatial zone:")

    print(
        aligned.groupby("spatial_zone_id")
        .size()
        .to_string()
    )

    print("\nSpatial zone summary:")

    print(
        zone_summary[
            [
                "spatial_zone_id",
                "event_count",
                "mean_entry_progress",
                "spatial_span_pct",
                "unique_laps",
                "unique_drivers",
                "zone_confidence"
            ]
        ].round(3).to_string(index=False)
    )

    print("\nSaved outputs:")

    print(aligned_path)
    print(summary_path)
    print(consistency_path)

    print("\nSpatial alignment completed.")


if __name__ == "__main__":
    main()