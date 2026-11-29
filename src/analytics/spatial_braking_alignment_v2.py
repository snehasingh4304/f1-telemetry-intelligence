from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/multi_lap_braking_events.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/bahrain_2024/multi_lap/features"
    / "braking_analysis/spatial_alignment_v2"
)

ENTRY_TOLERANCE = 1.5
EXIT_TOLERANCE = 1.5

SHORT_BRAKING_THRESHOLD = 20
LONG_BRAKING_THRESHOLD = 3.0


# --------------------------------------------------
# LOAD DATA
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
            f"Missing columns: {missing}"
        )

    numeric_columns = [
        "entry_progress_pct",
        "exit_progress_pct",
        "entry_speed",
        "exit_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_deceleration",
        "maximum_deceleration",
        "post_braking_throttle",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "entry_progress_pct",
            "exit_progress_pct"
        ]
    ).copy()

    for col in [
        "entry_progress_pct",
        "exit_progress_pct"
    ]:
        if not df[col].between(0, 100).all():
            raise ValueError(
                f"{col} contains values outside 0–100."
            )

    df["boundary_complete"] = (
        df["boundary_complete"].astype(bool)
    )

    df["sampling_gap_flag"] = (
        df["sampling_gap_flag"].astype(bool)
    )

    df = df.reset_index(drop=True)

    return df


# --------------------------------------------------
# CIRCULAR TRACK DISTANCE
# --------------------------------------------------

def circular_distance(a, b):

    difference = abs(a - b)

    return min(
        difference,
        100 - difference
    )


# --------------------------------------------------
# EVENT-TO-EVENT COMPATIBILITY
# --------------------------------------------------

def calculate_event_distance(event_a, event_b):

    entry_distance = circular_distance(
        event_a["entry_progress_pct"],
        event_b["entry_progress_pct"]
    )

    exit_distance = circular_distance(
        event_a["exit_progress_pct"],
        event_b["exit_progress_pct"]
    )

    return entry_distance, exit_distance


def are_events_compatible(event_a, event_b):

    # Same driver and lap cannot contribute two events
    # to the same braking zone.
    if (
        event_a["driver"] == event_b["driver"]
        and event_a["lap_number"] == event_b["lap_number"]
    ):
        return False

    entry_distance, exit_distance = (
        calculate_event_distance(
            event_a,
            event_b
        )
    )

    return (
        entry_distance <= ENTRY_TOLERANCE
        and exit_distance <= EXIT_TOLERANCE
    )


# --------------------------------------------------
# SPATIAL CLUSTERING
# --------------------------------------------------

def cluster_braking_events(df):

    records = df.to_dict("records")

    records = sorted(
        records,
        key=lambda x: x["entry_progress_pct"]
    )

    clusters = []

    for event in records:

        compatible_clusters = []

        for cluster_index, cluster in enumerate(clusters):

            compatible = all(
                are_events_compatible(
                    event,
                    existing_event
                )
                for existing_event in cluster
            )

            if compatible:

                distances = [
                    sum(
                        calculate_event_distance(
                            event,
                            existing_event
                        )
                    )
                    for existing_event in cluster
                ]

                average_distance = np.mean(
                    distances
                )

                compatible_clusters.append(
                    (
                        average_distance,
                        cluster_index
                    )
                )

        if compatible_clusters:

            compatible_clusters.sort()

            selected_index = (
                compatible_clusters[0][1]
            )

            clusters[selected_index].append(
                event
            )

        else:

            clusters.append([event])

    # Sort zones by circular mean entry position.
    def circular_mean_position(cluster):

        angles = np.radians(
            [
                event["entry_progress_pct"] * 3.6
                for event in cluster
            ]
        )

        sin_mean = np.mean(np.sin(angles))
        cos_mean = np.mean(np.cos(angles))

        angle = np.degrees(
            np.arctan2(sin_mean, cos_mean)
        )

        return (angle % 360) / 3.6

    clusters.sort(
        key=circular_mean_position
    )

    aligned_records = []

    for zone_id, cluster in enumerate(
        clusters,
        start=1
    ):

        for event in cluster:

            event["spatial_zone_id"] = zone_id

            aligned_records.append(
                event
            )

    return pd.DataFrame(aligned_records)


# --------------------------------------------------
# EVENT DIAGNOSTICS
# --------------------------------------------------

def create_event_diagnostics(df):

    df = df.copy()

    df["short_braking_event"] = (
        df["observed_speed_reduction"]
        <= SHORT_BRAKING_THRESHOLD
    )

    df["extended_braking_event"] = (
        df["active_duration_seconds"]
        > LONG_BRAKING_THRESHOLD
    )

    df["boundary_warning"] = (
        ~df["boundary_complete"]
    )

    df["sampling_warning"] = (
        df["sampling_gap_flag"]
    )

    df["event_review_required"] = (
        df["short_braking_event"]
        | df["extended_braking_event"]
        | df["boundary_warning"]
        | df["sampling_warning"]
    )

    return df


# --------------------------------------------------
# ZONE SUMMARY
# --------------------------------------------------

def create_zone_summary(df):

    summary = (
        df.groupby("spatial_zone_id")
        .agg(
            event_count=("event_id", "count"),

            mean_entry_progress=(
                "entry_progress_pct", "mean"
            ),

            mean_exit_progress=(
                "exit_progress_pct", "mean"
            ),

            mean_entry_speed=(
                "entry_speed", "mean"
            ),

            entry_speed_std=(
                "entry_speed", "std"
            ),

            mean_exit_speed=(
                "exit_speed", "mean"
            ),

            exit_speed_std=(
                "exit_speed", "std"
            ),

            mean_speed_reduction=(
                "observed_speed_reduction", "mean"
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

            mean_maximum_deceleration=(
                "maximum_deceleration", "mean"
            ),

            unique_drivers=("driver", "nunique"),

            unique_laps=("lap_number", "nunique"),

            short_events=("short_braking_event", "sum"),

            extended_events=("extended_braking_event", "sum"),

            review_events=("event_review_required", "sum"),

            complete_boundaries=("boundary_complete", "sum"),

            sampling_warnings=("sampling_gap_flag", "sum")
        )
        .reset_index()
    )

    coverage = (
        df.groupby("spatial_zone_id")
        .apply(
            lambda group: group[
                ["driver", "lap_number"]
            ].drop_duplicates().shape[0]
        )
    )

    summary["driver_lap_coverage"] = (
        summary["spatial_zone_id"].map(coverage)
    )

    summary["entry_position_span"] = (
        df.groupby("spatial_zone_id")[
            "entry_progress_pct"
        ].agg(lambda x: x.max() - x.min()).values
    )

    summary["exit_position_span"] = (
        df.groupby("spatial_zone_id")[
            "exit_progress_pct"
        ].agg(lambda x: x.max() - x.min()).values
    )

    summary["zone_status"] = np.select(
        [
            (
                (summary["event_count"] >= 4)
                & (summary["unique_drivers"] == 2)
                & (summary["driver_lap_coverage"] >= 4)
            ),

            (
                (summary["event_count"] >= 2)
                & (summary["unique_drivers"] >= 1)
            )
        ],
        [
            "well_supported_candidate",
            "candidate_needs_review"
        ],
        default="isolated_event"
    )

    return summary


# --------------------------------------------------
# ZONE VALIDATION REPORT
# --------------------------------------------------

def create_validation_report(
    aligned,
    summary
):

    report = []

    for _, zone in summary.iterrows():

        group = aligned[
            aligned["spatial_zone_id"]
            == zone["spatial_zone_id"]
        ]

        duplicate_laps = (
            group.groupby(
                ["driver", "lap_number"]
            ).size().gt(1).sum()
        )

        report.append({

            "spatial_zone_id": zone["spatial_zone_id"],

            "event_count": zone["event_count"],

            "unique_drivers": zone["unique_drivers"],

            "unique_laps": zone["unique_laps"],

            "duplicate_driver_lap_groups": duplicate_laps,

            "entry_position_span": zone["entry_position_span"],

            "exit_position_span": zone["exit_position_span"],

            "zone_status": zone["zone_status"],

            "validation_pass": (
                duplicate_laps == 0
                and zone["entry_position_span"]
                <= ENTRY_TOLERANCE
                and zone["exit_position_span"]
                <= EXIT_TOLERANCE
            )
        })

    return pd.DataFrame(report)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSPATIAL BRAKING ALIGNMENT V2")
    print("=" * 55)

    events = load_events()

    print(
        f"Loaded events: {len(events)}"
    )

    aligned = cluster_braking_events(
        events
    )

    aligned = create_event_diagnostics(
        aligned
    )

    summary = create_zone_summary(
        aligned
    )

    validation = create_validation_report(
        aligned,
        summary
    )

    unusual = aligned[
        aligned["event_review_required"]
    ].copy()

    aligned_path = (
        OUTPUT_DIR / "aligned_braking_events.csv"
    )

    summary_path = (
        OUTPUT_DIR / "braking_zone_summary.csv"
    )

    validation_path = (
        OUTPUT_DIR / "zone_validation_report.csv"
    )

    unusual_path = (
        OUTPUT_DIR / "unusual_braking_events.csv"
    )

    aligned.to_csv(
        aligned_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    validation.to_csv(
        validation_path,
        index=False
    )

    unusual.to_csv(
        unusual_path,
        index=False
    )

    print("\nALIGNMENT SUMMARY")
    print("=" * 55)

    print(
        f"Total events: {len(aligned)}"
    )

    print(
        f"Candidate zones: {len(summary)}"
    )

    print(
        f"Well-supported candidates: "
        f"{(summary['zone_status'] == 'well_supported_candidate').sum()}"
    )

    print(
        f"Isolated events: "
        f"{(summary['zone_status'] == 'isolated_event').sum()}"
    )

    print(
        f"Events requiring review: {len(unusual)}"
    )

    print("\nZONE SUMMARY:")

    print(
        summary[
            [
                "spatial_zone_id",
                "event_count",
                "mean_entry_progress",
                "mean_exit_progress",
                "unique_drivers",
                "unique_laps",
                "zone_status"
            ]
        ].round(3).to_string(index=False)
    )

    print("\nVALIDATION:")

    print(
        validation[
            [
                "spatial_zone_id",
                "duplicate_driver_lap_groups",
                "validation_pass"
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES:")

    print(aligned_path)
    print(summary_path)
    print(validation_path)
    print(unusual_path)

    print("\nSpatial alignment V2 completed.")


if __name__ == "__main__":
    main()