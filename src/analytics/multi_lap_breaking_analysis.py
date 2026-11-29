from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "location"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
)

DRIVERS = ["VER", "LEC"]

MAX_EVENT_GAP = 0.5
MIN_EVENT_OBSERVATIONS = 3


# --------------------------------------------------
# LOAD LAP DATA
# --------------------------------------------------

def load_lap_data(file_path):

    df = pd.read_csv(file_path)

    required_columns = [
        "date",
        "speed",
        "brake",
        "throttle",
        "track_progress_pct",
        "driver_acronym",
        "lap_number",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {file_path.name}: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    df = (
        df.dropna(subset=["date", "speed", "brake"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    df["speed"] = pd.to_numeric(
        df["speed"], errors="coerce"
    )

    df["brake"] = pd.to_numeric(
        df["brake"], errors="coerce"
    )

    df["throttle"] = pd.to_numeric(
        df["throttle"], errors="coerce"
    )

    df["track_progress_pct"] = pd.to_numeric(
        df["track_progress_pct"], errors="coerce"
    )

    df = df.dropna(
        subset=["speed", "brake"]
    ).reset_index(drop=True)

    return df


# --------------------------------------------------
# CALCULATE DECELERATION
# --------------------------------------------------

def calculate_deceleration(df):

    df = df.copy()

    time_gap = (
        df["date"].diff().dt.total_seconds()
    )

    speed_mps = df["speed"] / 3.6

    acceleration = speed_mps.diff() / time_gap

    df["deceleration"] = (
        -acceleration.clip(upper=0)
    )

    return df


# --------------------------------------------------
# DETECT BRAKING EVENTS
# --------------------------------------------------

def detect_braking_events(df):

    df = df.copy()

    df["brake_active"] = (
        df["brake"] > 0
    ).astype(int)

    active = df.loc[
        df["brake_active"] == 1
    ].copy()

    if active.empty:
        return []

    active["time_gap"] = (
        active["date"].diff().dt.total_seconds()
    )

    active["new_event"] = (
        active["time_gap"].isna()
        | (active["time_gap"] > MAX_EVENT_GAP)
    )

    active["event_id"] = (
        active["new_event"].cumsum()
    )

    events = []

    for event_id, event in active.groupby("event_id"):

        if len(event) < MIN_EVENT_OBSERVATIONS:
            continue

        events.append({
            "event_id": int(event_id),
            "active_positions": event.index.tolist()
        })

    return events


# --------------------------------------------------
# FIND PRE-BRAKING AND POST-BRAKING OBSERVATIONS
# --------------------------------------------------

def get_boundary_positions(df, first_pos, last_pos):

    previous_positions = [
        pos for pos in range(first_pos - 1, -1, -1)
        if df.loc[pos, "brake"] <= 0
    ]

    next_positions = [
        pos for pos in range(last_pos + 1, len(df))
        if df.loc[pos, "brake"] <= 0
    ]

    pre_pos = (
        previous_positions[0]
        if previous_positions else None
    )

    post_pos = (
        next_positions[0]
        if next_positions else None
    )

    return pre_pos, post_pos


# --------------------------------------------------
# EXTRACT EVENT FEATURES
# --------------------------------------------------

def extract_event_features(
    df,
    event,
    driver,
    lap_number
):

    positions = event["active_positions"]

    first_pos = positions[0]
    last_pos = positions[-1]

    braking = df.loc[positions]

    first = df.loc[first_pos]
    last = df.loc[last_pos]

    pre_pos, post_pos = get_boundary_positions(
        df,
        first_pos,
        last_pos
    )

    pre = (
        df.loc[pre_pos]
        if pre_pos is not None else None
    )

    post = (
        df.loc[post_pos]
        if post_pos is not None else None
    )

    active_duration = (
        last["date"] - first["date"]
    ).total_seconds()

    speed_reduction = (
        first["speed"] - last["speed"]
    )

    active_gaps = (
        braking["date"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    max_sampling_gap = (
        active_gaps.max()
        if not active_gaps.empty else np.nan
    )

    mean_deceleration = (
        braking["deceleration"].mean()
    )

    maximum_deceleration = (
        braking["deceleration"].max()
    )

    pre_speed = (
        pre["speed"] if pre is not None else np.nan
    )

    post_speed = (
        post["speed"] if post is not None else np.nan
    )

    pre_progress = (
        pre["track_progress_pct"]
        if pre is not None else np.nan
    )

    post_progress = (
        post["track_progress_pct"]
        if post is not None else np.nan
    )

    pre_time = (
        pre["date"] if pre is not None else pd.NaT
    )

    post_time = (
        post["date"] if post is not None else pd.NaT
    )

    pre_braking_change = (
        pre_speed - first["speed"]
        if pre is not None else np.nan
    )

    post_braking_change = (
        last["speed"] - post_speed
        if post is not None else np.nan
    )

    post_throttle = (
        post["throttle"]
        if post is not None else np.nan
    )

    full_phase_duration = (
        (post_time - pre_time).total_seconds()
        if pre is not None and post is not None
        else np.nan
    )

    return {

        "driver": driver,
        "lap_number": lap_number,
        "event_id": event["event_id"],

        "pre_braking_time": pre_time,
        "braking_start_time": first["date"],
        "braking_end_time": last["date"],
        "post_braking_time": post_time,

        "pre_braking_speed": pre_speed,
        "entry_speed": first["speed"],
        "exit_speed": last["speed"],
        "post_braking_speed": post_speed,

        "observed_speed_reduction": speed_reduction,

        "active_duration_seconds": active_duration,
        "full_phase_duration_seconds": full_phase_duration,

        "mean_deceleration": mean_deceleration,
        "maximum_deceleration": maximum_deceleration,

        "pre_braking_speed_change": pre_braking_change,
        "post_braking_speed_change": post_braking_change,

        "entry_progress_pct": first["track_progress_pct"],
        "exit_progress_pct": last["track_progress_pct"],
        "pre_braking_progress_pct": pre_progress,
        "post_braking_progress_pct": post_progress,

        "post_braking_throttle": post_throttle,

        "telemetry_sample_count": len(braking),
        "maximum_sampling_gap_seconds": max_sampling_gap,

        "pre_boundary_available": pre is not None,
        "post_boundary_available": post is not None,

        "boundary_complete": (
            pre is not None and post is not None
        ),

        "sampling_gap_flag": (
            pd.notna(max_sampling_gap)
            and max_sampling_gap > MAX_EVENT_GAP
        )
    }


# --------------------------------------------------
# PROCESS ONE LAP
# --------------------------------------------------

def process_one_lap(file_path, driver):

    df = load_lap_data(file_path)

    df = calculate_deceleration(df)

    lap_number = int(df["lap_number"].iloc[0])

    events = detect_braking_events(df)

    results = []

    for event in events:

        result = extract_event_features(
            df,
            event,
            driver,
            lap_number
        )

        results.append(result)

    print(
        f"{driver} | Lap {lap_number}: "
        f"{len(events)} braking events detected"
    )

    return results


# --------------------------------------------------
# PROCESS ALL DRIVER LAPS
# --------------------------------------------------

def process_all_laps():

    all_events = []

    for driver in DRIVERS:

        driver_dir = INPUT_DIR / driver

        lap_files = sorted(
            driver_dir.glob("lap_*_with_location.csv")
        )

        if not lap_files:
            print(f"No files found for {driver}")
            continue

        for file_path in lap_files:

            events = process_one_lap(
                file_path,
                driver
            )

            all_events.extend(events)

    return pd.DataFrame(all_events)


# --------------------------------------------------
# LAP-LEVEL SUMMARY
# --------------------------------------------------

def create_lap_summary(events_df):

    if events_df.empty:
        return pd.DataFrame()

    summary = (
        events_df
        .groupby(["driver", "lap_number"])
        .agg(
            braking_event_count=("event_id", "count"),

            mean_entry_speed=("entry_speed", "mean"),

            mean_exit_speed=("exit_speed", "mean"),

            mean_speed_reduction=(
                "observed_speed_reduction", "mean"
            ),

            mean_braking_duration=(
                "active_duration_seconds", "mean"
            ),

            mean_deceleration=(
                "mean_deceleration", "mean"
            ),

            mean_post_braking_throttle=(
                "post_braking_throttle", "mean"
            ),

            complete_boundary_events=(
                "boundary_complete", "sum"
            )
        )
        .reset_index()
    )

    return summary


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nMULTI-LAP BRAKING ANALYSIS")
    print("=" * 50)

    events_df = process_all_laps()

    if events_df.empty:
        print("No braking events detected.")
        return

    events_path = (
        OUTPUT_DIR / "multi_lap_braking_events.csv"
    )

    events_df.to_csv(
        events_path,
        index=False
    )

    summary_df = create_lap_summary(
        events_df
    )

    summary_path = (
        OUTPUT_DIR / "multi_lap_braking_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\nANALYSIS SUMMARY")
    print("=" * 50)

    print(
        f"Total braking events: {len(events_df)}"
    )

    print(
        f"Total laps: "
        f"{events_df[['driver', 'lap_number']].drop_duplicates().shape[0]}"
    )

    print("\nEvents by driver:")

    print(
        events_df.groupby("driver")
        .size()
        .to_string()
    )

    print("\nEvents by lap:")

    print(
        summary_df[
            ["driver", "lap_number", "braking_event_count"]
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print(events_path)
    print(summary_path)

    print("\nMulti-lap braking analysis completed.")


if __name__ == "__main__":
    main()