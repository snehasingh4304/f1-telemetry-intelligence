import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR /
    "data" /
    "processed" /
    "bahrain_2024" /
    "features"
)

INPUT_DIR = FEATURE_DIR / "braking_analysis"

OUTPUT_DIR = INPUT_DIR / "refined"

DRIVERS = ["VER", "LEC"]

MAX_EVENT_GAP = 0.5
MIN_EVENT_OBSERVATIONS = 3


def load_driver_data(driver):

    file_path = FEATURE_DIR / f"{driver}_features.csv"

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True
    )

    df = df.sort_values("date").reset_index(drop=True)

    return df


def detect_braking_events(df):

    braking = df[df["brake_active"] == 1].copy()

    braking["time_gap"] = (
        braking["date"]
        .diff()
        .dt.total_seconds()
    )

    braking["new_event"] = (
        braking["time_gap"].isna() |
        (braking["time_gap"] > MAX_EVENT_GAP)
    )

    braking["event_id"] = (
        braking["new_event"].cumsum()
    )

    events = []

    for event_id, group in braking.groupby("event_id"):

        if len(group) < MIN_EVENT_OBSERVATIONS:
            continue

        first_index = group.index[0]
        last_index = group.index[-1]

        first_position = df.index.get_loc(first_index)
        last_position = df.index.get_loc(last_index)

        if first_position == 0:
            continue

        if last_position == len(df) - 1:
            continue

        before = df.iloc[first_position - 1]
        first = df.loc[first_index]
        last = df.loc[last_index]
        after = df.iloc[last_position + 1]

        active_duration = (
            last["date"] - first["date"]
        ).total_seconds()

        full_duration = (
            after["date"] - before["date"]
        ).total_seconds()

        pre_braking_speed_change = (
            before["speed"] - first["speed"]
        )

        active_braking_speed_reduction = (
    first["speed"] - last["speed"]
)

        post_braking_speed_change = (
            last["speed"] - after["speed"]
        )


        total_speed_reduction = (
            before["speed"] - after["speed"]
        )

        pre_braking_anomaly = (
            abs(pre_braking_speed_change) > 20
        )

        events.append({

            "event_id": int(event_id),

            "pre_braking_time": before["date"],
            "braking_start_time": first["date"],
            "braking_end_time": last["date"],
            "post_braking_time": after["date"],

            "pre_braking_speed": before["speed"],
            "brake_entry_speed": first["speed"],
            "brake_exit_speed": last["speed"],
            "post_braking_speed": after["speed"],

            "active_braking_duration": active_duration,
            "full_braking_phase_duration": full_duration,

            "pre_braking_speed_change": pre_braking_speed_change,

            "active_braking_speed_reduction": active_braking_speed_reduction,

            "post_braking_speed_change": post_braking_speed_change,

            "total_speed_reduction": total_speed_reduction,

            "pre_braking_anomaly": pre_braking_anomaly,

            "maximum_deceleration": group["deceleration"].max(),

            "observations": len(group)

        })

    return pd.DataFrame(events)


def analyze_driver(driver):

    print("\n" + "=" * 60)
    print(f"BRAKING EVENT REFINEMENT: {driver}")
    print("=" * 60)

    df = load_driver_data(driver)

    events = detect_braking_events(df)

    if events.empty:
        print("No valid braking events found.")
        return

    events.insert(0, "driver", driver)

    print("\nRefined braking events:")

    print(
        events[
            [
                "event_id",
                "pre_braking_speed",
                "brake_entry_speed",
                "brake_exit_speed",
                "post_braking_speed",
                "active_braking_duration",
                "full_braking_phase_duration",
                "total_speed_reduction",
                "pre_braking_speed_change",
                "active_braking_speed_reduction",
                "post_braking_speed_change",
                "pre_braking_anomaly"
            ]
        ].round(2).to_string(index=False)
    )

    return events


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_events = []

    for driver in DRIVERS:

        events = analyze_driver(driver)

        if events is not None and not events.empty:
            all_events.append(events)

    if not all_events:
        print("No braking events generated.")
        return

    combined = pd.concat(
        all_events,
        ignore_index=True
    )

    output_path = (
        OUTPUT_DIR /
        "braking_event_refinement.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("REFINEMENT COMPLETED")
    print("=" * 60)

    print(f"\nTotal events: {len(combined)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()