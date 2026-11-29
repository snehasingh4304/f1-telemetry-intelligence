import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

OUTPUT_DIR = DATA_DIR / "braking_analysis"

MAX_EVENT_GAP = 0.5
MIN_EVENT_OBSERVATIONS = 3


def detect_braking_events(df, driver):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True
    )

    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations where brake is active
    braking = df[df["brake_active"] == 1].copy()

    if braking.empty:
        return pd.DataFrame()

    # Time difference between consecutive braking observations
    braking["gap"] = (
        braking["date"].diff().dt.total_seconds()
    )

    # Start a new event if the gap exceeds threshold
    braking["new_event"] = (
        braking["gap"].isna()
        |
        (braking["gap"] > MAX_EVENT_GAP)
    )

    braking["event_id"] = (
        braking["new_event"].cumsum()
    )

    events = (
        braking.groupby("event_id")
        .agg(
            start_time=("date", "min"),
            end_time=("date", "max"),
            start_speed=("speed", "first"),
            end_speed=("speed", "last"),
            minimum_speed=("speed", "min"),
            maximum_deceleration=("deceleration", "max"),
            mean_deceleration=("deceleration", "mean"),
            observations=("speed", "count")
        )
        .reset_index()
    )

    events["duration_seconds"] = (
        events["end_time"] - events["start_time"]
    ).dt.total_seconds()

    events["speed_reduction_kmh"] = (
        events["start_speed"] - events["end_speed"]
    )

    events["driver"] = driver

    # Exclude isolated observations
    events = events[
        events["observations"] >= MIN_EVENT_OBSERVATIONS
    ].copy()

    return events


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_events = []

    for driver in ["VER", "LEC"]:

        print("\n" + "=" * 55)
        print(f"REFINED BRAKING ANALYSIS: {driver}")
        print("=" * 55)

        df = pd.read_csv(
            DATA_DIR / f"{driver}_features.csv"
        )

        events = detect_braking_events(
            df,
            driver
        )

        all_events.append(events)

        print("\nValid braking events:", len(events))

        if not events.empty:

            print(
                events[
                    [
                        "start_time",
                        "end_time",
                        "duration_seconds",
                        "start_speed",
                        "end_speed",
                        "speed_reduction_kmh",
                        "maximum_deceleration",
                        "observations"
                    ]
                ].to_string(index=False)
            )

    combined = pd.concat(
        all_events,
        ignore_index=True
    )

    output_path = OUTPUT_DIR / "refined_braking_events.csv"

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nRefined braking dataset saved:")
    print(output_path)


if __name__ == "__main__":
    main()