import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

EVENT_FILE = (
    FEATURE_DIR
    / "braking_analysis"
    / "refined_braking_events.csv"
)

OUTPUT_DIR = FEATURE_DIR / "braking_analysis"


def enrich_braking_events(driver):

    telemetry = pd.read_csv(
        FEATURE_DIR / f"{driver}_features.csv"
    )

    events = pd.read_csv(EVENT_FILE)

    events = events[
        events["driver"] == driver
    ].copy()

    telemetry["date"] = pd.to_datetime(
        telemetry["date"], utc=True
    )

    events["start_time"] = pd.to_datetime(
        events["start_time"], utc=True
    )

    events["end_time"] = pd.to_datetime(
        events["end_time"], utc=True
    )

    enriched = []

    for _, event in events.iterrows():

        start_idx = (
            telemetry["date"] - event["start_time"]
        ).abs().idxmin()

        end_idx = (
            telemetry["date"] - event["end_time"]
        ).abs().idxmin()

        start = telemetry.loc[start_idx]
        end = telemetry.loc[end_idx]

        enriched.append({

            "driver": driver,

            "start_time": event["start_time"],
            "end_time": event["end_time"],

            "duration_seconds": event["duration_seconds"],

            "start_speed": event["start_speed"],
            "end_speed": event["end_speed"],

            "speed_reduction_kmh":
                event["speed_reduction_kmh"],

            "maximum_deceleration":
                event["maximum_deceleration"],

            "start_track_progress_pct":
                start["track_progress_pct"],

            "end_track_progress_pct":
                end["track_progress_pct"],

            "start_distance_proxy":
                start["distance_proxy"],

            "end_distance_proxy":
                end["distance_proxy"],

            "start_x": start["x"],
            "start_y": start["y"],

            "end_x": end["x"],
            "end_y": end["y"],

            "observations": event["observations"]

        })

    return pd.DataFrame(enriched)


def main():

    all_events = []

    for driver in ["VER", "LEC"]:

        print("\n" + "=" * 55)
        print(f"BRAKING LOCATION ANALYSIS: {driver}")
        print("=" * 55)

        events = enrich_braking_events(driver)

        all_events.append(events)

        print(
            events[
                [
                    "driver",
                    "start_track_progress_pct",
                    "end_track_progress_pct",
                    "start_speed",
                    "end_speed",
                    "speed_reduction_kmh"
                ]
            ].to_string(index=False)
        )

    combined = pd.concat(
        all_events,
        ignore_index=True
    )

    output_path = (
        OUTPUT_DIR / "braking_location_events.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nLocation-enriched events saved:")
    print(output_path)


if __name__ == "__main__":
    main()