import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

BRAKING_DIR = FEATURE_DIR / "braking_analysis"

OUTPUT_DIR = BRAKING_DIR / "corner_comparison"


def load_braking_events():

    file_path = BRAKING_DIR / "braking_location_events.csv"

    df = pd.read_csv(file_path)

    required_columns = [
        "driver",
        "start_track_progress_pct",
        "end_track_progress_pct",
        "start_speed",
        "end_speed",
        "speed_reduction_kmh",
        "duration_seconds",
        "maximum_deceleration"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


def prepare_driver_events(df, driver):

    events = df[df["driver"] == driver].copy()

    events = events.sort_values(
        "start_track_progress_pct"
    ).reset_index(drop=True)

    events["braking_zone_id"] = range(
        1, len(events) + 1
    )

    return events


def compare_braking_events():

    df = load_braking_events()

    ver = prepare_driver_events(df, "VER")
    lec = prepare_driver_events(df, "LEC")

    if len(ver) != len(lec):
        raise ValueError(
            "Different event counts. "
            "Pairing by event order needs review."
        )

    comparison = pd.DataFrame()

    comparison["braking_zone_id"] = ver["braking_zone_id"]

    # Track position
    comparison["VER_start_progress"] = (
        ver["start_track_progress_pct"]
    )

    comparison["LEC_start_progress"] = (
        lec["start_track_progress_pct"]
    )

    comparison["start_progress_difference"] = (
        lec["start_track_progress_pct"]
        - ver["start_track_progress_pct"]
    )

    # Entry speed
    comparison["VER_entry_speed"] = ver["start_speed"]
    comparison["LEC_entry_speed"] = lec["start_speed"]

    comparison["entry_speed_difference"] = (
        lec["start_speed"] - ver["start_speed"]
    )

    # Exit speed
    comparison["VER_exit_speed"] = ver["end_speed"]
    comparison["LEC_exit_speed"] = lec["end_speed"]

    comparison["exit_speed_difference"] = (
        lec["end_speed"] - ver["end_speed"]
    )

    # Speed reduction
    comparison["VER_speed_reduction"] = (
        ver["speed_reduction_kmh"]
    )

    comparison["LEC_speed_reduction"] = (
        lec["speed_reduction_kmh"]
    )

    comparison["speed_reduction_difference"] = (
        lec["speed_reduction_kmh"]
        - ver["speed_reduction_kmh"]
    )

    # Braking duration
    comparison["VER_braking_duration"] = (
        ver["duration_seconds"]
    )

    comparison["LEC_braking_duration"] = (
        lec["duration_seconds"]
    )

    comparison["duration_difference"] = (
        lec["duration_seconds"]
        - ver["duration_seconds"]
    )

    # Maximum observed deceleration
    comparison["VER_max_deceleration"] = (
        ver["maximum_deceleration"]
    )

    comparison["LEC_max_deceleration"] = (
        lec["maximum_deceleration"]
    )

    comparison["deceleration_difference"] = (
        lec["maximum_deceleration"]
        - ver["maximum_deceleration"]
    )

    # Validate spatial correspondence
    if (comparison["start_progress_difference"].abs() > 0.5).any():
        print(
            "\nWARNING: Some paired events differ by more "
            "than 0.5 percentage points in track progress."
        )

    return comparison


def save_comparison(comparison):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / "corner_braking_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False
    )

    print("\nComparison dataset saved:")
    print(output_path)


def plot_speed_reduction(comparison):

    zones = comparison["braking_zone_id"]

    plt.figure(figsize=(11, 6))

    plt.plot(
        zones,
        comparison["VER_speed_reduction"],
        marker="o",
        label="VER"
    )

    plt.plot(
        zones,
        comparison["LEC_speed_reduction"],
        marker="o",
        label="LEC"
    )

    plt.title(
        "Bahrain 2024: Braking Speed Reduction Comparison"
    )

    plt.xlabel("Braking Zone")
    plt.ylabel("Speed Reduction (km/h)")

    plt.xticks(zones)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "speed_reduction_comparison.png",
        dpi=300
    )

    plt.show()


def plot_braking_duration(comparison):

    zones = comparison["braking_zone_id"]

    plt.figure(figsize=(11, 6))

    plt.plot(
        zones,
        comparison["VER_braking_duration"],
        marker="o",
        label="VER"
    )

    plt.plot(
        zones,
        comparison["LEC_braking_duration"],
        marker="o",
        label="LEC"
    )

    plt.title(
        "Bahrain 2024: Braking Duration Comparison"
    )

    plt.xlabel("Braking Zone")
    plt.ylabel("Duration (seconds)")

    plt.xticks(zones)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "braking_duration_comparison.png",
        dpi=300
    )

    plt.show()


def main():

    print("=" * 65)
    print("CORNER-LEVEL BRAKING INTELLIGENCE")
    print("BAHRAIN 2024 QUALIFYING")
    print("=" * 65)

    comparison = compare_braking_events()

    print("\nBRAKING ZONE COMPARISON")
    print(comparison.round(3).to_string(index=False))

    save_comparison(comparison)

    plot_speed_reduction(comparison)

    plot_braking_duration(comparison)

    print("\nANALYSIS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()