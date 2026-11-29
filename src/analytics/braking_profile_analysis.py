from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

REFINED_FILE = (
    FEATURE_DIR
    / "braking_analysis"
    / "refined"
    / "braking_event_refinement.csv"
)

OUTPUT_DIR = (
    FEATURE_DIR
    / "braking_analysis"
    / "braking_profiles"
)

PROFILE_OUTPUT = (
    OUTPUT_DIR
    / "braking_profile_samples.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "braking_profile_summary.csv"
)

MAX_TIMESTAMP_OFFSET_SECONDS = 0.05


# ============================================================
# 2. LOAD TELEMETRY
# ============================================================

def load_telemetry():

    print("\nLoading telemetry datasets...")

    files = {
        "VER": FEATURE_DIR / "VER_features.csv",
        "LEC": FEATURE_DIR / "LEC_features.csv"
    }

    datasets = []

    for driver, path in files.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Telemetry file not found: {path}"
            )

        df = pd.read_csv(path)

        df["date"] = pd.to_datetime(
            df["date"],
            utc=True,
            errors="coerce"
        )

        df = df.dropna(
            subset=["date"]
        ).copy()

        df["driver"] = driver

        df = df.sort_values(
            "date"
        ).reset_index(drop=True)

        print(
            f"{driver}: {len(df)} telemetry samples loaded"
        )

        datasets.append(df)

    return pd.concat(
        datasets,
        ignore_index=True
    )


# ============================================================
# 3. LOAD REFINED BRAKING EVENTS
# ============================================================

def load_braking_events():

    print("\nLoading refined braking events...")

    if not REFINED_FILE.exists():
        raise FileNotFoundError(
            f"Refined event file not found: {REFINED_FILE}"
        )

    events = pd.read_csv(REFINED_FILE)

    timestamp_columns = [
        "pre_braking_time",
        "braking_start_time",
        "braking_end_time",
        "post_braking_time"
    ]

    for column in timestamp_columns:

        events[column] = pd.to_datetime(
            events[column],
            utc=True,
            errors="coerce"
        )

    events = events.dropna(
        subset=timestamp_columns
    ).copy()

    print(
        f"Total refined events: {len(events)}"
    )

    return events


# ============================================================
# 4. VALIDATE INPUT DATA
# ============================================================

def validate_inputs(telemetry, events):

    required_telemetry = [
        "date",
        "speed",
        "brake",
        "throttle",
        "deceleration",
        "driver"
    ]

    required_events = [
        "driver",
        "braking_start_time",
        "braking_end_time",
        "pre_braking_time",
        "post_braking_time"
    ]

    for column in required_telemetry:

        if column not in telemetry.columns:
            raise ValueError(
                f"Missing telemetry column: {column}"
            )

    for column in required_events:

        if column not in events.columns:
            raise ValueError(
                f"Missing event column: {column}"
            )

    print("\nInput validation successful.")


# ============================================================
# 5. EXTRACT TELEMETRY PROFILES
# ============================================================

def extract_profiles(telemetry, events):

    print("\nExtracting braking profiles...")

    all_profiles = []

    for driver in ["VER", "LEC"]:

        driver_telemetry = telemetry[
            telemetry["driver"] == driver
        ].copy()

        driver_events = events[
            events["driver"] == driver
        ].copy()

        driver_events = driver_events.sort_values(
            "braking_start_time"
        ).reset_index(drop=True)

        print(
            f"\nProcessing {driver}: "
            f"{len(driver_events)} braking events"
        )

        for index, event in driver_events.iterrows():

            start_time = event["pre_braking_time"]
            brake_start = event["braking_start_time"]
            brake_end = event["braking_end_time"]
            end_time = event["post_braking_time"]

            # Extract complete event context.
            profile = driver_telemetry[
                (
                    driver_telemetry["date"]
                    >= start_time
                )
                &
                (
                    driver_telemetry["date"]
                    <= end_time
                )
            ].copy()

            if profile.empty:

                print(
                    f"Warning: No samples for "
                    f"{driver} event {index + 1}"
                )

                continue

            profile = profile.sort_values(
                "date"
            ).reset_index(drop=True)

            # Assign event metadata.
            profile["driver"] = driver

            profile["braking_zone_id"] = index + 1

            profile["braking_start_time"] = brake_start

            profile["braking_end_time"] = brake_end

            # Time relative to brake activation.
            profile["relative_time_seconds"] = (
                profile["date"] - brake_start
            ).dt.total_seconds()

            # Identify event phases.
            profile["event_phase"] = np.select(
                [
                    profile["date"] < brake_start,

                    (
                        profile["date"] >= brake_start
                    )
                    &
                    (
                        profile["date"] <= brake_end
                    ),

                    profile["date"] > brake_end
                ],
                [
                    "pre_braking",
                    "active_braking",
                    "post_braking"
                ],
                default="unknown"
            )

            # Identify brake and throttle states.
            profile["brake_applied"] = (
                profile["brake"] > 0
            ).astype(int)

            profile["throttle_applied"] = (
                profile["throttle"] > 0
            ).astype(int)

            # Time elapsed from beginning of event.
            profile["event_elapsed_seconds"] = (
                profile["date"] - start_time
            ).dt.total_seconds()

            all_profiles.append(profile)

    if not all_profiles:

        raise ValueError(
            "No braking profiles could be extracted."
        )

    result = pd.concat(
        all_profiles,
        ignore_index=True
    )

    print(
        "\nTotal extracted telemetry samples:",
        len(result)
    )

    return result


# ============================================================
# 6. CALCULATE PROFILE SUMMARY
# ============================================================

def calculate_profile_summary(profiles):

    print("\nCalculating profile-level metrics...")

    summaries = []

    grouped = profiles.groupby(
        ["driver", "braking_zone_id"]
    )

    for (driver, zone), group in grouped:

        group = group.sort_values(
            "date"
        ).copy()

        pre = group[
            group["event_phase"] == "pre_braking"
        ]

        active = group[
            group["event_phase"] == "active_braking"
        ]

        post = group[
            group["event_phase"] == "post_braking"
        ]

        if active.empty:
            continue

        # Speed metrics.
        entry_speed = active["speed"].iloc[0]

        exit_speed = active["speed"].iloc[-1]

        minimum_speed = active["speed"].min()

        # Brake signal.
        brake_mean = active["brake"].mean()

        brake_max = active["brake"].max()

        # Throttle recovery.
        post_throttle_mean = (
            post["throttle"].mean()
            if not post.empty
            else np.nan
        )

        # Deceleration.
        mean_deceleration = (
            active["deceleration"].mean()
        )

        maximum_deceleration = (
            active["deceleration"].max()
        )

        # Calculate time intervals.
        active_duration = (
            group.loc[
                group["event_phase"] == "active_braking",
                "date"
            ].max()
            -
            group.loc[
                group["event_phase"] == "active_braking",
                "date"
            ].min()
        ).total_seconds()

        # Count observed samples.
        sample_count = len(group)

        active_sample_count = len(active)

        # Estimate observed throttle recovery.
        post_throttle_recovery = (
            post["throttle"].max()
            if not post.empty
            else np.nan
        )

        summaries.append({

            "driver": driver,

            "braking_zone_id": zone,

            "entry_speed": entry_speed,

            "exit_speed": exit_speed,

            "minimum_speed": minimum_speed,

            "observed_speed_reduction": (
                entry_speed - exit_speed
            ),

            "active_duration_seconds": active_duration,

            "mean_brake_application": brake_mean,

            "maximum_brake_application": brake_max,

            "mean_deceleration": mean_deceleration,

            "maximum_deceleration": maximum_deceleration,

            "post_braking_mean_throttle": (
                post_throttle_mean
            ),

            "post_braking_max_throttle": (
                post_throttle_recovery
            ),

            "total_samples": sample_count,

            "active_braking_samples": active_sample_count,

            "pre_braking_samples": len(pre),

            "post_braking_samples": len(post)

        })

    return pd.DataFrame(summaries)


# ============================================================
# 7. PLOT INDIVIDUAL BRAKING PROFILES
# ============================================================

def plot_driver_profiles(profiles, driver):

    driver_data = profiles[
        profiles["driver"] == driver
    ].copy()

    zones = sorted(
        driver_data["braking_zone_id"].unique()
    )

    for zone in zones:

        data = driver_data[
            driver_data["braking_zone_id"] == zone
        ].sort_values("date")

        fig, axes = plt.subplots(
            4,
            1,
            figsize=(12, 10),
            sharex=True
        )

        time = data["relative_time_seconds"]

        # Speed.
        axes[0].plot(
            time,
            data["speed"],
            marker="o",
            markersize=3
        )

        axes[0].set_ylabel("Speed (km/h)")

        axes[0].set_title(
            f"{driver} - Braking Zone {zone}"
        )

        # Brake application.
        axes[1].plot(
            time,
            data["brake"],
            marker="o",
            markersize=3
        )

        axes[1].set_ylabel("Brake (%)")

        axes[1].set_ylim(-5, 105)

        # Throttle.
        axes[2].plot(
            time,
            data["throttle"],
            marker="o",
            markersize=3
        )

        axes[2].set_ylabel("Throttle (%)")

        axes[2].set_ylim(-5, 105)

        # Deceleration.
        axes[3].plot(
            time,
            data["deceleration"],
            marker="o",
            markersize=3
        )

        axes[3].set_ylabel("Deceleration (m/s²)")

        axes[3].set_xlabel(
            "Time relative to brake activation (seconds)"
        )

        for ax in axes:

            ax.axvline(
                0,
                linestyle="--",
                alpha=0.6
            )

            ax.grid(alpha=0.3)

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"{driver}_zone_{zone}_profile.png"
        )

        plt.savefig(
            output_file,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

    print(
        f"{driver}: profile visualizations generated."
    )


# ============================================================
# 8. CREATE DRIVER COMPARISON
# ============================================================

def create_driver_comparison(summary):

    ver = summary[
        summary["driver"] == "VER"
    ].copy()

    lec = summary[
        summary["driver"] == "LEC"
    ].copy()

    metrics = [
        "entry_speed",
        "exit_speed",
        "minimum_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_brake_application",
        "mean_deceleration",
        "post_braking_mean_throttle"
    ]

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

    comparison["speed_reduction_difference"] = (
        comparison["VER_observed_speed_reduction"]
        -
        comparison["LEC_observed_speed_reduction"]
    )

    return comparison.sort_values(
        "braking_zone_id"
    ).reset_index(drop=True)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 65)

    print("BRAKING PROFILE ANALYSIS")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    telemetry = load_telemetry()

    events = load_braking_events()

    validate_inputs(
        telemetry,
        events
    )

    profiles = extract_profiles(
        telemetry,
        events
    )

    profiles.to_csv(
        PROFILE_OUTPUT,
        index=False
    )

    print(
        "\nTelemetry profiles saved:",
        PROFILE_OUTPUT
    )

    summary = calculate_profile_summary(
        profiles
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    print(
        "\nProfile summary saved:",
        SUMMARY_OUTPUT
    )

    plot_driver_profiles(
        profiles,
        "VER"
    )

    plot_driver_profiles(
        profiles,
        "LEC"
    )

    comparison = create_driver_comparison(
        summary
    )

    print("\nDRIVER PROFILE COMPARISON")

    print("-" * 65)

    print(
        comparison.round(2).to_string(
            index=False
        )
    )

    print("\nAnalysis completed successfully!")

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()