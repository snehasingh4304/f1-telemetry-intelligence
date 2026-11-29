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

ANALYSIS_DIR = FEATURE_DIR / "braking_analysis"

REFINED_FILE = (
    ANALYSIS_DIR
    / "refined"
    / "braking_event_refinement.csv"
)

OUTPUT_DIR = (
    ANALYSIS_DIR
    / "comparative_profiles"
)

PROFILE_OUTPUT = (
    OUTPUT_DIR
    / "comparative_profile_samples.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "comparative_profile_summary.csv"
)

MAX_TELEMETRY_GAP_SECONDS = 1.5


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

        required_columns = [
            "date",
            "speed",
            "brake",
            "throttle",
            "deceleration"
        ]

        for column in required_columns:

            if column not in df.columns:
                raise ValueError(
                    f"{column} missing from {driver} telemetry"
                )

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

        datasets.append(df)

        print(
            f"{driver}: {len(df)} samples loaded"
        )

    return pd.concat(
        datasets,
        ignore_index=True
    )


# ============================================================
# 3. LOAD REFINED BRAKING EVENTS
# ============================================================

def load_events():

    print("\nLoading refined braking events...")

    if not REFINED_FILE.exists():
        raise FileNotFoundError(REFINED_FILE)

    events = pd.read_csv(REFINED_FILE)

    timestamp_columns = [
        "pre_braking_time",
        "braking_start_time",
        "braking_end_time",
        "post_braking_time"
    ]

    for column in timestamp_columns:

        if column not in events.columns:
            raise ValueError(
                f"Missing event timestamp: {column}"
            )

        events[column] = pd.to_datetime(
            events[column],
            utc=True,
            errors="coerce"
        )

    events = events.dropna(
        subset=timestamp_columns
    ).copy()

    if "driver" not in events.columns:

        if "driver_acronym" in events.columns:

            events = events.rename(
                columns={
                    "driver_acronym": "driver"
                }
            )

        else:

            raise ValueError(
                "Driver column not found in refined events."
            )

    print(
        f"Total refined events: {len(events)}"
    )

    return events


# ============================================================
# 4. VALIDATE INPUTS
# ============================================================

def validate_inputs(telemetry, events):

    print("\nValidating input datasets...")

    for driver in ["VER", "LEC"]:

        telemetry_count = (
            telemetry["driver"] == driver
        ).sum()

        event_count = (
            events["driver"] == driver
        ).sum()

        print(
            f"{driver}: "
            f"{telemetry_count} telemetry samples, "
            f"{event_count} braking events"
        )

        if telemetry_count == 0:
            raise ValueError(
                f"No telemetry available for {driver}"
            )

        if event_count == 0:
            raise ValueError(
                f"No braking events available for {driver}"
            )

    print("Validation successful.")


# ============================================================
# 5. EXTRACT INDIVIDUAL DRIVER PROFILES
# ============================================================

def extract_profiles(telemetry, events):

    print("\nExtracting comparative braking profiles...")

    profiles = []

    for driver in ["VER", "LEC"]:

        driver_telemetry = telemetry[
            telemetry["driver"] == driver
        ].copy()

        driver_events = events[
            events["driver"] == driver
        ].sort_values(
            "braking_start_time"
        ).reset_index(drop=True)

        for index, event in driver_events.iterrows():

            zone_id = index + 1

            start_time = event["pre_braking_time"]

            brake_start = event["braking_start_time"]

            brake_end = event["braking_end_time"]

            end_time = event["post_braking_time"]

            profile = driver_telemetry[
                (
                    driver_telemetry["date"] >= start_time
                )
                &
                (
                    driver_telemetry["date"] <= end_time
                )
            ].copy()

            if profile.empty:

                print(
                    f"Warning: No samples for "
                    f"{driver} Zone {zone_id}"
                )

                continue

            profile = profile.sort_values(
                "date"
            ).reset_index(drop=True)

            # ------------------------------------------------
            # Event metadata
            # ------------------------------------------------

            profile["driver"] = driver

            profile["braking_zone_id"] = zone_id

            profile["braking_start_time"] = brake_start

            profile["braking_end_time"] = brake_end

            # ------------------------------------------------
            # Time relative to braking activation
            # ------------------------------------------------

            profile["relative_time_seconds"] = (
                profile["date"] - brake_start
            ).dt.total_seconds()

            # ------------------------------------------------
            # Event phase
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Brake and throttle states
            # ------------------------------------------------

            profile["brake_applied"] = (
                profile["brake"] > 0
            ).astype(int)

            profile["throttle_applied"] = (
                profile["throttle"] > 0
            ).astype(int)

            # ------------------------------------------------
            # Sampling interval diagnostics
            # ------------------------------------------------

            profile["sample_interval_seconds"] = (
                profile["date"]
                .diff()
                .dt.total_seconds()
            )

            profile["large_sampling_gap"] = (
                profile["sample_interval_seconds"]
                > MAX_TELEMETRY_GAP_SECONDS
            )

            profiles.append(profile)

    if not profiles:

        raise ValueError(
            "No braking profiles could be extracted."
        )

    result = pd.concat(
        profiles,
        ignore_index=True
    )

    print(
        "\nTotal profile samples:",
        len(result)
    )

    return result


# ============================================================
# 6. CREATE COMPARISON SUMMARY
# ============================================================

def calculate_summary(profiles):

    print("\nCalculating comparative profile metrics...")

    summaries = []

    grouped = profiles.groupby(
        ["driver", "braking_zone_id"]
    )

    for (driver, zone), group in grouped:

        group = group.sort_values(
            "date"
        )

        active = group[
            group["event_phase"] == "active_braking"
        ]

        pre = group[
            group["event_phase"] == "pre_braking"
        ]

        post = group[
            group["event_phase"] == "post_braking"
        ]

        if active.empty:
            continue

        first_speed = active["speed"].iloc[0]

        last_speed = active["speed"].iloc[-1]

        summary = {

            "driver": driver,

            "braking_zone_id": zone,

            "entry_speed": first_speed,

            "exit_speed": last_speed,

            "minimum_speed": active["speed"].min(),

            "observed_speed_reduction": (
                first_speed - last_speed
            ),

            "mean_active_deceleration": (
                active["deceleration"].mean()
            ),

            "maximum_active_deceleration": (
                active["deceleration"].max()
            ),

            "mean_brake_application": (
                active["brake"].mean()
            ),

            "mean_pre_braking_throttle": (
                pre["throttle"].mean()
                if not pre.empty
                else np.nan
            ),

            "mean_post_braking_throttle": (
                post["throttle"].mean()
                if not post.empty
                else np.nan
            ),

            "active_samples": len(active),

            "pre_braking_samples": len(pre),

            "post_braking_samples": len(post),

            "maximum_sampling_gap": (
                group["sample_interval_seconds"].max()
            )

        }

        summaries.append(summary)

    return pd.DataFrame(summaries)


# ============================================================
# 7. PLOT COMPARATIVE SIGNALS
# ============================================================

def plot_comparison(profiles, zone_id):

    zone_data = profiles[
        profiles["braking_zone_id"] == zone_id
    ].copy()

    ver = zone_data[
        zone_data["driver"] == "VER"
    ].sort_values(
        "relative_time_seconds"
    )

    lec = zone_data[
        zone_data["driver"] == "LEC"
    ].sort_values(
        "relative_time_seconds"
    )

    if ver.empty or lec.empty:

        print(
            f"Skipping Zone {zone_id}: "
            "missing driver profile."
        )

        return

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 11),
        sharex=True
    )

    signals = [
        ("speed", "Speed (km/h)"),
        ("brake", "Brake application (%)"),
        ("deceleration", "Deceleration (m/s²)"),
        ("throttle", "Throttle application (%)")
    ]

    for ax, (column, ylabel) in zip(
        axes,
        signals
    ):

        # VER observations.
        ax.plot(
            ver["relative_time_seconds"],
            ver[column],
            marker="o",
            markersize=4,
            linewidth=1.3,
            label="VER"
        )

        # LEC observations.
        ax.plot(
            lec["relative_time_seconds"],
            lec[column],
            marker="s",
            markersize=4,
            linewidth=1.3,
            label="LEC"
        )

        # Brake activation reference.
        ax.axvline(
            0,
            linestyle="--",
            alpha=0.7
        )

        ax.set_ylabel(ylabel)

        ax.grid(
            alpha=0.3
        )

        ax.legend()

    axes[-1].set_xlabel(
        "Time relative to brake activation (seconds)"
    )

    fig.suptitle(
        f"Bahrain 2024 - VER vs LEC "
        f"Braking Zone {zone_id}",
        fontsize=14
    )

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR
        / f"zone_{zone_id}_comparative_profile.png"
    )

    plt.savefig(
        output_file,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved Zone {zone_id} comparison:"
        f"\n{output_file}"
    )


# ============================================================
# 8. GENERATE ALL COMPARISONS
# ============================================================

def generate_all_comparisons(profiles):

    print("\nGenerating comparative visualizations...")

    zones = sorted(
        profiles["braking_zone_id"].unique()
    )

    for zone in zones:

        plot_comparison(
            profiles,
            zone
        )


# ============================================================
# 9. PRINT COMPARISON REPORT
# ============================================================

def print_report(summary):

    print("\n" + "=" * 70)

    print("COMPARATIVE BRAKING PROFILE REPORT")

    print("=" * 70)

    for driver in ["VER", "LEC"]:

        data = summary[
            summary["driver"] == driver
        ]

        print(f"\n{driver}")

        print("-" * 45)

        print(
            "Average active deceleration:",
            round(
                data["mean_active_deceleration"].mean(),
                2
            ),
            "m/s²"
        )

        print(
            "Average braking speed reduction:",
            round(
                data["observed_speed_reduction"].mean(),
                2
            ),
            "km/h"
        )

        print(
            "Average post-braking throttle:",
            round(
                data["mean_post_braking_throttle"].mean(),
                2
            ),
            "%"
        )

    print("\nZONE-LEVEL COMPARISON")

    print("-" * 70)

    comparison = summary.pivot(
        index="braking_zone_id",
        columns="driver",
        values="observed_speed_reduction"
    )

    print(
        comparison.round(2).to_string()
    )

    print("\n" + "=" * 70)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 70)

    print("COMPARATIVE BRAKING PROFILE ANALYSIS")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    telemetry = load_telemetry()

    events = load_events()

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
        "\nProfile samples saved:",
        PROFILE_OUTPUT
    )

    summary = calculate_summary(
        profiles
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    print(
        "\nComparison summary saved:",
        SUMMARY_OUTPUT
    )

    generate_all_comparisons(
        profiles
    )

    print_report(
        summary
    )

    print("\nAnalysis completed successfully!")

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()