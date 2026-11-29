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
    / "signal_diagnostics"
)

# Diagnostic thresholds.
# These are exploratory settings, not F1 engineering standards.

LARGE_GAP_SECONDS = 0.5

VERY_LARGE_GAP_SECONDS = 1.0

HIGH_DECELERATION_THRESHOLD = 15.0

THROTTLE_RECOVERY_THRESHOLD = 10.0

THROTTLE_FULL_RECOVERY_THRESHOLD = 95.0


# Output files.

SAMPLING_OUTPUT = (
    OUTPUT_DIR / "sampling_diagnostics.csv"
)

EVENT_OUTPUT = (
    OUTPUT_DIR / "braking_signal_diagnostics.csv"
)

ANOMALY_OUTPUT = (
    OUTPUT_DIR / "anomaly_investigation.csv"
)

DECELERATION_OUTPUT = (
    OUTPUT_DIR / "deceleration_diagnostics.csv"
)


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

    required_columns = [
        "date",
        "speed",
        "brake",
        "throttle",
        "deceleration"
    ]

    for driver, path in files.items():

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        for column in required_columns:

            if column not in df.columns:
                raise ValueError(
                    f"{column} missing from {driver} dataset"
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

    if "driver" not in events.columns:

        if "driver_acronym" in events.columns:

            events = events.rename(
                columns={
                    "driver_acronym": "driver"
                }
            )

        else:

            raise ValueError(
                "Driver column missing from refined events."
            )

    timestamp_columns = [
        "pre_braking_time",
        "braking_start_time",
        "braking_end_time",
        "post_braking_time"
    ]

    for column in timestamp_columns:

        if column not in events.columns:
            raise ValueError(
                f"Missing timestamp column: {column}"
            )

        events[column] = pd.to_datetime(
            events[column],
            utc=True,
            errors="coerce"
        )

    events = events.dropna(
        subset=timestamp_columns
    ).copy()

    print(
        f"Total braking events: {len(events)}"
    )

    return events


# ============================================================
# 4. SAMPLING DIAGNOSTICS
# ============================================================

def analyze_sampling(telemetry):

    print("\nRunning sampling diagnostics...")

    results = []

    for driver in ["VER", "LEC"]:

        data = telemetry[
            telemetry["driver"] == driver
        ].copy()

        data = data.sort_values(
            "date"
        )

        data["sampling_interval_seconds"] = (
            data["date"]
            .diff()
            .dt.total_seconds()
        )

        intervals = data[
            "sampling_interval_seconds"
        ].dropna()

        if intervals.empty:
            continue

        result = {

            "driver": driver,

            "total_samples": len(data),

            "mean_interval_seconds": intervals.mean(),

            "median_interval_seconds": intervals.median(),

            "minimum_interval_seconds": intervals.min(),

            "maximum_interval_seconds": intervals.max(),

            "std_interval_seconds": intervals.std(),

            "gaps_above_0_5s": (
                intervals > LARGE_GAP_SECONDS
            ).sum(),

            "gaps_above_1s": (
                intervals > VERY_LARGE_GAP_SECONDS
            ).sum(),

            "percentage_gaps_above_0_5s": (
                (intervals > LARGE_GAP_SECONDS).mean()
                * 100
            )

        }

        results.append(result)

        print(f"\n{driver} sampling summary")

        for key, value in result.items():

            if key != "driver":
                print(
                    f"{key}: {value:.4f}"
                    if isinstance(value, (float, np.floating))
                    else f"{key}: {value}"
                )

    return pd.DataFrame(results)


# ============================================================
# 5. DECELERATION QUALITY DIAGNOSTICS
# ============================================================

def analyze_deceleration(telemetry):

    print("\nRunning deceleration diagnostics...")

    results = []

    for driver in ["VER", "LEC"]:

        data = telemetry[
            telemetry["driver"] == driver
        ].copy()

        data = data.sort_values("date")

        data["time_gap"] = (
            data["date"]
            .diff()
            .dt.total_seconds()
        )

        data["speed_mps"] = (
            data["speed"] / 3.6
        )

        data["calculated_acceleration"] = (
            data["speed_mps"].diff()
            / data["time_gap"]
        )

        # Positive values represent deceleration.
        data["calculated_deceleration"] = (
            -data["calculated_acceleration"]
        )

        # Restrict comparison to brake-active samples.
        braking = data[
            (data["brake"] > 0)
            & (data["time_gap"] > 0)
            & (data["time_gap"] <= VERY_LARGE_GAP_SECONDS)
        ].copy()

        braking = braking.replace(
            [np.inf, -np.inf],
            np.nan
        )

        braking = braking.dropna(
            subset=[
                "calculated_deceleration",
                "deceleration"
            ]
        )

        if braking.empty:
            continue

        # Both metrics now use positive deceleration.
        braking["deceleration_discrepancy"] = (
            braking["deceleration"]
            - braking["calculated_deceleration"]
        ).abs()

        result = {

            "driver": driver,

            "brake_active_samples": len(braking),

            "mean_feature_deceleration": (
                braking["deceleration"].mean()
            ),

            "mean_recalculated_deceleration": (
                braking["calculated_deceleration"].mean()
            ),

            "mean_absolute_discrepancy": (
                braking["deceleration_discrepancy"].mean()
            ),

            "maximum_absolute_discrepancy": (
                braking["deceleration_discrepancy"].max()
            ),

            "samples_above_15_mps2": (
                braking["deceleration"].abs()
                > HIGH_DECELERATION_THRESHOLD
            ).sum(),

            "samples_with_large_time_gap": (
                braking["time_gap"]
                > LARGE_GAP_SECONDS
            ).sum()

        }

        results.append(result)

        print(f"\n{driver} braking deceleration summary")

        for key, value in result.items():

            if key != "driver":

                if isinstance(value, (float, np.floating)):
                    print(f"{key}: {value:.4f}")
                else:
                    print(f"{key}: {value}")

    return pd.DataFrame(results)

# ============================================================
# 6. BRAKE TRANSITION AND THROTTLE RECOVERY
# ============================================================

def analyze_braking_events(telemetry, events):

    print("\nAnalyzing braking transitions...")

    results = []

    for driver in ["VER", "LEC"]:

        driver_data = telemetry[
            telemetry["driver"] == driver
        ].copy()

        driver_events = events[
            events["driver"] == driver
        ].sort_values(
            "braking_start_time"
        ).reset_index(drop=True)

        for index, event in driver_events.iterrows():

            zone = index + 1

            start_time = event["pre_braking_time"]

            end_time = event["post_braking_time"]

            # Extract event and boundary context.
            profile = driver_data[
                (
                    driver_data["date"] >= start_time
                )
                &
                (
                    driver_data["date"] <= end_time
                )
            ].copy()

            profile = profile.sort_values(
                "date"
            ).reset_index(drop=True)

            if profile.empty:
                continue

            profile["time_gap"] = (
                profile["date"]
                .diff()
                .dt.total_seconds()
            )

            # Identify observed brake-active samples.
            active = profile[
                profile["brake"] > 0
            ]

            if active.empty:
                continue

            first_active = active.iloc[0]

            last_active = active.iloc[-1]

            brake_activation_time = (
                first_active["date"]
            )

            brake_release_time = (
                last_active["date"]
            )

            # Find first recorded brake-off sample
            # after the last brake-active observation.
            after_braking = profile[
                (
                    profile["date"]
                    > brake_release_time
                )
                &
                (
                    profile["brake"] == 0
                )
            ]

            if after_braking.empty:

                observed_release_time = pd.NaT

                brake_release_observed = False

            else:

                observed_release_time = (
                    after_braking.iloc[0]["date"]
                )

                brake_release_observed = True

            # Find first positive throttle after the
            # observed brake-off sample.
            if brake_release_observed:

                after_release = profile[
                    profile["date"]
                    >= observed_release_time
                ]

                positive_throttle = after_release[
                    after_release["throttle"] > 0
                ]

                throttle_10 = after_release[
                    after_release["throttle"]
                    >= THROTTLE_RECOVERY_THRESHOLD
                ]

                throttle_95 = after_release[
                    after_release["throttle"]
                    >= THROTTLE_FULL_RECOVERY_THRESHOLD
                ]

            else:

                positive_throttle = pd.DataFrame()

                throttle_10 = pd.DataFrame()

                throttle_95 = pd.DataFrame()

            # Recovery times.
            if not positive_throttle.empty:

                first_throttle_time = (
                    positive_throttle.iloc[0]["date"]
                )

                time_to_first_throttle = (
                    first_throttle_time
                    - observed_release_time
                ).total_seconds()

            else:

                time_to_first_throttle = np.nan

            if not throttle_10.empty:

                time_to_10_percent = (
                    throttle_10.iloc[0]["date"]
                    - observed_release_time
                ).total_seconds()

            else:

                time_to_10_percent = np.nan

            if not throttle_95.empty:

                time_to_95_percent = (
                    throttle_95.iloc[0]["date"]
                    - observed_release_time
                ).total_seconds()

            else:

                time_to_95_percent = np.nan

            # Pre-braking anomaly flag.
            anomaly = event.get(
                "pre_braking_anomaly",
                False
            )

            anomaly = (
                str(anomaly).strip().lower()
                in ["true", "1", "yes"]
            )

            # Boundary diagnostics.
            first_gap = (
                brake_activation_time - start_time
            ).total_seconds()

            if brake_release_observed:

                release_gap = (
                    observed_release_time
                    - brake_release_time
                ).total_seconds()

            else:

                release_gap = np.nan

            results.append({

                "driver": driver,

                "braking_zone_id": zone,

                "pre_braking_time": start_time,

                "observed_brake_activation": (
                    brake_activation_time
                ),

                "last_brake_active_time": (
                    brake_release_time
                ),

                "observed_brake_release": (
                    observed_release_time
                ),

                "brake_activation_offset_seconds": (
                    first_gap
                ),

                "brake_release_sampling_gap_seconds": (
                    release_gap
                ),

                "brake_release_observed": (
                    brake_release_observed
                ),

                "observed_active_duration_seconds": (
                    brake_release_time
                    - brake_activation_time
                ).total_seconds(),

                "first_throttle_recovery_seconds": (
                    time_to_first_throttle
                ),

                "time_to_10_percent_throttle_seconds": (
                    time_to_10_percent
                ),

                "time_to_95_percent_throttle_seconds": (
                    time_to_95_percent
                ),

                "pre_braking_anomaly": anomaly,

                "total_event_samples": len(profile),

                "active_braking_samples": len(active),

                "post_braking_samples": len(
                    profile[
                        profile["date"] > brake_release_time
                    ]
                )

            })

    return pd.DataFrame(results)


# ============================================================
# 7. INVESTIGATE ANOMALOUS EVENTS
# ============================================================

def investigate_anomalies(event_results):

    print("\nInvestigating flagged braking events...")

    anomalies = event_results[
        event_results["pre_braking_anomaly"] == True
    ].copy()

    if anomalies.empty:

        print("No flagged events found.")

        return anomalies

    print("\nFlagged events:")

    print(
        anomalies[
            [
                "driver",
                "braking_zone_id",
                "brake_activation_offset_seconds",
                "brake_release_sampling_gap_seconds",
                "observed_active_duration_seconds",
                "first_throttle_recovery_seconds",
                "pre_braking_anomaly"
            ]
        ].to_string(index=False)
    )

    return anomalies


# ============================================================
# 8. CREATE EVENT DIAGNOSTIC VISUALIZATION
# ============================================================

def plot_event_diagnostics(event_results):

    print("\nGenerating diagnostic visualization...")

    for driver in ["VER", "LEC"]:

        data = event_results[
            event_results["driver"] == driver
        ].copy()

        if data.empty:
            continue

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(11, 8)
        )

        zones = data["braking_zone_id"].astype(str)

        # Brake activation offset.
        axes[0].bar(
            zones,
            data["brake_activation_offset_seconds"]
        )

        axes[0].set_title(
            f"{driver} - Brake Activation Sampling Offset"
        )

        axes[0].set_ylabel("Seconds")

        axes[0].grid(
            axis="y",
            alpha=0.3
        )

        # Throttle recovery.
        axes[1].plot(
            zones,
            data["first_throttle_recovery_seconds"],
            marker="o",
            label="First positive throttle"
        )

        axes[1].plot(
            zones,
            data["time_to_10_percent_throttle_seconds"],
            marker="s",
            label="10% throttle"
        )

        axes[1].set_title(
            f"{driver} - Throttle Recovery After Brake Release"
        )

        axes[1].set_ylabel("Seconds")

        axes[1].set_xlabel("Braking Zone")

        axes[1].legend()

        axes[1].grid(
            alpha=0.3
        )

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"{driver}_signal_diagnostics.png"
        )

        plt.savefig(
            output_file,
            dpi=250,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", output_file)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 70)

    print("BRAKING SIGNAL DIAGNOSTICS")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    telemetry = load_telemetry()

    events = load_events()

    # Sampling diagnostics.
    sampling = analyze_sampling(
        telemetry
    )

    # Deceleration diagnostics.
    deceleration = analyze_deceleration(
        telemetry
    )

    # Brake and throttle transitions.
    event_results = analyze_braking_events(
        telemetry,
        events
    )

    # Anomaly investigation.
    anomalies = investigate_anomalies(
        event_results
    )

    # Save all diagnostic datasets.
    sampling.to_csv(
        SAMPLING_OUTPUT,
        index=False
    )

    deceleration.to_csv(
        DECELERATION_OUTPUT,
        index=False
    )

    event_results.to_csv(
        EVENT_OUTPUT,
        index=False
    )

    anomalies.to_csv(
        ANOMALY_OUTPUT,
        index=False
    )

    # Visualizations.
    plot_event_diagnostics(
        event_results
    )

    print("\n" + "=" * 70)

    print("DIAGNOSTIC ANALYSIS COMPLETED")

    print("=" * 70)

    print("\nSampling diagnostics:", SAMPLING_OUTPUT)

    print("Deceleration diagnostics:", DECELERATION_OUTPUT)

    print("Event diagnostics:", EVENT_OUTPUT)

    print("Anomaly investigation:", ANOMALY_OUTPUT)

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()