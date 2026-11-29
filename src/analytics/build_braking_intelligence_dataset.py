from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
    / "braking_analysis"
)
FEATURES_DIR = (

    ROOT

    / "data"

    / "processed"

    / "bahrain_2024"

    / "features"

)

LOCATION_FILE = BASE / "braking_location_events.csv"

REFINED_FILE = (
    BASE / "refined" / "braking_event_refinement.csv"
)

PROFILE_FILE = (
    BASE
    / "braking_profiles"
    / "braking_profile_summary.csv"
)

DIAGNOSTIC_FILE = (
    BASE
    / "signal_diagnostics"
    / "braking_signal_diagnostics.csv"
)

SAMPLING_FILE = (
    BASE
    / "signal_diagnostics"
    / "sampling_diagnostics.csv"
)

DECELERATION_FILE = (
    BASE
    / "signal_diagnostics"
    / "deceleration_diagnostics.csv"
)

OUTPUT_DIR = BASE / "intelligence_dataset"

OUTPUT_FILE = (
    OUTPUT_DIR / "braking_intelligence_dataset.csv"
)


# ============================================================
# 2. LOAD INPUT DATA
# ============================================================

def load_inputs():

    files = {
        "location": LOCATION_FILE,
        "refined": REFINED_FILE,
        "profile": PROFILE_FILE,
        "diagnostic": DIAGNOSTIC_FILE,
        "sampling": SAMPLING_FILE,
        "deceleration": DECELERATION_FILE
    }

    data = {}

    print("\nLoading analytical datasets...")

    for name, path in files.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} file: {path}"
            )

        data[name] = pd.read_csv(path)

        print(
            f"{name}: {data[name].shape}"
        )

    return data


# ============================================================
# 3. STANDARDIZE DRIVER IDENTIFIERS
# ============================================================

def standardize_driver(df):

    df = df.copy()

    if "driver" not in df.columns:

        if "driver_acronym" in df.columns:

            df = df.rename(
                columns={
                    "driver_acronym": "driver"
                }
            )

        else:

            raise ValueError(
                "Driver column not found."
            )

    return df


# ============================================================
# 4. PREPARE LOCATION AND REFINED EVENTS
# ============================================================

def prepare_event_data(location, refined):

    location = standardize_driver(location)

    refined = standardize_driver(refined)

    location["start_time"] = pd.to_datetime(
        location["start_time"],
        utc=True,
        errors="coerce"
    )

    refined["braking_start_time"] = pd.to_datetime(
        refined["braking_start_time"],
        utc=True,
        errors="coerce"
    )

    combined = []

    for driver in ["VER", "LEC"]:

        loc = location[
            location["driver"] == driver
        ].copy()

        ref = refined[
            refined["driver"] == driver
        ].copy()

        loc = loc.dropna(
            subset=["start_time"]
        ).sort_values("start_time")

        ref = ref.dropna(
            subset=["braking_start_time"]
        ).sort_values("braking_start_time")

        matched = pd.merge_asof(
            loc,
            ref,
            left_on="start_time",
            right_on="braking_start_time",
            direction="nearest",
            tolerance=pd.Timedelta(seconds=1),
            suffixes=("_location", "_refined")
        )

        matched["driver"] = driver

        matched = matched.dropna(
            subset=["active_braking_speed_reduction"]
        ).copy()

        matched = matched.sort_values(
            "start_track_progress_pct"
        ).reset_index(drop=True)

        matched["braking_zone_id"] = range(
            1,
            len(matched) + 1
        )

        matched["event_timestamp_difference_seconds"] = (
            matched["start_time"]
            - matched["braking_start_time"]
        ).abs().dt.total_seconds()

        combined.append(matched)

    result = pd.concat(
        combined,
        ignore_index=True
    )

    print(
        "\nMatched location and refined events:",
        len(result)
    )

    return result


# ============================================================
# 5. PREPARE PROFILE DATA
# ============================================================

def prepare_profiles(profile):

    profile = standardize_driver(profile)

    profile = profile.sort_values(
        ["driver", "braking_zone_id"]
    ).copy()

    return profile


# ============================================================
# 6. PREPARE EVENT DIAGNOSTICS
# ============================================================

def prepare_diagnostics(diagnostic):

    diagnostic = standardize_driver(
        diagnostic
    )

    return diagnostic


# ============================================================
# 7. MERGE EVENT-LEVEL FEATURES
# ============================================================

def merge_event_features(events, profiles, diagnostics):

    print("\nMerging event-level analytical features...")

    # -------------------------------
    # Prepare profile data
    # -------------------------------

    profile_columns = [
        "driver",
        "braking_zone_id",
        "entry_speed",
        "exit_speed",
        "minimum_speed",
        "observed_speed_reduction",
        "active_duration_seconds",
        "mean_brake_application",
        "maximum_brake_application",
        "mean_deceleration",
        "maximum_deceleration",
        "post_braking_mean_throttle",
        "post_braking_max_throttle",
        "total_samples",
        "active_braking_samples",
        "pre_braking_samples",
        "post_braking_samples"
    ]

    profile_columns = [
        col for col in profile_columns
        if col in profiles.columns
    ]

    profile_data = profiles[
        profile_columns
    ].copy()

    # -------------------------------
    # Prepare diagnostic data
    # -------------------------------

    diagnostic_columns = [
        "driver",
        "braking_zone_id",
        "brake_activation_offset_seconds",
        "brake_release_sampling_gap_seconds",
        "observed_active_duration_seconds",
        "first_throttle_recovery_seconds",
        "time_to_10_percent_throttle_seconds",
        "time_to_95_percent_throttle_seconds",
        "brake_release_observed",
        "pre_braking_anomaly",
        "total_event_samples",
        "active_braking_samples",
        "post_braking_samples"
    ]

    diagnostic_columns = [
        col for col in diagnostic_columns
        if col in diagnostics.columns
    ]

    diagnostic_data = diagnostics[
        diagnostic_columns
    ].copy()

    # Give the diagnostic anomaly field a unique name.
    if "pre_braking_anomaly" in diagnostic_data.columns:

        diagnostic_data = diagnostic_data.rename(
            columns={
                "pre_braking_anomaly":
                "diagnostic_pre_braking_anomaly"
            }
        )

    # Avoid duplicate sample-count columns.
    diagnostic_data = diagnostic_data.rename(
        columns={
            "active_braking_samples":
                "diagnostic_active_samples",

            "post_braking_samples":
                "diagnostic_post_samples",

            "total_event_samples":
                "diagnostic_total_samples"
        }
    )

    # -------------------------------
    # Merge profile information
    # -------------------------------

    result = events.merge(
        profile_data,
        on=["driver", "braking_zone_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_profile")
    )

    # -------------------------------
    # Merge diagnostic information
    # -------------------------------

    result = result.merge(
        diagnostic_data,
        on=["driver", "braking_zone_id"],
        how="left",
        validate="one_to_one"
    )

    # -------------------------------
    # Resolve anomaly flag
    # -------------------------------

    if "pre_braking_anomaly" not in result.columns:

        if "diagnostic_pre_braking_anomaly" in result.columns:

            result["pre_braking_anomaly"] = (
                result["diagnostic_pre_braking_anomaly"]
            )

        else:

            raise ValueError(
                "No pre-braking anomaly column found."
            )

    return result


# ============================================================
# 8. ADD DATA QUALITY FEATURES
# ============================================================

def add_quality_features(dataset, sampling, deceleration):

    dataset = dataset.copy()

    sampling = standardize_driver(sampling)
    deceleration = standardize_driver(deceleration)

    # A. Merge lap-level sampling statistics

    sampling_columns = [
        "driver",
        "mean_interval_seconds",
        "median_interval_seconds",
        "maximum_interval_seconds",
        "gaps_above_0_5s",
        "gaps_above_1s"
    ]

    deceleration_columns = [
        "driver",
        "mean_absolute_discrepancy",
        "maximum_absolute_discrepancy",
        "samples_above_15_mps2"
    ]

    dataset = dataset.merge(
        sampling[sampling_columns],
        on="driver",
        how="left",
        validate="many_to_one"
    )

    dataset = dataset.merge(
        deceleration[deceleration_columns],
        on="driver",
        how="left",
        validate="many_to_one"
    )

    # B. Load processed telemetry

    telemetry_data = {}

    for driver in ["VER", "LEC"]:

        telemetry_file = (
            FEATURES_DIR / f"{driver}_features.csv"
        )

        if not telemetry_file.exists():
            raise FileNotFoundError(telemetry_file)

        telemetry = pd.read_csv(telemetry_file)

        telemetry = standardize_driver(telemetry)

        telemetry["date"] = pd.to_datetime(
            telemetry["date"],
            utc=True,
            errors="coerce"
        )

        telemetry = telemetry.dropna(
            subset=["date"]
        ).sort_values("date")

        telemetry_data[driver] = telemetry

    # C. Calculate event-level sampling gaps

    event_maximum_gaps = []
    event_sample_counts = []

    for _, event in dataset.iterrows():

        driver = event["driver"]
        telemetry = telemetry_data[driver]

        start_time = pd.to_datetime(
            event["pre_braking_time"],
            utc=True,
            errors="coerce"
        )

        end_time = pd.to_datetime(
            event["post_braking_time"],
            utc=True,
            errors="coerce"
        )

        if (
            pd.isna(start_time)
            or pd.isna(end_time)
            or end_time < start_time
        ):
            event_maximum_gaps.append(np.nan)
            event_sample_counts.append(0)
            continue

        event_samples = telemetry[
            (telemetry["date"] >= start_time)
            & (telemetry["date"] <= end_time)
        ].sort_values("date")

        intervals = (
            event_samples["date"]
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        event_maximum_gaps.append(
            intervals.max() if not intervals.empty else np.nan
        )

        event_sample_counts.append(len(event_samples))

    dataset["event_maximum_sampling_gap_seconds"] = (
        event_maximum_gaps
    )

    dataset["event_telemetry_sample_count"] = (
        event_sample_counts
    )

    # D. Sampling quality flags

    dataset["sampling_gap_flag"] = (
        dataset["event_maximum_sampling_gap_seconds"] > 0.5
    )

    dataset["sampling_data_missing_flag"] = (
        dataset["event_maximum_sampling_gap_seconds"].isna()
    )

    # E. Boundary anomaly

    dataset["boundary_anomaly_flag"] = (
        dataset["pre_braking_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # F. Event matching

    dataset["event_match_flag"] = (
        dataset["event_timestamp_difference_seconds"] <= 1.0
    )

    # G. Event completeness

    dataset["event_completeness_flag"] = (
        (dataset["pre_braking_samples"] >= 1)
        & (dataset["post_braking_samples"] >= 1)
    )

    # H. Overall quality flag

    dataset["data_quality_flag"] = (
        dataset["sampling_gap_flag"]
        | dataset["sampling_data_missing_flag"]
        | dataset["boundary_anomaly_flag"]
        | ~dataset["event_match_flag"]
        | ~dataset["event_completeness_flag"]
    )

    return dataset


# ============================================================
# 9. CALCULATE DERIVED FEATURES
# ============================================================

def calculate_derived_features(dataset):

    print("\nCalculating derived intelligence features...")

    dataset["average_speed_reduction_rate"] = np.where(
        dataset["active_duration_seconds"] > 0,
        dataset["observed_speed_reduction"]
        / dataset["active_duration_seconds"],
        np.nan
    )

    dataset["entry_exit_speed_difference"] = (
        dataset["entry_speed"]
        - dataset["exit_speed"]
    )

    dataset["braking_boundary_overhead"] = (
        dataset["full_braking_phase_duration"]
        - dataset["active_braking_duration"]
    )

    dataset["pre_braking_speed_change_abs"] = (
        dataset["pre_braking_speed_change"].abs()
    )

    return dataset


# ============================================================
# 10. VALIDATE FINAL DATASET
# ============================================================

def validate_dataset(dataset):

    print("\nValidating consolidated dataset...")

    print("Dataset shape:", dataset.shape)

    print(
        "\nRows per driver:"
    )

    print(
        dataset.groupby("driver").size()
    )

    print(
        "\nDuplicate driver-zone combinations:",
        dataset.duplicated(
            ["driver", "braking_zone_id"]
        ).sum()
    )

    print(
        "\nData quality flags:"
    )

    print(
        dataset["data_quality_flag"].value_counts(
            dropna=False
        )
    )

    print(
        "\nMissing values:"
    )

    print(
        dataset.isna().sum()[
            dataset.isna().sum() > 0
        ]
    )

    if len(dataset) != 14:

        raise ValueError(
            f"Expected 14 events, found {len(dataset)}"
        )

    if dataset.duplicated(
        ["driver", "braking_zone_id"]
    ).any():

        raise ValueError(
            "Duplicate driver-zone records detected."
        )

    print(
        "\nDataset validation successful."
    )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 70)

    print("BUILDING BRAKING INTELLIGENCE DATASET")

    print("BAHRAIN 2024 QUALIFYING")

    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_inputs()

    events = prepare_event_data(
        data["location"],
        data["refined"]
    )

    profiles = prepare_profiles(
        data["profile"]
    )

    diagnostics = prepare_diagnostics(
        data["diagnostic"]
    )

    dataset = merge_event_features(
        events,
        profiles,
        diagnostics
    )

    dataset = add_quality_features(
        dataset,
        data["sampling"],
        data["deceleration"]
    )

    dataset = calculate_derived_features(
        dataset
    )

    validate_dataset(dataset)

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFinal dataset saved:")

    print(OUTPUT_FILE)

    print("\nBraking Intelligence Dataset created successfully!")


if __name__ == "__main__":
    main()