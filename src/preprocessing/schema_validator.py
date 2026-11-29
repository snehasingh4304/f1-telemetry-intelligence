import pandas as pd
import numpy as np


# ============================================================
# TELEMETRY SCHEMA
# ============================================================

REQUIRED_TELEMETRY_COLUMNS = [
    "date",
    "speed",
    "throttle",
    "brake",
    "rpm",
    "n_gear",
    "drs",
    "driver_acronym",
    "lap_number"
]

REQUIRED_LOCATION_COLUMNS = [
    "x",
    "y",
    "z"
]

OPTIONAL_FEATURE_COLUMNS = [
    "distance_proxy",
    "track_progress_pct",
    "distance_increment"
]


# ============================================================
# 1. SCHEMA VALIDATION
# ============================================================

def validate_schema(df):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    required = REQUIRED_TELEMETRY_COLUMNS

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required telemetry columns: {missing}"
        )

    return True


# ============================================================
# 2. LOCATION SCHEMA VALIDATION
# ============================================================

def validate_location_schema(df):

    missing = [
        column
        for column in REQUIRED_LOCATION_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing location columns: {missing}"
        )

    return True


# ============================================================
# 3. DATA TYPE NORMALISATION
# ============================================================

def normalize_data_types(df):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    numeric_columns = [
        "speed",
        "throttle",
        "brake",
        "rpm",
        "n_gear",
        "drs",
        "lap_number",
        "x",
        "y",
        "z",
        "distance_proxy",
        "track_progress_pct",
        "distance_increment"
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


# ============================================================
# 4. TIMESTAMP VALIDATION
# ============================================================

def validate_timestamps(df):

    results = {}

    results["missing_timestamps"] = int(
        df["date"].isna().sum()
    )

    valid_dates = df["date"].dropna()

    results["duplicate_timestamps"] = int(
        valid_dates.duplicated().sum()
    )

    sorted_dates = valid_dates.sort_values()

    time_gaps = (
        sorted_dates.diff().dt.total_seconds()
    )

    results["non_positive_time_gaps"] = int(
        (time_gaps <= 0).sum()
    )

    results["median_time_gap_seconds"] = (
        float(time_gaps.median())
        if not time_gaps.empty
        else None
    )

    results["maximum_time_gap_seconds"] = (
        float(time_gaps.max())
        if not time_gaps.empty
        else None
    )

    return results


# ============================================================
# 5. TELEMETRY RANGE VALIDATION
# ============================================================

def validate_telemetry_ranges(df):

    ranges = {
        "speed": (0, 400),
        "throttle": (0, 100),
        "brake": (0, 100),
        "rpm": (0, 20000),
        "n_gear": (0, 10),
        "lap_number": (1, None)
    }

    results = {}

    for column, limits in ranges.items():

        if column not in df.columns:
            continue

        minimum, maximum = limits

        series = df[column]

        invalid = series.isna()

        if minimum is not None:
            invalid |= series < minimum

        if maximum is not None:
            invalid |= series > maximum

        results[column] = {
            "invalid_count": int(invalid.sum()),
            "minimum_observed": (
                float(series.min())
                if series.notna().any()
                else None
            ),
            "maximum_observed": (
                float(series.max())
                if series.notna().any()
                else None
            )
        }

    return results


# ============================================================
# 6. LOCATION VALIDATION
# ============================================================

def validate_location_data(df):

    if not all(
        column in df.columns
        for column in REQUIRED_LOCATION_COLUMNS
    ):
        return {
            "location_available": False,
            "reason": "Location columns unavailable."
        }

    matched = df[
        REQUIRED_LOCATION_COLUMNS
    ].notna().all(axis=1)

    return {
        "location_available": True,
        "matched_samples": int(matched.sum()),
        "unmatched_samples": int((~matched).sum()),
        "match_percentage": float(
            matched.mean() * 100
        )
    }


# ============================================================
# 7. COMPLETE VALIDATION
# ============================================================

def validate_dataset(df):

    validate_schema(df)

    normalized = normalize_data_types(df)

    timestamp_results = validate_timestamps(
        normalized
    )

    range_results = validate_telemetry_ranges(
        normalized
    )

    location_results = validate_location_data(
        normalized
    )

    report = {
        "dataset_shape": {
            "rows": int(len(normalized)),
            "columns": int(len(normalized.columns))
        },
        "timestamp_validation": timestamp_results,
        "telemetry_range_validation": range_results,
        "location_validation": location_results
    }

    return normalized, report