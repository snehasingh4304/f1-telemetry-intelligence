from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
    / "braking_analysis"
    / "intelligence_dataset"
    / "braking_intelligence_dataset.csv"
)

OUTPUT_DIR = INPUT_FILE.parent

EVENT_REPORT = OUTPUT_DIR / "event_quality_report.csv"

DRIVER_REPORT = OUTPUT_DIR / "driver_quality_summary.csv"

TEXT_REPORT = OUTPUT_DIR / "braking_quality_report.txt"

SAMPLING_THRESHOLD = 0.5


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading braking intelligence dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 3. STANDARDIZE BOOLEAN VALUES
# ============================================================

def to_boolean(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


# ============================================================
# 4. GENERATE EVENT QUALITY REPORT
# ============================================================

def generate_event_report(df):

    print("\nGenerating event quality report...")

    required_columns = [
        "driver",
        "braking_zone_id",
        "event_maximum_sampling_gap_seconds",
        "event_telemetry_sample_count",
        "sampling_gap_flag",
        "boundary_anomaly_flag",
        "sampling_data_missing_flag",
        "event_match_flag",
        "event_completeness_flag",
        "data_quality_flag"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    report = df[required_columns].copy()

    boolean_columns = [
        "sampling_gap_flag",
        "boundary_anomaly_flag",
        "sampling_data_missing_flag",
        "event_match_flag",
        "event_completeness_flag",
        "data_quality_flag"
    ]

    for col in boolean_columns:
        report[col] = to_boolean(report[col])

    # --------------------------------------------------------
    # Identify anomaly reasons
    # --------------------------------------------------------

    def identify_reasons(row):

        reasons = []

        if row["sampling_gap_flag"]:
            reasons.append("Sampling gap above threshold")

        if row["boundary_anomaly_flag"]:
            reasons.append("Pre-braking boundary anomaly")

        if row["sampling_data_missing_flag"]:
            reasons.append("Sampling data unavailable")

        if not row["event_match_flag"]:
            reasons.append("Event timestamp matching issue")

        if not row["event_completeness_flag"]:
            reasons.append("Incomplete event observations")

        return (
            "; ".join(reasons)
            if reasons
            else "No quality warnings"
        )

    report["quality_warning_reasons"] = report.apply(
        identify_reasons,
        axis=1
    )

    report["quality_status"] = report[
        "data_quality_flag"
    ].map({
        True: "REVIEW",
        False: "PASS"
    })

    report.to_csv(
        EVENT_REPORT,
        index=False
    )

    print("Event report saved:", EVENT_REPORT)

    return report


# ============================================================
# 5. GENERATE DRIVER SUMMARY
# ============================================================

def generate_driver_summary(report):

    print("\nGenerating driver quality summary...")

    summary = report.groupby("driver").agg(

        total_events=("braking_zone_id", "count"),

        passed_events=(
            "quality_status",
            lambda x: (x == "PASS").sum()
        ),

        flagged_events=(
            "quality_status",
            lambda x: (x == "REVIEW").sum()
        ),

        maximum_sampling_gap=(
            "event_maximum_sampling_gap_seconds",
            "max"
        ),

        average_sampling_gap=(
            "event_maximum_sampling_gap_seconds",
            "mean"
        ),

        total_boundary_anomalies=(
            "boundary_anomaly_flag",
            "sum"
        ),

        total_sampling_gap_flags=(
            "sampling_gap_flag",
            "sum"
        )

    ).reset_index()

    summary["pass_percentage"] = (
        summary["passed_events"]
        / summary["total_events"]
        * 100
    )

    summary.to_csv(
        DRIVER_REPORT,
        index=False
    )

    print("Driver summary saved:", DRIVER_REPORT)

    return summary


# ============================================================
# 6. ANALYZE MISSING VALUES
# ============================================================

def analyze_missing_values(df):

    missing = df.isna().sum()

    missing = missing[missing > 0]

    if missing.empty:

        return pd.DataFrame(
            columns=[
                "feature",
                "missing_values",
                "missing_percentage"
            ]
        )

    result = pd.DataFrame({

        "feature": missing.index,

        "missing_values": missing.values,

        "missing_percentage": (
            missing.values / len(df) * 100
        )

    })

    return result.sort_values(
        "missing_percentage",
        ascending=False
    )


# ============================================================
# 7. GENERATE TEXT REPORT
# ============================================================

def generate_text_report(
    df,
    event_report,
    driver_summary,
    missing_report
):

    total_events = len(event_report)

    passed = (
        event_report["quality_status"] == "PASS"
    ).sum()

    flagged = (
        event_report["quality_status"] == "REVIEW"
    ).sum()

    boundary_anomalies = (
        event_report["boundary_anomaly_flag"]
    ).sum()

    sampling_anomalies = (
        event_report["sampling_gap_flag"]
    ).sum()

    missing_sampling = (
        event_report["sampling_data_missing_flag"]
    ).sum()

    lines = [

        "=" * 65,

        "BRAKING QUALITY INTELLIGENCE REPORT",

        "BAHRAIN 2024 QUALIFYING",

        "=" * 65,

        "",

        "1. DATASET OVERVIEW",

        f"Total braking events: {total_events}",

        f"Total analytical features: {len(df.columns)}",

        "",

        "2. EVENT QUALITY",

        f"Passed events: {passed}",

        f"Events requiring review: {flagged}",

        f"Pass percentage: {passed / total_events * 100:.2f}%",

        "",

        "3. ANOMALY SUMMARY",

        f"Boundary anomalies: {boundary_anomalies}",

        f"Sampling gap anomalies: {sampling_anomalies}",

        f"Missing sampling data: {missing_sampling}",

        "",

        "4. DRIVER SUMMARY",

        driver_summary.to_string(index=False),

        "",

        "5. EVENTS REQUIRING REVIEW",

        event_report[
            event_report["quality_status"] == "REVIEW"
        ][
            [
                "driver",
                "braking_zone_id",
                "quality_warning_reasons"
            ]
        ].to_string(index=False),

        "",

        "6. MISSING FEATURE VALUES",

        missing_report.to_string(index=False),

        "",

        "7. INTERPRETATION",

        "PASS means the event satisfies the implemented quality rules.",

        "REVIEW means at least one quality warning was detected.",

        "A warning does not automatically make an event invalid.",

        f"Event sampling threshold: {SAMPLING_THRESHOLD} seconds.",

        "The sampling threshold is provisional and exploratory.",

        "",

        "=" * 65,

        "END OF REPORT",

        "=" * 65

    ]

    report_text = "\n".join(lines)

    with open(
        TEXT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)

    print("\n", report_text)

    print("\nText report saved:", TEXT_REPORT)


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("BRAKING QUALITY INTELLIGENCE SYSTEM")

    print("=" * 65)

    df = load_dataset()

    event_report = generate_event_report(df)

    driver_summary = generate_driver_summary(
        event_report
    )

    missing_report = analyze_missing_values(df)

    generate_text_report(
        df,
        event_report,
        driver_summary,
        missing_report
    )

    print("\nAll quality reports generated successfully!")


if __name__ == "__main__":

    main()