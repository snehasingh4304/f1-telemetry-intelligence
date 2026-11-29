import argparse
import json
import re

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# =====================================================
# METADATA HELPERS
# =====================================================

def infer_session_metadata(input_dir):
    """
    Infer session metadata from the directory structure.

    Supports structures such as:
    data/processed/2025/bahrain/qualifying/
    data/processed/bahrain_2024/universal_preprocessed/
    """

    input_path = Path(input_dir).resolve()

    metadata = {
        "year": None,
        "country": None,
        "session_name": None,
        "session_key": None
    }

    parts = list(input_path.parts)

    # Structure: .../2025/bahrain/qualifying/...
    for index, part in enumerate(parts):

        if re.fullmatch(r"\d{4}", part):

            metadata["year"] = int(part)

            if index + 1 < len(parts):
                metadata["country"] = parts[index + 1]

            if index + 2 < len(parts):
                metadata["session_name"] = parts[index + 2]

            break

        # Legacy structure: .../bahrain_2024/...
        match = re.fullmatch(
            r"(.+)_(\d{4})",
            part
        )

        if match:

            metadata["country"] = match.group(1)
            metadata["year"] = int(match.group(2))

            # Session name is not reliably encoded
            # in the legacy folder structure.
            break

    return metadata


def merge_session_metadata(input_dir, session_metadata=None):

    inferred = infer_session_metadata(input_dir)

    supplied = session_metadata or {}

    metadata = {}

    for key in [
        "year",
        "country",
        "session_name",
        "session_key"
    ]:

        value = supplied.get(key)

        metadata[key] = (
            value if value is not None else inferred.get(key)
        )

    return metadata


# =====================================================
# FILE DISCOVERY
# =====================================================

def discover_files(input_dir, output_dir):

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    feature_files = []
    summary_files = []
    quality_files = []

    for file_path in input_dir.rglob("*.csv"):

        resolved_path = file_path.resolve()

        if output_dir == resolved_path or output_dir in resolved_path.parents:
            continue

        if file_path.name.endswith("_features.csv"):

            feature_files.append(file_path)

        elif file_path.name.endswith("_lap_summary.csv"):

            summary_files.append(file_path)

    for file_path in input_dir.rglob("*_quality.json"):

        resolved_path = file_path.resolve()

        if output_dir == resolved_path or output_dir in resolved_path.parents:
            continue

        quality_files.append(file_path)

    return (
        sorted(feature_files),
        sorted(summary_files),
        sorted(quality_files)
    )


# =====================================================
# CSV COMBINATION
# =====================================================

def combine_csv_files(files, dataset_name):

    if not files:

        raise FileNotFoundError(
            f"No {dataset_name} files found."
        )

    datasets = []

    for file_path in files:

        print(
            f"Loading {dataset_name}: {file_path}"
        )

        df = pd.read_csv(file_path)

        if df.empty:

            print(
                f"WARNING: Empty dataset skipped: {file_path}"
            )

            continue

        datasets.append(df)

    if not datasets:

        raise ValueError(
            f"All discovered {dataset_name} files were empty."
        )

    combined = pd.concat(
        datasets,
        ignore_index=True,
        sort=False
    )

    return combined


# =====================================================
# DATA VALIDATION
# =====================================================

def validate_session_datasets(
    session_features,
    session_lap_summary
):

    required_feature_columns = [
        "driver_acronym",
        "lap_number"
    ]

    required_summary_columns = [
        "driver_acronym",
        "lap_number",
        "mean_speed",
        "maximum_speed"
    ]

    missing_features = [
        column
        for column in required_feature_columns
        if column not in session_features.columns
    ]

    missing_summaries = [
        column
        for column in required_summary_columns
        if column not in session_lap_summary.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing required feature columns: "
            f"{missing_features}"
        )

    if missing_summaries:

        raise ValueError(
            "Missing required lap summary columns: "
            f"{missing_summaries}"
        )

    session_features["lap_number"] = pd.to_numeric(
        session_features["lap_number"],
        errors="coerce"
    )

    session_lap_summary["lap_number"] = pd.to_numeric(
        session_lap_summary["lap_number"],
        errors="coerce"
    )

    if session_features["lap_number"].isna().any():

        raise ValueError(
            "Feature dataset contains invalid lap numbers."
        )

    if session_lap_summary["lap_number"].isna().any():

        raise ValueError(
            "Lap summary dataset contains invalid lap numbers."
        )

    session_features["lap_number"] = (
        session_features["lap_number"].astype(int)
    )

    session_lap_summary["lap_number"] = (
        session_lap_summary["lap_number"].astype(int)
    )

    return session_features, session_lap_summary


# =====================================================
# DRIVER SUMMARY
# =====================================================

def create_driver_summary(lap_summary):

    required_columns = [
        "driver_acronym",
        "lap_number",
        "mean_speed",
        "maximum_speed",
        "mean_acceleration",
        "braking_samples",
        "gear_changes",
        "heavy_braking_samples",
        "drs_samples"
    ]

    missing = [
        column
        for column in required_columns
        if column not in lap_summary.columns
    ]

    if missing:

        raise ValueError(
            f"Missing summary columns: {missing}"
        )

    driver_summary = (
        lap_summary.groupby("driver_acronym")
        .agg(
            total_laps=("lap_number", "nunique"),
            average_speed=("mean_speed", "mean"),
            maximum_speed=("maximum_speed", "max"),
            average_acceleration=("mean_acceleration", "mean"),
            average_braking_samples=("braking_samples", "mean"),
            average_heavy_braking_samples=(
                "heavy_braking_samples", "mean"
            ),
            average_gear_changes=("gear_changes", "mean"),
            average_drs_samples=("drs_samples", "mean")
        )
        .reset_index()
    )

    return driver_summary


# =====================================================
# QUALITY STATISTICS
# =====================================================

def collect_quality_statistics(quality_files):

    total_reports = len(quality_files)

    passed = 0
    review_required = 0
    unavailable = 0

    report_errors = []

    for file_path in quality_files:

        try:

            with open(file_path, "r") as file:

                report = json.load(file)

            status = report.get("overall_status")

            if status == "PASS":

                passed += 1

            elif status == "REVIEW_REQUIRED":

                review_required += 1

            else:

                unavailable += 1

        except Exception as error:

            report_errors.append({
                "file": str(file_path),
                "error": str(error)
            })

    return {
        "total_quality_reports": total_reports,
        "passed": passed,
        "review_required": review_required,
        "unknown_status": unavailable,
        "report_read_errors": report_errors
    }


# =====================================================
# SESSION AGGREGATION
# =====================================================

def aggregate_session(
    input_dir,
    output_dir,
    session_metadata=None
):

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    print("\n" + "=" * 60)
    print("F1 SESSION DATA AGGREGATOR")
    print("=" * 60)

    if not input_dir.exists():

        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    # -------------------------------------------------
    # SESSION METADATA
    # -------------------------------------------------

    metadata = merge_session_metadata(
        input_dir,
        session_metadata
    )

    print("\nSession metadata:")

    for key, value in metadata.items():

        print(f"{key}: {value}")

    # -------------------------------------------------
    # DISCOVER FILES
    # -------------------------------------------------

    feature_files, summary_files, quality_files = (
        discover_files(
            input_dir,
            output_dir
        )
    )

    print("\nFiles discovered:")

    print(
        "Feature datasets:",
        len(feature_files)
    )

    print(
        "Lap summaries:",
        len(summary_files)
    )

    print(
        "Quality reports:",
        len(quality_files)
    )

    # -------------------------------------------------
    # COMBINE DATASETS
    # -------------------------------------------------

    session_features = combine_csv_files(
        feature_files,
        "feature dataset"
    )

    session_lap_summary = combine_csv_files(
        summary_files,
        "lap summary"
    )

    # -------------------------------------------------
    # VALIDATE DATASETS
    # -------------------------------------------------

    session_features, session_lap_summary = (
        validate_session_datasets(
            session_features,
            session_lap_summary
        )
    )

    # -------------------------------------------------
    # NORMALIZE TIMESTAMPS
    # -------------------------------------------------

    if "date" in session_features.columns:

        session_features["date"] = pd.to_datetime(
            session_features["date"],
            format="mixed",
            utc=True,
            errors="coerce"
        )

        session_features = session_features.sort_values(
            [
                "driver_acronym",
                "lap_number",
                "date"
            ]
        ).reset_index(drop=True)

    session_lap_summary = session_lap_summary.sort_values(
        [
            "driver_acronym",
            "lap_number"
        ]
    ).reset_index(drop=True)

    # -------------------------------------------------
    # DRIVER SUMMARY
    # -------------------------------------------------

    session_driver_summary = create_driver_summary(
        session_lap_summary
    )

    # -------------------------------------------------
    # QUALITY STATISTICS
    # -------------------------------------------------

    quality_statistics = collect_quality_statistics(
        quality_files
    )

    # -------------------------------------------------
    # DATASET STATISTICS
    # -------------------------------------------------

    dataset_statistics = {

        "total_feature_files": len(feature_files),

        "total_lap_summary_files": len(summary_files),

        "total_drivers": int(
            session_lap_summary[
                "driver_acronym"
            ].nunique()
        ),

        "total_laps": int(
            len(session_lap_summary)
        ),

        "total_telemetry_samples": int(
            len(session_features)
        ),

        "feature_columns": int(
            len(session_features.columns)
        ),

        "drivers": sorted(
            session_features[
                "driver_acronym"
            ].dropna().unique().tolist()
        ),

        "laps_per_driver": {
            str(driver): int(
                group["lap_number"].nunique()
            )
            for driver, group in session_lap_summary.groupby(
                "driver_acronym"
            )
        }
    }

    # -------------------------------------------------
    # SAVE OUTPUTS
    # -------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    features_path = (
        output_dir / "session_features.csv"
    )

    lap_summary_path = (
        output_dir / "session_lap_summary.csv"
    )

    driver_summary_path = (
        output_dir / "session_driver_summary.csv"
    )

    report_path = (
        output_dir / "session_report.json"
    )

    session_features.to_csv(
        features_path,
        index=False
    )

    session_lap_summary.to_csv(
        lap_summary_path,
        index=False
    )

    session_driver_summary.to_csv(
        driver_summary_path,
        index=False
    )

    # -------------------------------------------------
    # SESSION REPORT
    # -------------------------------------------------

    session_report = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "session_metadata": metadata,

        "input_directory": str(input_dir),

        "dataset_statistics": dataset_statistics,

        "quality_statistics": quality_statistics,

        "outputs": {

            "session_features": str(
                features_path
            ),

            "session_lap_summary": str(
                lap_summary_path
            ),

            "session_driver_summary": str(
                driver_summary_path
            ),

            "session_report": str(
                report_path
            )
        }
    }

    with open(
        report_path,
        "w"
    ) as file:

        json.dump(
            session_report,
            file,
            indent=4
        )

    # -------------------------------------------------
    # FINAL OUTPUT
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("SESSION AGGREGATION COMPLETED")
    print("=" * 60)

    print(
        "\nSession features:",
        session_features.shape
    )

    print(
        "Lap summaries:",
        session_lap_summary.shape
    )

    print("\nDriver summary:")

    print(
        session_driver_summary.to_string(
            index=False
        )
    )

    print("\nQuality statistics:")

    print(
        json.dumps(
            quality_statistics,
            indent=4
        )
    )

    print("\nGenerated files:")

    print(features_path)
    print(lap_summary_path)
    print(driver_summary_path)
    print(report_path)

    return session_report


# =====================================================
# COMMAND LINE INTERFACE
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Aggregate F1 telemetry into "
            "session-level datasets"
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        help="Universal preprocessing output directory"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Session aggregation output directory"
    )

    parser.add_argument(
        "--year",
        type=int,
        help="Season year"
    )

    parser.add_argument(
        "--country",
        help="Country or Grand Prix location"
    )

    parser.add_argument(
        "--session-name",
        help="Session name, e.g. Qualifying"
    )

    parser.add_argument(
        "--session-key",
        type=int,
        help="OpenF1 session key"
    )

    args = parser.parse_args()

    session_metadata = {

        "year": args.year,

        "country": args.country,

        "session_name": args.session_name,

        "session_key": args.session_key
    }

    aggregate_session(
        args.input_dir,
        args.output,
        session_metadata
    )


if __name__ == "__main__":

    main()