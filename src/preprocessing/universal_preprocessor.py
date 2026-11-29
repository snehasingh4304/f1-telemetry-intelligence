import argparse
import json
import pandas as pd

from pathlib import Path

from src.preprocessing.schema_validator import validate_dataset

from src.preprocessing.data_quality_report import (
    generate_quality_report,
    save_quality_report
)

from src.preprocessing.feature_engineering import (
    validate_data,
    calculate_time_features,
    calculate_speed_features,
    calculate_throttle_features,
    calculate_braking_features,
    calculate_gear_features,
    calculate_position_features,
    calculate_cornering_features,
    create_lap_summary
)


FEATURE_REQUIRED_COLUMNS = [
    "date",
    "speed",
    "throttle",
    "brake",
    "rpm",
    "n_gear",
    "drs",
    "driver_acronym",
    "lap_number",
    "x",
    "y",
    "z",
    "distance_proxy"
]


def load_telemetry(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Telemetry file not found: {file_path}"
        )

    print(f"\nLoading telemetry: {file_path}")

    return pd.read_csv(file_path)


def validate_feature_schema(df):
    missing = [
        column
        for column in FEATURE_REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature-engineering columns: {missing}"
        )

    validate_data(df)


def engineer_features(df):
    df = df.copy()

    df = df.sort_values(
        ["driver_acronym", "lap_number", "date"]
    ).reset_index(drop=True)

    df = calculate_time_features(df)
    df = calculate_speed_features(df)
    df = calculate_throttle_features(df)
    df = calculate_braking_features(df)
    df = calculate_gear_features(df)
    df = calculate_position_features(df)
    df = calculate_cornering_features(df)

    return df


def process_telemetry(file_path, output_dir):
    file_path = Path(file_path)
    output_dir = Path(output_dir)

    print("\n" + "=" * 60)
    print("PROCESSING:", file_path.name)
    print("=" * 60)

    df = load_telemetry(file_path)

    normalized_df, validation_report = validate_dataset(df)

    validate_feature_schema(normalized_df)

    quality_report = generate_quality_report(
        normalized_df,
        validation_report
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    quality_path = (
        output_dir / f"{file_path.stem}_quality.json"
    )

    save_quality_report(
        quality_report,
        quality_path
    )

    if quality_report["overall_status"] != "PASS":
        raise ValueError(
            "Data quality review required. "
            f"Inspect: {quality_path}"
        )

    engineered_df = engineer_features(normalized_df)

    lap_summary = create_lap_summary(engineered_df)

    features_path = (
        output_dir / f"{file_path.stem}_features.csv"
    )

    summary_path = (
        output_dir / f"{file_path.stem}_lap_summary.csv"
    )

    engineered_df.to_csv(
        features_path,
        index=False
    )

    lap_summary.to_csv(
        summary_path,
        index=False
    )

    print("\nProcessing completed.")
    print("Input shape:", df.shape)
    print("Feature shape:", engineered_df.shape)
    print("Summary shape:", lap_summary.shape)

    return {
        "input_file": str(file_path),
        "status": "SUCCESS",
        "rows": len(df),
        "feature_columns": len(engineered_df.columns),
        "summary_rows": len(lap_summary),
        "features_file": str(features_path),
        "summary_file": str(summary_path),
        "quality_file": str(quality_path)
    }


def process_directory(input_dir, output_dir, recursive=False):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(
            f"Input directory not found: {input_dir}"
        )

    if recursive:
        csv_files = sorted(input_dir.rglob("*.csv"))
    else:
        csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in: {input_dir}"
        )

    print("\n" + "=" * 60)
    print("BATCH TELEMETRY PREPROCESSING")
    print("=" * 60)

    print("Input directory:", input_dir)
    print("Files discovered:", len(csv_files))

    results = []

    for index, file_path in enumerate(csv_files, start=1):

        print(
            f"\nFILE {index}/{len(csv_files)}"
        )

        relative_parent = file_path.parent.relative_to(
            input_dir
        )

        file_output_dir = output_dir / relative_parent

        try:
            result = process_telemetry(
                file_path,
                file_output_dir
            )

        except Exception as error:
            print("\nPROCESSING FAILED:", error)

            result = {
                "input_file": str(file_path),
                "status": "FAILED",
                "error": str(error)
            }

        results.append(result)

    successful = sum(
        result["status"] == "SUCCESS"
        for result in results
    )

    failed = len(results) - successful

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    batch_report = {
        "input_directory": str(input_dir),
        "total_files": len(csv_files),
        "successful_files": successful,
        "failed_files": failed,
        "results": results
    }

    report_path = output_dir / "batch_processing_report.json"

    with open(report_path, "w") as file:
        json.dump(batch_report, file, indent=4)

    print("\n" + "=" * 60)
    print("BATCH PROCESSING COMPLETED")
    print("=" * 60)

    print("Total files:", len(csv_files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Batch report:", report_path)

    return batch_report


def main():
    parser = argparse.ArgumentParser(
        description="Universal F1 telemetry preprocessing"
    )

    input_group = parser.add_mutually_exclusive_group(
        required=True
    )

    input_group.add_argument(
        "--input",
        help="Path to a single enriched telemetry CSV"
    )

    input_group.add_argument(
        "--input-dir",
        help="Directory containing enriched telemetry CSV files"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Directory for processed outputs"
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search for CSV files in nested directories"
    )

    args = parser.parse_args()

    if args.input:
        process_telemetry(
            args.input,
            args.output
        )

    else:
        process_directory(
            args.input_dir,
            args.output,
            recursive=args.recursive
        )


if __name__ == "__main__":
    main()