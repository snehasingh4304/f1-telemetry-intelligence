import json
from pathlib import Path
from datetime import datetime, timezone


def generate_quality_report(df, validation_report):
    rows = len(df)

    missing_values = {
        column: int(count)
        for column, count in df.isna().sum().items()
        if count > 0
    }

    timestamp = validation_report["timestamp_validation"]
    ranges = validation_report["telemetry_range_validation"]
    location = validation_report["location_validation"]

    total_invalid = sum(
        values["invalid_count"]
        for values in ranges.values()
    )

    location_percentage = location.get(
        "match_percentage", 0
    )

    checks = {
        "missing_timestamps": timestamp["missing_timestamps"],
        "duplicate_timestamps": timestamp["duplicate_timestamps"],
        "invalid_telemetry_values": total_invalid,
        "location_match_percentage": location_percentage
    }

    issues = []

    if checks["missing_timestamps"] > 0:
        issues.append("Missing timestamps detected.")

    if checks["duplicate_timestamps"] > 0:
        issues.append("Duplicate timestamps detected.")

    if total_invalid > 0:
        issues.append("Invalid telemetry values detected.")

    if location.get("location_available") and location_percentage < 90:
        issues.append("Location coverage is below 90%.")

    if not location.get("location_available"):
        issues.append("Location data is unavailable.")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "rows": rows,
            "columns": len(df.columns)
        },
        "missing_values": missing_values,
        "timestamp_quality": timestamp,
        "telemetry_range_validation": ranges,
        "location_quality": location,
        "quality_checks": checks,
        "issues": issues,
        "overall_status": status
    }

    return report


def save_quality_report(report, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w") as file:
        json.dump(report, file, indent=4)

    print(f"Quality report saved: {output_path}")


def display_quality_report(report):
    print("\nDATA QUALITY REPORT")
    print("=" * 50)

    print("Overall Status:", report["overall_status"])

    print("\nDataset:")
    print(report["dataset"])

    print("\nMissing Values:")
    print(report["missing_values"])

    print("\nTimestamp Quality:")
    print(report["timestamp_quality"])

    print("\nLocation Quality:")
    print(report["location_quality"])

    print("\nIssues:")
    if report["issues"]:
        for issue in report["issues"]:
            print("-", issue)
    else:
        print("No quality issues detected.")