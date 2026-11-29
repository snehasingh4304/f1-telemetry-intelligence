import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Support both the new features directory and older processed datasets.
DATA_DIRECTORIES = [
    PROJECT_ROOT / "data" / "features",
    PROJECT_ROOT / "data" / "processed",
]

REQUIRED_FILES = [
    "session_features.csv",
    "session_lap_summary.csv",
    "session_driver_summary.csv",
    "session_report.json",
]


def discover_sessions():
    """
    Discover dashboard-ready aggregated F1 sessions.

    Deduplicate sessions using their metadata rather than
    their file paths. The features directory has priority
    over the legacy processed directory.
    """

    sessions = []
    discovered_paths = set()
    discovered_identities = set()

    for data_directory in DATA_DIRECTORIES:

        if not data_directory.exists():
            continue

        for report_path in data_directory.rglob("session_report.json"):

            session_dir = report_path.parent
            resolved_path = report_path.resolve()

            if resolved_path in discovered_paths:
                continue

            missing_files = [
                filename
                for filename in REQUIRED_FILES
                if not (session_dir / filename).is_file()
            ]

            if missing_files:
                continue

            try:
                with open(report_path, "r", encoding="utf-8") as file:
                    report = json.load(file)

            except (json.JSONDecodeError, OSError):
                continue

            metadata = report.get("session_metadata", {})
            statistics = report.get("dataset_statistics", {})
            quality = report.get("quality_statistics", {})

            path_parts = session_dir.parts

            year = metadata.get("year")
            country = metadata.get("country")
            session_name = metadata.get("session_name")
            session_key = metadata.get("session_key")

            if year is None:
                year = next(
                    (
                        int(part)
                        for part in path_parts
                        if part.isdigit() and len(part) == 4
                    ),
                    None,
                )

            if country is None:
                country = session_dir.parent.parent.name

            if session_name is None:
                session_name = session_dir.parent.name

            # Deduplicate using session identity.
            identity = (
                int(year) if year is not None else None,
                str(country).strip().lower(),
                str(session_name).strip().lower(),
                int(session_key) if session_key is not None else None,
            )

            if identity in discovered_identities:
                continue

            review_required = quality.get("review_required", 0)
            unknown_status = quality.get("unknown_status", 0)

            quality_status = (
                "PASS"
                if not review_required and not unknown_status
                else "REVIEW_REQUIRED"
            )

            sessions.append({
                "year": int(year) if year is not None else None,
                "country": country,
                "session_name": session_name,
                "session_key": session_key,

                "total_drivers": statistics.get("total_drivers", 0),
                "total_laps": statistics.get("total_laps", 0),
                "total_telemetry_samples": statistics.get(
                    "total_telemetry_samples", 0
                ),

                "quality_status": quality_status,
                "session_dir": session_dir,

                "features_file": session_dir / "session_features.csv",
                "lap_summary_file": session_dir / "session_lap_summary.csv",
                "driver_summary_file": session_dir / "session_driver_summary.csv",
                "report_file": report_path,
            })

            discovered_paths.add(resolved_path)
            discovered_identities.add(identity)

    sessions.sort(
        key=lambda session: (
            session["year"] or 0,
            session["country"] or "",
            session["session_name"] or "",
        ),
        reverse=True,
    )

    return sessions


def get_session_label(session):
    """Generate a readable session label."""

    year = session.get("year", "Unknown")
    country = session.get("country", "Unknown")
    session_name = session.get("session_name", "Unknown")

    return f"{year} {country} - {session_name}"


def load_session_data(session):
    """Load the aggregate datasets for a selected session."""

    features = pd.read_csv(session["features_file"])

    lap_summary = pd.read_csv(
        session["lap_summary_file"]
    )

    driver_summary = pd.read_csv(
        session["driver_summary_file"]
    )

    with open(
        session["report_file"],
        "r",
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    if "date" in features.columns:
        features["date"] = pd.to_datetime(
            features["date"],
            errors="coerce",
            utc=True
        )

    return {
        "features": features,
        "lap_summary": lap_summary,
        "driver_summary": driver_summary,
        "report": report,
    }