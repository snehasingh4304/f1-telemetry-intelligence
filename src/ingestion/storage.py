from pathlib import Path
from datetime import datetime, timezone
import json
import re


BASE_DIR = Path("data/raw")


def create_slug(value):
    """Convert a name into a filesystem-friendly slug."""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def get_storage_path(
    year,
    country,
    session_name,
    driver_acronym,
    lap_number
):
    """Build a dynamic storage path for a telemetry lap."""

    output_dir = (
        BASE_DIR
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
        / create_slug(driver_acronym)
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = output_dir / f"lap_{int(lap_number):02d}.csv"

    return file_path


def save_telemetry(
    telemetry,
    driver_acronym,
    lap_number,
    lap_duration,
    year=None,
    country=None,
    session_name=None,
    session_key=None,
    overwrite=False
):
    """
    Save telemetry and its metadata.

    Dynamic storage requires year, country and session_name.
    """

    if year is None or country is None or session_name is None:
        raise ValueError(
            "Dynamic storage requires year, country and session_name."
        )

    if telemetry is None or telemetry.empty:
        raise ValueError("Cannot save empty telemetry data.")

    file_path = get_storage_path(
        year,
        country,
        session_name,
        driver_acronym,
        lap_number
    )

    metadata_path = file_path.with_name(
        f"{file_path.stem}_metadata.json"
    )

    if file_path.exists() and not overwrite:
        print(f"Already exists. Skipping: {file_path}")
        return file_path

    telemetry = telemetry.copy()

    telemetry["driver_acronym"] = driver_acronym
    telemetry["lap_number"] = int(lap_number)
    telemetry["lap_duration"] = lap_duration

    telemetry.to_csv(
        file_path,
        index=False
    )

    metadata = {
        "season_year": int(year),
        "country": country,
        "session_name": session_name,
        "session_key": session_key,
        "driver_acronym": driver_acronym,
        "lap_number": int(lap_number),
        "lap_duration": float(lap_duration),
        "sample_count": int(len(telemetry)),
        "columns": list(telemetry.columns),
        "retrieved_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    print(f"Telemetry saved: {file_path}")
    print(f"Metadata saved: {metadata_path}")

    return file_path


def save_multi_lap_telemetry(
    telemetry,
    driver_acronym,
    lap_number,
    lap_duration,
    year=None,
    country=None,
    session_name=None,
    session_key=None,
    overwrite=False
):
    """
    Save an individual lap from a multi-lap retrieval.

    Uses the same dynamic directory structure.
    """

    return save_telemetry(
        telemetry=telemetry,
        driver_acronym=driver_acronym,
        lap_number=lap_number,
        lap_duration=lap_duration,
        year=year,
        country=country,
        session_name=session_name,
        session_key=session_key,
        overwrite=overwrite
    )