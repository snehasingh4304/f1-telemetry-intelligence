from pathlib import Path

import pandas as pd

from src.ingestion.session_loader import get_sessions

from src.ingestion.session_downloader import (
    discover_session_coverage,
    load_manifest,
    save_manifest,
    process_session_bulk,
    PROJECT_ROOT,
)

from src.ingestion.storage import create_slug


# ============================================================
# CONFIGURATION
# ============================================================

REQUIRED_AGGREGATE_FILES = [
    "session_features.csv",
    "session_lap_summary.csv",
    "session_driver_summary.csv",
    "session_report.json",
]


# ============================================================
# SESSION DISCOVERY
# ============================================================

def discover_openf1_sessions(
    year,
    country_name=None,
    session_name=None
):
    """
    Discover F1 sessions dynamically using OpenF1.

    Parameters
    ----------
    year : int
        F1 season.

    country_name : str, optional
        Grand Prix country.

    session_name : str, optional
        Practice, Qualifying, Race, etc.

    Returns
    -------
    pd.DataFrame
        Available sessions.
    """

    sessions = get_sessions(
        year=int(year),
        country_name=country_name,
        session_name=session_name
    )

    return sessions.reset_index(drop=True)


# ============================================================
# SESSION METADATA
# ============================================================

def get_session_metadata(session):
    """
    Normalize OpenF1 session metadata.
    Supports both OpenF1 API records and dashboard session dictionaries.
    """

    if isinstance(session, pd.Series):
        session = session.to_dict()

    country = (
        session.get("country_name")
        or session.get("country")
    )

    if not country:
        raise ValueError(
            "Country information is missing from session metadata."
        )

    return {
        "year": int(session["year"]),
        "country": country,
        "session_name": session["session_name"],
        "session_key": int(session["session_key"]),
    }


# ============================================================
# SESSION DIRECTORY
# ============================================================

def get_aggregate_directory(session):
    """
    Return the aggregate directory for a session.
    """

    metadata = get_session_metadata(session)

    return (
        PROJECT_ROOT
        / "data"
        / "features"
        / str(metadata["year"])
        / create_slug(metadata["country"])
        / create_slug(metadata["session_name"])
        / "session_aggregate"
    )


# ============================================================
# LOCAL SESSION STATUS
# ============================================================

def is_session_processed(session):
    """
    Check whether all required aggregate files exist.
    """

    aggregate_dir = get_aggregate_directory(session)

    return all(
        (aggregate_dir / filename).is_file()
        for filename in REQUIRED_AGGREGATE_FILES
    )


def get_session_status(session):
    """
    Return the processing status of a session.
    """

    if is_session_processed(session):
        return "PROCESSED"

    return "NOT_PROCESSED"


# ============================================================
# MANIFEST MANAGEMENT
# ============================================================

def get_or_create_manifest(session):
    """
    Load an existing manifest or discover session coverage
    and create a new manifest.
    """

    metadata = get_session_metadata(session)

    try:

        manifest = load_manifest(
            year=metadata["year"],
            country=metadata["country"],
            session_name=metadata["session_name"]
        )

        return manifest

    except FileNotFoundError:

        pass

    # Discover drivers and eligible laps.
    manifest = discover_session_coverage(session)

    # Save manifest for future use.
    save_manifest(manifest)

    return manifest


# ============================================================
# DRIVER DISCOVERY
# ============================================================

def get_session_drivers_from_manifest(manifest):
    """
    Return available drivers from a session manifest.
    """

    drivers = []

    for driver in manifest.get("drivers", []):

        if driver.get("discovery_status") != "SUCCESS":
            continue

        if not driver.get("laps"):
            continue

        drivers.append({
            "driver_number": driver["driver_number"],
            "driver_acronym": driver["driver_acronym"],
            "full_name": driver.get("full_name"),
            "team_name": driver.get("team_name"),
            "total_laps": len(driver["laps"]),
        })

    return pd.DataFrame(drivers)


# ============================================================
# DRIVER LAP DISCOVERY
# ============================================================

def get_driver_laps_from_manifest(
    manifest,
    driver_acronym
):
    """
    Return available laps for a selected driver.
    """

    driver = next(
        (
            item
            for item in manifest.get("drivers", [])
            if item["driver_acronym"] == driver_acronym
        ),
        None
    )

    if driver is None:
        raise ValueError(
            f"Driver {driver_acronym} not found."
        )

    laps = []

    for lap in driver.get("laps", []):

        laps.append({
            "lap_number": int(lap["lap_number"]),
            "lap_duration": lap.get("lap_duration"),
            "telemetry_status": lap.get("telemetry_status"),
            "location_status": lap.get("location_status"),
            "preprocessing_status": lap.get(
                "preprocessing_status"
            ),
        })

    return pd.DataFrame(laps)


# ============================================================
# SESSION PROCESSING
# ============================================================

def process_selected_driver(
    session,
    driver_acronym,
    lap_limit=10
):
    """
    Download, enrich, preprocess and aggregate laps
    for one selected driver.

    Parameters
    ----------
    session : pandas.Series or dict
        Selected OpenF1 session.

    driver_acronym : str
        Selected driver.

    lap_limit : int
        Maximum number of laps to process.

    Returns
    -------
    dict
        Processing result.
    """

    if not isinstance(lap_limit, int) or lap_limit < 1:
        raise ValueError(
            "Lap limit must be a positive integer."
        )

    driver_acronym = driver_acronym.upper()

    # --------------------------------------------------------
    # LOAD OR CREATE MANIFEST
    # --------------------------------------------------------

    manifest = get_or_create_manifest(session)

    driver_exists = any(
        driver.get("driver_acronym") == driver_acronym
        and driver.get("discovery_status") == "SUCCESS"
        for driver in manifest.get("drivers", [])
    )

    if not driver_exists:
        raise ValueError(
            f"Driver {driver_acronym} is unavailable "
            "in this session."
        )

    # --------------------------------------------------------
    # PROCESS SELECTED DRIVER
    # --------------------------------------------------------

    manifest = process_session_bulk(
        manifest=manifest,
        limit=lap_limit,
        driver_filter=driver_acronym
    )

    # --------------------------------------------------------
    # CHECK AGGREGATE OUTPUT
    # --------------------------------------------------------

    aggregate_dir = get_aggregate_directory(session)

    missing_files = [
        filename
        for filename in REQUIRED_AGGREGATE_FILES
        if not (aggregate_dir / filename).is_file()
    ]

    if missing_files:

        raise RuntimeError(
            "Session processing did not produce all "
            f"required aggregate files: {missing_files}"
        )

    return {
        "success": True,
        "session_metadata": get_session_metadata(session),
        "driver_acronym": driver_acronym,
        "lap_limit": lap_limit,
        "aggregate_directory": aggregate_dir,
        "manifest": manifest,
    }


# ============================================================
# PROCESSED SESSION DATA
# ============================================================

def load_processed_session(session):
    """
    Return paths to the aggregated session datasets.
    """

    aggregate_dir = get_aggregate_directory(session)

    if not is_session_processed(session):
        raise FileNotFoundError(
            "This session has not been completely processed."
        )

    return {
        "features_file": (
            aggregate_dir / "session_features.csv"
        ),

        "lap_summary_file": (
            aggregate_dir / "session_lap_summary.csv"
        ),

        "driver_summary_file": (
            aggregate_dir / "session_driver_summary.csv"
        ),

        "report_file": (
            aggregate_dir / "session_report.json"
        ),
    }


# ============================================================
# AVAILABLE LOCAL SESSIONS
# ============================================================

def get_available_openf1_years():
    """
    Return years supported by the OpenF1 API.

    OpenF1 historical coverage starts in 2023.
    """

    from datetime import datetime

    current_year = datetime.now().year

    return list(range(2023, current_year + 1))