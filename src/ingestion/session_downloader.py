from requests import session

from src.preprocessing.universal_preprocessor import process_telemetry
from src.preprocessing.session_aggregator import aggregate_session

import argparse
from html import parser
import json

from pathlib import Path
from datetime import datetime, timezone

#from certifi.__main__ import args

#from certifi.__main__ import args

from src.ingestion.location_loader import enrich_one_lap
import pandas as pd

from src.ingestion.session_loader import (
    get_sessions,
    get_session_drivers,
    get_driver_laps
)

from src.ingestion.telemetry_loader import (
    select_analysis_laps,
    get_car_telemetry
)

from src.ingestion.storage import (
    create_slug,
    save_telemetry
)

#from src.ingestion.storage import create_slug


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"


# ============================================================
# PATH HELPERS
# ============================================================

def get_session_directory(year, country, session_name):

    return (
        RAW_DIR
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
    )


def get_manifest_path(year, country, session_name):

    return (
        get_session_directory(year, country, session_name)
        / "download_manifest.json"
    )


# ============================================================
# JSON CONVERSION
# ============================================================

def make_json_safe(value):

    if pd.isna(value):
        return None

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if hasattr(value, "item"):
        return value.item()

    return value


# ============================================================
# SESSION SELECTION
# ============================================================

def discover_session(year, country=None, session_name=None):

    print("\nDiscovering sessions...")

    sessions = get_sessions(
        year=year,
        country_name=country,
        session_name=session_name
    )

    sessions = sessions.reset_index(drop=True)

    print("\nAVAILABLE SESSIONS")
    print("=" * 75)

    for index, row in sessions.iterrows():

        print(
            f"{index}: "
            f"{row.get('country_name')} | "
            f"{row.get('session_name')} | "
            f"{row.get('date_start')} | "
            f"Session Key: {row.get('session_key')}"
        )

    if sessions.empty:
        raise ValueError("No sessions found.")

    if len(sessions) == 1:

        selected_index = 0

    else:

        selected_index = int(
            input("\nSelect session index: ")
        )

    if selected_index < 0 or selected_index >= len(sessions):

        raise ValueError("Invalid session selection.")

    return sessions.iloc[selected_index]


# ============================================================
# DRIVER AND LAP DISCOVERY
# ============================================================

def discover_session_coverage(session):

    session_key = int(session["session_key"])

    year = int(session["year"])

    country = (
        session.get("country_name")
        or session.get("country")
    )

    if not country:
        raise ValueError(
            "Country information is missing from session metadata."
        )

    session_name = session["session_name"]
    print("\n" + "=" * 75)
    print("SESSION COVERAGE DISCOVERY")
    print("=" * 75)

    print(f"Year: {year}")
    print(f"Country: {country}")
    print(f"Session: {session_name}")
    print(f"Session Key: {session_key}")

    # --------------------------------------------------------
    # DISCOVER DRIVERS
    # --------------------------------------------------------

    drivers = get_session_drivers(session_key)

    if drivers.empty:
        raise ValueError("No drivers discovered.")

    drivers = drivers.drop_duplicates(
        subset=["driver_number"]
    ).reset_index(drop=True)

    print(f"\nDrivers discovered: {len(drivers)}")

    manifest_drivers = []

    total_eligible_laps = 0

    # --------------------------------------------------------
    # DISCOVER LAPS FOR EACH DRIVER
    # --------------------------------------------------------

    for _, driver in drivers.iterrows():

        driver_number = int(driver["driver_number"])

        driver_acronym = str(
            driver["name_acronym"]
        ).strip()

        full_name = driver.get("full_name")

        team_name = driver.get("team_name")

        print("\n" + "-" * 60)

        print(
            f"Discovering laps: "
            f"{driver_acronym} "
            f"(#{driver_number})"
        )

        try:

            laps = get_driver_laps(
                session_key=session_key,
                driver_number=driver_number
            )

            eligible_laps = select_analysis_laps(laps)

            lap_records = []

            for _, lap in eligible_laps.iterrows():

                lap_number = int(lap["lap_number"])

                lap_records.append({

                    "lap_number": lap_number,

                    "lap_duration": make_json_safe(
                        lap["lap_duration"]
                    ),

                    "date_start": make_json_safe(
                        lap["date_start"]
                    ),

                    "telemetry_status": "PENDING",

                    "location_status": "PENDING",

                    "preprocessing_status": "PENDING",

                    "error": None
                })

            total_eligible_laps += len(lap_records)

            print(
                f"Eligible laps discovered: "
                f"{len(lap_records)}"
            )

            manifest_drivers.append({

                "driver_number": driver_number,

                "driver_acronym": driver_acronym,

                "full_name": make_json_safe(full_name),

                "team_name": make_json_safe(team_name),

                "discovery_status": "SUCCESS",

                "total_eligible_laps": len(lap_records),

                "laps": lap_records
            })

        except Exception as error:

            print(
                f"Lap discovery failed for "
                f"{driver_acronym}: {error}"
            )

            manifest_drivers.append({

                "driver_number": driver_number,

                "driver_acronym": driver_acronym,

                "full_name": make_json_safe(full_name),

                "team_name": make_json_safe(team_name),

                "discovery_status": "FAILED",

                "total_eligible_laps": 0,

                "laps": [],

                "error": str(error)
            })

    # --------------------------------------------------------
    # BUILD MANIFEST
    # --------------------------------------------------------

    successful_drivers = sum(
        driver["discovery_status"] == "SUCCESS"
        for driver in manifest_drivers
    )

    manifest = {

        "manifest_version": 1,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "session_metadata": {

            "year": year,

            "country": country,

            "session_name": session_name,

            "session_key": session_key,

            "date_start": make_json_safe(
                session.get("date_start")
            )
        },

        "discovery_statistics": {

            "total_drivers_discovered": len(manifest_drivers),

            "successful_driver_discoveries": successful_drivers,

            "failed_driver_discoveries": (
                len(manifest_drivers) - successful_drivers
            ),

            "total_eligible_laps": total_eligible_laps
        },

        "drivers": manifest_drivers
    }

    return manifest

# ============================================================
# LOAD EXISTING MANIFEST
# ============================================================

def load_manifest(year, country, session_name):

    manifest_path = get_manifest_path(
        year,
        country,
        session_name
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}\n"
            "Run session discovery first."
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    print("\nExisting manifest loaded:")
    print(manifest_path)

    return manifest
# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(manifest):

    metadata = manifest["session_metadata"]

    manifest_path = get_manifest_path(
        metadata["year"],
        metadata["country"],
        metadata["session_name"]
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nManifest saved:")
    print(manifest_path)

    return manifest_path

# ============================================================
# PILOT TELEMETRY DOWNLOAD
# ============================================================

def download_pilot_lap(
    manifest,
    driver_acronym="VER",
    lap_number=2
):

    metadata = manifest["session_metadata"]

    session_key = int(metadata["session_key"])

    year = int(metadata["year"])

    country = metadata["country"]

    session_name = metadata["session_name"]

    # --------------------------------------------------------
    # FIND DRIVER
    # --------------------------------------------------------

    driver = next(
        (
            item
            for item in manifest["drivers"]
            if item["driver_acronym"] == driver_acronym
        ),
        None
    )

    if driver is None:
        raise ValueError(
            f"Driver {driver_acronym} not found in manifest."
        )

    driver_number = int(driver["driver_number"])

    # --------------------------------------------------------
    # FIND LAP
    # --------------------------------------------------------

    lap_record = next(
        (
            item
            for item in driver["laps"]
            if int(item["lap_number"]) == int(lap_number)
        ),
        None
    )

    if lap_record is None:
        raise ValueError(
            f"Lap {lap_number} not found for {driver_acronym}."
        )

    print("\n" + "=" * 75)
    print("PILOT TELEMETRY DOWNLOAD")
    print("=" * 75)

    print(f"Session: {country} {session_name} {year}")
    print(f"Session key: {session_key}")
    print(f"Driver: {driver_acronym} (#{driver_number})")
    print(f"Lap: {lap_number}")
    print(f"Lap duration: {lap_record['lap_duration']} seconds")

    # --------------------------------------------------------
    # UPDATE STATUS BEFORE DOWNLOAD
    # --------------------------------------------------------

    lap_record["telemetry_status"] = "DOWNLOADING"
    lap_record["error"] = None

    manifest["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    save_manifest(manifest)

    try:

        # ----------------------------------------------------
        # DOWNLOAD TELEMETRY
        # ----------------------------------------------------

        print("\nDownloading car telemetry...")

        lap = pd.Series(lap_record)

        telemetry = get_car_telemetry(
            session_key=session_key,
            driver_number=driver_number,
            lap=lap
        )

        if telemetry.empty:
            raise ValueError(
                "Downloaded telemetry is empty."
            )

        print(
            f"\nTelemetry samples retrieved: {len(telemetry)}"
        )

        # ----------------------------------------------------
        # SAVE RAW TELEMETRY
        # ----------------------------------------------------

        file_path = save_telemetry(
            telemetry=telemetry,
            driver_acronym=driver_acronym,
            lap_number=lap_number,
            lap_duration=lap_record["lap_duration"],
            year=year,
            country=country,
            session_name=session_name,
            session_key=session_key,
            overwrite=False
        )

        # ----------------------------------------------------
        # VERIFY SAVED FILE
        # ----------------------------------------------------

        saved_data = pd.read_csv(file_path)

        if saved_data.empty:
            raise ValueError(
                "Saved telemetry CSV is empty."
            )

        # ----------------------------------------------------
        # UPDATE MANIFEST
        # ----------------------------------------------------

        lap_record["telemetry_status"] = "DOWNLOADED"

        lap_record["telemetry_samples"] = int(
            len(saved_data)
        )

        lap_record["telemetry_file"] = str(
            file_path
        )

        lap_record["error"] = None

        print("\nPilot download successful.")
        print(f"Verified samples: {len(saved_data)}")
        print(f"Saved file: {file_path}")

    except Exception as error:

        lap_record["telemetry_status"] = "FAILED"

        lap_record["error"] = str(error)

        print("\nPilot download failed:")
        print(error)

        raise

    finally:

        manifest["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        save_manifest(manifest)

    return manifest

# ============================================================
# PILOT LOCATION ENRICHMENT
# ============================================================

def enrich_pilot_lap(
    manifest,
    driver_acronym="VER",
    lap_number=2
):

    metadata = manifest["session_metadata"]

    year = int(metadata["year"])
    country = metadata["country"]
    session_name = metadata["session_name"]
    session_key = int(metadata["session_key"])

    # Find driver
    driver = next(
        (
            item for item in manifest["drivers"]
            if item["driver_acronym"] == driver_acronym
        ),
        None
    )

    if driver is None:
        raise ValueError(f"Driver {driver_acronym} not found.")

    driver_number = int(driver["driver_number"])

    # Find lap
    lap_record = next(
        (
            item for item in driver["laps"]
            if int(item["lap_number"]) == int(lap_number)
        ),
        None
    )

    if lap_record is None:
        raise ValueError(f"Lap {lap_number} not found.")

    # Build paths
    raw_file = (
        RAW_DIR
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
        / create_slug(driver_acronym)
        / f"lap_{lap_number:02d}.csv"
    )

    output_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
        / create_slug(driver_acronym)
        / f"lap_{lap_number:02d}_with_location.csv"
    )

    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw telemetry not found: {raw_file}"
        )

    print("\nStarting location enrichment...")
    print(f"Driver: {driver_acronym}")
    print(f"Lap: {lap_number}")

    lap_record["location_status"] = "ENRICHING"
    lap_record["error"] = None

    manifest["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    save_manifest(manifest)

    try:

        result = enrich_one_lap(
            file_path=raw_file,
            session_key=session_key,
            driver_number=driver_number,
            output_path=output_file
        )

        # Update manifest
        lap_record["location_status"] = "ENRICHED"

        lap_record["location_match_percentage"] = round(
            float(result["match_percentage"]), 2
        )

        lap_record["matched_locations"] = int(
            result["matched_locations"]
        )

        lap_record["mean_abs_location_offset_ms"] = round(
            float(result["mean_abs_offset_ms"]), 2
        )

        lap_record["enriched_file"] = str(
            output_file.relative_to(PROJECT_ROOT)
        )

        lap_record["error"] = None

        print("\nLocation enrichment successful.")

    except Exception as error:

        lap_record["location_status"] = "FAILED"
        lap_record["error"] = str(error)

        print("\nLocation enrichment failed:", error)

        raise

    finally:

        manifest["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        save_manifest(manifest)

    return manifest
def preprocess_lap(
    enriched_file,
    year,
    country,
    session_name,
    driver_acronym
):
    features_dir = (
        PROJECT_ROOT
        / "data"
        / "features"
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
        / create_slug(driver_acronym)
    )

    features_dir.mkdir(parents=True, exist_ok=True)

    result = process_telemetry(
        enriched_file,
        features_dir
    )

    return result
# ============================================================
# BULK SESSION PROCESSOR
# ============================================================

def process_session_bulk(manifest, limit=None, driver_filter=None):

    metadata = manifest["session_metadata"]

    year = int(metadata["year"])
    country = metadata["country"]
    session_name = metadata["session_name"]

    print("\n" + "=" * 75)
    print("BULK SESSION PROCESSING")
    print("=" * 75)

    print(f"Session: {country} {session_name} {year}")
    print(f"Driver filter: {driver_filter or 'ALL'}")
    print(f"Lap limit: {limit or 'ALL'}")

    processed_count = 0
    successful_count = 0
    failed_count = 0
    skipped_count = 0

    # --------------------------------------------------------
    # ITERATE THROUGH DRIVERS
    # --------------------------------------------------------

    for driver in manifest["drivers"]:

        driver_acronym = driver["driver_acronym"]

        if driver_filter and driver_acronym != driver_filter:
            continue

        if driver["discovery_status"] != "SUCCESS":
            continue

        driver_number = int(driver["driver_number"])

        print("\n" + "-" * 65)
        print(f"DRIVER: {driver_acronym}")
        print("-" * 65)

        for lap_record in driver["laps"]:

            if limit is not None and processed_count >= limit:
                break

            lap_number = int(lap_record["lap_number"])

            processed_count += 1

            raw_file = (
                RAW_DIR
                / str(year)
                / create_slug(country)
                / create_slug(session_name)
                / create_slug(driver_acronym)
                / f"lap_{lap_number:02d}.csv"
            )

            enriched_file = (
                PROJECT_ROOT
                / "data"
                / "processed"
                / str(year)
                / create_slug(country)
                / create_slug(session_name)
                / create_slug(driver_acronym)
                / f"lap_{lap_number:02d}_with_location.csv"
            )

            print(
                f"\n[{processed_count}] "
                f"{driver_acronym} Lap {lap_number}"
            )

            lap_failed = False

            # ------------------------------------------------
            # 1. TELEMETRY DOWNLOAD / VALIDATION
            # ------------------------------------------------

            try:

                telemetry_exists = False

                if raw_file.exists():

                    existing_data = pd.read_csv(raw_file)

                    if not existing_data.empty:
                        telemetry_exists = True

                if telemetry_exists:

                    lap_record["telemetry_status"] = "DOWNLOADED"

                    lap_record["telemetry_samples"] = int(
                        len(existing_data)
                    )

                    lap_record["telemetry_file"] = str(
                        raw_file.relative_to(PROJECT_ROOT)
                    )

                    print(
                        f"Telemetry already available: "
                        f"{len(existing_data)} samples"
                    )

                else:

                    print("Downloading telemetry...")

                    download_pilot_lap(
                        manifest=manifest,
                        driver_acronym=driver_acronym,
                        lap_number=lap_number
                    )

                # --------------------------------------------
                # 2. LOCATION ENRICHMENT
                # --------------------------------------------

                if (
                    lap_record.get("location_status") == "ENRICHED"
                    and enriched_file.exists()
                ):

                    print("Location enrichment already completed.")

                    skipped_count += 1

                elif raw_file.exists():

                    print("Starting location enrichment...")

                    enrich_pilot_lap(
                        manifest=manifest,
                        driver_acronym=driver_acronym,
                        lap_number=lap_number
                    )

                else:

                    raise FileNotFoundError(
                        f"Telemetry unavailable: {raw_file}"
                    )

                if (
                    lap_record.get("telemetry_status") == "DOWNLOADED"
                    and lap_record.get("location_status") == "ENRICHED"
                ):

                    features_file = (
                        PROJECT_ROOT
                        / "data"
                        / "features"
                        / str(year)
                        / create_slug(country)
                        / create_slug(session_name)
                        / create_slug(driver_acronym)
                        / f"lap_{lap_number:02d}_with_location_features.csv"
                    )

                    summary_file = features_file.with_name(
                        features_file.stem.replace(
                            "_features",
                            "_lap_summary"
                        ) + ".csv"
                    )

                    quality_file = features_file.with_name(
                        features_file.stem.replace(
                            "_features",
                            "_quality"
                        ) + ".json"
                    )

                    if (
                        features_file.exists()
                        and summary_file.exists()
                        and quality_file.exists()
                    ):
                        print("Features already available. Skipping preprocessing.")

                        lap_record["preprocessing_status"] = "PROCESSED"

                        lap_record["features_file"] = str(
                            features_file.relative_to(PROJECT_ROOT)
                        )

                        lap_record["lap_summary_file"] = str(
                            summary_file.relative_to(PROJECT_ROOT)
                        )

                        lap_record["quality_file"] = str(
                            quality_file.relative_to(PROJECT_ROOT)
                        )

                    else:
                        print("Starting feature engineering...")

                        result = preprocess_lap(
                            enriched_file=enriched_file,
                            year=year,
                            country=country,
                            session_name=session_name,
                            driver_acronym=driver_acronym
                        )

                        lap_record["preprocessing_status"] = "PROCESSED"
                        lap_record["features_file"] = result["features_file"]
                        lap_record["lap_summary_file"] = result["summary_file"]
                        lap_record["quality_file"] = result["quality_file"]


                    successful_count += 1

            except Exception as error:

                lap_failed = True
                failed_count += 1

                lap_record["error"] = str(error)

                print(
                    f"FAILED: {driver_acronym} "
                    f"Lap {lap_number}: {error}"
                )

            finally:

                manifest["updated_at"] = datetime.now(
                    timezone.utc
                ).isoformat()

                save_manifest(manifest)

            if lap_failed:
                print("Moving to the next lap...")

        if limit is not None and processed_count >= limit:
            break
    # --------------------------------------------------------
    # SESSION AGGREGATION
    # --------------------------------------------------------

    features_root = (
        PROJECT_ROOT
        / "data"
        / "features"
        / str(year)
        / create_slug(country)
        / create_slug(session_name)
    )

    aggregate_output = features_root / "session_aggregate"

    if list(features_root.rglob("*_features.csv")):

        print("\nAggregating session datasets...")

        aggregate_session(
            input_dir=features_root,
            output_dir=aggregate_output,
            session_metadata={
                "year": year,
                "country": country,
                "session_name": session_name,
                "session_key": metadata.get("session_key")
            }
        )        
    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("BULK PROCESSING SUMMARY")
    print("=" * 75)

    print("Laps examined:", processed_count)
    print("Successfully completed:", successful_count)
    print("Failed:", failed_count)
    print("Already enriched:", skipped_count)

    print("\nManifest updated successfully.")

    return manifest

# ============================================================
# SUMMARY
# ============================================================

def print_discovery_summary(manifest):

    stats = manifest["discovery_statistics"]

    print("\n" + "=" * 75)
    print("SESSION DISCOVERY SUMMARY")
    print("=" * 75)

    print(
        "Drivers discovered:",
        stats["total_drivers_discovered"]
    )

    print(
        "Successful driver discoveries:",
        stats["successful_driver_discoveries"]
    )

    print(
        "Failed driver discoveries:",
        stats["failed_driver_discoveries"]
    )

    print(
        "Total eligible laps:",
        stats["total_eligible_laps"]
    )

    print("\nLAPS PER DRIVER")
    print("-" * 60)

    for driver in manifest["drivers"]:

        print(
            f"{driver['driver_acronym']:>5} | "
            f"{driver['total_eligible_laps']:>3} laps | "
            f"{driver['discovery_status']}"
        )


# ============================================================
# MAIN
# ============================================================

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="F1 full-session telemetry downloader"
    )

    parser.add_argument(
        "--year",
        type=int,
        required=True
    )

    parser.add_argument(
        "--country",
        type=str,
        required=True
    )

    parser.add_argument(
        "--session",
        type=str,
        required=True
    )

    parser.add_argument(
        "--download-pilot",
        action="store_true",
        help="Download one selected driver lap for testing."
    )
    parser.add_argument(
        "--enrich-pilot",
        action="store_true",
        help="Enrich one downloaded lap with location data."
    )
    parser.add_argument(
        "--download-all",
        action="store_true",
        help="Download and enrich multiple laps from the session."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of laps to process."
    )

    parser.add_argument(
        "--bulk-driver",
        type=str,
        default=None,
        help="Restrict bulk processing to one driver."
    )

    parser.add_argument(
        "--driver",
        type=str,
        default="VER"
    )

    parser.add_argument(
        "--lap",
        type=int,
        default=2
    )

    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero.")

    if sum([
        args.download_pilot,
        args.enrich_pilot,
        args.download_all
    ]) > 1:
        parser.error(
            "Choose only one of --download-pilot, "
            "--enrich-pilot, or --download-all."
        )

    if args.download_pilot:
        manifest = load_manifest(
            year=args.year,
            country=args.country,
            session_name=args.session
        )

        download_pilot_lap(
            manifest=manifest,
            driver_acronym=args.driver.upper(),
            lap_number=args.lap
        )

    elif args.enrich_pilot:

        manifest = load_manifest(
            year=args.year,
            country=args.country,
            session_name=args.session
        )

        enrich_pilot_lap(
            manifest=manifest,
            driver_acronym=args.driver.upper(),
            lap_number=args.lap
        )
    elif args.download_all:

        manifest = load_manifest(
            year=args.year,
            country=args.country,
            session_name=args.session
        )

        process_session_bulk(
            manifest=manifest,
            limit=args.limit,
            driver_filter=(
                args.bulk_driver.upper()
                if args.bulk_driver
                else None
            )
        )

    else:

        session = discover_session(
            year=args.year,
            country=args.country,
            session_name=args.session
        )

        

        manifest = discover_session_coverage(session)

        save_manifest(manifest)

        print_discovery_summary(manifest)


if __name__ == "__main__":
    main()