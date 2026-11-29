from pathlib import Path
import pandas as pd
import json

from src.ingestion.location_loader import enrich_one_lap
from src.ingestion.storage import create_slug


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent

YEAR = 2024
COUNTRY = "Bahrain"
SESSION_NAME = "Qualifying"

SESSION_KEY = 9468

DRIVER = "VER"
DRIVER_NUMBER = 1

LAP_NUMBER = 2


# =====================================================
# FILE PATHS
# =====================================================

raw_file = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / str(YEAR)
    / create_slug(COUNTRY)
    / create_slug(SESSION_NAME)
    / create_slug(DRIVER)
    / f"lap_{LAP_NUMBER:02d}.csv"
)

output_file = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / str(YEAR)
    / create_slug(COUNTRY)
    / create_slug(SESSION_NAME)
    / create_slug(DRIVER)
    / f"lap_{LAP_NUMBER:02d}_with_location.csv"
)


# =====================================================
# VALIDATE RAW FILE
# =====================================================

if not raw_file.exists():
    raise FileNotFoundError(
        f"Raw telemetry not found: {raw_file}"
    )

print("\nRaw telemetry file:", raw_file)

raw_data = pd.read_csv(raw_file)

print("Raw telemetry samples:", len(raw_data))


# =====================================================
# LOCATION ENRICHMENT
# =====================================================

result = enrich_one_lap(
    file_path=raw_file,
    session_key=SESSION_KEY,
    driver_number=DRIVER_NUMBER,
    output_path=output_file
)


# =====================================================
# VALIDATE OUTPUT
# =====================================================

enriched = pd.read_csv(output_file)

required_columns = [
    "date",
    "speed",
    "throttle",
    "brake",
    "rpm",
    "n_gear",
    "x",
    "y",
    "z",
    "distance_proxy",
    "track_progress_pct",
    "location_time_offset_ms"
]

missing_columns = [
    column
    for column in required_columns
    if column not in enriched.columns
]

if missing_columns:
    raise ValueError(
        f"Missing enriched columns: {missing_columns}"
    )

matched = enriched["x"].notna().sum()

print("\n" + "=" * 60)
print("LOCATION ENRICHMENT VALIDATION")
print("=" * 60)

print("Raw samples:", len(raw_data))
print("Enriched samples:", len(enriched))
print("Matched locations:", matched)

print(
    "Location match percentage:",
    round(matched / len(enriched) * 100, 2),
    "%"
)

print(
    "Unique track progress values:",
    enriched["track_progress_pct"].nunique()
)

print(
    "Final track progress:",
    enriched["track_progress_pct"].iloc[-1]
)

print("\nRequired columns:")
print(required_columns)

print("\nEnriched file:")
print(output_file)

print("\nRESULT: LOCATION ENRICHMENT COMPLETED")