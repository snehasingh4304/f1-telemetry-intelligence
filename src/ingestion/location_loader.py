import requests
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import timedelta
from time import sleep

from src.ingestion.session_loader import (
    get_sessions,
    get_session_drivers
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://api.openf1.org/v1"

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

LOCATION_TOLERANCE_MS = 500


# ============================================================
# 1. LOCATION DATA RETRIEVAL
# ============================================================

def get_location_data(
    session_key,
    driver_number,
    start_time,
    end_time
):

    endpoint = f"{BASE_URL}/location"

    all_data = []

    current_time = start_time

    while current_time < end_time:

        chunk_end = min(
            current_time + timedelta(seconds=30),
            end_time
        )

        params = {
            "session_key": session_key,
            "driver_number": driver_number,
            "date>": current_time.isoformat(),
            "date<": chunk_end.isoformat()
        }

        max_retries = 6

        for attempt in range(max_retries):

            response = requests.get(
                endpoint,
                params=params,
                timeout=60
            )

            if response.status_code == 429:

                wait_time = min(
                    30 * (2 ** attempt),
                    300
                )

                print(
                    f"Location API rate limit. "
                    f"Waiting {wait_time} seconds..."
                )

                sleep(wait_time)
                continue

            response.raise_for_status()
            break

        else:

            raise RuntimeError(
                "Location API rate limit persisted."
            )

        all_data.extend(response.json())

        current_time = chunk_end

        sleep(0.2)

    location = pd.DataFrame(all_data)

    if location.empty:

        raise ValueError(
            f"No location data found for driver {driver_number}"
        )

    required_columns = [
        "date",
        "x",
        "y",
        "z"
    ]

    missing = [
        column
        for column in required_columns
        if column not in location.columns
    ]

    if missing:
        raise ValueError(
            f"Location data missing columns: {missing}"
        )

    location["date"] = pd.to_datetime(
        location["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    location = location.dropna(
        subset=["date", "x", "y", "z"]
    )

    location = (
        location
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    return location


# ============================================================
# 2. LOCATION MATCHING
# ============================================================

def match_location_to_telemetry(
    telemetry,
    location
):

    telemetry = telemetry.copy()

    telemetry["date"] = pd.to_datetime(
        telemetry["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    telemetry = (
        telemetry
        .dropna(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    location = location.copy()

    location = (
        location
        .sort_values("date")
        .rename(columns={"date": "location_date"})
    )

    enriched = pd.merge_asof(
        telemetry,
        location[
            [
                "location_date",
                "x",
                "y",
                "z"
            ]
        ],
        left_on="date",
        right_on="location_date",
        direction="nearest",
        tolerance=pd.Timedelta(
            LOCATION_TOLERANCE_MS,
            unit="ms"
        )
    )

    enriched["location_time_offset_ms"] = (
        enriched["location_date"]
        - enriched["date"]
    ).dt.total_seconds() * 1000

    return enriched


# ============================================================
# 3. TRACK PROGRESS CALCULATION
# ============================================================

def calculate_track_progress(df):

    df = df.copy()

    valid_mask = df[
        ["x", "y", "z"]
    ].notna().all(axis=1)

    matched = df.loc[
        valid_mask,
        ["x", "y", "z"]
    ].copy()

    if len(matched) < 2:

        raise ValueError(
            "Insufficient matched coordinates "
            "to calculate track progress."
        )

    dx = matched["x"].diff()
    dy = matched["y"].diff()

    distance_increment = np.sqrt(
        dx ** 2 + dy ** 2
    ).fillna(0)

    distance_proxy = distance_increment.cumsum()

    total_distance = distance_proxy.iloc[-1]

    if pd.isna(total_distance) or total_distance <= 0:

        raise ValueError(
            "Unable to calculate track progress."
        )

    track_progress = (
        distance_proxy / total_distance
    ) * 100

    df["distance_increment"] = np.nan
    df["distance_proxy"] = np.nan
    df["track_progress_pct"] = np.nan

    df.loc[
        valid_mask,
        "distance_increment"
    ] = distance_increment.values

    df.loc[
        valid_mask,
        "distance_proxy"
    ] = distance_proxy.values

    df.loc[
        valid_mask,
        "track_progress_pct"
    ] = track_progress.values

    # Interpolate progress between matched observations.
    df["distance_proxy"] = (
        df["distance_proxy"].interpolate()
    )

    df["track_progress_pct"] = (
        df["track_progress_pct"].interpolate()
    )

    return df


# ============================================================
# 4. ENRICH ONE TELEMETRY FILE
# ============================================================

def enrich_one_lap(
    file_path,
    session_key,
    driver_number,
    output_path
):

    telemetry = pd.read_csv(file_path)

    if telemetry.empty:

        raise ValueError(
            f"Empty telemetry file: {file_path}"
        )

    telemetry["date"] = pd.to_datetime(
        telemetry["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    telemetry = (
        telemetry
        .dropna(subset=["date"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    if telemetry.empty:
        raise ValueError(
            "Telemetry contains no valid timestamps."
        )

    start_time = (
        telemetry["date"].min()
        - timedelta(seconds=1)
    )

    end_time = (
        telemetry["date"].max()
        + timedelta(seconds=1)
    )

    print(
        f"\nRetrieving location data: "
        f"{file_path.name}"
    )

    location = get_location_data(
        session_key=session_key,
        driver_number=driver_number,
        start_time=start_time,
        end_time=end_time
    )

    enriched = match_location_to_telemetry(
        telemetry,
        location
    )

    matched_count = enriched["x"].notna().sum()

    total_count = len(enriched)

    match_percentage = (
        matched_count / total_count
    ) * 100

    print(
        f"Location matches: "
        f"{matched_count}/{total_count} "
        f"({match_percentage:.2f}%)"
    )

    if matched_count < 2:

        raise ValueError(
            f"Insufficient location matches: "
            f"{file_path.name}"
        )

    enriched = calculate_track_progress(
        enriched
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    enriched.to_csv(
        output_path,
        index=False
    )

    print(f"Saved: {output_path}")

    mean_offset = (
        enriched["location_time_offset_ms"]
        .abs()
        .mean()
    )

    print(
        "Mean absolute location offset (ms):",
        round(mean_offset, 2)
    )

    return {
        "lap_file": file_path.name,
        "telemetry_samples": total_count,
        "matched_locations": int(matched_count),
        "match_percentage": match_percentage,
        "mean_abs_offset_ms": mean_offset,
        "output_path": str(output_path)
    }


# ============================================================
# 5. MULTI-LAP LOCATION ENRICHMENT
# ============================================================

def enrich_driver_laps(
    year,
    country,
    session_name,
    session_key,
    driver_acronym,
    driver_number
):

    print("\n" + "=" * 65)

    print(
        f"LOCATION ENRICHMENT: {driver_acronym}"
    )

    print("=" * 65)

    raw_driver_dir = (
        RAW_DIR
        / str(year)
        / country.lower().replace(" ", "_")
        / session_name.lower().replace(" ", "_")
        / driver_acronym.lower()
    )

    output_driver_dir = (
        PROCESSED_DIR
        / str(year)
        / country.lower().replace(" ", "_")
        / session_name.lower().replace(" ", "_")
        / driver_acronym.lower()
    )

    lap_files = sorted(
        raw_driver_dir.glob("lap_*.csv")
    )

    if not lap_files:

        raise FileNotFoundError(
            f"No telemetry files found in {raw_driver_dir}"
        )

    results = []

    for file_path in lap_files:

        lap_number = int(
            file_path.stem.split("_")[1]
        )

        print(
            f"\nProcessing {driver_acronym} "
            f"Lap {lap_number}"
        )

        output_path = (
            output_driver_dir
            / f"lap_{lap_number:02d}_with_location.csv"
        )

        try:

            result = enrich_one_lap(
                file_path=file_path,
                session_key=session_key,
                driver_number=driver_number,
                output_path=output_path
            )

            result["driver"] = driver_acronym
            result["lap_number"] = lap_number

            results.append(result)

        except Exception as error:

            print(
                f"Failed to enrich Lap {lap_number}: {error}"
            )

    return results


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("F1 UNIVERSAL LOCATION ENRICHMENT")

    print("=" * 65)

    year = int(
        input("Enter season year: ")
    )

    country = input(
        "Enter Grand Prix country: "
    ).strip()

    session_name = input(
        "Enter session name: "
    ).strip()

    sessions = get_sessions(
        year=year,
        country_name=country,
        session_name=session_name
    )

    if sessions.empty:
        print("\nNo matching sessions found.")
        return

    sessions = sessions.reset_index(drop=True)

    print("\nAVAILABLE SESSIONS")
    print("=" * 65)

    for index, row in sessions.iterrows():

        print(
            f"{index}: "
            f"{row.get('country_name')} | "
            f"{row.get('session_name')} | "
            f"{row.get('date_start')} | "
            f"Session Key: {row.get('session_key')}"
        )

    session_index = int(
        input("\nSelect session index: ")
    )

    if session_index < 0 or session_index >= len(sessions):
        print("Invalid session selection.")
        return

    session = sessions.iloc[session_index]

    session_key = int(
        session["session_key"]
    )

    actual_country = session["country_name"]
    actual_session_name = session["session_name"]

    drivers = get_session_drivers(
        session_key
    )

    if drivers.empty:
        print("\nNo drivers found.")
        return

    print("\nAVAILABLE DRIVERS")
    print("=" * 65)

    columns = [
        "driver_number",
        "full_name",
        "name_acronym",
        "team_name"
    ]

    available_columns = [
        column
        for column in columns
        if column in drivers.columns
    ]

    print(
        drivers[available_columns].to_string(index=False)
    )

    driver_number = int(
        input("\nEnter driver number: ")
    )

    selected_driver = drivers[
        drivers["driver_number"] == driver_number
    ]

    if selected_driver.empty:
        print("Invalid driver selection.")
        return

    driver_acronym = selected_driver.iloc[0][
        "name_acronym"
    ]

    results = enrich_driver_laps(
        year=year,
        country=actual_country,
        session_name=actual_session_name,
        session_key=session_key,
        driver_acronym=driver_acronym,
        driver_number=driver_number
    )

    if not results:
        print("\nNo laps were successfully enriched.")
        return

    diagnostics = pd.DataFrame(results)

    diagnostics_dir = (
        PROCESSED_DIR
        / str(year)
        / actual_country.lower().replace(" ", "_")
        / actual_session_name.lower().replace(" ", "_")
        / "diagnostics"
    )

    diagnostics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    diagnostics_path = (
        diagnostics_dir
        / f"{driver_acronym.lower()}_location_summary.csv"
    )

    diagnostics.to_csv(
        diagnostics_path,
        index=False
    )

    print("\n" + "=" * 65)

    print("LOCATION ENRICHMENT COMPLETED")

    print("=" * 65)

    print(
        diagnostics[
            [
                "driver",
                "lap_number",
                "telemetry_samples",
                "matched_locations",
                "match_percentage",
                "mean_abs_offset_ms"
            ]
        ].to_string(index=False)
    )

    print("\nDiagnostics saved:")
    print(diagnostics_path)


if __name__ == "__main__":
    main()