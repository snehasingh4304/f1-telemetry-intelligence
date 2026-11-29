import requests
import pandas as pd

from datetime import timedelta
from time import sleep

from src.ingestion.session_loader import (
    get_sessions,
    get_session_drivers
)

from src.ingestion.storage import save_telemetry


BASE_URL = "https://api.openf1.org/v1"


# =====================================================
# 1. DRIVER LAP RETRIEVAL
# =====================================================

def get_driver_laps(session_key, driver_number):

    endpoint = f"{BASE_URL}/laps"

    params = {
        "session_key": session_key,
        "driver_number": driver_number
    }

    response = requests.get(
        endpoint,
        params=params,
        timeout=30
    )

    if response.status_code == 404:
        raise ValueError(
            f"Lap data endpoint returned 404 for "
            f"session {session_key}, driver {driver_number}. "
            "Check OpenF1 data availability."
        )

    response.raise_for_status()

    laps = pd.DataFrame(response.json())

    if laps.empty:
        raise ValueError(
            f"No laps found for driver {driver_number}"
        )

    return laps


# =====================================================
# 2. FASTEST LAP
# =====================================================

def get_fastest_lap(session_key, driver_number):

    laps = get_driver_laps(
        session_key,
        driver_number
    )

    valid_laps = laps.dropna(
        subset=["lap_duration", "date_start"]
    )

    if "is_pit_out_lap" in valid_laps.columns:
        valid_laps = valid_laps[
            valid_laps["is_pit_out_lap"] != True
        ]

    if valid_laps.empty:
        raise ValueError("No valid laps found.")

    fastest = valid_laps.loc[
        valid_laps["lap_duration"].idxmin()
    ]

    return fastest


# =====================================================
# 3. LAP SELECTION
# =====================================================

def select_analysis_laps(laps):

    required_columns = [
        "lap_duration",
        "date_start"
    ]

    missing = [
        column
        for column in required_columns
        if column not in laps.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required lap columns: {missing}"
        )

    valid_laps = laps.dropna(
        subset=required_columns
    ).copy()

    if "is_pit_out_lap" in valid_laps.columns:
        valid_laps = valid_laps[
            valid_laps["is_pit_out_lap"] != True
        ]

    valid_laps = valid_laps[
        valid_laps["lap_duration"] > 0
    ]

    return valid_laps.sort_values(
        "lap_number"
    ).reset_index(drop=True)


# =====================================================
# 4. CAR TELEMETRY RETRIEVAL
# =====================================================

def get_car_telemetry(
    session_key,
    driver_number,
    lap
):

    start_time = pd.to_datetime(
        lap["date_start"],
        utc=True
    )

    end_time = start_time + timedelta(
        seconds=float(lap["lap_duration"])
    )

    start_time -= timedelta(seconds=1)
    end_time += timedelta(seconds=1)

    endpoint = f"{BASE_URL}/car_data"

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
                    f"Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                sleep(wait_time)
                continue

            response.raise_for_status()
            break

        else:
            raise RuntimeError(
                "API rate limit persisted after retries."
            )

        all_data.extend(response.json())

        current_time = chunk_end

        sleep(0.2)

    telemetry = pd.DataFrame(all_data)

    if telemetry.empty:
        raise ValueError(
            f"No telemetry found for lap {lap['lap_number']}."
        )

    telemetry["date"] = pd.to_datetime(
        telemetry["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    telemetry = telemetry.dropna(
        subset=["date"]
    )

    telemetry = (
        telemetry
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    return telemetry


# =====================================================
# 5. COMPLETE LAP RETRIEVAL
# =====================================================

def download_selected_lap(
    session_key,
    driver_number,
    lap_number,
    laps=None
):

    if laps is None:
        laps = get_driver_laps(
            session_key,
            driver_number
        )

    valid_laps = select_analysis_laps(laps)

    selected = valid_laps[
        valid_laps["lap_number"] == lap_number
    ]

    if selected.empty:
        raise ValueError(
            f"Lap {lap_number} is not available "
            f"for driver {driver_number}."
        )

    lap = selected.iloc[0]

    telemetry = get_car_telemetry(
        session_key,
        driver_number,
        lap
    )

    return telemetry, lap


# =====================================================
# 6. INTERACTIVE SESSION WORKFLOW
# =====================================================

def main():

    print("\nF1 UNIVERSAL TELEMETRY RETRIEVAL")
    print("=" * 60)

    year = int(input("Enter season year: "))

    country = input(
        "Enter Grand Prix country: "
    ).strip()

    session_name = input(
        "Enter session name: "
    ).strip()

    sessions = get_sessions(
        year=year,
        country_name=country or None,
        session_name=session_name or None
    )

    if sessions.empty:
        print("\nNo matching sessions found.")
        return

    sessions = sessions.reset_index(drop=True)

    print("\nAVAILABLE SESSIONS")
    print("=" * 60)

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

    selected_session = sessions.iloc[session_index]

    session_key = int(
        selected_session["session_key"]
    )

    actual_country = selected_session["country_name"]
    actual_session_name = selected_session["session_name"]

    drivers = get_session_drivers(session_key)

    if drivers.empty:
        print("\nNo drivers found for this session.")
        return

    print("\nAVAILABLE DRIVERS")
    print("=" * 60)

    driver_columns = [
        "driver_number",
        "full_name",
        "name_acronym",
        "team_name"
    ]

    available_columns = [
        column
        for column in driver_columns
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

    driver = selected_driver.iloc[0]

    driver_acronym = driver.get(
        "name_acronym",
        str(driver_number)
    )

    try:
        laps = get_driver_laps(
            session_key,
            driver_number
        )

    except (ValueError, requests.RequestException) as error:
        print(f"\nUnable to retrieve lap data: {error}")
        return

    available_laps = select_analysis_laps(laps)

    if available_laps.empty:
        print("\nNo valid analysis laps found.")
        return

    print(f"\nAVAILABLE LAPS - {driver_acronym}")
    print("=" * 60)

    lap_columns = [
        "lap_number",
        "lap_duration",
        "duration_sector_1",
        "duration_sector_2",
        "duration_sector_3"
    ]

    available_columns = [
        column
        for column in lap_columns
        if column in available_laps.columns
    ]

    print(
        available_laps[available_columns].to_string(index=False)
    )

    lap_number = int(
        input("\nEnter lap number: ")
    )

    try:
        telemetry, lap = download_selected_lap(
            session_key=session_key,
            driver_number=driver_number,
            lap_number=lap_number,
            laps=laps
        )

    except (ValueError, RuntimeError, requests.RequestException) as error:
        print(f"\nTelemetry retrieval failed: {error}")
        return

    print("\nTELEMETRY DOWNLOAD COMPLETE")
    print("=" * 60)

    print("Season:", year)
    print("Grand Prix:", actual_country)
    print("Session:", actual_session_name)
    print("Driver:", driver_acronym)
    print("Lap:", lap_number)
    print("Session Key:", session_key)
    print("Telemetry records:", len(telemetry))

    # Save telemetry automatically

    saved_path = save_telemetry(
        telemetry=telemetry,
        driver_acronym=driver_acronym,
        lap_number=lap_number,
        lap_duration=float(lap["lap_duration"]),
        year=year,
        country=actual_country,
        session_name=actual_session_name,
        session_key=session_key
    )

    print("\nDATA STORAGE COMPLETE")
    print("=" * 60)
    print("Saved file:", saved_path)

    print("\nAvailable columns:")
    print(telemetry.columns.tolist())

    print("\nFirst five records:")
    print(telemetry.head().to_string(index=False))


if __name__ == "__main__":
    main()