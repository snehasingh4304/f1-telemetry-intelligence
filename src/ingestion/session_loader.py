import requests
import pandas as pd


BASE_URL = "https://api.openf1.org/v1"
REQUEST_TIMEOUT = 30


def get_sessions(
    year,
    country_name=None,
    session_name=None
):
    """
    Retrieve F1 sessions dynamically.

    Parameters
    ----------
    year : int
        Championship year.

    country_name : str, optional
        Country name, e.g. Bahrain, Japan, Monaco.

    session_name : str, optional
        Session type, e.g. Practice 1, Qualifying, Race.

    Returns
    -------
    pd.DataFrame
        Available sessions and their metadata.
    """

    if not isinstance(year, int) or year < 1950:
        raise ValueError("Please provide a valid F1 season year.")

    endpoint = f"{BASE_URL}/sessions"

    params = {
        "year": year
    }

    if country_name:
        params["country_name"] = country_name

    if session_name:
        params["session_name"] = session_name

    response = requests.get(
        endpoint,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError(
            f"No sessions found for the requested filters: {params}"
        )

    sessions = pd.DataFrame(data)

    return sessions.sort_values(
        ["date_start", "session_key"],
        na_position="last"
    ).reset_index(drop=True)


def get_session_drivers(session_key):
    """
    Retrieve all drivers participating in a session.
    """

    endpoint = f"{BASE_URL}/drivers"

    params = {
        "session_key": session_key
    }

    response = requests.get(
        endpoint,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError(
            f"No driver data found for session {session_key}."
        )

    return pd.DataFrame(data)


def get_driver_laps(session_key, driver_number):
    """
    Retrieve lap information for a driver in a session.
    """

    endpoint = f"{BASE_URL}/laps"

    params = {
        "session_key": session_key,
        "driver_number": driver_number
    }

    response = requests.get(
        endpoint,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError(
            f"No lap data found for driver {driver_number} "
            f"in session {session_key}."
        )

    return pd.DataFrame(data)


if __name__ == "__main__":

    print("UNIVERSAL F1 SESSION DISCOVERY")

    year = int(input("Enter season year: "))

    country = input(
        "Enter country name (press Enter for all): "
    ).strip()

    session_name = input(
        "Enter session name (press Enter for all): "
    ).strip()

    sessions = get_sessions(
        year=year,
        country_name=country or None,
        session_name=session_name or None
    )

    display_columns = [
        "year",
        "country_name",
        "location",
        "session_name",
        "date_start",
        "session_key"
    ]

    available_columns = [
        column
        for column in display_columns
        if column in sessions.columns
    ]

    print("\nAVAILABLE SESSIONS")
    print("=" * 90)

    print(
        sessions[available_columns].to_string(index=False)
    )

    print("\nTotal sessions:", len(sessions))