from src.ai.response_validator import validate_engineer_response
from datetime import datetime

from src.ai.llm_service import (
    check_ollama_connection,
    load_braking_data,
    get_event_context,
    build_braking_context,
    build_engineer_prompt,
    generate_engineer_response,
    validate_response,
    OUTPUT_DIR,
)


# ==================================================
# 1. DISPLAY AVAILABLE OPTIONS
# ==================================================

def display_available_options(df):

    print("\nAVAILABLE DRIVERS")

    drivers = sorted(df["driver"].unique())

    for driver in drivers:
        print(f"- {driver}")

    print("\nAVAILABLE LAPS")

    for driver in drivers:

        laps = sorted(
            df.loc[
                df["driver"] == driver,
                "lap_number"
            ].unique()
        )

        print(f"{driver}: {list(laps)}")


# ==================================================
# 2. DISPLAY EVENTS FOR SELECTED LAP
# ==================================================

def display_available_events(df, driver, lap_number):

    events = df[
        (df["driver"] == driver)
        & (df["lap_number"] == lap_number)
    ]

    if events.empty:
        print("\nNo braking events found for this lap.")
        return False

    print(f"\nAVAILABLE EVENTS FOR {driver} - LAP {lap_number}")

    for _, row in events.iterrows():

        print(
            f"Event {int(row['event_id'])} | "
            f"Zone {int(row['spatial_zone_id'])} | "
            f"Cluster: {row['cluster_label']} | "
            f"Entry speed: {row['entry_speed']:.2f} km/h"
        )

    return True


# ==================================================
# 3. ANALYZE SELECTED BRAKING EVENT
# ==================================================

def analyze_event(df, driver, lap_number, event_id):

    event = get_event_context(
        df,
        driver,
        lap_number,
        event_id
    )

    context = build_braking_context(event)

    prompt = build_engineer_prompt(context)

    response = generate_engineer_response(prompt)

    validation = validate_engineer_response(
        response,
        event
    )

    return response, validation


# ==================================================
# 4. SAVE GENERATED EXPLANATION
# ==================================================

def save_analysis(
    driver,
    lap_number,
    event_id,
    response
):

    output_directory = OUTPUT_DIR / "interactive_reports"

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    filename = (
        f"{driver}_lap_{lap_number}_"
        f"event_{event_id}_{timestamp}.txt"
    )

    output_file = output_directory / filename

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(response)

    return output_file


# ==================================================
# 5. INTERACTIVE RACE ENGINEER
# ==================================================

def main():

    print("\n" + "=" * 60)
    print("          F1 AI RACE ENGINEER")
    print("=" * 60)

    # Verify Ollama
    check_ollama_connection()

    # Load braking data
    df = load_braking_data()

    display_available_options(df)

    while True:

        print("\n" + "-" * 60)

        driver = input(
            "\nEnter driver (VER/LEC): "
        ).strip().upper()

        if driver not in df["driver"].unique():

            print("Invalid driver. Try again.")
            continue

        try:

            lap_number = int(
                input("Enter lap number: ")
            )

        except ValueError:

            print("Please enter a valid lap number.")
            continue

        lap_exists = (
            (df["driver"] == driver)
            & (df["lap_number"] == lap_number)
        ).any()

        if not lap_exists:

            print("No data found for this driver and lap.")
            continue

        display_available_events(
            df,
            driver,
            lap_number
        )

        try:

            event_id = int(
                input("\nEnter event ID: ")
            )

        except ValueError:

            print("Please enter a valid event ID.")
            continue

        try:

            print("\nGenerating engineering analysis...")

            response, validation = analyze_event(
                df,
                driver,
                lap_number,
                event_id
            )
            print("\n" + "=" * 60)
            print("RESPONSE VALIDATION")
            print("=" * 60)

            print(f"Status: {validation['status']}")
            print(f"Issues found: {validation['issue_count']}")

            if validation["issues"]:

                for issue in validation["issues"]:
                    print(f"- {issue}")

            print("\n" + "=" * 60)
            print("       AI RACE ENGINEER RESPONSE")
            print("=" * 60)

            print(response)

            output_file = save_analysis(
                driver,
                lap_number,
                event_id,
                response
            )

            print("\nAnalysis saved successfully:")
            print(output_file)

        except (ValueError, RuntimeError, TimeoutError) as error:

            print(f"\nAnalysis failed: {error}")

        except Exception as error:

            print(f"\nUnexpected error: {error}")

        choice = input(
            "\nAnalyze another event? (yes/no): "
        ).strip().lower()

        if choice not in ["yes", "y"]:

            print("\nExiting AI Race Engineer.")
            break


if __name__ == "__main__":
    main()