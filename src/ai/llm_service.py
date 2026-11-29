from pathlib import Path
import json
import re

import pandas as pd
import requests


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
    / "ai_explanations"
    / "braking_event_explanations.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "multi_lap"
    / "features"
    / "braking_analysis"
    / "braking_style"
    / "ai_explanations"
)

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_NAME = "qwen2.5:3b"

REQUEST_TIMEOUT = 180

GENERATION_OPTIONS = {
    "temperature": 0.2,
    "num_predict": 450,
    "num_ctx": 2048,
    "top_p": 0.8,
}


# ==================================================
# 2. CHECK OLLAMA CONNECTION
# ==================================================

def check_ollama_connection():

    print("\nChecking Ollama connection...")

    try:

        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            model["name"] for model in models
        ]

        if MODEL_NAME not in available_models:

            raise RuntimeError(
                f"{MODEL_NAME} is not available. "
                f"Installed models: {available_models}"
            )

        print("Ollama connection successful.")
        print(f"Selected model: {MODEL_NAME}")

        return True

    except requests.RequestException as error:

        raise ConnectionError(
            f"Unable to connect to Ollama: {error}"
        )


# ==================================================
# 3. LOAD BRAKING EVENT DATA
# ==================================================

def load_braking_data():

    print("\nLoading braking event explanations...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if df.empty:

        raise ValueError(
            "Braking event dataset is empty."
        )

    required_columns = [
        "driver",
        "lap_number",
        "event_id",
        "spatial_zone_id",
        "cluster",
        "cluster_label",
        "entry_speed",
        "speed_reduction_pct",
        "speed_reduction_rate_kmh_s",
        "braking_phase_ratio",
        "feature_deviations",
        "unusual_features",
        "explanation",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in input CSV: {missing}"
        )

    print(f"Loaded {len(df)} braking events.")

    return df


# ==================================================
# 4. SELECT A SPECIFIC BRAKING EVENT
# ==================================================

def get_event_context(
    df,
    driver,
    lap_number,
    event_id
):

    matches = df[
        (df["driver"].astype(str).str.upper() == driver.upper())
        & (df["lap_number"] == lap_number)
        & (df["event_id"] == event_id)
    ]

    if matches.empty:

        raise ValueError(
            f"No event found for driver={driver}, "
            f"lap={lap_number}, event={event_id}"
        )

    if len(matches) > 1:

        raise ValueError(
            "Multiple matching events found. "
            "The event identifier is not unique."
        )

    event = matches.iloc[0].to_dict()

    return event


# ==================================================
# 5. BUILD STRUCTURED TELEMETRY CONTEXT
# ==================================================

def build_braking_context(event):

    try:

        deviations = json.loads(
            event["feature_deviations"]
        )

        unusual_features = json.loads(
            event["unusual_features"]
        )

    except (json.JSONDecodeError, TypeError):

        deviations = {}
        unusual_features = []

    context = {
        "driver": str(event["driver"]),
        "lap_number": int(event["lap_number"]),
        "event_id": int(event["event_id"]),
        "spatial_zone_id": int(event["spatial_zone_id"]),
        "cluster": int(event["cluster"]),
        "cluster_label": str(event["cluster_label"]),
        "telemetry": {
            "entry_speed_kmh": float(event["entry_speed"]),
            "speed_reduction_percentage": float(
                event["speed_reduction_pct"]
            ),
            "speed_reduction_rate_kmh_per_second": float(
                event["speed_reduction_rate_kmh_s"]
            ),
            "braking_phase_ratio": float(
                event["braking_phase_ratio"]
            ),
        },
        "feature_deviations_z_score": deviations,
        "unusual_features": unusual_features,
        "existing_rule_based_explanation": str(
            event["explanation"]
        ),
    }

    return context
# ==================================================
# 6. BUILD RACE ENGINEER PROMPT
# ==================================================

def build_engineer_prompt(context):

    context_json = json.dumps(
        context,
        indent=2
    )

    prompt = f"""
You are a professional Formula 1 telemetry analyst.

Your task is to explain one braking event using
only the supplied telemetry evidence.
If the telemetry does not establish why a braking
pattern occurred, state:

"The available telemetry identifies the observed
pattern but does not establish its underlying cause."
TELEMETRY EVIDENCE:

{context_json}


STRICT FEATURE DEFINITIONS:

1. entry_speed_kmh:
   Vehicle speed at the beginning of the braking event,
   measured in km/h.

2. speed_reduction_percentage:
   Percentage reduction in vehicle speed during the
   braking event.

3. speed_reduction_rate_kmh_per_second:
   Speed reduction rate measured in km/h per second.
   This is NOT a percentage.

4. braking_phase_ratio:
   Ratio representing the active braking phase relative
   to the full braking phase.
   This is NOT a duration in seconds.

5. feature_deviations_z_score:
   Statistical deviation of an event from its own
   cluster average.


STRICT ANALYTICAL RULES:

1. Never confuse speed reduction percentage with
   speed reduction rate.

2. Never interpret braking phase ratio as time,
   duration or braking force.

3. Do not invent missing telemetry measurements.

4. Do not infer tyre grip, understeer, oversteer,
   vehicle balance or aerodynamic performance.

5. Do not describe braking as risky, aggressive,
   superior or inferior without supporting evidence.

6. Do not infer driver intentions or race strategy.

7. Explain unusual features only when supported
   by the supplied z-scores.

8. Distinguish measured observations from
   engineering interpretations.

9. Explicitly acknowledge missing information.

10. Do not claim that one driver is better
    than another.
11. Never introduce gear, kinetic energy, tyre grip,
    track conditions or acceleration explanations
    unless those measurements are explicitly supplied.

12. Do not use the term Race ID when referring to
    event_id. Always call it Event ID.

13. A z-score compares the event with its assigned
    cluster distribution. Do not describe it as a
    comparison with the same driver's performance.

14. Do not suggest causes for an observed braking
    pattern unless supporting evidence is available.

15. Keep the complete response under 180 words.
    Finish every section with a complete sentence.


OUTPUT FORMAT:

Driver and Event:

Braking Characteristics:

Unusual Observations:

Engineering Interpretation:

Data Limitations:


Write a concise, technically accurate explanation
for a professional race engineer.

Use the exact supplied telemetry measurements.
Do not introduce additional numerical values.
"""

    return prompt

# ==================================================
# 7. GENERATE RESPONSE USING OLLAMA
# ==================================================

def generate_engineer_response(prompt):

    print("\nSending telemetry context to Ollama...")

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": GENERATION_OPTIONS,
        "keep_alive": 0,
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        generated_text = result.get(
            "response",
            ""
        ).strip()

        if not generated_text:

            raise ValueError(
                "Ollama returned an empty response."
            )

        print("LLM response generated successfully.")

        return generated_text

    except requests.Timeout:

        raise TimeoutError(
            "Ollama request timed out. "
            "Try again after checking system resources."
        )

    except requests.RequestException as error:

        raise RuntimeError(
            f"Ollama API request failed: {error}"
        )


# ==================================================
# 8. BASIC RESPONSE VALIDATION
# ==================================================

def validate_response(response):

    if not response or len(response.strip()) < 30:

        raise ValueError(
            "Generated explanation is too short."
        )

    suspicious_phrases = [
        "I have accessed live telemetry",
        "I checked the live race data",
        "I know the driver's intention",
    ]

    for phrase in suspicious_phrases:

        if phrase.lower() in response.lower():

            raise ValueError(
                "Response contains an unsupported claim: "
                f"{phrase}"
            )

    return True


# ==================================================
# 9. MAIN EXECUTION
# ==================================================

def main():

    print("\n" + "=" * 60)

    print("F1 AI RACE ENGINEER - LOCAL LLM SERVICE")

    print("=" * 60)

    check_ollama_connection()

    df = load_braking_data()

    # Initial test event
    driver = "VER"
    lap_number = 11
    event_id = 1

    event = get_event_context(
        df,
        driver,
        lap_number,
        event_id
    )

    context = build_braking_context(event)

    prompt = build_engineer_prompt(context)

    generated_response = generate_engineer_response(
        prompt
    )

    validate_response(generated_response)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR
        / "llm_braking_explanation.txt"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(generated_response)

    print("\n" + "=" * 60)

    print("AI RACE ENGINEER RESPONSE")

    print("=" * 60)

    print(generated_response)

    print("\nResponse saved to:")

    print(output_file)

    print("\nLLM service execution completed.")


if __name__ == "__main__":
    main()