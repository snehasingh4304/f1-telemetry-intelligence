import re
import json
import pandas as pd

from src.ai.llm_service import (
    check_ollama_connection,
    load_braking_data,
    generate_engineer_response,
)

from src.ai.response_validator import (
    validate_engineer_response,
)

from src.ai.aggregate_validator import (
    validate_aggregate_response,
)

from src.ai.response_generator import (
    generate_response,
)

from src.ai.interpretation_generator import (
    generate_interpretation,
)

from src.ai.response_composer import (
    compose_response,
)

from src.analytics.conversation_analytics import (
    analyze_event,
    analyze_lap,
    analyze_zone,
    analyze_cluster,
    analyze_driver,
)

from src.ai.conversation_memory import ConversationMemory

from src.ai.context_resolver import resolve_context


# ==================================================
# CONFIGURATION
# ==================================================

MAX_EVIDENCE_RECORDS = 6
MAX_CONVERSATION_HISTORY = 3


# ==================================================
# 1. QUERY UNDERSTANDING
# ==================================================

def understand_query(question):

    text = question.lower().strip()

    event_match = re.search(
        r"(ver|lec).*?lap\s*(\d+).*?event\s*(\d+)",
        text
    )

    if event_match:

        return {
            "type": "event",
            "driver": event_match.group(1).upper(),
            "lap": int(event_match.group(2)),
            "event": int(event_match.group(3)),
        }

    lap_match = re.search(
        r"(ver|lec).*?lap\s*(\d+)",
        text
    )

    if lap_match:

        return {
            "type": "lap",
            "driver": lap_match.group(1).upper(),
            "lap": int(lap_match.group(2)),
        }

    zone_match = re.search(
        r"zone\s*(\d+)",
        text
    )

    if zone_match:

        return {
            "type": "zone",
            "zone": int(zone_match.group(1)),
        }

    cluster_match = re.search(
        r"cluster\s*(\d+)",
        text
    )

    if cluster_match:

        return {
            "type": "cluster",
            "cluster": int(cluster_match.group(1)),
        }

    driver_match = re.search(
        r"\b(ver|lec)\b",
        text
    )

    if driver_match:

        return {
            "type": "driver",
            "driver": driver_match.group(1).upper(),
        }

    return {"type": "unknown"}


# ==================================================
# 2. FOLLOW-UP QUERY DETECTION
# ==================================================

def is_bare_driver_followup(question):

    return bool(
        re.match(
            r"^\s*(what about|how about|and|for)\s+"
            r"(VER|LEC)\s*[?.!]*$",
            question,
            re.IGNORECASE
        )
    )


# ==================================================
# 3. RETRIEVE TELEMETRY EVIDENCE
# ==================================================

def retrieve_evidence(df, query):

    query_type = query["type"]

    if query_type == "event":

        result = df[
            (df["driver"] == query["driver"])
            & (df["lap_number"] == query["lap"])
            & (df["event_id"] == query["event"])
        ]

    elif query_type == "lap":

        result = df[
            (df["driver"] == query["driver"])
            & (df["lap_number"] == query["lap"])
        ]

    elif query_type == "zone":

        result = df[
            df["spatial_zone_id"] == query["zone"]
        ]

    elif query_type == "cluster":

        result = df[
            df["cluster"] == query["cluster"]
        ]

    elif query_type == "driver":

        result = df[
            df["driver"] == query["driver"]
        ]

    else:

        return pd.DataFrame()

    return result.copy()


# ==================================================
# 4. PYTHON ANALYTICS ROUTER
# ==================================================

def calculate_query_analytics(df, query):

    query_type = query["type"]

    if query_type == "lap":

        result = analyze_lap(
            df,
            query["driver"],
            query["lap"]
        )

        driver = query["driver"]
        statistics = result["statistics"]

        return {
            "query_type": "lap",
            "total_events": statistics["event_count"],

            "driver_distribution": {
                driver: statistics["event_count"]
            },

            "driver_statistics": {
                driver: statistics
            },

            "overall_statistics": statistics,

            "lap_details": {
                "driver": result["driver"],
                "lap": result["lap"],
            },
        }

    elif query_type == "zone":

        result = analyze_zone(
            df,
            query["zone"]
        )

        return {
            "query_type": "zone",
            **result,
        }

    elif query_type == "cluster":

        result = analyze_cluster(
            df,
            query["cluster"]
        )

        return {
            "query_type": "cluster",
            **result,
        }

    elif query_type == "driver":

        result = analyze_driver(
            df,
            query["driver"]
        )

        driver = query["driver"]

        return {
            "query_type": "driver",
            "total_events": result["total_events"],

            "driver_distribution": {
                driver: result["total_events"]
            },

            "driver_statistics": {
                driver: result["statistics"]
            },

            "overall_statistics": result["statistics"],

            "lap_count": result["lap_count"],

            "cluster_distribution":
                result["cluster_distribution"],
        }

    return None


# ==================================================
# 5. BUILD EVIDENCE CONTEXT
# ==================================================

def build_evidence_context(
    question,
    evidence,
    analytics=None,
    query=None,
    history=None
):

    records = []

    sample = evidence.head(MAX_EVIDENCE_RECORDS)

    for _, row in sample.iterrows():

        record = {
            "driver": str(row["driver"]),
            "lap": int(row["lap_number"]),
            "event": int(row["event_id"]),
            "spatial_zone": int(row["spatial_zone_id"]),
            "cluster": int(row["cluster"]),
            "cluster_label": str(row["cluster_label"]),

            "entry_speed": round(
                float(row["entry_speed"]), 3
            ),

            "speed_reduction_pct": round(
                float(row["speed_reduction_pct"]), 3
            ),

            "speed_reduction_rate_kmh_s": round(
                float(row["speed_reduction_rate_kmh_s"]), 3
            ),

            "braking_phase_ratio": round(
                float(row["braking_phase_ratio"]), 3
            ),
        }

        try:

            record["unusual_features"] = json.loads(
                row["unusual_features"]
            )

        except (TypeError, ValueError, KeyError):

            record["unusual_features"] = []

        records.append(record)

    context = {
        "user_question": question,
        "resolved_query": query,
        "number_of_events": int(len(evidence)),
        "sample_records": records,
        "sample_record_count": len(records),
    }

    if analytics is not None:

        context["calculated_analytics"] = analytics

    if history:

        context["conversation_history"] = [
            {
                "question": turn["question"],
                "query": turn["query"],
            }
            for turn in history
        ]

    return context


# ==================================================
# 6. BUILD EVENT-LEVEL CONVERSATIONAL PROMPT
# ==================================================

def build_conversation_prompt(context):

    context_json = json.dumps(
        context,
        indent=2,
        allow_nan=False
    )

    total_events = context["number_of_events"]
    sample_count = context["sample_record_count"]

    return f"""
You are an evidence-grounded Formula 1 AI Race Engineer.

Your task is to explain a specific braking event using
the supplied telemetry evidence.

==================================================
USER QUESTION
==================================================

{context["user_question"]}


==================================================
TELEMETRY EVIDENCE
==================================================

{context_json}


==================================================
IMPORTANT RULES
==================================================

1. Answer the current user question.

2. Use only supplied telemetry evidence.

3. Do not invent numerical measurements.

4. Do not infer tyre grip, braking force, understeer,
   oversteer, driver intentions or race strategy.

5. Do not infer braking aggressiveness or efficiency.

6. Distinguish speed reduction percentage from
   speed reduction rate.

7. Speed reduction rate is measured in km/h/s.

8. Braking phase ratio is dimensionless.

9. Do not claim that a driver is superior, faster,
   safer or more efficient based only on these metrics.

10. Do not interpret descriptive clusters as
    confirmed real-world driving styles.

11. Do not invent event references.

12. Distinguish observations from interpretations.

13. Acknowledge insufficient information.

There are {total_events} matching records.
Only {sample_count} illustrative records are provided.

Answer concisely and technically.
"""


# ==================================================
# 7. RESPONSE VALIDATION
# ==================================================

def validate_conversation_response(
    response,
    query,
    evidence,
    analytics=None
):

    if query["type"] == "event":

        if evidence.empty:

            return {
                "status": "REVIEW_REQUIRED",
                "issue_count": 1,
                "issues": ["No event available for validation."]
            }

        event = evidence.iloc[0].to_dict()

        return validate_engineer_response(
            response,
            event
        )

    return validate_aggregate_response(
        response,
        analytics,
        evidence
    )


# ==================================================
# 8. GENERATE AGGREGATE RESPONSE
# ==================================================

def generate_aggregate_response(
    analytics,
    query,
    evidence
):
    """
    Generate a deterministic Python report,
    obtain an optional LLM interpretation,
    compose the final response and validate it.
    """

    # ----------------------------------------------
    # A. Generate deterministic Python report
    # ----------------------------------------------

    python_report = generate_response(
        analytics,
        query
    )

    # ----------------------------------------------
    # B. Generate qualitative interpretation
    # ----------------------------------------------

    interpretation_result = generate_interpretation(
        analytics
    )

    print(
        "\nInterpretation status:",
        interpretation_result["status"]
    )

    if interpretation_result.get("issues"):

        print("\nInterpretation warnings:")

        for issue in interpretation_result["issues"]:

            print("-", issue)

    # ----------------------------------------------
    # C. Compose final response
    # ----------------------------------------------

    final_response = compose_response(
        python_report,
        interpretation_result
    )

    # ----------------------------------------------
    # D. Validate complete aggregate response
    # ----------------------------------------------

    validation = validate_aggregate_response(
        final_response,
        analytics,
        evidence
    )

    print(
        "\nAggregate response validation:",
        validation["status"]
    )

    # ----------------------------------------------
    # E. Preserve deterministic report on failure
    # ----------------------------------------------

    if validation["status"] != "PASSED":

        print("\nAggregate validation warnings:")

        for issue in validation["issues"]:

            print("-", issue)

        # If the composed response fails validation,
        # fall back to the deterministic Python report.

        fallback_validation = validate_aggregate_response(
            python_report,
            analytics,
            evidence
        )

        if fallback_validation["status"] == "PASSED":

            final_response = python_report

            final_response += (
                "\n\nNote: The optional AI interpretation "
                "was excluded because the combined response "
                "did not pass aggregate validation."
            )

        else:

            final_response = python_report

            final_response += (
                "\n\nVALIDATION WARNING: "
                "The deterministic report requires review."
            )

            for issue in fallback_validation["issues"]:

                final_response += f"\n- {issue}"

    return final_response


# ==================================================
# 9. GENERATE EVENT RESPONSE
# ==================================================

def generate_event_response(
    question,
    evidence,
    query,
    history
):
    """
    Preserve the existing LLM-based event analysis.
    """

    context = build_evidence_context(
        question,
        evidence,
        analytics=None,
        query=query,
        history=history
    )

    prompt = build_conversation_prompt(context)

    response = generate_engineer_response(prompt)

    validation = validate_conversation_response(
        response,
        query,
        evidence
    )

    print(
        "\nEvent response validation:",
        validation["status"]
    )

    if validation["issues"]:

        print("\nValidation warnings:")

        for issue in validation["issues"]:

            print("-", issue)

        response += "\n\nVALIDATION WARNINGS:\n"

        for issue in validation["issues"]:

            response += f"- {issue}\n"

        response += (
            "\nThis response requires review because "
            "one or more validation checks failed."
        )

    return response


# ==================================================
# 10. GENERATE CONVERSATIONAL RESPONSE
# ==================================================

def generate_conversation_response(
    question,
    df,
    memory=None
):

    if memory is None:

        memory = ConversationMemory()

    previous_query = memory.get_current_context()

    parsed_query = understand_query(question)

    if is_bare_driver_followup(question):

        parsed_query = {"type": "unknown"}

    query = resolve_context(
        question,
        previous_query,
        parsed_query=parsed_query
    )

    # ----------------------------------------------
    # Comparison handling
    # ----------------------------------------------

    if query["type"] == "comparison":

        response = (
            "I recognized your request to compare both drivers "
            "using the previous query context. However, the "
            "driver-comparison analytics router has not yet "
            "been implemented."
        )

        memory.add_turn(
            question,
            response,
            {"type": "unknown"}
        )

        return response

    # ----------------------------------------------
    # Unknown query handling
    # ----------------------------------------------

    if query["type"] == "unknown":

        response = (
            "I could not identify the requested telemetry "
            "query or resolve it from the previous context. "
            "Please mention a driver, lap, event, zone or cluster."
        )

        memory.add_turn(
            question,
            response,
            {"type": "unknown"}
        )

        return response

    # ----------------------------------------------
    # Retrieve evidence
    # ----------------------------------------------

    evidence = retrieve_evidence(
        df,
        query
    )

    if evidence.empty:

        response = (
            "No matching telemetry records were found "
            "for your question."
        )

        memory.add_turn(
            question,
            response,
            {"type": "unknown"}
        )

        return response

    # ----------------------------------------------
    # Retrieve conversation history
    # ----------------------------------------------

    history = memory.get_recent_history(
        MAX_CONVERSATION_HISTORY
    )

    # ----------------------------------------------
    # Event-level query
    # ----------------------------------------------

    if query["type"] == "event":

        response = generate_event_response(
            question,
            evidence,
            query,
            history
        )

    # ----------------------------------------------
    # Aggregate query
    # ----------------------------------------------

    else:

        analytics = calculate_query_analytics(
            df,
            query
        )

        if not analytics:

            response = (
                "Unable to calculate analytics for "
                "the requested query."
            )

            memory.add_turn(
                question,
                response,
                {"type": "unknown"}
            )

            return response

        response = generate_aggregate_response(
            analytics,
            query,
            evidence
        )

    # ----------------------------------------------
    # Save conversation turn
    # ----------------------------------------------

    memory.add_turn(
        question,
        response,
        query
    )

    return response


# ==================================================
# 11. CONVERSATIONAL INTERFACE
# ==================================================

def main():

    print("\n" + "=" * 60)

    print("F1 CONVERSATIONAL AI RACE ENGINEER")

    print("=" * 60)

    check_ollama_connection()

    df = load_braking_data()

    memory = ConversationMemory()

    print(
        f"\nLoaded {len(df)} braking events."
    )

    print("\nSUPPORTED QUERY TYPES:")

    print("\n1. Event-level analysis")
    print("   Explain VER Lap 11 Event 1")

    print("\n2. Lap-level analysis")
    print("   Analyse LEC Lap 12")

    print("\n3. Spatial-zone analysis")
    print("   Analyse Zone 1")

    print("\n4. Cluster analysis")
    print("   Explain Cluster 2")

    print("\n5. Driver-level analysis")
    print("   Summarise VER braking behaviour")

    print("\n6. Follow-up questions")
    print("   What about VER?")
    print("   What about the previous lap?")
    print("   Explain that further.")

    print("\nType 'reset' to clear conversation memory.")
    print("Type 'exit' to quit.")

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in ["exit", "quit"]:

            print(
                "\nAI Race Engineer session ended."
            )

            break

        if question.lower() == "reset":

            memory.reset()

            print("\nConversation memory cleared.")

            continue

        if not question:
            continue

        try:

            print(
                "\nAnalysing telemetry evidence..."
            )

            response = generate_conversation_response(
                question,
                df,
                memory
            )

            print("\nAI RACE ENGINEER:")

            print("-" * 60)

            print(response)

            print("-" * 60)

        except Exception as error:

            print(
                f"\nError: {error}"
            )


if __name__ == "__main__":

    main()