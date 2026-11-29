"""
Rule-based conversational context resolver.

Resolves follow-up questions using the previous query context.
This module does not call an LLM and has no dependency on conversation_engine.py.
"""

import re
from copy import deepcopy


def _unknown_query():
    return {"type": "unknown"}


def _extract_driver(question):
    """Extract a supported driver abbreviation from the question."""
    match = re.search(r"\b(VER|LEC)\b", question.upper())
    return match.group(1) if match else None


def _extract_lap(question):
    """Extract an explicitly mentioned lap number."""
    match = re.search(r"\blap\s*(\d+)\b", question, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _is_comparison_request(question):
    patterns = [
        r"\bcompare\s+both\s+drivers\b",
        r"\bcompare\s+the\s+drivers\b",
        r"\bcompare\s+them\b",
        r"\bcompare\s+both\b",
        r"\bboth\s+drivers\b",
    ]

    return any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in patterns
    )


def _is_distribution_request(question):
    patterns = [
        r"\bdistribution\b",
        r"\bhow\s+is\s+it\s+distributed\b",
        r"\bshow\s+the\s+breakdown\b",
        r"\bbreakdown\b",
    ]

    return any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in patterns
    )


def _get_lap_direction(question):
    if re.search(
        r"\b(previous|preceding|last)\s+lap\b",
        question,
        re.IGNORECASE,
    ):
        return -1

    if re.search(
        r"\b(next|following)\s+lap\b",
        question,
        re.IGNORECASE,
    ):
        return 1

    return 0


def _is_elaboration_request(question):
    patterns = [
        r"\btell\s+me\s+more\b",
        r"\bexplain\s+further\b",
        r"\belaborate\b",
        r"\bwhy\b",
        r"\bexplain\s+that\b",
        r"\bmore\s+details\b",
    ]

    return any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in patterns
    )


def resolve_context(question, previous_query, parsed_query=None):
    """
    Resolve a question using the previous query context.

    Parameters
    ----------
    question : str
        Current user question.

    previous_query : dict or None
        Query context from the previous conversation turn.

    parsed_query : dict or None
        Result from conversation_engine.understand_query().
        Explicitly recognized queries always take priority.

    Returns
    -------
    dict
        Resolved query or an unknown query.
    """

    if not isinstance(question, str) or not question.strip():
        return _unknown_query()

    # --------------------------------------------------
    # 1. Explicit new queries take priority
    # --------------------------------------------------

    if isinstance(parsed_query, dict):
        if parsed_query.get("type", "unknown") != "unknown":
            return deepcopy(parsed_query)

    # --------------------------------------------------
    # 2. Check whether previous context exists
    # --------------------------------------------------

    if not isinstance(previous_query, dict):
        return _unknown_query()

    if not previous_query:
        return _unknown_query()

    previous_type = previous_query.get("type", "unknown")

    if previous_type == "unknown":
        return _unknown_query()

    question_lower = question.lower().strip()

    # --------------------------------------------------
    # 3. Compare both drivers
    # --------------------------------------------------

    if _is_comparison_request(question):

        return {
            "type": "comparison",
            "context": deepcopy(previous_query),
            "drivers": ["VER", "LEC"],
        }

    # --------------------------------------------------
    # 4. Resolve previous or next lap
    # --------------------------------------------------

    lap_direction = _get_lap_direction(question)

    if lap_direction != 0 and previous_type == "lap":

        previous_lap = previous_query.get("lap")
        previous_driver = previous_query.get("driver")

        if isinstance(previous_lap, int) and previous_driver:

            new_lap = previous_lap + lap_direction

            if new_lap > 0:
                return {
                    "type": "lap",
                    "driver": previous_driver,
                    "lap": new_lap,
                }

    # --------------------------------------------------
    # 5. Resolve driver changes
    # --------------------------------------------------

    new_driver = _extract_driver(question)

    if new_driver:

        if previous_type == "lap":

            previous_lap = previous_query.get("lap")

            if isinstance(previous_lap, int):
                return {
                    "type": "lap",
                    "driver": new_driver,
                    "lap": previous_lap,
                }

        elif previous_type == "driver":

            return {
                "type": "driver",
                "driver": new_driver,
            }

    # --------------------------------------------------
    # 6. Resolve distribution follow-ups
    # --------------------------------------------------

    if _is_distribution_request(question):

        if previous_type == "cluster":
            result = deepcopy(previous_query)
            result["intent"] = "distribution"
            return result

        if previous_type == "driver":
            result = deepcopy(previous_query)
            result["intent"] = "cluster_distribution"
            return result

        if previous_type == "lap":
            result = deepcopy(previous_query)
            result["intent"] = "distribution"
            return result

    # --------------------------------------------------
    # 7. Resolve generic elaboration requests
    # --------------------------------------------------

    if _is_elaboration_request(question):

        result = deepcopy(previous_query)
        result["intent"] = "elaborate"
        return result

    # --------------------------------------------------
    # 8. Unrecognized follow-up
    # --------------------------------------------------

    return _unknown_query()