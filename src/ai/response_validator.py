import re
import json


# ==================================================
# 1. CONFIGURATION
# ==================================================

NUMERIC_TOLERANCE = 0.03

REQUIRED_FEATURES = {
    "entry_speed": [
        "entry speed",
        "entered the corner at",
    ],

    "speed_reduction_pct": [
        "speed reduction percentage",
        "speed reduction",
    ],

    "speed_reduction_rate_kmh_s": [
        "speed reduction rate",
        "deceleration rate",
    ],

    "braking_phase_ratio": [
        "braking phase ratio",
    ],
}

UNSUPPORTED_CLAIM_PATTERNS = [
    r"applied more force",
    r"greater braking force",
    r"poor tyre grip",
    r"poor tire grip",
    r"reduced tyre grip",
    r"reduced tire grip",
    r"understeer",
    r"oversteer",
    r"kinetic energy",
    r"driver intended",
    r"deliberate braking strategy",
    r"risky braking",
    r"braking efficiency",
    r"more efficient braking",
    r"less efficient braking",
    r"momentary error",
    r"exceptional condition",
]


# ==================================================
# 2. UNUSUAL FEATURE PARSING
# ==================================================

def parse_unusual_features(event):

    value = event.get("unusual_features", [])

    if isinstance(value, str):

        try:
            value = json.loads(value)

        except (ValueError, TypeError):
            return []

    if isinstance(value, list):
        return value

    return []


# ==================================================
# 3. NUMERIC VALIDATION
# ==================================================

def check_numeric_values(response, event):

    issues = []

    expected_values = {
        "entry_speed": float(event["entry_speed"]),

        "speed_reduction_pct": float(
            event["speed_reduction_pct"]
        ),

        "speed_reduction_rate_kmh_s": float(
            event["speed_reduction_rate_kmh_s"]
        ),

        "braking_phase_ratio": float(
            event["braking_phase_ratio"]
        ),
    }

    text = response.lower()

    # Feature-specific patterns ensure that unrelated
    # numbers such as z-scores are not mistaken for
    # telemetry measurements.

    feature_patterns = {

        "entry_speed": [
            r"entry speed.{0,35}?(-?\d+(?:\.\d+)?)",
            r"entered.{0,35}?(-?\d+(?:\.\d+)?)\s*km/h",
        ],

        "speed_reduction_pct": [
            r"speed reduction percentage.{0,35}?(-?\d+(?:\.\d+)?)",
            r"speed reduction.{0,35}?(-?\d+(?:\.\d+)?)\s*%",
        ],

        "speed_reduction_rate_kmh_s": [
            r"speed reduction rate.{0,35}?(-?\d+(?:\.\d+)?)",
            r"deceleration rate.{0,35}?(-?\d+(?:\.\d+)?)",
        ],

        "braking_phase_ratio": [
            r"braking phase ratio.{0,35}?(-?\d+(?:\.\d+)?)",
        ],
    }

    for feature, expected in expected_values.items():

        matches = []

        for pattern in feature_patterns[feature]:

            matches.extend(
                re.findall(
                    pattern,
                    text,
                    re.IGNORECASE
                )
            )

        if not matches:

            issues.append(
                f"{feature} was not explicitly identified."
            )

            continue

        actual_values = [
            float(value)
            for value in matches
        ]

        if not any(
            abs(actual - expected) <= NUMERIC_TOLERANCE
            for actual in actual_values
        ):

            issues.append(
                f"{feature} mismatch: expected "
                f"{expected}, received {actual_values}."
            )

    return issues


# ==================================================
# 4. UNIT VALIDATION
# ==================================================

def check_terminology(response):

    issues = []

    text = response.lower()

    incorrect_patterns = [

        (
            r"braking phase ratio[^.!?\n]{0,60}"
            r"(?:seconds|second|duration|time)",

            "Braking phase ratio is incorrectly "
            "described as a duration."
        ),

        (
            r"speed reduction rate[^.!?\n]{0,60}%",

            "Speed reduction rate is incorrectly "
            "described as a percentage."
        ),

        (
            r"speed reduction percentage[^.!?\n]{0,60}"
            r"(?:km/h/s|km/h per second)",

            "Speed reduction percentage is confused "
            "with speed reduction rate."
        ),

        (
            r"speed reduction rate[^.!?\n]{0,60}"
            r"\bkm/s\b",

            "Speed reduction rate uses km/s instead "
            "of km/h/s."
        ),

        (
            r"race id",

            "Event ID must not be described as Race ID."
        ),
    ]

    for pattern, message in incorrect_patterns:

        if re.search(pattern, text):

            issues.append(message)

    return issues

# ==================================================
# 5. UNSUPPORTED CLAIM VALIDATION
# ==================================================

def check_unsupported_claims(response):

    issues = []

    for pattern in UNSUPPORTED_CLAIM_PATTERNS:

        if re.search(
            pattern,
            response,
            re.IGNORECASE
        ):

            issues.append(
                f"Potentially unsupported claim: {pattern}"
            )

    return issues


# ==================================================
# 6. UNUSUAL FEATURE VALIDATION
# ==================================================

def check_unusual_features(response, event):

    issues = []

    unusual_features = parse_unusual_features(event)

    text = response.lower()

    for feature in unusual_features:

        feature_name = feature.get("feature", "")

        readable_name = feature_name.replace(
            "_", " "
        )

        if (
            feature_name.lower() not in text
            and readable_name.lower() not in text
        ):

            issues.append(
                f"Unusual feature {readable_name} "
                "was not mentioned."
            )

    return issues


# ==================================================
# 7. RESPONSE COMPLETENESS
# ==================================================

def check_response_completeness(response):

    issues = []

    if len(response.strip()) < 80:

        issues.append(
            "Generated response is too short."
        )

    if response.rstrip().endswith(
        ("-", ":", ",", "and", "or")
    ):

        issues.append(
            "Response may be incomplete."
        )

    return issues


# ==================================================
# 8. COMPLETE VALIDATION
# ==================================================

def validate_engineer_response(response, event):

    print("\nValidating AI response...")

    issues = []

    issues.extend(
        check_numeric_values(
            response,
            event
        )
    )

    issues.extend(
        check_terminology(response)
    )

    issues.extend(
        check_unsupported_claims(response)
    )

    issues.extend(
        check_unusual_features(
            response,
            event
        )
    )

    issues.extend(
        check_response_completeness(response)
    )

    if issues:

        print("\nVALIDATION WARNINGS")

        for index, issue in enumerate(
            issues,
            start=1
        ):

            print(f"{index}. {issue}")

        status = "REVIEW_REQUIRED"

    else:

        print(
            "\nAll implemented validation checks passed."
        )

        status = "PASSED"

    return {
        "status": status,
        "issue_count": len(issues),
        "issues": issues,
    }