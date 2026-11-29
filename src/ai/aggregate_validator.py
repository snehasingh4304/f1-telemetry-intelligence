import re


# ============================================================
# CONFIGURATION
# ============================================================

NUMERIC_TOLERANCE = 0.05
APPROXIMATE_TOLERANCE = 0.50


FEATURES = {
    "entry_speed": [
        r"(?:mean|average|averaged)\s+entry\s+speed",
        r"entry\s+speed\s+(?:mean|average)",
    ],

    "speed_reduction_pct": [
        r"(?:mean|average|averaged)\s+speed\s+reduction\s+percentage",
        r"mean\s+speed\s+reduction",
        r"speed\s+reduction\s+percentage\s+(?:mean|average)",
    ],

    "speed_reduction_rate_kmh_s": [
        r"(?:mean|average|averaged)\s+speed\s+reduction\s+rate",
        r"speed\s+reduction\s+rate\s+(?:mean|average)",
    ],

    "braking_phase_ratio": [
        r"(?:mean|average|averaged)\s+braking\s+phase\s+ratio",
        r"braking\s+phase\s+ratio\s+(?:mean|average)",
    ],
}


# Headings used by the deterministic Python report generator.
REPORT_METRIC_HEADINGS = {
    "entry_speed": "Entry Speed",
    "speed_reduction_pct": "Speed Reduction",
    "speed_reduction_rate_kmh_s": "Speed Reduction Rate",
    "braking_phase_ratio": "Braking Phase Ratio",
}


# ============================================================
# 1. BASIC HELPERS
# ============================================================

def split_sentences(text):

    return re.split(
        r"(?<=[.!?])\s+|\n+",
        str(text)
    )


def is_approximate_statement(text):

    return bool(
        re.search(
            r"\b(?:approximately|approx\.?|about|around|roughly|nearly)\b",
            text,
            re.IGNORECASE
        )
    )


def get_numeric_tolerance(sentence, expected):

    if is_approximate_statement(sentence):

        return max(
            APPROXIMATE_TOLERANCE,
            abs(expected) * 0.01
        )

    return NUMERIC_TOLERANCE


# ============================================================
# 2. DETERMINISTIC REPORT METRIC EXTRACTION
# ============================================================

def extract_report_metric_mean(text, feature):
    """
    Extract the Mean value from the deterministic report format.

    Example:

        Entry Speed:
        - Mean: 278.00 km/h
        - Standard Deviation: 26.01 km/h

    The search is restricted to the relevant metric section.
    """

    heading = REPORT_METRIC_HEADINGS.get(feature)

    if not heading:
        return None

    lines = str(text).splitlines()

    heading_pattern = re.compile(
        rf"^\s*{re.escape(heading)}\s*:\s*$",
        re.IGNORECASE
    )

    next_metric_headings = {
        value.lower()
        for key, value in REPORT_METRIC_HEADINGS.items()
        if key != feature
    }

    for index, line in enumerate(lines):

        if not heading_pattern.match(line):
            continue

        # Search inside this metric section only.
        for next_index in range(index + 1, len(lines)):

            current_line = lines[next_index].strip()

            if not current_line:
                continue

            # Stop at another metric heading.
            normalized_heading = current_line.rstrip(":").lower()

            if (
                current_line.endswith(":")
                and normalized_heading in next_metric_headings
            ):
                break

            # Stop at another major report section.
            if current_line.startswith("###"):
                break

            mean_match = re.search(
                r"^\s*[-*]?\s*Mean\s*:\s*"
                r"(-?\d+(?:\.\d+)?)",
                current_line,
                re.IGNORECASE
            )

            if mean_match:
                return float(mean_match.group(1))

    return None


def feature_is_mentioned(text, feature):
    """
    Recognize conventional prose and deterministic report headings.
    """

    conventional_match = any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in FEATURES.get(feature, [])
    )

    if conventional_match:
        return True

    return extract_report_metric_mean(text, feature) is not None


# ============================================================
# 3. QUERY TYPE DETECTION
# ============================================================

def detect_query_type(analytics):

    if not isinstance(analytics, dict):
        return "unknown"

    query_type = analytics.get("query_type")

    if query_type in ("lap", "zone", "cluster", "driver"):
        return query_type

    # Backward compatibility with older structures.

    if (
        "cluster" in analytics
        and "cluster_label" in analytics
        and "overall_statistics" in analytics
    ):
        return "cluster"

    if (
        "zone" in analytics
        and "total_events" in analytics
        and "driver_distribution" in analytics
    ):
        return "zone"

    if (
        "lap" in analytics
        and "statistics" in analytics
        and "events" in analytics
    ):
        return "lap"

    if (
        "driver" in analytics
        and "cluster_distribution" in analytics
        and "lap_count" in analytics
    ):
        return "driver"

    return "unknown"


# ============================================================
# 4. EXPECTED STATISTICS
# ============================================================

def get_overall_statistics(analytics):

    query_type = detect_query_type(analytics)

    if query_type in ("lap", "driver", "cluster"):

        return analytics.get(
            "overall_statistics", {}
        )

    if query_type == "zone":

        driver_statistics = analytics.get(
            "driver_statistics", {}
        )

        distribution = analytics.get(
            "driver_distribution", {}
        )

        result = {
            "event_count": analytics.get("total_events", 0)
        }

        for feature in FEATURES:

            weighted_sum = 0.0
            valid_count = 0

            for driver, count in distribution.items():

                stats = driver_statistics.get(driver, {})
                feature_stats = stats.get(feature, {})

                mean = feature_stats.get("mean")

                if mean is None:
                    continue

                weighted_sum += float(mean) * int(count)
                valid_count += int(count)

            if valid_count:

                result[feature] = {
                    "mean": weighted_sum / valid_count
                }

        return result

    return {}


def get_expected_event_count(analytics):

    query_type = detect_query_type(analytics)

    if query_type in ("lap", "zone", "cluster", "driver"):

        return analytics.get("total_events")

    return None


# ============================================================
# 5. DRIVER SCOPE DETECTION
# ============================================================

def get_scoped_lines(response):

    current_driver = None
    results = []

    for line in str(response).splitlines():

        stripped = line.strip()

        if not stripped:
            continue

        heading_match = re.search(
            r"\b(VER|LEC)\b"
            r"(?:\s*\([^)]*\))?"
            r"\s*[:\-]\s*$",
            stripped,
            re.IGNORECASE
        )

        if heading_match:

            current_driver = heading_match.group(1).upper()

            results.append((stripped, current_driver))
            continue

        explicit_driver = re.search(
            r"\b(?:for|driver)\s+(VER|LEC)\b",
            stripped,
            re.IGNORECASE
        )

        if explicit_driver:

            current_driver = explicit_driver.group(1).upper()

        if re.search(
            r"\bVER\b.*\bLEC\b|\bLEC\b.*\bVER\b",
            stripped,
            re.IGNORECASE
        ):

            results.append((stripped, None))
            current_driver = None
            continue

        results.append((stripped, current_driver))

    return results


# ============================================================
# 6. NUMERICAL VALIDATION
# ============================================================

def check_statistics(response, statistics, scope="Overall"):

    issues = []

    if not statistics:
        return issues

    response_text = str(response)

    # --------------------------------------------------------
    # A. Validate conventional prose-style statistics.
    # --------------------------------------------------------

    for line in response_text.splitlines():

        for feature, patterns in FEATURES.items():

            feature_stats = statistics.get(feature)

            if not isinstance(feature_stats, dict):
                continue

            expected = feature_stats.get("mean")

            if expected is None:
                continue

            expected = float(expected)

            for metric_pattern in patterns:

                pattern = (
                    rf"(?:{metric_pattern})"
                    rf"\s*(?:(?:is|was|of)\s+)?"
                    rf"(?:(?:approximately|approx\.?|about|around|"
                    rf"roughly|nearly)\s+)?"
                    rf"[:=]?\s*"
                    rf"(-?\d+(?:\.\d+)?)"
                )

                match = re.search(
                    pattern,
                    line,
                    re.IGNORECASE
                )

                if not match:
                    continue

                received = float(match.group(1))

                tolerance = get_numeric_tolerance(
                    line,
                    expected
                )

                if abs(received - expected) > tolerance:

                    issues.append(
                        f"{scope} {feature} mismatch: "
                        f"expected mean {expected:.4f}, "
                        f"received {received:.4f}."
                    )

                break

    # --------------------------------------------------------
    # B. Validate deterministic report-style statistics.
    # --------------------------------------------------------

    for feature in FEATURES:

        feature_stats = statistics.get(feature)

        if not isinstance(feature_stats, dict):
            continue

        expected = feature_stats.get("mean")

        if expected is None:
            continue

        expected = float(expected)

        received = extract_report_metric_mean(
            response_text,
            feature
        )

        if received is None:
            continue

        tolerance = get_numeric_tolerance(
            response_text,
            expected
        )

        if abs(received - expected) > tolerance:

            issues.append(
                f"{scope} {feature} mismatch: "
                f"expected mean {expected:.4f}, "
                f"received {received:.4f}."
            )

    return issues


def check_overall_statistics(response, analytics):

    statistics = get_overall_statistics(analytics)

    if not statistics:
        return []

    query_type = detect_query_type(analytics)

    scoped_lines = get_scoped_lines(response)

    overall_lines = []

    for line, driver in scoped_lines:

        if query_type in ("zone", "cluster"):

            if driver is not None:
                continue

        overall_lines.append(line)

    return check_statistics(
        "\n".join(overall_lines),
        statistics,
        scope="Overall"
    )


def check_driver_statistics(response, analytics):

    issues = []

    driver_statistics = analytics.get(
        "driver_statistics", {}
    )

    scoped_lines = get_scoped_lines(response)

    for driver, statistics in driver_statistics.items():

        driver_lines = [
            line
            for line, scope in scoped_lines
            if scope == driver
        ]

        if not driver_lines:
            continue

        issues.extend(
            check_statistics(
                "\n".join(driver_lines),
                statistics,
                scope=driver
            )
        )

    return issues


# ============================================================
# 7. EVENT COUNT VALIDATION
# ============================================================

def extract_explicit_total_counts(response):

    patterns = [

        # Deterministic Python report format.
        r"\btotal\s+braking\s+events?\s*[:=]\s*(\d+)\b",

        r"\btotal\s+of\s+(\d+)\s+(?:braking\s+)?events?\b",

        r"\b(\d+)\s+(?:braking\s+)?events?\s+in\s+total\b",

        r"\boverall\s+event\s+count\s+is\s+(\d+)\b",

        r"\btotal\s+events?\s*[:=]\s*(\d+)\b",

        r"\btotal\s+number\s+of\s+events?\s*[:=]?\s*(\d+)\b",

        r"\bthere\s+(?:were|are)\s+"
        r"(?:a\s+)?(?:total\s+of\s+)?(\d+)\s+"
        r"(?:braking\s+)?events?\b",

        r"\bcontains\s+(\d+)\s+(?:braking\s+)?events?\b",

        r"\b(\d+)\s+(?:braking\s+)?events?\s+recorded\b",

        r"\b(\d+)\s+(?:braking\s+)?events?\s+across\b",
    ]

    counts = []

    for sentence in split_sentences(response):

        for pattern in patterns:

            matches = re.findall(
                pattern,
                sentence,
                re.IGNORECASE
            )

            for value in matches:

                if re.search(
                    r"\battributed\s+to\s+(?:VER|LEC)\b",
                    sentence,
                    re.IGNORECASE
                ):
                    continue

                counts.append(int(value))

    return counts


def check_event_count(response, analytics):

    expected = get_expected_event_count(analytics)

    if expected is None:
        return []

    detected = extract_explicit_total_counts(response)

    issues = []

    for received in detected:

        if received != int(expected):

            issues.append(
                f"Total event count mismatch: "
                f"expected {expected}, received {received}."
            )

    return issues


# ============================================================
# 8. DRIVER DISTRIBUTION VALIDATION
# ============================================================

def extract_driver_counts(response):

    patterns = [

        r"\b(VER|LEC)\b\s*[:=-]?\s*(\d+)\s+events?",

        r"\b(VER|LEC)\b\s*\(\s*(\d+)\s+events?\s*\)",

        r"\b(VER|LEC)\b\s+had\s+(\d+)\s+events?",

        r"\b(\d+)\s+events?\s+(?:were\s+)?attributed\s+to\s+"
        r"(?:driver\s+)?(VER|LEC)\b",
    ]

    counts = {}

    for pattern in patterns:

        for match in re.finditer(
            pattern,
            response,
            re.IGNORECASE
        ):

            first, second = match.groups()

            if first.upper() in ("VER", "LEC"):

                driver = first.upper()
                count = int(second)

            else:

                driver = second.upper()
                count = int(first)

            counts[driver] = count

    return counts


def check_driver_distribution(response, analytics):

    distribution = analytics.get(
        "driver_distribution", {}
    )

    if not distribution:
        return []

    detected = extract_driver_counts(response)

    issues = []

    for driver, expected in distribution.items():

        if driver not in detected:
            continue

        received = detected[driver]

        if received != int(expected):

            issues.append(
                f"{driver} event count mismatch: "
                f"expected {expected}, received {received}."
            )

    return issues


# ============================================================
# 9. UNSUPPORTED CLAIM VALIDATION
# ============================================================

def check_unsupported_claims(response):

    issues = []

    unsupported_patterns = {

        "braking efficiency":
            r"\bbraking\s+efficiency\b",

        "braking force":
            r"\b(?:braking\s+force|brake\s+force|"
            r"applying\s+more\s+force)\b",

        "braking aggressiveness":
            r"\b(?:aggressive(?:ly)?\s+braking|"
            r"braking\s+aggressively|"
            r"more\s+aggressive(?:ly)?\s+braking|"
            r"brakes?\s+more\s+aggressively|"
            r"harder\s+braking|braking\s+harder)\b",

        "braking effort":
            r"\bbraking\s+effort\b",

        "understeer inference":
            r"\bundersteer\b",

        "oversteer inference":
            r"\boversteer\b",

        "grip inference":
            r"\b(?:poor|low|high|reduced|insufficient)\s+grip\b",

        "driver intention":
            r"\b(?:driver intended|driver wanted|driver chose)\b",

        "driver error":
            r"\b(?:momentary|driver)\s+error\b",

        "deliberate strategy":
            r"\bdeliberate\s+strategy\b",

        "race strategy inference":
            r"\brace\s+strategy\b",

        "unsupported driver comparison":
            r"\b(?:superior|inferior|better|worse)\s+driver\b",

        "unsupported braking phase interpretation":
            r"\b(?:mid-braking\s+phase|early-braking\s+phase|"
            r"late-braking\s+phase)\b",

        "unsupported comparison with other clusters":
            r"\b(?:compared\s+to|compared\s+with|"
            r"relative\s+to)\s+(?:the\s+)?other\s+clusters?\b",
    }

    negation_before = re.compile(
        r"\b(?:"
        r"not|cannot|can't|does\s+not|do\s+not|"
        r"no\s+evidence\s+of|"
        r"insufficient\s+evidence\s+for|"
        r"insufficient\s+evidence\s+to\s+confirm|"
        r"not\s+enough\s+evidence\s+to\s+confirm|"
        r"unable\s+to\s+confirm|"
        r"cannot\s+confirm|"
        r"no\s+evidence\s+to\s+support|"
        r"cannot\s+infer|"
        r"cannot\s+determine"
        r")"
        r"[^.:;]{0,100}$",
        re.IGNORECASE
    )

    negation_after = re.compile(
        r"^[^.;:]{0,100}"
        r"\b(?:cannot|can't|is\s+not\s+established|"
        r"cannot\s+be\s+inferred|is\s+unsupported|"
        r"cannot\s+be\s+determined|"
        r"cannot\s+be\s+confirmed)\b",
        re.IGNORECASE
    )
    normalized_response = re.sub(
        r"\s+",
        " ",
        str(response)
    )

    for sentence in split_sentences(normalized_response):

        text = sentence.lower()

        # Remove the explicitly permitted measurement limitation.
        # Other unsupported claims in the same sentence are still checked.
        text = re.sub(
            r"\bnot\s+a\s+direct\s+measurement\s+of\s+"
            r"(?:physical\s+)?braking\s+force\b",
            "",
            text,
            flags=re.IGNORECASE
        )

        for claim, pattern in unsupported_patterns.items():

            matches = list(
                re.finditer(
                    pattern,
                    text,
                    re.IGNORECASE
                )
            )

            for match in matches:

                prefix = text[
                    max(0, match.start() - 100):
                    match.start()
                ]

                suffix = text[
                    match.end():
                    min(len(text), match.end() + 100)
                ]

                if negation_before.search(prefix):
                    continue

                if negation_after.search(suffix):
                    continue

                issues.append(
                    f"Unsupported inference detected: {claim}."
                )

                break

    return list(dict.fromkeys(issues))


# ============================================================
# 10. EVENT REFERENCE VALIDATION
# ============================================================

def check_event_references(response, evidence):

    if evidence is None or evidence.empty:
        return []

    required_columns = {
        "driver",
        "lap_number",
        "event_id"
    }

    if not required_columns.issubset(evidence.columns):
        return []

    valid_events = set(
        zip(
            evidence["driver"].astype(str).str.upper(),
            evidence["lap_number"].astype(int),
            evidence["event_id"].astype(int)
        )
    )

    pattern = (
        r"\b(VER|LEC)\b"
        r"[^.\n]{0,40}?"
        r"\bLap\s*(\d+)\b"
        r"[^.\n]{0,40}?"
        r"\bEvent\s*(\d+)\b"
    )

    issues = []

    matches = re.findall(
        pattern,
        response,
        re.IGNORECASE
    )

    for driver, lap, event in matches:

        reference = (
            driver.upper(),
            int(lap),
            int(event)
        )

        if reference not in valid_events:

            issues.append(
                f"Unsupported event reference: "
                f"{driver.upper()} Lap {lap} Event {event}."
            )

    return issues


# ============================================================
# 11. RESPONSE COMPLETENESS
# ============================================================

def check_response_completeness(response, analytics):

    issues = []

    query_type = detect_query_type(analytics)
    text = response.lower()

    expected_count = get_expected_event_count(analytics)
    detected_counts = extract_explicit_total_counts(response)

    if query_type == "lap":

        lap_details = analytics.get("lap_details", {})

        driver = lap_details.get("driver")
        lap = lap_details.get("lap")

        if driver and not re.search(
            rf"\b{driver}\b", text, re.IGNORECASE
        ):
            issues.append(
                "Lap response does not identify the driver."
            )

        if lap is not None and not re.search(
            rf"\blap\s*{lap}\b", text, re.IGNORECASE
        ):
            issues.append(
                "Lap response does not identify the lap."
            )

        if not detected_counts:
            issues.append(
                "Lap response does not report event count."
            )

        for feature in FEATURES:

            if not feature_is_mentioned(text, feature):
                issues.append(
                    f"Lap response missing metric: {feature}."
                )

    elif query_type == "zone":

        distribution = analytics.get(
            "driver_distribution", {}
        )

        detected_distribution = extract_driver_counts(response)

        distribution_sum = sum(
            detected_distribution.get(driver, 0)
            for driver in distribution
        )

        if (
            not detected_counts
            and distribution_sum != int(expected_count or 0)
        ):
            issues.append(
                "Zone response does not report total event count."
            )

        for driver in distribution:

            if driver not in detected_distribution:
                issues.append(
                    f"Zone response missing {driver} event count."
                )

        for feature in FEATURES:

            if not feature_is_mentioned(text, feature):
                issues.append(
                    f"Zone response missing metric: {feature}."
                )

    elif query_type == "cluster":

        cluster_id = analytics.get("cluster")
        cluster_label = analytics.get("cluster_label", "")

        if cluster_id is not None and not re.search(
            rf"\bcluster\s*{re.escape(str(cluster_id))}\b",
            text,
            re.IGNORECASE
        ):

            if not cluster_label or cluster_label.lower() not in text:
                issues.append(
                    "Cluster response does not identify the cluster."
                )

        distribution = analytics.get(
            "driver_distribution", {}
        )

        detected_distribution = extract_driver_counts(response)

        distribution_sum = sum(
            detected_distribution.get(driver, 0)
            for driver in distribution
        )

        if (
            not detected_counts
            and distribution_sum != int(expected_count or 0)
        ):
            issues.append(
                "Cluster response does not report total event count."
            )

        for driver in distribution:

            if driver not in detected_distribution:
                issues.append(
                    f"Cluster response missing {driver} event count."
                )

        for feature in FEATURES:

            if not feature_is_mentioned(text, feature):
                issues.append(
                    f"Cluster response missing metric: {feature}."
                )

    elif query_type == "driver":

        distribution = analytics.get(
            "driver_distribution", {}
        )

        driver = next(iter(distribution), None)

        if driver and not re.search(
            rf"\b{driver}\b", text, re.IGNORECASE
        ):
            issues.append(
                "Driver response does not identify the driver."
            )

        if not detected_counts:
            issues.append(
                "Driver response does not report total event count."
            )

        lap_count = analytics.get("lap_count")

        if lap_count is not None and not re.search(
            rf"(?:\b{int(lap_count)}\s+laps?\b|"
            rf"\btotal\s+laps?\s+analysed\s*:\s*{int(lap_count)}\b)",
            text,
            re.IGNORECASE
        ):
            issues.append(
                "Driver response does not report lap count."
            )

        for feature in FEATURES:

            if not feature_is_mentioned(text, feature):
                issues.append(
                    f"Driver response missing metric: {feature}."
                )

        cluster_distribution = analytics.get(
            "cluster_distribution", {}
        )

        for cluster_id in cluster_distribution:

            if not re.search(
                rf"\bcluster\s*{re.escape(str(cluster_id))}\b",
                text,
                re.IGNORECASE
            ):
                issues.append(
                    f"Driver response missing Cluster {cluster_id} "
                    "distribution information."
                )

    return list(dict.fromkeys(issues))


# ============================================================
# 12. COMPLETE AGGREGATE VALIDATION
# ============================================================

def validate_aggregate_response(
    response,
    analytics,
    evidence
):

    print("\nValidating aggregate AI response...")

    issues = []

    if not isinstance(response, str) or not response.strip():

        return {
            "status": "REVIEW_REQUIRED",
            "issue_count": 1,
            "issues": ["Empty AI response."]
        }

    if not isinstance(analytics, dict):

        return {
            "status": "REVIEW_REQUIRED",
            "issue_count": 1,
            "issues": ["Invalid analytics structure."]
        }

    if detect_query_type(analytics) == "unknown":

        return {
            "status": "REVIEW_REQUIRED",
            "issue_count": 1,
            "issues": ["Unable to identify analytics query type."]
        }

    # Numerical event count.
    issues.extend(
        check_event_count(response, analytics)
    )

    # Driver distribution.
    issues.extend(
        check_driver_distribution(response, analytics)
    )

    # Overall statistics.
    issues.extend(
        check_overall_statistics(response, analytics)
    )

    # Driver-specific statistics.
    issues.extend(
        check_driver_statistics(response, analytics)
    )

    # Unsupported interpretations.
    issues.extend(
        check_unsupported_claims(response)
    )

    # Event reference verification.
    issues.extend(
        check_event_references(response, evidence)
    )

    # Response completeness.
    issues.extend(
        check_response_completeness(response, analytics)
    )

    issues = list(dict.fromkeys(issues))

    if issues:

        print("\nAGGREGATE VALIDATION WARNINGS")

        for index, issue in enumerate(issues, start=1):
            print(f"{index}. {issue}")

        status = "REVIEW_REQUIRED"

    else:

        print("\nAggregate response validation passed.")

        status = "PASSED"

    print(f"\nResponse validation: {status}")

    return {
        "status": status,
        "issue_count": len(issues),
        "issues": issues
    }