from typing import Any, Dict, Optional


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

METRICS = {
    "entry_speed": {
        "label": "Entry Speed",
        "unit": "km/h",
        "precision": 2,
    },
    "speed_reduction_pct": {
        "label": "Speed Reduction",
        "unit": "%",
        "precision": 2,
    },
    "speed_reduction_rate_kmh_s": {
        "label": "Speed Reduction Rate",
        "unit": "km/h/s",
        "precision": 2,
    },
    "braking_phase_ratio": {
        "label": "Braking Phase Ratio",
        "unit": "",
        "precision": 3,
    },
}


# ---------------------------------------------------------
# BASIC HELPERS
# ---------------------------------------------------------

def format_number(value: Any, precision: int = 2) -> str:
    """Format a numerical value safely."""

    if value is None:
        return "N/A"

    try:
        return f"{float(value):.{precision}f}"
    except (ValueError, TypeError):
        return "N/A"


def get_statistic(
    statistics: Optional[Dict],
    metric: str,
    statistic: str,
) -> Any:
    """
    Retrieve a statistic from the analytics dictionary.

    Expected structure:
    {
        "entry_speed": {
            "mean": 278,
            "std": 26,
            "min": 241,
            "max": 307
        }
    }
    """

    if not isinstance(statistics, dict):
        return None

    metric_data = statistics.get(metric)

    if not isinstance(metric_data, dict):
        return None

    return metric_data.get(statistic)


def get_statistics_block(analytics: Dict) -> Dict:
    """
    Retrieve overall statistics from normalized analytics.
    """

    query_type = analytics.get("query_type")

    if query_type in ("lap", "driver", "cluster"):
        return analytics.get("overall_statistics", {}) or {}

    if query_type == "zone":
        return calculate_zone_statistics(analytics)

    return {}


# ---------------------------------------------------------
# ZONE STATISTICS
# ---------------------------------------------------------

def calculate_zone_statistics(analytics: Dict) -> Dict:
    """
    Calculate weighted overall means for zone analytics.

    The weights are the number of events for each driver.
    Standard deviations, minimums and maximums are not
    reconstructed from driver-level summary statistics.
    """

    driver_statistics = analytics.get("driver_statistics", {})
    driver_distribution = analytics.get("driver_distribution", {})

    if not isinstance(driver_statistics, dict):
        return {}

    result = {}

    for metric in METRICS:

        weighted_sum = 0.0
        total_weight = 0

        for driver, statistics in driver_statistics.items():

            count = driver_distribution.get(driver, 0)
            mean_value = get_statistic(statistics, metric, "mean")

            if mean_value is None or count <= 0:
                continue

            try:
                weighted_sum += float(mean_value) * count
                total_weight += count
            except (ValueError, TypeError):
                continue

        if total_weight > 0:
            result[metric] = {
                "mean": weighted_sum / total_weight
            }

    return result


# ---------------------------------------------------------
# QUERY DESCRIPTION
# ---------------------------------------------------------

def get_query_description(
    analytics: Dict,
    query: Optional[Dict] = None
) -> str:
    """Build a readable description of the requested analysis."""

    query_type = analytics.get("query_type", "unknown")

    query = query or {}

    if query_type == "lap":

        details = analytics.get("lap_details", {})

        driver = details.get("driver", "Unknown")
        lap = details.get("lap", "Unknown")

        return f"{driver} - Lap {lap}"

    if query_type == "zone":

        zone_id = query.get(
            "zone",
            analytics.get("zone_id", "Unknown")
        )

        return f"Braking Zone {zone_id}"

    if query_type == "cluster":

        cluster_id = query.get(
            "cluster",
            analytics.get("cluster_id", "Unknown")
        )

        return f"Braking Cluster {cluster_id}"

    if query_type == "driver":

        distribution = analytics.get("driver_distribution", {})
        drivers = list(distribution.keys())

        if len(drivers) == 1:
            return f"Driver Analysis - {drivers[0]}"

        return "Driver Analysis"

    return "Braking Telemetry Analysis"

# ---------------------------------------------------------
# DRIVER DISTRIBUTION
# ---------------------------------------------------------

def format_driver_distribution(analytics: Dict) -> str:
    """Format the event distribution across drivers."""

    distribution = analytics.get("driver_distribution", {})

    if not distribution:
        return ""

    lines = ["\nDriver Event Distribution:"]

    for driver, count in sorted(distribution.items()):

        lines.append(f"- {driver}: {count} events")

    return "\n".join(lines)


# ---------------------------------------------------------
# METRIC REPORT
# ---------------------------------------------------------

def format_metric_report(statistics: Dict) -> str:
    """Generate a deterministic report for telemetry metrics."""

    lines = ["\nTelemetry Statistics:"]

    for metric, config in METRICS.items():

        label = config["label"]
        unit = config["unit"]
        precision = config["precision"]

        mean_value = get_statistic(statistics, metric, "mean")
        std_value = get_statistic(statistics, metric, "std")
        min_value = get_statistic(statistics, metric, "min")
        max_value = get_statistic(statistics, metric, "max")

        if mean_value is None:
            lines.append(f"\n{label}: N/A")
            continue

        suffix = f" {unit}" if unit else ""

        lines.append(f"\n{label}:")
        lines.append(
            f"- Mean: {format_number(mean_value, precision)}{suffix}"
        )

        if std_value is not None:
            lines.append(
                f"- Standard Deviation: "
                f"{format_number(std_value, precision)}{suffix}"
            )

        if min_value is not None:
            lines.append(
                f"- Minimum: {format_number(min_value, precision)}{suffix}"
            )

        if max_value is not None:
            lines.append(
                f"- Maximum: {format_number(max_value, precision)}{suffix}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------
# DATASET LIMITATIONS
# ---------------------------------------------------------

def get_dataset_limitations() -> str:
    """
    Explain the limitations of the current telemetry analysis.

    These are fixed methodological notes, not conclusions
    generated by the LLM.
    """

    return """
Data and Interpretation Limitations:

- These metrics are derived from the available telemetry samples.
- Speed reduction rate is calculated from sampled speed changes.
- Braking intensity is a heuristic metric, not a direct measurement
  of physical braking force.
- Braking phase ratio is a dimensionless derived metric.
- The analysis does not establish grip levels, tyre condition,
  fuel load, traffic effects, or driver intent.
- Statistical differences should not automatically be interpreted
  as differences in driver skill or performance.
"""


# ---------------------------------------------------------
# MAIN RESPONSE GENERATOR
# ---------------------------------------------------------

def generate_response(
    analytics: Dict,
    query: Optional[Dict] = None,
) -> str:
    """
    Generate a deterministic telemetry report.

    Parameters
    ----------
    analytics : dict
        Output from calculate_query_analytics().

    query : dict, optional
        Resolved query information.

    Returns
    -------
    str
        Deterministic report containing verified statistics.
    """

    if not isinstance(analytics, dict):
        return "Unable to generate report: invalid analytics data."

    query_type = analytics.get("query_type")

    supported_types = {"lap", "zone", "cluster", "driver"}

    if query_type not in supported_types:
        return (
            "Unable to generate report: "
            f"unsupported query type '{query_type}'."
        )

    total_events = analytics.get("total_events", 0)

    try:
        total_events = int(total_events)
    except (ValueError, TypeError):
        total_events = 0

    if total_events <= 0:
        return "No braking events are available for this analysis."

    description = get_query_description(analytics, query)

    statistics = get_statistics_block(analytics)

    report = [
        "F1 TELEMETRY ANALYSIS REPORT",
        "=" * 40,
        f"Analysis: {description}",
        f"Query Type: {query_type.title()}",
        f"Total Braking Events: {total_events}",
    ]

    report.append(format_driver_distribution(analytics))

    report.append(format_metric_report(statistics))

    if query_type == "driver":

        lap_count = analytics.get("lap_count")

        if lap_count is not None:
            report.append(f"\nTotal Laps Analysed: {lap_count}")

        cluster_distribution = analytics.get(
            "cluster_distribution", {}
        )

        if cluster_distribution:
            report.append("\nCluster Distribution:")

            for cluster, count in sorted(
                cluster_distribution.items(),
                key=lambda item: str(item[0])
            ):
                report.append(
                    f"- Cluster {cluster}: {count} events"
                )

    report.append(get_dataset_limitations())

    report.append(
        "\nNote: All numerical values in this report are "
        "generated from Python analytics."
    )

    return "\n".join(
        section for section in report if section
    )


# ---------------------------------------------------------
# TESTING ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    sample_analytics = {
        "query_type": "lap",
        "total_events": 7,
        "driver_distribution": {
            "LEC": 7
        },
        "lap_details": {
            "driver": "LEC",
            "lap": 12
        },
        "overall_statistics": {
            "entry_speed": {
                "mean": 278.0,
                "std": 26.013,
                "min": 241,
                "max": 307,
            },
            "speed_reduction_pct": {
                "mean": 53.743,
                "std": 14.535,
                "min": 38.235,
                "max": 72.607,
            },
            "speed_reduction_rate_kmh_s": {
                "mean": 92.229,
                "std": 11.274,
                "min": 78.182,
                "max": 106.649,
            },
            "braking_phase_ratio": {
                "mean": 0.725,
                "std": 0.104,
                "min": 0.553,
                "max": 0.871,
            },
        },
    }

    print(generate_response(sample_analytics))