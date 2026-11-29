from pathlib import Path

import pandas as pd
from pyarrow import dataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT
    / "data/processed/bahrain_2024/features"
    / "braking_analysis"
)

DATASET_FILE = (
    BASE
    / "intelligence_dataset"
    / "braking_intelligence_dataset.csv"
)

ANOMALY_FILE = (
    BASE
    / "anomaly_detection"
    / "braking_anomaly_results.csv"
)

OUTPUT_DIR = BASE / "race_engineer"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    dataset = pd.read_csv(DATASET_FILE)

    anomalies = pd.read_csv(ANOMALY_FILE)

    print("Braking events:", len(dataset))

    print("Anomaly records:", len(anomalies))

    return dataset, anomalies


# ============================================================
# 3. GENERATE ENGINEERING OBSERVATIONS
# ============================================================

def generate_observations(row):

    observations = []

    if row["entry_speed"] >= 300:

        observations.append(
            "High braking entry speed observed."
        )

    if row["active_duration_seconds"] >= 2.3:

        observations.append(
            "Braking duration is relatively long "
            "compared with this sample."
        )

    if row["mean_deceleration"] >= 25:

        observations.append(
            "Calculated mean deceleration is elevated."
        )

    if row["maximum_deceleration"] >= 70:

        observations.append(
            "Peak deceleration estimate is unusually high. "
            "Inspect sampling and signal quality."
        )

    if row["braking_boundary_overhead"] >= 0.7:

        observations.append(
            "Braking boundary overhead is relatively high."
        )

    pre_anomaly = str(row["pre_braking_anomaly"]).strip().lower()

    if pre_anomaly in ["true", "1", "yes"]:

        observations.append(
            "Unusual speed change detected before "
            "recorded braking activation."
        )

    return observations


# ============================================================
# 4. GENERATE ENGINEERING RECOMMENDATIONS
# ============================================================

def generate_recommendations(row):

    recommendations = []

    if row["maximum_deceleration"] >= 70:

        recommendations.append(
            "Inspect raw speed and timestamp signals "
            "around peak deceleration."
        )

    if row["pre_braking_anomaly"]:

        recommendations.append(
            "Validate brake activation timestamp "
            "and event boundaries."
        )

    if row["braking_boundary_overhead"] >= 0.7:

        recommendations.append(
            "Review pre-braking and post-braking "
            "observation windows."
        )

    if row["entry_speed"] >= 300:

        recommendations.append(
            "Compare entry speed with other laps "
            "at the same spatial braking location."
        )

    if row["active_duration_seconds"] >= 2.3:

        recommendations.append(
            "Compare braking duration and speed profile "
            "across repeated laps."
        )

    if not recommendations:

        recommendations.append(
            "Review the complete telemetry profile "
            "before drawing conclusions."
        )

    return recommendations


# ============================================================
# 5. BUILD EXPLANATIONS
# ============================================================

def build_explanations(dataset, anomalies):

    anomalies_for_merge = anomalies.drop(

        columns=["pre_braking_anomaly"],

        errors="ignore"

    )

    merged = anomalies_for_merge.merge(
        dataset,
        on=["driver", "braking_zone_id"],
        how="left",
        validate="one_to_one"
    )

    reports = []

    for _, row in merged.iterrows():

        if row["anomaly_status"] != "ANOMALY":
            continue

        observations = generate_observations(row)

        recommendations = generate_recommendations(row)

        reports.append({

            "driver": row["driver"],

            "braking_zone_id": row["braking_zone_id"],

            "anomaly_score": row["anomaly_score"],

            "observations": " | ".join(observations),

            "recommendations": " | ".join(recommendations),

            "pre_braking_anomaly": row["pre_braking_anomaly"],

            "sampling_gap": row["event_maximum_sampling_gap_seconds"],

            "mean_deceleration": row["mean_deceleration"],

            "maximum_deceleration": row["maximum_deceleration"],

            "entry_speed": row["entry_speed"],

            "active_duration_seconds": row["active_duration_seconds"]

        })

    return pd.DataFrame(reports)


# ============================================================
# 6. GENERATE HUMAN-READABLE REPORT
# ============================================================

def save_text_report(reports):

    lines = [

        "=" * 70,

        "AI RACE ENGINEER",

        "BRAKING ANOMALY INVESTIGATION REPORT",

        "BAHRAIN 2024 QUALIFYING",

        "=" * 70,

        ""

    ]

    for _, row in reports.iterrows():

        lines.extend([

            f"Driver: {row['driver']}",

            f"Braking Zone: {row['braking_zone_id']}",

            f"Anomaly Score: {row['anomaly_score']:.5f}",

            "",

            "ENGINEERING OBSERVATIONS:"

        ])

        for item in row["observations"].split(" | "):

            lines.append(f"- {item}")

        lines.extend([

            "",

            "ENGINEERING RECOMMENDATIONS:"

        ])

        for item in row["recommendations"].split(" | "):

            lines.append(f"- {item}")

        lines.extend([

            "",

            "-" * 70,

            ""

        ])

    lines.extend([

        "Note: Anomaly detection identifies unusual observations.",

        "It does not establish driver error or vehicle failure.",

        "Recommendations require engineering validation.",

        "",

        "=" * 70

    ])

    report = "\n".join(lines)

    report_path = OUTPUT_DIR / "race_engineer_report.txt"

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print(report)

    print("\nReport saved:", report_path)


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\nAI RACE ENGINEER")

    print("Building explanation engine...")

    dataset, anomalies = load_data()

    reports = build_explanations(
        dataset,
        anomalies
    )

    output_file = (
        OUTPUT_DIR
        / "braking_engineering_recommendations.csv"
    )

    reports.to_csv(
        output_file,
        index=False
    )

    save_text_report(reports)

    print("\nExplanation engine completed successfully!")


if __name__ == "__main__":

    main()