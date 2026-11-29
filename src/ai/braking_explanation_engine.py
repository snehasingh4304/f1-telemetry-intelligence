from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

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
    / "interpretation"
    / "braking_cluster_assignments.csv"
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

FEATURES = [
    "entry_speed",
    "speed_reduction_pct",
    "speed_reduction_rate_kmh_s",
    "braking_phase_ratio",
]

UNUSUAL_Z_THRESHOLD = 1.5

CLUSTER_LABELS = {
    0: "Sustained braking",
    1: "Lower-entry-speed braking",
    2: "Higher-rate braking",
}

CLUSTER_DESCRIPTIONS = {
    0: (
        "This cluster generally shows a sustained braking pattern, "
        "with a relatively high braking phase ratio."
    ),
    1: (
        "This cluster generally represents braking events with "
        "comparatively lower entry speeds."
    ),
    2: (
        "This cluster generally shows a higher speed-reduction rate "
        "and a relatively lower braking phase ratio."
    ),
}


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():

    print("\nLoading braking cluster assignments...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    required_columns = FEATURES + [
        "cluster",
        "driver",
        "lap_number",
        "event_id",
        "spatial_zone_id",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    if df[FEATURES].isnull().any().any():
        missing_counts = df[FEATURES].isnull().sum()

        raise ValueError(
            "Missing or non-finite feature values detected:\n"
            f"{missing_counts}"
        )

    df["cluster"] = pd.to_numeric(
        df["cluster"],
        errors="raise"
    ).astype(int)

    print(f"Loaded {len(df)} braking events.")
    print(f"Number of clusters: {df['cluster'].nunique()}")

    return df


# --------------------------------------------------
# 3. CALCULATE CLUSTER PROFILES
# --------------------------------------------------

def calculate_cluster_profiles(df):

    print("\nCalculating cluster profiles...")

    profiles = (
        df.groupby("cluster")[FEATURES]
        .agg(["mean", "std", "count"])
    )

    records = []

    for cluster_id in profiles.index:

        record = {
            "cluster": cluster_id,
            "cluster_label": CLUSTER_LABELS.get(
                cluster_id,
                f"Cluster {cluster_id}"
            ),
            "event_count": int(
                (df["cluster"] == cluster_id).sum()
            ),
        }

        for feature in FEATURES:

            mean_value = profiles.loc[
                cluster_id, (feature, "mean")
            ]

            std_value = profiles.loc[
                cluster_id, (feature, "std")
            ]

            record[f"{feature}_mean"] = float(
                mean_value
            )

            record[f"{feature}_std"] = (
                float(std_value)
                if pd.notna(std_value)
                else 0.0
            )

        records.append(record)

    profile_df = pd.DataFrame(records)

    print("\nCluster profile calculation completed.")

    return profile_df


# --------------------------------------------------
# 4. CALCULATE EVENT-LEVEL DEVIATIONS
# --------------------------------------------------

def calculate_feature_deviations(df, profile_df):

    print("\nCalculating event-level deviations...")

    profile_lookup = profile_df.set_index("cluster")

    deviations_list = []

    for _, row in df.iterrows():

        cluster_id = int(row["cluster"])

        deviations = {}

        for feature in FEATURES:

            cluster_mean = profile_lookup.loc[
                cluster_id,
                f"{feature}_mean"
            ]

            cluster_std = profile_lookup.loc[
                cluster_id,
                f"{feature}_std"
            ]

            if cluster_std == 0 or pd.isna(cluster_std):

                z_score = None

            else:

                z_score = (
                    row[feature] - cluster_mean
                ) / cluster_std

            deviations[feature] = (
                round(float(z_score), 3)
                if z_score is not None
                else None
            )

        deviations_list.append(deviations)

    return deviations_list
# --------------------------------------------------
# 5. IDENTIFY UNUSUAL FEATURES
# --------------------------------------------------

def identify_unusual_features(deviations):

    unusual_features = []

    for feature, z_score in deviations.items():

        if z_score is None:
            continue

        if abs(z_score) >= UNUSUAL_Z_THRESHOLD:

            direction = (
                "higher"
                if z_score > 0
                else "lower"
            )

            unusual_features.append({
                "feature": feature,
                "z_score": z_score,
                "direction": direction,
            })

    return unusual_features


# --------------------------------------------------
# 6. GENERATE CLUSTER DESCRIPTION
# --------------------------------------------------

def generate_cluster_description(cluster_id):

    label = CLUSTER_LABELS.get(
        cluster_id,
        f"Cluster {cluster_id}"
    )

    description = CLUSTER_DESCRIPTIONS.get(
        cluster_id,
        "No predefined interpretation is available."
    )

    return label, description


# --------------------------------------------------
# 7. GENERATE EVENT-LEVEL EXPLANATION
# --------------------------------------------------

def generate_event_explanation(
    row,
    deviations,
    unusual_features
):

    cluster_id = int(row["cluster"])

    cluster_label, cluster_description = (
        generate_cluster_description(cluster_id)
    )

    explanation = []

    explanation.append(
        f"Braking event {row['event_id']} "
        f"for driver {row['driver']} "
        f"on lap {row['lap_number']}."
    )

    explanation.append(
        f"The event belongs to cluster {cluster_id}, "
        f"identified as '{cluster_label}'."
    )

    explanation.append(cluster_description)

    explanation.append(
        f"The event occurred in braking zone "
        f"{row['spatial_zone_id']}."
    )

    explanation.append(
        "Measured event characteristics: "
        f"entry speed = {row['entry_speed']:.2f} km/h, "
        f"speed reduction = {row['speed_reduction_pct']:.2f}%, "
        f"speed reduction rate = "
        f"{row['speed_reduction_rate_kmh_s']:.2f} km/h/s, "
        f"braking phase ratio = "
        f"{row['braking_phase_ratio']:.3f}."
    )

    if unusual_features:

        explanation.append(
            "The following features show relatively unusual "
            "values compared with other events in the same cluster:"
        )

        for item in unusual_features:

            explanation.append(
                f"{item['feature']} is {item['direction']} "
                f"than the cluster average "
                f"(z-score: {item['z_score']})."
            )

    else:

        explanation.append(
            "No feature crossed the exploratory unusual-value "
            f"threshold of {UNUSUAL_Z_THRESHOLD} standard deviations "
            "from its cluster mean."
        )

    explanation.append(
        "These observations describe statistical patterns in the "
        "selected dataset. They should not be interpreted as proof "
        "of superior driving performance, braking skill, or safety."
    )

    explanation.append(
        "Deviations are calculated relative to the event's own "
        "cluster, not against the driver's complete historical "
        "performance."
    )

    return " ".join(explanation)


# --------------------------------------------------
# 8. GENERATE EXPLANATIONS FOR ALL EVENTS
# --------------------------------------------------

def generate_explanations(df, deviations_list):

    print("\nGenerating event explanations...")

    records = []

    for index, row in df.iterrows():

        deviations = deviations_list[index]

        unusual_features = identify_unusual_features(
            deviations
        )

        explanation = generate_event_explanation(
            row,
            deviations,
            unusual_features
        )

        record = row.to_dict()

        record["cluster_label"] = CLUSTER_LABELS.get(
            int(row["cluster"]),
            f"Cluster {row['cluster']}"
        )

        record["feature_deviations"] = json.dumps(
            deviations
        )

        record["unusual_features"] = json.dumps(
            unusual_features
        )

        record["explanation"] = explanation

        records.append(record)

    explanation_df = pd.DataFrame(records)

    print(
        f"Generated explanations for "
        f"{len(explanation_df)} events."
    )

    return explanation_df
# --------------------------------------------------
# 9. GENERATE CLUSTER-LEVEL REPORT
# --------------------------------------------------

def generate_cluster_report(profile_df):

    print("\nGenerating cluster report...")

    report = []

    report.append(
        "F1 TELEMETRY INTELLIGENCE"
    )

    report.append(
        "AI BRAKING STYLE EXPLANATION REPORT"
    )

    report.append("=" * 60)

    report.append(
        "\nDataset overview:"
    )

    report.append(
        "This report summarizes exploratory braking "
        "patterns identified from selected Bahrain 2024 "
        "qualifying telemetry."
    )

    report.append(
        "\nImportant methodological limitations:"
    )

    report.append(
        "- The analysis uses selected laps from two drivers."
    )

    report.append(
        "- The dataset represents one qualifying session "
        "at one circuit."
    )

    report.append(
        "- Cluster labels are descriptive interpretations "
        "of an unsupervised model."
    )

    report.append(
        "- The unusual-value threshold is exploratory "
        "and has not been independently validated."
    )

    report.append(
        "- These clusters do not establish driver superiority."
    )

    report.append(
        "\nCLUSTER PROFILES"
    )

    report.append("=" * 60)

    for _, row in profile_df.iterrows():

        cluster_id = int(row["cluster"])

        label, description = generate_cluster_description(
            cluster_id
        )

        report.append(
            f"\nCluster {cluster_id}: {label}"
        )

        report.append(
            f"Number of events: {row['event_count']}"
        )

        report.append(description)

        report.append(
            f"Average entry speed: "
            f"{row['entry_speed_mean']:.2f} km/h"
        )

        report.append(
            f"Average speed reduction: "
            f"{row['speed_reduction_pct_mean']:.2f}%"
        )

        report.append(
            f"Average speed reduction rate: "
            f"{row['speed_reduction_rate_kmh_s_mean']:.2f} km/h/s"
        )

        report.append(
            f"Average braking phase ratio: "
            f"{row['braking_phase_ratio_mean']:.3f}"
        )

    report.append(
        "\n\nINTERPRETATION"
    )

    report.append("=" * 60)

    report.append(
        "The clusters represent different statistical patterns "
        "in braking events. Considerable overlap may exist between "
        "clusters, and the labels should be treated as provisional."
    )

    report.append(
        "Further validation using additional circuits, sessions, "
        "drivers, and telemetry conditions is required before "
        "drawing broader conclusions."
    )

    return "\n".join(report)


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)

    print(
        "F1 AI BRAKING EXPLANATION ENGINE"
    )

    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load input data
    df = load_data()

    # Calculate cluster profiles
    profile_df = calculate_cluster_profiles(df)

    # Calculate event deviations
    deviations_list = calculate_feature_deviations(
        df,
        profile_df
    )

    # Generate event explanations
    explanation_df = generate_explanations(
        df,
        deviations_list
    )

    # Generate cluster report
    cluster_report = generate_cluster_report(
        profile_df
    )

    # Save event explanations
    explanation_file = (
        OUTPUT_DIR / "braking_event_explanations.csv"
    )

    explanation_df.to_csv(
        explanation_file,
        index=False
    )

    # Save cluster profiles
    profile_file = (
        OUTPUT_DIR / "braking_explanation_cluster_profiles.csv"
    )

    profile_df.to_csv(
        profile_file,
        index=False
    )

    # Save cluster report
    report_file = (
        OUTPUT_DIR / "braking_cluster_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(cluster_report)

    print("\n" + "=" * 60)

    print("EXPLANATION ENGINE COMPLETED")

    print("=" * 60)

    print("\nGenerated files:")

    print(explanation_file)

    print(profile_file)

    print(report_file)

    print(
        f"\nTotal events explained: {len(explanation_df)}"
    )


if __name__ == "__main__":
    main()