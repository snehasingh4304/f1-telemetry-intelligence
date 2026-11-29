from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "data/processed/bahrain_2024/features"
    / "braking_analysis/intelligence_dataset"
    / "braking_intelligence_dataset.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/bahrain_2024/features"
    / "braking_analysis/anomaly_detection"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FEATURES = [
    "entry_speed",
    "active_duration_seconds",
    "mean_deceleration",
    "maximum_deceleration",
    "braking_boundary_overhead"
]

CONTAMINATION = 0.15

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading braking intelligence dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 3. PREPARE DATA
# ============================================================

def prepare_data(df):

    print("\nPreparing anomaly detection features...")

    required = [
        "driver",
        "braking_zone_id",
        "data_quality_flag"
    ] + FEATURES

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.copy()

    df["data_quality_flag"] = (
        df["data_quality_flag"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Only use events passing existing quality checks.
    clean = df[
        ~df["data_quality_flag"]
    ].copy()

    clean[FEATURES] = clean[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    print("Total events:", len(df))
    print("Quality-passing events:", len(clean))

    if len(clean) < 3:
        raise ValueError(
            "Insufficient quality-passing events."
        )

    return clean


# ============================================================
# 4. BUILD MODEL
# ============================================================

def build_model():

    model = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "isolation_forest",
            IsolationForest(
                n_estimators=100,
                contamination=CONTAMINATION,
                random_state=RANDOM_STATE
            )
        )

    ])

    return model


# ============================================================
# 5. DETECT ANOMALIES
# ============================================================

def detect_anomalies(df):

    print("\nRunning Isolation Forest...")

    X = df[FEATURES]

    model = build_model()

    model.fit(X)

    predictions = model.predict(X)

    anomaly_scores = model.decision_function(X)

    results = df[
        [
            "driver",
            "braking_zone_id",
            "pre_braking_anomaly"
        ]
    ].copy()

    results["anomaly_prediction"] = predictions

    results["anomaly_status"] = np.where(
        predictions == -1,
        "ANOMALY",
        "NORMAL"
    )

    results["anomaly_score"] = anomaly_scores

    results["anomaly_score_rank"] = (
        results["anomaly_score"]
        .rank(ascending=True, method="min")
        .astype(int)
    )

    results = results.sort_values(
        "anomaly_score"
    )

    output_file = (
        OUTPUT_DIR / "braking_anomaly_results.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    print("Anomaly results saved:", output_file)

    return results


# ============================================================
# 6. EXPLAIN ANOMALIES
# ============================================================

def explain_anomalies(df, results):

    print("\nGenerating anomaly explanations...")

    combined = results.merge(
        df[
            [
                "driver",
                "braking_zone_id"
            ] + FEATURES
        ],
        on=[
            "driver",
            "braking_zone_id"
        ],
        how="left",
        validate="one_to_one"
    )

    explanations = []

    for _, row in combined.iterrows():

        if row["anomaly_status"] != "ANOMALY":
            continue

        explanation = []

        for feature in FEATURES:

            value = row[feature]

            median = df[feature].median()

            deviation = abs(value - median)

            scale = df[feature].std()

            if pd.notna(scale) and scale > 0:

                standardized_deviation = (
                    deviation / scale
                )

                if standardized_deviation >= 1:

                    direction = (
                        "higher than"
                        if value > median
                        else "lower than"
                    )

                    explanation.append(
                        f"{feature}: {value:.2f}, "
                        f"{direction} the sample median "
                        f"({median:.2f})"
                    )

        explanations.append({

            "driver": row["driver"],

            "braking_zone_id": row["braking_zone_id"],

            "anomaly_score": row["anomaly_score"],

            "explanation": (
                "; ".join(explanation)
                if explanation
                else "Multivariate deviation; "
                     "no individual feature exceeded "
                     "the explanation threshold."
            )

        })

    explanation_df = pd.DataFrame(
        explanations
    )

    explanation_df.to_csv(
        OUTPUT_DIR / "anomaly_explanations.csv",
        index=False
    )

    print("\nAnomaly explanations:")

    print(
        explanation_df.to_string(index=False)
    )

    return explanation_df


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 65)

    print("AI RACE ENGINEER")

    print("BRAKING ANOMALY DETECTION")

    print("=" * 65)

    df = load_data()

    clean = prepare_data(df)

    results = detect_anomalies(clean)

    explain_anomalies(
        clean,
        results
    )

    print("\nAnomaly detection completed.")

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()