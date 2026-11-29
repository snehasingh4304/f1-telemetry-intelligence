import numpy as np
import pandas as pd

from pathlib import Path


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

FILES = {
    "VER": "VER_features.csv",
    "LEC": "LEC_features.csv"
}


# =====================================================
# LOAD DATA
# =====================================================

def load_features(acronym, filename):

    path = FEATURE_DIR / filename

    df = pd.read_csv(path)

    print("\n" + "=" * 65)
    print(f"FEATURE VALIDATION: {acronym}")
    print("=" * 65)

    print("\nDataset shape:", df.shape)

    return df


# =====================================================
# 1. MISSING VALUE ANALYSIS
# =====================================================

def check_missing_values(df):

    print("\n1. MISSING VALUE ANALYSIS")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:

        print("No missing values.")

    else:

        print(missing.sort_values(ascending=False))

    print(
        "\nTotal missing cells:",
        df.isnull().sum().sum()
    )


# =====================================================
# 2. INFINITE VALUE ANALYSIS
# =====================================================

def check_infinite_values(df):

    print("\n2. INFINITE VALUE ANALYSIS")

    numeric = df.select_dtypes(
        include=np.number
    )

    infinite = np.isinf(numeric).sum()

    infinite = infinite[infinite > 0]

    if infinite.empty:

        print("No infinite values.")

    else:

        print(infinite)


# =====================================================
# 3. FEATURE DISTRIBUTION
# =====================================================

def check_feature_distributions(df):

    print("\n3. FEATURE DISTRIBUTIONS")

    features = [

        "speed",
        "speed_mps",
        "acceleration",
        "deceleration",
        "throttle",
        "brake",
        "rpm",
        "coordinate_displacement",
        "coordinate_velocity_proxy",
        "speed_variation"

    ]

    available = [
        col for col in features
        if col in df.columns
    ]

    print(
        df[available].describe().round(3)
    )


# =====================================================
# 4. PHYSICAL RANGE CHECKS
# =====================================================

def check_physical_ranges(df):

    print("\n4. PHYSICAL RANGE CHECKS")

    checks = {

        "speed": (0, 400),

        "throttle": (0, 100),

        "brake": (0, 100),

        "n_gear": (0, 10),

        "rpm": (0, 20000),

    }

    for column, (minimum, maximum) in checks.items():

        if column not in df.columns:
            continue

        invalid = (
            (df[column] < minimum)
            | (df[column] > maximum)
        )

        print(
            f"{column}: "
            f"{invalid.sum()} observations "
            f"outside [{minimum}, {maximum}]"
        )


# =====================================================
# 5. OUTLIER INVESTIGATION
# =====================================================

def investigate_outliers(df):

    print("\n5. OUTLIER INVESTIGATION")

    features = [

        "acceleration",
        "deceleration",
        "coordinate_displacement",
        "coordinate_velocity_proxy"

    ]

    for column in features:

        if column not in df.columns:
            continue

        series = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)

        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr

        upper = q3 + 1.5 * iqr

        outliers = (
            (series < lower)
            | (series > upper)
        ).sum()

        print(f"\n{column}")

        print("Lower bound:", round(lower, 3))

        print("Upper bound:", round(upper, 3))

        print("Potential outliers:", outliers)


# =====================================================
# 6. LAP SUMMARY VALIDATION
# =====================================================

def validate_lap_summary():

    print("\n6. LAP SUMMARY VALIDATION")

    path = FEATURE_DIR / "lap_feature_summary.csv"

    df = pd.read_csv(path)

    print("\nLap summary shape:", df.shape)

    print("\nLaps per driver:")

    print(
        df.groupby("driver_acronym")[
            "lap_number"
        ].nunique()
    )

    print("\nDuplicate driver-lap combinations:")

    duplicates = df.duplicated(
        subset=[
            "driver_acronym",
            "lap_number"
        ]
    ).sum()

    print(duplicates)


# =====================================================
# 7. DRIVER COMPARISON
# =====================================================

def compare_drivers():

    print("\n7. DRIVER COMPARISON")

    path = FEATURE_DIR / "driver_feature_summary.csv"

    df = pd.read_csv(path)

    print(
        df.to_string(index=False)
    )


# =====================================================
# MAIN
# =====================================================

def main():

    print("\nF1 TELEMETRY FEATURE VALIDATION")

    print("BAHRAIN 2024")

    print("=" * 65)

    for acronym, filename in FILES.items():

        df = load_features(
            acronym,
            filename
        )

        check_missing_values(df)

        check_infinite_values(df)

        check_feature_distributions(df)

        check_physical_ranges(df)

        investigate_outliers(df)

    validate_lap_summary()

    compare_drivers()

    print("\n" + "=" * 65)

    print("FEATURE VALIDATION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":

    main()