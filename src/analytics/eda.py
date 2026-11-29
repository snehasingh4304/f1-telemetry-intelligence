import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

DATA_DIR = Path("data/raw/bahrain_2024")
OUTPUT_DIR = Path("data/processed/bahrain_2024")

VER_PATH = DATA_DIR / "VER_telemetry.csv"
LEC_PATH = DATA_DIR / "LEC_telemetry.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD TELEMETRY DATA
# =====================================================

def load_telemetry():

    print("\nLoading F1 telemetry datasets...")

    if not VER_PATH.exists():
        raise FileNotFoundError(f"Missing file: {VER_PATH}")

    if not LEC_PATH.exists():
        raise FileNotFoundError(f"Missing file: {LEC_PATH}")

    ver = pd.read_csv(VER_PATH)
    lec = pd.read_csv(LEC_PATH)

    # Convert timestamps
    ver["date"] = pd.to_datetime(ver["date"], utc=True)
    lec["date"] = pd.to_datetime(lec["date"], utc=True)

    # Ensure numerical columns are numeric
    numeric_columns = [
        "speed",
        "throttle",
        "brake",
        "rpm",
        "n_gear",
        "drs"
    ]

    for df in [ver, lec]:

        for column in numeric_columns:

            if column in df.columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        # Calculate elapsed time
        df["elapsed_time"] = (
            df["date"] - df["date"].min()
        ).dt.total_seconds()

    print("Datasets loaded successfully!")

    print(f"Verstappen shape: {ver.shape}")
    print(f"Leclerc shape: {lec.shape}")

    return ver, lec


# =====================================================
# 3. DATA QUALITY ANALYSIS
# =====================================================

def data_quality_report(df, driver):

    print(f"\n{'=' * 60}")
    print(f"DATA QUALITY REPORT: {driver}")
    print("=" * 60)

    print("\nDataset dimensions:")
    print(df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDuplicate timestamps:")
    print(df["date"].duplicated().sum())

    print("\nStatistical summary:")

    columns = [
        col for col in
        ["speed", "throttle", "brake", "rpm", "n_gear"]
        if col in df.columns
    ]

    print(df[columns].describe())

    # Basic domain checks
    print("\nBasic telemetry validation:")

    if "speed" in df.columns:
        print(
            "Negative speed values:",
            (df["speed"] < 0).sum()
        )

    if "throttle" in df.columns:
        print(
            "Throttle outside 0-100:",
            (
                (df["throttle"] < 0) |
                (df["throttle"] > 100)
            ).sum()
        )

    if "rpm" in df.columns:
        print(
            "Negative RPM values:",
            (df["rpm"] < 0).sum()
        )


# =====================================================
# 4. TELEMETRY SAMPLING ANALYSIS
# =====================================================

def sampling_analysis(df, driver):

    time_diff = (
        df["date"]
        .sort_values()
        .diff()
        .dt.total_seconds()
    )

    time_diff = time_diff.dropna()

    print(f"\n{'=' * 60}")
    print(f"TELEMETRY SAMPLING ANALYSIS: {driver}")
    print("=" * 60)

    if time_diff.empty:

        print("Insufficient timestamp data.")
        return

    median_interval = time_diff.median()

    print(
        "Average interval:",
        round(time_diff.mean(), 4),
        "seconds"
    )

    print(
        "Median interval:",
        round(median_interval, 4),
        "seconds"
    )

    if median_interval > 0:

        print(
            "Approximate sampling frequency:",
            round(1 / median_interval, 2),
            "Hz"
        )


# =====================================================
# 5. GENERIC TELEMETRY COMPARISON PLOT
# =====================================================

def create_comparison_plot(
    ver,
    lec,
    column,
    title,
    yaxis_title,
    filename
):

    if column not in ver.columns or column not in lec.columns:

        print(f"Skipping {column}: column unavailable.")
        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ver["elapsed_time"],
            y=ver[column],
            mode="lines",
            name="Max Verstappen",
            line=dict(width=2)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=lec["elapsed_time"],
            y=lec[column],
            mode="lines",
            name="Charles Leclerc",
            line=dict(width=2)
        )
    )

    fig.update_layout(

        title=title,

        xaxis_title="Elapsed Time (seconds)",

        yaxis_title=yaxis_title,

        template="plotly_dark",

        hovermode="x unified",

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),

        height=550
    )

    output_path = OUTPUT_DIR / filename

    fig.write_html(str(output_path))

    print(f"Visualization saved: {output_path}")


# =====================================================
# 6. TELEMETRY VISUALIZATION MODULE
# =====================================================

def generate_visualizations(ver, lec):

    print("\nGenerating telemetry visualizations...")

    # Speed comparison
    create_comparison_plot(
        ver,
        lec,
        "speed",
        "F1 Speed Comparison",
        "Speed (km/h)",
        "speed_comparison.html"
    )

    # Throttle comparison
    create_comparison_plot(
        ver,
        lec,
        "throttle",
        "F1 Throttle Application Comparison",
        "Throttle (%)",
        "throttle_comparison.html"
    )

    # Braking comparison
    create_comparison_plot(
        ver,
        lec,
        "brake",
        "F1 Braking Behaviour Comparison",
        "Brake Status",
        "brake_comparison.html"
    )

    # RPM comparison
    create_comparison_plot(
        ver,
        lec,
        "rpm",
        "F1 Engine RPM Comparison",
        "RPM",
        "rpm_comparison.html"
    )

    # Gear comparison
    create_comparison_plot(
        ver,
        lec,
        "n_gear",
        "F1 Gear Selection Comparison",
        "Gear",
        "gear_comparison.html"
    )


# =====================================================
# 7. DRIVER PERFORMANCE SUMMARY
# =====================================================

def driver_summary(df, driver):

    print(f"\n{'=' * 60}")
    print(f"DRIVER PERFORMANCE SUMMARY: {driver}")
    print("=" * 60)

    metrics = [
        "speed",
        "throttle",
        "rpm"
    ]

    for metric in metrics:

        if metric in df.columns:

            print(f"\n{metric.upper()}")

            print("Average:", round(df[metric].mean(), 2))
            print("Maximum:", round(df[metric].max(), 2))
            print("Minimum:", round(df[metric].min(), 2))

    if "brake" in df.columns:

        print(
            "\nBrake-active samples:",
            int((df["brake"] > 0).sum())
        )


# =====================================================
# 8. MAIN EXECUTION
# =====================================================

def main():

    print("\n")
    print("=" * 60)
    print("       F1 TELEMETRY INTELLIGENCE - EDA")
    print("       Bahrain Grand Prix 2024")
    print("=" * 60)

    # Load datasets
    ver, lec = load_telemetry()

    # Data quality
    data_quality_report(ver, "MAX VERSTAPPEN")
    data_quality_report(lec, "CHARLES LECLERC")

    # Sampling analysis
    sampling_analysis(ver, "MAX VERSTAPPEN")
    sampling_analysis(lec, "CHARLES LECLERC")

    # Driver summaries
    driver_summary(ver, "MAX VERSTAPPEN")
    driver_summary(lec, "CHARLES LECLERC")

    # Generate visualizations
    generate_visualizations(ver, lec)

    print("\n")
    print("=" * 60)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()