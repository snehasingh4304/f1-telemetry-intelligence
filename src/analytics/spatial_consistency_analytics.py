import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "bahrain_2024"
    / "features"
)

OUTPUT_DIR = FEATURE_DIR / "spatial_analysis"


def analyze_driver(driver):

    df = pd.read_csv(
        FEATURE_DIR / f"{driver}_features.csv"
    )

    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    df["time_gap"] = df["date"].diff().dt.total_seconds()

    df["dx"] = df["x"].diff()
    df["dy"] = df["y"].diff()

    df["coordinate_jump"] = np.sqrt(
        df["dx"] ** 2 + df["dy"] ** 2
    )

    df["coordinate_speed"] = (
        df["coordinate_jump"] / df["time_gap"]
    )

    # Convert vehicle speed from km/h to m/s
    df["speed_mps"] = df["speed"] / 3.6

    # Remove invalid observations
    valid = df[
        (df["time_gap"] > 0)
        & df["coordinate_speed"].notna()
        & df["speed_mps"].notna()
    ].copy()

    correlation = valid[
        ["coordinate_speed", "speed_mps"]
    ].corr().iloc[0, 1]

    print(f"\n{'=' * 50}")
    print(f"SPATIAL CONSISTENCY: {driver}")
    print(f"{'=' * 50}")

    print(f"Correlation: {correlation:.4f}")

    print("\nCoordinate rate vs vehicle speed:")
    print(
        valid[
            ["coordinate_speed", "speed_mps"]
        ].describe()
    )

    # Scatter plot
    plt.figure(figsize=(9, 6))

    plt.scatter(
        valid["speed_mps"],
        valid["coordinate_speed"],
        alpha=0.6
    )

    plt.xlabel("Vehicle Speed (m/s)")
    plt.ylabel("Coordinate Movement Rate (coordinate units/s)")

    plt.title(
        f"{driver}: Vehicle Speed vs Coordinate Movement Rate"
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        OUTPUT_DIR / f"{driver}_spatial_consistency.png",
        dpi=300
    )

    plt.show()


def main():

    for driver in ["VER", "LEC"]:
        analyze_driver(driver)


if __name__ == "__main__":
    main()