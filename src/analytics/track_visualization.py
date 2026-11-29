import pandas as pd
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

OUTPUT_DIR = (
    FEATURE_DIR
    / "braking_analysis"
    / "visualizations"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, ax = plt.subplots(figsize=(13, 10))

    drivers = {
        "VER": "VER_features.csv",
        "LEC": "LEC_features.csv"
    }

    for driver, filename in drivers.items():

        df = pd.read_csv(
            FEATURE_DIR / filename
        )

        # Plot complete telemetry trajectory
        ax.plot(
            df["x"],
            df["y"],
            label=f"{driver} track trajectory",
            linewidth=1.5
        )

        # Highlight braking observations
        braking = df[df["brake_active"] == 1]

        ax.scatter(
            braking["x"],
            braking["y"],
            label=f"{driver} braking",
            s=18,
            alpha=0.8
        )

        # Mark braking event initiation
        events = pd.read_csv(
            FEATURE_DIR
            / "braking_analysis"
            / "braking_location_events.csv"
        )

        events = events[
            events["driver"] == driver
        ]

        ax.scatter(
            events["start_x"],
            events["start_y"],
            marker="X",
            s=90,
            label=f"{driver} braking initiation"
        )

    ax.set_title(
        "Bahrain 2024 - F1 Telemetry and Braking Locations"
    )

    ax.set_xlabel("Track X coordinate")
    ax.set_ylabel("Track Y coordinate")

    ax.set_aspect("equal", adjustable="datalim")

    ax.grid(True, alpha=0.3)

    ax.legend()

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / "bahrain_braking_map.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nTrack visualisation saved:")
    print(output_path)

    plt.show()


if __name__ == "__main__":
    main()