import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    BASE_DIR /
    "data" /
    "processed" /
    "bahrain_2024" /
    "features"
)

MAX_EVENT_GAP = 0.5
MIN_EVENT_OBSERVATIONS = 3


def diagnose_driver(driver):

    path = FEATURE_DIR / f"{driver}_features.csv"

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"], utc=True)

    df = df.sort_values("date").reset_index(drop=True)

    braking = df[df["brake_active"] == 1].copy()

    braking["gap"] = (
        braking["date"].diff().dt.total_seconds()
    )

    braking["new_event"] = (
        braking["gap"].isna() |
        (braking["gap"] > MAX_EVENT_GAP)
    )

    braking["event_id"] = braking["new_event"].cumsum()

    print("\n" + "=" * 65)
    print(f"BOUNDARY DIAGNOSTICS: {driver}")
    print("=" * 65)

    for event_id, group in braking.groupby("event_id"):

        if len(group) < MIN_EVENT_OBSERVATIONS:
            continue

        first_index = group.index[0]
        last_index = group.index[-1]

        if first_index == 0 or last_index == len(df) - 1:
            continue

        before = df.iloc[first_index - 1]
        first = df.loc[first_index]
        last = df.loc[last_index]
        after = df.iloc[last_index + 1]

        print(f"\nEvent ID: {event_id}")

        for label, row in [
            ("Before", before),
            ("First brake", first),
            ("Last brake", last),
            ("After", after)
        ]:

            print(
                f"{label:12} | "
                f"Time: {row['date']} | "
                f"Speed: {row['speed']} | "
                f"Brake: {row['brake']}"
            )

        print(
            "Pre-to-entry time gap:",
            (first["date"] - before["date"]).total_seconds()
        )

        print(
            "Exit-to-post time gap:",
            (after["date"] - last["date"]).total_seconds()
        )


if __name__ == "__main__":

    for driver in ["VER", "LEC"]:
        diagnose_driver(driver)