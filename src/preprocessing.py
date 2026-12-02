
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "raw" / "synthetic_viewing_events_raw.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "cleaned_viewing_events.csv"


def preprocess_viewing_data():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

    print("Loading raw viewing data...")

    df = pd.read_csv(RAW_FILE)

    initial_rows = len(df)

    print(f"Initial records: {initial_rows}")

    # Remove duplicate events
    df = df.drop_duplicates(subset=["event_id"])

    # Handle missing viewing duration using content-type median
    df["watch_duration_minutes"] = (
        df.groupby("content_type")["watch_duration_minutes"]
        .transform(lambda x: x.fillna(x.median()))
    )

    # Handle missing region
    df["region"] = df["region"].fillna("Unknown")

    # Handle missing genre
    df["genre"] = df["genre"].fillna("Unknown")

    # Remove records with invalid duration
    df = df[
        (df["watch_duration_minutes"] > 0) &
        (df["content_duration_minutes"] > 0)
    ]

    # Recalculate completion rate
    df["completion_rate"] = (
        df["watch_duration_minutes"] /
        df["content_duration_minutes"]
    ).clip(upper=1.0).round(2)

    # Convert date column
    df["viewing_date"] = pd.to_datetime(
        df["viewing_date"], errors="coerce"
    )

    df = df.dropna(subset=["viewing_date"])

    df["is_weekend"] = df["viewing_date"].dt.weekday >= 5

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing completed!")
    print(f"Initial records: {initial_rows}")
    print(f"Final records: {len(df)}")
    print(f"Duplicates removed: {initial_rows - len(df)}")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")
    print(f"Saved cleaned data at: {OUTPUT_FILE}")

    return df


if __name__ == "__main__":
    preprocess_viewing_data()
