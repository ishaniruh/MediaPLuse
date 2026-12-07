
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "cleaned_viewing_events.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "ml_completion_dataset.csv"


def generate_ml_dataset():

    print("Loading cleaned viewing events...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run preprocessing.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Original records: {len(df)}")

    # Keep only required input features
    features = [
        "genre",
        "content_type",
        "region",
        "age_group",
        "device",
        "content_duration_minutes",
        "is_weekend",
        "platform"
    ]

    df = df[features].copy()

    # Handle missing values
    categorical_columns = [
        "genre",
        "content_type",
        "region",
        "age_group",
        "device",
        "platform"
    ]

    for column in categorical_columns:
        df[column] = df[column].fillna("Unknown").astype(str)

    df["content_duration_minutes"] = pd.to_numeric(
        df["content_duration_minutes"],
        errors="coerce"
    )

    df["is_weekend"] = (
        df["is_weekend"]
        .astype(str)
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0})
    )

    df = df.dropna(
        subset=["content_duration_minutes", "is_weekend"]
    )

    df = df[df["content_duration_minutes"] > 0]

    # Reproducible random variation
    rng = np.random.default_rng(42)

    # Genre-based simulated behaviour
    genre_effects = {
        genre: rng.uniform(-0.08, 0.08)
        for genre in sorted(df["genre"].unique())
    }

    genre_effect = df["genre"].map(genre_effects)

    # Device-based effects
    device_effects = {
        "Mobile": -0.03,
        "Smart TV": 0.08,
        "Laptop": 0.04,
        "Tablet": 0.01
    }

    device_effect = (
        df["device"]
        .map(device_effects)
        .fillna(0)
    )

    # Age-group effects
    age_effects = {
        "18-24": 0.06,
        "25-34": 0.04,
        "35-44": 0.02,
        "45-54": 0.00,
        "55+": -0.02
    }

    age_effect = (
        df["age_group"]
        .map(age_effects)
        .fillna(0)
    )

    # Content type effects
    content_effects = {
        "Movie": 0.03,
        "TV Show": -0.02
    }

    content_effect = (
        df["content_type"]
        .map(content_effects)
        .fillna(0)
    )

    # Region effects
    region_effects = {
        "North": 0.02,
        "South": 0.04,
        "East": -0.02,
        "West": 0.03,
        "Central": 0.00
    }

    region_effect = (
        df["region"]
        .map(region_effects)
        .fillna(0)
    )

    # Duration effect
    duration_effect = np.where(
        df["content_duration_minutes"] > 120,
        -0.07,
        np.where(
            df["content_duration_minutes"] < 45,
            0.04,
            0.00
        )
    )

    # Weekend effect
    weekend_effect = df["is_weekend"] * 0.04

    # Random variation
    noise = rng.normal(0, 0.04, size=len(df))

    # Generate simulated completion target
    completion_rate = (
        0.65
        + genre_effect
        + device_effect
        + age_effect
        + content_effect
        + region_effect
        + duration_effect
        + weekend_effect
        + noise
    )

    # Keep completion rate within valid range
    df["completion_rate"] = np.clip(
        completion_rate, 0.10, 1.00
    ).round(2)

    # Save ML dataset
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nML dataset generated successfully!")

    print(f"Total records: {len(df)}")

    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nCompletion rate statistics:")
    print(df["completion_rate"].describe())

    print("\nMissing values:")
    print(df.isnull().sum())

    print(f"\nSaved dataset at: {OUTPUT_FILE}")

    return df


if __name__ == "__main__":
    generate_ml_dataset()
