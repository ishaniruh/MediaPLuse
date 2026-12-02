
import random
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

NETFLIX_FILE = RAW_DIR / "netflix_titles.csv"
OUTPUT_FILE = RAW_DIR / "synthetic_viewing_events_raw.csv"


def generate_viewing_events():
    random.seed(42)

    if not NETFLIX_FILE.exists():
        raise FileNotFoundError(
            f"Netflix dataset not found: {NETFLIX_FILE}"
        )

    print("Loading Netflix dataset...")

    content_df = pd.read_csv(NETFLIX_FILE)
    content_df = content_df.dropna(subset=["title", "type"])

    content_df["listed_in"] = content_df["listed_in"].fillna("Unknown")

    content_df = content_df.reset_index(drop=True)

    viewers = {}

    age_groups = ["18-24", "25-34", "35-44", "45-54", "55+"]
    regions = ["North", "South", "East", "West", "Central"]
    devices = ["Mobile", "Smart TV", "Laptop", "Tablet"]

    for viewer_id in range(1, 5001):
        viewers[viewer_id] = {
            "age_group": random.choice(age_groups),
            "region": random.choice(regions),
        }

    events = []

    start_date = datetime(2025, 1, 1)

    print("Generating 50,000 synthetic viewing events...")

    for event_id in range(1, 50001):

        viewer_id = random.randint(1, 5000)

        content = content_df.iloc[
            random.randint(0, len(content_df) - 1)
        ]

        content_type = content["type"]

        if content_type == "Movie":
            duration = random.randint(30, 180)
        else:
            duration = random.randint(15, 90)

        watch_duration = random.randint(
            max(1, duration // 4),
            duration
        )

        completion_rate = round(
            min(watch_duration / duration, 1.0), 2
        )

        viewing_date = start_date + timedelta(
            days=random.randint(0, 364)
        )

        region = viewers[viewer_id]["region"]

        # Introduce missing values for preprocessing practice
        if random.random() < 0.03:
            watch_duration = None

        if random.random() < 0.02:
            region = None

        events.append({
            "event_id": event_id,
            "viewer_id": viewer_id,
            "content_id": content.get("show_id", "Unknown"),
            "title": content["title"],
            "content_type": content_type,
            "genre": content["listed_in"].split(",")[0].strip(),
            "viewing_date": viewing_date.strftime("%Y-%m-%d"),
            "region": region,
            "age_group": viewers[viewer_id]["age_group"],
            "device": random.choice(devices),
            "watch_duration_minutes": watch_duration,
            "content_duration_minutes": duration,
            "completion_rate": completion_rate,
            "is_weekend": viewing_date.weekday() >= 5,
            "platform": "Netflix"
        })

    events_df = pd.DataFrame(events)

    events_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSynthetic viewing data generated successfully!")
    print(f"Total events: {len(events_df)}")
    print(f"Unique viewers: {events_df['viewer_id'].nunique()}")
    print(f"Saved at: {OUTPUT_FILE}")

    return events_df


if __name__ == "__main__":
    generate_viewing_events()
