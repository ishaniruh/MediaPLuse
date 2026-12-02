
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_viewing_events.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_analysis():

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_FILE}")

    print("Loading cleaned viewing data...")

    df = pd.read_csv(DATA_FILE)
    df["viewing_date"] = pd.to_datetime(df["viewing_date"])

    # 1. Overall KPIs
    kpis = pd.DataFrame({
        "Metric": [
            "Total Viewing Events",
            "Unique Viewers",
            "Unique Content Titles",
            "Average Watch Duration",
            "Average Completion Rate"
        ],
        "Value": [
            len(df),
            df["viewer_id"].nunique(),
            df["title"].nunique(),
            round(df["watch_duration_minutes"].mean(), 2),
            round(df["completion_rate"].mean() * 100, 2)
        ]
    })

    kpis.to_csv(OUTPUT_DIR / "powerbi_kpis.csv", index=False)

    # 2. Genre Analysis
    genre_analysis = (
        df.groupby("genre")
        .agg(
            total_views=("event_id", "count"),
            unique_viewers=("viewer_id", "nunique"),
            avg_watch_duration=("watch_duration_minutes", "mean")
        )
        .reset_index()
        .sort_values("total_views", ascending=False)
    )

    genre_analysis.to_csv(
        OUTPUT_DIR / "genre_analysis.csv", index=False
    )

    # 3. Daily Viewing Trends
    daily_trends = (
        df.groupby("viewing_date")
        .agg(
            total_views=("event_id", "count"),
            unique_viewers=("viewer_id", "nunique"),
            total_watch_minutes=("watch_duration_minutes", "sum")
        )
        .reset_index()
    )

    daily_trends.to_csv(
        OUTPUT_DIR / "daily_trends.csv", index=False
    )

    # 4. Demographic Analysis
    demographic_analysis = (
        df.groupby("age_group")
        .agg(
            total_views=("event_id", "count"),
            unique_viewers=("viewer_id", "nunique"),
            avg_watch_duration=("watch_duration_minutes", "mean"),
            avg_completion_rate=("completion_rate", "mean")
        )
        .reset_index()
    )

    demographic_analysis.to_csv(
        OUTPUT_DIR / "demographic_analysis.csv", index=False
    )

    # 5. Device Analysis
    device_analysis = (
        df.groupby("device")
        .agg(
            total_views=("event_id", "count"),
            avg_watch_duration=("watch_duration_minutes", "mean")
        )
        .reset_index()
    )

    device_analysis.to_csv(
        OUTPUT_DIR / "device_analysis.csv", index=False
    )

    # 6. Stratified Sampling by Age Group
    sample_size = min(1000, len(df))

    sample_df = (
        df.groupby("age_group", group_keys=False)
        .apply(
            lambda group: group.sample(
                n=max(1, round(sample_size * len(group) / len(df))),
                random_state=42
            ),
            include_groups=True
        )
    )

    sample_df.to_csv(
        OUTPUT_DIR / "stratified_sample.csv", index=False
    )

    # 7. Representation Comparison
    population = (
        df["age_group"].value_counts(normalize=True)
        .mul(100).rename("population_percentage")
    )

    sample = (
        sample_df["age_group"].value_counts(normalize=True)
        .mul(100).rename("sample_percentage")
    )

    representation = pd.concat(
        [population, sample], axis=1
    ).fillna(0)

    representation["difference_percentage_points"] = (
        representation["sample_percentage"] -
        representation["population_percentage"]
    )

    representation.to_csv(
        OUTPUT_DIR / "sampling_representation.csv"
    )

    # 8. Genre Chart
    top_genres = genre_analysis.head(10)

    plt.figure(figsize=(11, 6))
    plt.bar(
        top_genres["genre"],
        top_genres["total_views"]
    )
    plt.title("Top 10 Genres by Viewing Events")
    plt.xlabel("Genre")
    plt.ylabel("Viewing Events")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_genres.png", dpi=150)
    plt.close()

    # 9. Daily Trend Chart
    plt.figure(figsize=(12, 5))
    plt.plot(
        daily_trends["viewing_date"],
        daily_trends["total_views"]
    )
    plt.title("Daily Viewing Trends")
    plt.xlabel("Date")
    plt.ylabel("Viewing Events")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_trends.png", dpi=150)
    plt.close()

    print("\nEDA and statistical sampling completed!")
    print(f"Total records analysed: {len(df)}")
    print(f"Unique viewers: {df['viewer_id'].nunique()}")
    print(f"Sample records: {len(sample_df)}")
    print(f"Outputs saved in: {OUTPUT_DIR}")

    return df


if __name__ == "__main__":
    run_analysis()
