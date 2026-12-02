
import sqlite3
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = DATA_DIR / "mediapulse.db"


def load_csv_to_database(connection, file_path, table_name):
    if file_path.exists():
        df = pd.read_csv(file_path)
        df.to_sql(table_name, connection, if_exists="replace", index=False)
        print(f"Loaded {table_name}: {len(df)} rows")
        return len(df)

    print(f"Skipped missing file: {file_path.name}")
    return 0


def run_database():

    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    files = {
        "viewing_events": DATA_DIR / "processed" / "cleaned_viewing_events.csv",

        "daily_trends": OUTPUT_DIR / "daily_trends.csv",
        "demographic_analysis": OUTPUT_DIR / "demographic_analysis.csv",
        "device_analysis": OUTPUT_DIR / "device_analysis.csv",
        "genre_analysis": OUTPUT_DIR / "genre_analysis.csv",
        "powerbi_kpis": OUTPUT_DIR / "powerbi_kpis.csv",
        "sampling_representation": OUTPUT_DIR / "sampling_representation.csv",
        "stratified_sample": OUTPUT_DIR / "stratified_sample.csv",

        "viewer_segments": OUTPUT_DIR / "viewer_segments.csv",
        "segment_summary": OUTPUT_DIR / "segment_summary.csv",

        "spark_region_summary": OUTPUT_DIR / "spark_region_summary.csv",
        "spark_genre_summary": OUTPUT_DIR / "spark_genre_summary.csv",
        "spark_device_summary": OUTPUT_DIR / "spark_device_summary.csv"
    }

    print("Connecting to SQLite database...")

    with sqlite3.connect(DB_PATH) as connection:

        for table_name, file_path in files.items():
            load_csv_to_database(
                connection,
                file_path,
                table_name
            )

        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",
            connection
        )

    print("\nDatabase tables:")
    print(tables.to_string(index=False))

    print("\nDatabase successfully updated!")
    print("Database location:", DB_PATH)


if __name__ == "__main__":
    run_database()
