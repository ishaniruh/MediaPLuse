
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "mediapulse.db"

app = FastAPI(
    title="MediaPulse API",
    description="Media Audience Analytics and Viewership Insights API",
    version="1.0.0"
)


def get_connection():
    if not DB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Database not found. Run the pipeline first."
        )

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def get_tables():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

    return [row["name"] for row in rows]


def read_table(table_name: str, limit: int = 1000):
    allowed_tables = get_tables()

    if table_name not in allowed_tables:
        raise HTTPException(
            status_code=404,
            detail=f"Table '{table_name}' not found."
        )

    with get_connection() as conn:
        rows = conn.execute(
            f'SELECT * FROM "{table_name}" LIMIT ?',
            (limit,)
        ).fetchall()

    return [dict(row) for row in rows]


def table_exists(table_name: str):
    return table_name in get_tables()


def require_table(table_name: str):
    if not table_exists(table_name):
        raise HTTPException(
            status_code=404,
            detail=f"Table '{table_name}' is not available."
        )


@app.get("/")
def home():
    return {
        "project": "MediaPulse",
        "message": "MediaPulse API is running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    try:
        tables = get_tables()
        return {
            "status": "healthy",
            "database": "connected",
            "tables_available": len(tables)
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.get("/tables")
def list_tables():
    return {
        "tables": get_tables()
    }


@app.get("/kpis")
def get_kpis():
    require_table("viewing_events")

    with get_connection() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) AS total_views,
                COUNT(DISTINCT viewer_id) AS unique_viewers,
                COALESCE(SUM(watch_duration_minutes), 0)
                    AS total_watch_minutes,
                COALESCE(AVG(completion_rate), 0)
                    AS avg_completion_rate
            FROM viewing_events
        """).fetchone()

    return {
        "total_views": row["total_views"],
        "unique_viewers": row["unique_viewers"],
        "total_watch_minutes": round(
            row["total_watch_minutes"], 2
        ),
        "avg_completion_percentage": round(
            row["avg_completion_rate"] * 100, 2
        )
    }


@app.get("/regions")
def get_regions():
    return read_table("spark_region_summary")


@app.get("/genres")
def get_genres():
    return read_table("spark_genre_summary")


@app.get("/devices")
def get_devices():
    return read_table("spark_device_summary")


@app.get("/segments")
def get_segments(
    limit: int = Query(default=100, ge=1, le=1000)
):
    return read_table("viewer_segments", limit)


@app.get("/segments/summary")
def get_segment_summary():
    return read_table("segment_summary")


@app.get("/tables/{table_name}")
def get_table_data(
    table_name: str,
    limit: int = Query(default=100, ge=1, le=1000)
):
    return {
        "table": table_name,
        "data": read_table(table_name, limit)
    }
