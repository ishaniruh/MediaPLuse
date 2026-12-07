
import sqlite3
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "mediapulse.db"
MODEL_PATH = BASE_DIR / "models" / "completion_model.pkl"


# Load ML Model
try:
    completion_model = joblib.load(MODEL_PATH)
    print("Completion prediction model loaded successfully!")

except Exception as error:
    completion_model = None
    print(f"Model loading error: {error}")


app = FastAPI(
    title="MediaPulse API",
    description="Media Audience Analytics and ML Prediction API",
    version="2.0.0"
)


# Prediction Input Schema
class PredictionInput(BaseModel):
    genre: str
    content_type: str
    region: str
    age_group: str
    device: str
    content_duration_minutes: float = Field(gt=0)
    is_weekend: int = Field(ge=0, le=1)
    platform: str


# Database Connection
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


# Home Endpoint
@app.get("/")
def home():

    return {
        "project": "MediaPulse",
        "message": "MediaPulse API is running",
        "version": "2.0.0"
    }


# Health Check
@app.get("/health")
def health():

    try:
        tables = get_tables()

        return {
            "status": "healthy",
            "database": "connected",
            "tables_available": len(tables),
            "ml_model_loaded": completion_model is not None
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# List Tables
@app.get("/tables")
def list_tables():

    return {
        "tables": get_tables()
    }


# KPI Endpoint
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


# Region Analytics
@app.get("/regions")
def get_regions():

    return read_table("spark_region_summary")


# Genre Analytics
@app.get("/genres")
def get_genres():

    return read_table("spark_genre_summary")


# Device Analytics
@app.get("/devices")
def get_devices():

    return read_table("spark_device_summary")


# Viewer Segments
@app.get("/segments")
def get_segments(
    limit: int = Query(default=100, ge=1, le=1000)
):

    return read_table("viewer_segments", limit)


@app.get("/segments/summary")
def get_segment_summary():

    return read_table("segment_summary")


# Read Table Data
@app.get("/tables/{table_name}")
def get_table_data(
    table_name: str,
    limit: int = Query(default=100, ge=1, le=1000)
):

    return {
        "table": table_name,
        "data": read_table(table_name, limit)
    }


# ML Prediction Endpoint
@app.post("/predict")
def predict_completion(data: PredictionInput):

    if completion_model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not available."
        )

    try:

        input_data = pd.DataFrame([{
            "genre": data.genre,
            "content_type": data.content_type,
            "region": data.region,
            "age_group": data.age_group,
            "device": data.device,
            "content_duration_minutes":
                data.content_duration_minutes,
            "is_weekend": data.is_weekend,
            "platform": data.platform
        }])

        prediction = completion_model.predict(input_data)[0]

        prediction = max(0, min(1, float(prediction)))

        return {
            "model": "Gradient Boosting",
            "predicted_completion_rate": round(
                prediction, 4
            ),
            "predicted_completion_percentage": round(
                prediction * 100, 2
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
