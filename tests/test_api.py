
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["project"] == "MediaPulse"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_tables():
    response = client.get("/tables")
    assert response.status_code == 200


def test_kpis():
    response = client.get("/kpis")
    assert response.status_code == 200

    data = response.json()
    assert data["total_views"] > 0
    assert data["unique_viewers"] > 0
    assert data["total_watch_minutes"] >= 0
    assert 0 <= data["avg_completion_percentage"] <= 100


def test_regions():
    response = client.get("/regions")
    assert response.status_code == 200


def test_genres():
    response = client.get("/genres")
    assert response.status_code == 200


def test_devices():
    response = client.get("/devices")
    assert response.status_code == 200


def test_segments():
    response = client.get("/segments?limit=10")
    assert response.status_code == 200


def test_segments_summary():
    response = client.get("/segments/summary")
    assert response.status_code == 200


def test_invalid_table():
    response = client.get("/tables/invalid_table")
    assert response.status_code == 404


def test_invalid_segment_limit():
    response = client.get("/segments?limit=0")
    assert response.status_code == 422
