
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_viewing_events.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"


def run_segmentation():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading viewing data...")

    df = pd.read_csv(DATA_FILE)

    # Aggregate viewer behaviour
    viewers = df.groupby("viewer_id").agg(
        total_views=("event_id", "count"),
        avg_watch_duration=("watch_duration_minutes", "mean"),
        avg_completion_rate=("completion_rate", "mean"),
        unique_genres=("genre", "nunique"),
        unique_devices=("device", "nunique")
    ).reset_index()

    features = [
        "total_views",
        "avg_watch_duration",
        "avg_completion_rate",
        "unique_genres",
        "unique_devices"
    ]

    X = viewers[features].to_numpy(dtype=float)

    # Standardization using NumPy
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1

    X_scaled = (X - mean) / std

    # NumPy-based K-Means
    rng = np.random.default_rng(42)

    n_clusters = 4
    centroids = X_scaled[
        rng.choice(len(X_scaled), n_clusters, replace=False)
    ]

    for iteration in range(100):

        distances = np.linalg.norm(
            X_scaled[:, None, :] - centroids[None, :, :],
            axis=2
        )

        labels = np.argmin(distances, axis=1)

        new_centroids = np.array([
            X_scaled[labels == i].mean(axis=0)
            if np.any(labels == i)
            else centroids[i]
            for i in range(n_clusters)
        ])

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    viewers["segment"] = labels

    # Save viewer-level segments
    viewers.to_csv(
        OUTPUT_DIR / "viewer_segments.csv",
        index=False
    )

    # Segment summary
    summary = viewers.groupby("segment").agg(
        viewers=("viewer_id", "count"),
        avg_views=("total_views", "mean"),
        avg_watch_duration=("avg_watch_duration", "mean"),
        avg_completion_rate=("avg_completion_rate", "mean")
    ).reset_index()

    summary.to_csv(
        OUTPUT_DIR / "segment_summary.csv",
        index=False
    )

    # Save model parameters
    model_data = {
        "centroids": centroids,
        "mean": mean,
        "std": std,
        "features": features,
        "n_clusters": n_clusters
    }

    with open(MODEL_DIR / "viewer_kmeans.pkl", "wb") as file:
        pickle.dump(model_data, file)

    print("\nViewer segmentation completed!")
    print(f"Total viewers segmented: {len(viewers)}")
    print(f"Number of segments: {n_clusters}")
    print(f"Iterations: {iteration + 1}")
    print("\nSegment Summary:")
    print(summary.to_string(index=False))

    print("\nOutputs saved successfully!")

    return viewers


if __name__ == "__main__":
    run_segmentation()
