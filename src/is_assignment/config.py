"""Shared configuration for the clustering benchmark and Streamlit app."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_DATA_PATH = PACKAGE_DIR / "dataset" / "dataset.csv"
ARTIFACTS_DIR = PACKAGE_DIR / "artifacts"

BENCHMARK_SAMPLE_PATH = ARTIFACTS_DIR / "benchmark_sample.csv"
BENCHMARK_SCALED_PATH = ARTIFACTS_DIR / "benchmark_scaled.npy"
BENCHMARK_PCA_PATH = ARTIFACTS_DIR / "benchmark_pca.npy"
MODEL_LABELS_PATH = ARTIFACTS_DIR / "model_labels.csv"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MODELS_PATH = ARTIFACTS_DIR / "models.joblib"
BENCHMARK_RESULTS_PATH = ARTIFACTS_DIR / "benchmark_results.csv"
KMEANS_SELECTION_PATH = ARTIFACTS_DIR / "kmeans_k_selection.csv"
DBSCAN_GRID_PATH = ARTIFACTS_DIR / "dbscan_grid.csv"
CLUSTER_PROFILES_PATH = ARTIFACTS_DIR / "cluster_profiles.csv"
BENCHMARK_METADATA_PATH = ARTIFACTS_DIR / "benchmark_metadata.json"

RANDOM_STATE = 42
BENCHMARK_N = 20_000
N_CLUSTERS = 6

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]
FEATURES = [*AUDIO_FEATURES, "duration_min"]
FEATURE_LABELS = {
    "danceability": "Danceability",
    "energy": "Energy",
    "loudness": "Loudness",
    "speechiness": "Speechiness",
    "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness",
    "liveness": "Liveness",
    "valence": "Valence",
    "tempo": "Tempo",
    "duration_min": "Duration (min)",
}

KMEANS_K_RANGE = list(range(2, 11))
DBSCAN_EPS_CANDIDATES = [1.0, 1.3, 1.5, 1.8, 2.0]
DBSCAN_MIN_SAMPLES_CANDIDATES = [5, 10, 15]
