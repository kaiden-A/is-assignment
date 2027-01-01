"""Shared configuration for the clustering benchmark and Streamlit app."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_DATA_PATH = PACKAGE_DIR / "dataset" / "dataset.csv"
ARTIFACTS_DIR = PACKAGE_DIR / "artifacts"
MODEL_DIR = PROJECT_ROOT / "model"

BENCHMARK_SAMPLE_PATH = ARTIFACTS_DIR / "benchmark_sample.csv"
BENCHMARK_SCALED_PATH = ARTIFACTS_DIR / "benchmark_scaled.npy"
BENCHMARK_PCA_PATH = ARTIFACTS_DIR / "benchmark_pca.npy"
MODEL_LABELS_PATH = ARTIFACTS_DIR / "model_labels.csv"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
MODELS_PATH = MODEL_DIR / "models.joblib"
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

# "Build a vibe" uses one 1-5 scale per training feature. Each level maps
# to a percentile of that feature's distribution in the training sample:
# 1 = 1st percentile, 2 = 25th, 3 = median, 4 = 75th, 5 = 99th.
VIBE_LEVEL_QUANTILES = [0.01, 0.25, 0.50, 0.75, 0.99]
# Instrumentalness and speechiness are heavily zero-inflated, so the default
# percentiles would map several levels to the same value. Wider percentile
# spacing keeps every 1-5 step on a distinct, meaningful raw value.
VIBE_LEVEL_QUANTILE_OVERRIDES = {
    "instrumentalness": [0.25, 0.72, 0.80, 0.90, 0.98],
    "speechiness": [0.30, 0.60, 0.80, 0.93, 0.99],
}
VIBE_FEATURE_COLUMNS = [
    ("Feel", ["valence", "energy", "danceability", "tempo", "loudness"]),
    (
        "Sound & shape",
        ["acousticness", "instrumentalness", "speechiness", "liveness", "duration_min"],
    ),
]
VIBE_FEATURE_SCALES = {
    "valence": {
        "label": "Mood",
        "levels": ["Dark", "Somber", "Balanced", "Bright", "Euphoric"],
    },
    "energy": {
        "label": "Energy",
        "levels": ["Calm", "Gentle", "Balanced", "Energetic", "Intense"],
    },
    "danceability": {
        "label": "Dance feel",
        "levels": ["Still", "Subtle", "Balanced", "Groovy", "Dance-floor"],
    },
    "tempo": {
        "label": "Pace",
        "levels": ["Very slow", "Slow", "Medium", "Fast", "Very fast"],
    },
    "loudness": {
        "label": "Loudness",
        "levels": ["Very quiet", "Quiet", "Balanced", "Loud", "Very loud"],
    },
    "acousticness": {
        "label": "Acoustic feel",
        "levels": ["Produced", "Mostly produced", "Balanced", "Mostly acoustic", "Acoustic"],
    },
    "instrumentalness": {
        "label": "Vocals",
        "levels": ["Vocals", "Mostly vocals", "Mixed", "Mostly instrumental", "Instrumental"],
    },
    "speechiness": {
        "label": "Spoken word",
        "levels": ["Sung", "Mostly sung", "Some spoken", "Talky", "Spoken word"],
    },
    "liveness": {
        "label": "Live feel",
        "levels": ["Studio", "Mostly studio", "Balanced", "Live feel", "Concert"],
    },
    "duration_min": {
        "label": "Track length",
        "levels": ["Very short", "Short", "Medium", "Long", "Very long"],
    },
}
VIBE_FEATURE_LABELS = {
    **FEATURE_LABELS,
    "valence": "Mood (valence)",
    "loudness": "Loudness (dB)",
    "tempo": "Tempo (BPM)",
    "duration_min": "Track length (min)",
}
VIBE_FEATURE_DATA_NOTES = {
    "danceability": "How easy it is to move to",
    "energy": "How calm or intense it feels",
    "loudness": "How loud it is",
    "speechiness": "How close it is to spoken word",
    "acousticness": "How acoustic versus produced it sounds",
    "instrumentalness": "How little singing or speech it has",
    "liveness": "How much it sounds like a live show",
    "valence": "How dark or bright it feels",
    "tempo": "How fast it moves",
    "duration_min": "How long a track runs",
}
# Step ranges and display formats used when mapping percentile values to
# clean numbers (for example, 0.5 dB steps for loudness).
VIBE_VALUE_SPECS = {
    "valence": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "energy": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "danceability": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "tempo": {"min": 60.0, "max": 200.0, "step": 1.0, "format": "%.0f"},
    "acousticness": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "instrumentalness": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "speechiness": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "liveness": {"min": 0.0, "max": 1.0, "step": 0.01, "format": "%.2f"},
    "loudness": {"min": -30.0, "max": 0.0, "step": 0.5, "format": "%.1f"},
    "duration_min": {"min": 0.5, "max": 10.0, "step": 0.5, "format": "%.1f"},
}
