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

# "Build a vibe" controls. The slider bounds cover the practical 1st-99th
# percentile range of the training sample; all ten values are still passed
# through the frozen training scaler before any matching happens.
VIBE_FEATURE_GROUPS = [
    ("Mood & motion", ["valence", "energy", "danceability", "tempo"]),
    ("Texture", ["acousticness", "instrumentalness", "speechiness", "liveness"]),
    ("Level & length", ["loudness", "duration_min"]),
]
VIBE_FEATURE_LABELS = {
    **FEATURE_LABELS,
    "valence": "Mood (valence)",
    "loudness": "Loudness (dB)",
    "tempo": "Tempo (BPM)",
    "duration_min": "Track length (min)",
}
VIBE_FEATURE_HELP = {
    "valence": "Low values feel darker or more melancholic; high values feel brighter and more euphoric.",
    "energy": "Perceived intensity and activity, from calm and gentle to intense and forceful.",
    "danceability": "How suitable a track is for dancing, based on rhythm, beat strength and tempo.",
    "tempo": "Estimated pace in beats per minute.",
    "acousticness": "High values suggest acoustic instruments; low values suggest electric or produced sound.",
    "instrumentalness": "High values suggest no vocals; low values suggest singing or speech.",
    "speechiness": "High values are closer to spoken word. Most songs sit low on this scale.",
    "liveness": "High values sound like a live performance; low values sound studio-made.",
    "loudness": "Overall loudness in decibels. Tracks closer to 0 dB are louder; quieter tracks sit lower.",
    "duration_min": "Track length in minutes.",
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
# Friendly public names for the presets, keyed by the data-generated
# K-Means cluster label. Unknown labels fall back to a numbered vibe name.
VIBE_PRESET_COPY = {
    "High-energy, loud, low acousticness": (
        "High-voltage",
        "Loud, driving and intense, with a raw, electric edge.",
    ),
    "Instrumental, acoustic, quiet": (
        "Quiet focus",
        "Soft, acoustic and mostly instrumental. Good for reading, rest or deep focus.",
    ),
    "Upbeat, danceable, low instrumentalness": (
        "Feel-good groove",
        "Bright, upbeat and easy to move to.",
    ),
    "Acoustic, low energy": (
        "Warm acoustic",
        "Relaxed, organic and singer-songwriter friendly.",
    ),
    "Instrumental, long, low acousticness": (
        "Long instrumental flow",
        "Steady, produced and mostly instrumental, with room to stretch out.",
    ),
    "Spoken-word, live-sounding, slow": (
        "Spoken word & live",
        "Talk-heavy, stage-like and a little off the beaten path.",
    ),
}
VIBE_MEDIAN_COPY = (
    "Everyday mix",
    "Balanced and easy-going, right in the middle of the library.",
)
VIBE_SLIDER_SPECS = {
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
