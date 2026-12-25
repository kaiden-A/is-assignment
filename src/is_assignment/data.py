"""Data loading, cleaning and feature preparation.

Every model and notebook uses the same frozen benchmark sample and feature
definition so that comparisons are on identical data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import (
    BENCHMARK_N,
    BENCHMARK_SAMPLE_PATH,
    BENCHMARK_SCALED_PATH,
    DEFAULT_DATA_PATH,
    FEATURES,
    RANDOM_STATE,
)

TEXT_COLUMNS = ["track_name", "artists", "album_name", "track_genre"]


def load_tracks(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw Spotify tracks CSV and return the canonical cleaned table.

    Cleaning rules:
    - keep the first row for each ``track_id`` (the dataset repeats tracks
      once per genre),
    - keep every row with the ten audio features (no row is dropped because a
      display-only text field is missing),
    - fill missing display text with ``"Unknown"``,
    - derive ``duration_min`` from ``duration_ms``.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
    df = df.drop_duplicates(subset=["track_id"], keep="first").reset_index(drop=True)
    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown").astype(str)
    df["duration_min"] = df["duration_ms"].astype(float) / 60_000.0
    missing = df[FEATURES].isna().sum()
    if missing.any():
        raise ValueError(f"Unexpected missing feature values:\n{missing[missing > 0]}")
    return df


def sample_tracks(
    df: pd.DataFrame, n: int = BENCHMARK_N, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Draw the fixed, reproducible common benchmark sample."""
    if n > len(df):
        raise ValueError(f"Cannot sample {n} rows from {len(df)} rows")
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(len(df), size=n, replace=False))
    return df.iloc[indices].reset_index(drop=True)


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the ten raw features in the canonical column order."""
    return df[FEATURES].astype(float).copy()


def fit_preprocessor(
    features: pd.DataFrame | np.ndarray,
) -> tuple[StandardScaler, PCA, np.ndarray, np.ndarray]:
    """Fit the shared scaler and the 2-D PCA (for plots only)."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(np.asarray(features, dtype=float))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    x_pca = pca.fit_transform(x_scaled)
    return scaler, pca, x_scaled, x_pca


def load_benchmark_sample(path: str | Path = BENCHMARK_SAMPLE_PATH) -> pd.DataFrame:
    """Load the frozen 20,000-song benchmark table written by the build step."""
    df = pd.read_csv(path)
    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown").astype(str)
    return df


def load_benchmark_matrix(
    path: str | Path = BENCHMARK_SCALED_PATH,
) -> np.ndarray:
    """Load the frozen standardized benchmark matrix."""
    return np.load(path)
