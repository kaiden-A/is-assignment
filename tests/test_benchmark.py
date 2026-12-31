"""Tests that the three-model comparison stays on one shared dataset."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from is_assignment.config import (
    ARTIFACTS_DIR,
    AUDIO_FEATURES,
    BENCHMARK_METADATA_PATH,
    BENCHMARK_SAMPLE_PATH,
    BENCHMARK_SCALED_PATH,
    CLUSTER_PROFILES_PATH,
    DBSCAN_GRID_PATH,
    FEATURES,
    KMEANS_SELECTION_PATH,
    MODEL_DIR,
    MODEL_LABELS_PATH,
    MODELS_PATH,
    PREPROCESSOR_PATH,
)
from is_assignment.data import feature_matrix, load_benchmark_sample, load_tracks, sample_tracks


def test_frozen_sample_is_exactly_the_shared_20k_sample() -> None:
    saved = load_benchmark_sample()
    rebuilt = sample_tracks(load_tracks())
    assert len(saved) == 20_000
    assert saved["track_id"].nunique() == 20_000
    assert saved["track_id"].tolist() == rebuilt["track_id"].tolist()
    assert list(saved[FEATURES].columns) == list(FEATURES)
    assert saved[FEATURES].isna().sum().sum() == 0
    assert len(FEATURES) == 10
    assert len(AUDIO_FEATURES) == 9


def test_saved_scaled_matrix_matches_raw_features_through_shared_scaler() -> None:
    sample = load_benchmark_sample()
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    scaled = np.load(ARTIFACTS_DIR / BENCHMARK_SCALED_PATH.name)
    assert preprocessor["features"] == FEATURES
    rebuilt = preprocessor["scaler"].transform(feature_matrix(sample).to_numpy())
    np.testing.assert_allclose(scaled, rebuilt, atol=1e-10, rtol=0)
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-10)


def test_trained_models_live_in_the_dedicated_model_folder() -> None:
    assert PREPROCESSOR_PATH.parent == MODEL_DIR
    assert MODELS_PATH.parent == MODEL_DIR
    assert PREPROCESSOR_PATH.exists()
    assert MODELS_PATH.exists()
    assert not (ARTIFACTS_DIR / PREPROCESSOR_PATH.name).exists()
    assert not (ARTIFACTS_DIR / MODELS_PATH.name).exists()

    models = joblib.load(MODELS_PATH)
    assert set(["kmeans", "hierarchical", "dbscan"]).issubset(models)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    assert set(["scaler", "pca", "features"]).issubset(preprocessor)


def test_results_table_scores_every_model_on_the_same_rows_and_features() -> None:
    results = pd.read_csv(ARTIFACTS_DIR / "benchmark_results.csv")
    assert results["model"].tolist() == ["kmeans", "hierarchical", "dbscan"]
    assert (results["n_rows"] == 20_000).all()
    assert (results["n_features"] == 10).all()
    assert (results.loc[results["model"] != "dbscan", "non_noise_rows"] == 20_000).all()
    for column in [
        "silhouette_all",
        "davies_bouldin_all",
        "calinski_harabasz_all",
    ]:
        assert results[column].notna().all()

    kmeans = results.set_index("model").loc["kmeans"]
    ward = results.set_index("model").loc["hierarchical"]
    dbscan = results.set_index("model").loc["dbscan"]
    assert int(kmeans["n_clusters"]) == 6
    assert int(ward["n_clusters"]) == 6
    assert int(kmeans["noise_rows"]) == 0
    assert int(ward["noise_rows"]) == 0
    assert int(dbscan["noise_rows"]) == 270
    assert int(dbscan["n_clusters"]) == 2
    assert int(dbscan["non_noise_rows"]) == 20_000 - 270
    assert dbscan["noise_pct"] == 1.35
    assert dbscan["parameters"] == "eps=2.0, min_samples=10"


def test_labels_and_profiles_match_the_benchmark_tables() -> None:
    sample = load_benchmark_sample()
    labels = pd.read_csv(ARTIFACTS_DIR / MODEL_LABELS_PATH.name)
    assert len(labels) == 20_000
    assert labels["track_id"].tolist() == sample["track_id"].tolist()
    assert labels["kmeans"].nunique() == 6
    assert labels["hierarchical"].nunique() == 6
    assert int((labels["dbscan"] == -1).sum()) == 270
    assert len(set(labels["dbscan"].tolist()) - {-1}) == 2

    profiles = pd.read_csv(ARTIFACTS_DIR / CLUSTER_PROFILES_PATH.name)
    for key in ["kmeans", "hierarchical", "dbscan"]:
        part = profiles[(profiles["model"] == key) & (~profiles["is_noise"])]
        assert part["songs"].sum() == len(labels) or key == "dbscan"
    dbscan_real = profiles[(profiles["model"] == "dbscan") & (~profiles["is_noise"])]
    assert dbscan_real["songs"].sum() == int((labels["dbscan"] != -1).sum())


def test_k_selection_and_dbscan_grid_are_consistent_with_headline_results() -> None:
    results = pd.read_csv(ARTIFACTS_DIR / "benchmark_results.csv").set_index("model")
    selection = pd.read_csv(ARTIFACTS_DIR / KMEANS_SELECTION_PATH)
    assert selection["k"].tolist() == list(range(2, 11))
    row6 = selection.set_index("k").loc[6]
    assert np.isclose(row6["silhouette"], results.loc["kmeans", "silhouette_all"], atol=1e-9)

    grid = pd.read_csv(ARTIFACTS_DIR / DBSCAN_GRID_PATH)
    assert len(grid) == 15
    selected = grid[grid["selected"]]
    assert len(selected) == 1
    best = selected.iloc[0]
    assert best["eps"] == 2.0
    assert best["min_samples"] == 10
    assert np.isclose(best["silhouette_all"], results.loc["dbscan", "silhouette_all"], atol=1e-9)
    eligible = grid[(grid["n_clusters"] >= 2) & grid["silhouette_all"].notna()]
    assert best["silhouette_all"] == eligible["silhouette_all"].max()

    metadata = json.loads(BENCHMARK_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["benchmark_rows"] == 20_000
    assert metadata["features"] == FEATURES
    assert metadata["kmeans_k"] == 6
    assert metadata["hierarchical_k"] == 6
    assert metadata["dbscan"]["eps"] == 2.0
    assert metadata["dbscan"]["min_samples"] == 10
    assert BENCHMARK_SAMPLE_PATH.exists()
    assert BENCHMARK_SCALED_PATH.exists()
