"""Tests for taste-profile recommendations and playback links."""

from __future__ import annotations

import numpy as np
import pytest

from is_assignment.config import FEATURES, VIBE_SLIDER_SPECS
from is_assignment.playback import spotify_embed_url, spotify_track_url, youtube_search_url
from is_assignment.recommend import MODEL_KEYS, RecommendationEngine


@pytest.fixture(scope="module")
def engine() -> RecommendationEngine:
    return RecommendationEngine()


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_recommendations_are_valid_unique_and_ranked(
    engine: RecommendationEngine, model_key: str
) -> None:
    seed = engine.default_seed_index()
    result = engine.recommend([seed], model_key, top_n=10, diversify=True)
    recs = result.recommendations

    assert len(recs) == 10
    assert seed not in set(recs["library_index"])
    assert recs["library_index"].is_unique
    assert recs["similarity"].is_monotonic_decreasing
    assert (recs["cluster"] == result.cluster).all()
    assert int(engine.labels_df.iloc[seed][model_key]) in (result.cluster, -1)
    # Exact title+artist duplicates in the raw dataset are collapsed.
    keys = list(zip(recs["track_name"].str.casefold(), recs["artists"].str.casefold()))
    assert len(keys) == len(set(keys))
    # At most two songs per artist unless the diversity cap had to be relaxed.
    assert recs["artists"].value_counts().max() <= 2 or len(recs) < 10


def test_more_liked_songs_blend_into_one_taste_profile(engine: RecommendationEngine) -> None:
    seeds = [engine.default_seed_index(), engine.default_seed_index() + 1]
    for model_key in MODEL_KEYS:
        result = engine.recommend(seeds, model_key, top_n=5)
        assert len(result.recommendations) == 5
        assert not set(seeds) & set(result.recommendations["library_index"])
        assert (result.recommendations["cluster"] == result.cluster).all()


def test_dbscan_noise_seed_uses_nearest_real_cluster(engine: RecommendationEngine) -> None:
    noise_indices = np.flatnonzero(engine.labels_df["dbscan"].to_numpy() == -1)
    assert len(noise_indices) == 270
    seed = int(noise_indices[0])
    result = engine.recommend([seed], "dbscan", top_n=10)
    assert result.fallback_used is True
    assert result.cluster != -1
    assert result.cluster in (0, 1)
    assert len(result.recommendations) == 10
    assert (result.recommendations["cluster"] == result.cluster).all()


def test_diversity_cap_limits_artist_repetition(engine: RecommendationEngine) -> None:
    seed = engine.default_seed_index()
    result = engine.recommend([seed], "kmeans", top_n=10, diversify=True)
    assert result.recommendations["artists"].value_counts().max() <= 2


def test_empty_or_invalid_input_raises(engine: RecommendationEngine) -> None:
    with pytest.raises(ValueError):
        engine.recommend([], "kmeans")
    with pytest.raises(ValueError):
        engine.recommend([engine.default_seed_index()], "not-a-model")
    with pytest.raises(IndexError):
        engine.recommend([len(engine.sample) + 5], "kmeans")


def test_vibe_presets_come_from_the_training_data_and_fit_the_sliders(
    engine: RecommendationEngine,
) -> None:
    presets = engine.vibe_presets()
    assert presets[0].key == engine.default_vibe_preset_key() == "median"
    assert presets[0].label == "Everyday mix"
    assert len(presets) == 7
    assert len({preset.key for preset in presets}) == len(presets)
    assert len({preset.label for preset in presets}) == len(presets)
    assert "Quiet focus" in {preset.label for preset in presets}
    assert {preset.label for preset in presets} == {
        "Everyday mix",
        "High-voltage",
        "Quiet focus",
        "Feel-good groove",
        "Warm acoustic",
        "Long instrumental flow",
        "Spoken word & live",
    }

    for preset in presets:
        assert preset.description
        assert preset.source
        assert preset.cluster_label
        assert list(preset.values) == FEATURES
        for feature, value in preset.values.items():
            spec = VIBE_SLIDER_SPECS[feature]
            assert spec["min"] <= value <= spec["max"]

    quiet_focus = engine.vibe_preset("kmeans:1")
    assert quiet_focus.label == "Quiet focus"
    assert quiet_focus.source == "K-Means cluster 1 center"
    assert quiet_focus.cluster_label == "Instrumental, acoustic, quiet"
    assert "sleep" in quiet_focus.top_genres

    median = engine.sample[FEATURES].median()
    for feature, value in engine.vibe_preset_values("median").items():
        step = VIBE_SLIDER_SPECS[feature]["step"]
        assert abs(value - float(median[feature])) <= step / 2 + 1e-9

    kmeans_profiles = engine.profiles[engine.profiles["model"] == "kmeans"]
    for _, row in kmeans_profiles.iterrows():
        preset = engine.vibe_preset(f"kmeans:{int(row['cluster'])}")
        for feature in FEATURES:
            step = VIBE_SLIDER_SPECS[feature]["step"]
            assert abs(preset.values[feature] - float(row[f"mean_{feature}"])) <= step / 2 + 1e-9


def test_vibe_from_each_kmeans_center_recommends_that_cluster(
    engine: RecommendationEngine,
) -> None:
    clusters = sorted(
        int(value)
        for value in engine.profiles.loc[engine.profiles["model"] == "kmeans", "cluster"]
    )
    for cluster in clusters:
        values = engine.vibe_preset_values(f"kmeans:{cluster}")
        result = engine.recommend_by_features(values, "kmeans", top_n=10, diversify=True)
        recs = result.recommendations

        assert result.cluster == cluster
        assert result.fallback_used is False
        assert len(recs) == 10
        assert recs["library_index"].is_unique
        assert recs["similarity"].is_monotonic_decreasing
        assert (recs["cluster"] == cluster).all()
        assert recs["artists"].value_counts().max() <= 2 or len(recs) < 10


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_vibe_search_works_for_every_model(
    engine: RecommendationEngine, model_key: str
) -> None:
    values = engine.vibe_preset_values("kmeans:2")
    result = engine.recommend_by_features(values, model_key, top_n=7)
    recs = result.recommendations

    assert len(recs) == 7
    assert recs["similarity"].is_monotonic_decreasing
    assert (recs["cluster"] == result.cluster).all()
    assert result.cluster != -1
    assert result.fallback_used is (model_key == "dbscan")
    if model_key == "dbscan":
        assert "nearest dense group" in result.fallback_reason


def test_vibe_scaling_uses_the_frozen_preprocessor(
    engine: RecommendationEngine,
) -> None:
    values = engine.vibe_preset_values("kmeans:1")
    ordered = [values[feature] for feature in FEATURES]
    expected = engine.preprocessor["scaler"].transform(np.asarray([ordered])).ravel()

    np.testing.assert_allclose(engine.scale_features(values), expected)
    np.testing.assert_allclose(engine.scale_features(ordered), expected)

    raw_seed = engine.sample.iloc[engine.default_seed_index()][FEATURES].to_dict()
    result = engine.recommend_by_features(raw_seed, "kmeans", top_n=5)
    actual_cluster = int(engine.labels_df.iloc[engine.default_seed_index()]["kmeans"])
    assert result.cluster == actual_cluster
    assert len(result.recommendations) == 5


def test_vibe_input_validation(engine: RecommendationEngine) -> None:
    with pytest.raises(ValueError, match="Missing training features"):
        engine.recommend_by_features({"energy": 0.5}, "kmeans")
    with pytest.raises(ValueError, match="Expected 10 raw feature values"):
        engine.recommend_by_features([0.5] * 9, "kmeans")
    with pytest.raises(ValueError, match="finite"):
        bad = engine.vibe_preset_values("median")
        bad["energy"] = float("nan")
        engine.recommend_by_features(bad, "kmeans")
    with pytest.raises(ValueError, match="Unknown model key"):
        engine.recommend_by_features(engine.vibe_preset_values("median"), "nope")
    with pytest.raises(ValueError, match="Unknown vibe preset"):
        engine.vibe_preset_values("nope")


def test_playback_links_are_official_embeds_and_search_links() -> None:
    track_id = "5yDcLPIh0e0bwV09d6jWE1"
    embed = spotify_embed_url(track_id)
    assert embed.startswith("https://open.spotify.com/embed/track/")
    assert track_id in embed
    assert spotify_track_url(track_id) == f"https://open.spotify.com/track/{track_id}"
    search = youtube_search_url("Me Porto Bonito", "Bad Bunny;Chencho Corleone")
    assert search.startswith("https://www.youtube.com/results?search_query=")
    assert "official+audio" in search
    assert " " not in search
