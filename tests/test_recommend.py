"""Tests for taste-profile recommendations and playback links."""

from __future__ import annotations

import numpy as np
import pytest

from is_assignment.config import (
    FEATURES,
    VIBE_FEATURE_SCALES,
    VIBE_LEVEL_QUANTILE_OVERRIDES,
    VIBE_LEVEL_QUANTILES,
    VIBE_VALUE_SPECS,
)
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


def test_vibe_levels_map_to_training_percentiles_and_clean_steps(
    engine: RecommendationEngine,
) -> None:
    assert VIBE_LEVEL_QUANTILES == [0.01, 0.25, 0.50, 0.75, 0.99]
    assert set(VIBE_FEATURE_SCALES) == set(FEATURES)
    for scale in VIBE_FEATURE_SCALES.values():
        assert pretty_nonempty(scale["label"])
        assert len(scale["levels"]) == 5
        assert all(pretty_nonempty(word) for word in scale["levels"])

    raw = engine.sample[FEATURES].astype(float)
    mapped = [engine.vibe_level_values(level) for level in range(1, 6)]
    assert set(VIBE_LEVEL_QUANTILE_OVERRIDES) == {"instrumentalness", "speechiness"}
    for level in range(1, 6):
        assert list(mapped[level - 1]) == FEATURES

    for feature in FEATURES:
        quantiles = VIBE_LEVEL_QUANTILE_OVERRIDES.get(feature, VIBE_LEVEL_QUANTILES)
        assert len(quantiles) == 5
        thresholds = raw[feature].quantile(quantiles).tolist()
        spec = VIBE_VALUE_SPECS[feature]
        for level, threshold in enumerate(thresholds, start=1):
            value = mapped[level - 1][feature]
            assert spec["min"] <= value <= spec["max"]
            assert abs(value - float(threshold)) <= spec["step"] / 2 + 1e-9

        # Every step on every feature lands on a strictly higher raw value,
        # including the sparse features with wider percentile spacing.
        feature_values = [mapped[level][feature] for level in range(5)]
        assert all(
            lower < higher for lower, higher in zip(feature_values, feature_values[1:])
        )


def pretty_nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def test_features_from_vibe_levels_uses_each_features_own_level(
    engine: RecommendationEngine,
) -> None:
    levels = {
        "valence": 5,
        "energy": 4,
        "danceability": 3,
        "tempo": 2,
        "loudness": 1,
        "acousticness": 5,
        "instrumentalness": 4,
        "speechiness": 2,
        "liveness": 3,
        "duration_min": 1,
    }
    values = engine.features_from_vibe_levels(levels)
    assert list(values) == FEATURES
    for feature, level in levels.items():
        assert values[feature] == engine.vibe_level_values(level)[feature]

    ordered_levels = [levels[feature] for feature in FEATURES]
    assert engine.features_from_vibe_levels(ordered_levels) == values


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_vibe_from_middle_levels_works_for_every_model(
    engine: RecommendationEngine, model_key: str
) -> None:
    levels = {feature: 3 for feature in FEATURES}
    values = engine.features_from_vibe_levels(levels)
    result = engine.recommend_by_features(values, model_key, top_n=7, diversify=True)
    recs = result.recommendations

    assert len(recs) == 7
    assert recs["library_index"].is_unique
    assert recs["similarity"].is_monotonic_decreasing
    assert (recs["cluster"] == result.cluster).all()
    assert result.cluster != -1
    assert result.fallback_used is (model_key == "dbscan")
    if model_key == "dbscan":
        assert "nearest dense group" in result.fallback_reason


def test_spoken_word_extremes_land_in_the_spoken_word_cluster(
    engine: RecommendationEngine,
) -> None:
    levels = {
        "valence": 3,
        "energy": 2,
        "danceability": 1,
        "tempo": 2,
        "loudness": 2,
        "acousticness": 4,
        "instrumentalness": 5,
        "speechiness": 5,
        "liveness": 4,
        "duration_min": 3,
    }
    values = engine.features_from_vibe_levels(levels)
    assert values["speechiness"] == engine.vibe_level_values(5)["speechiness"]
    assert values["speechiness"] > 0.7

    result = engine.recommend_by_features(values, "kmeans", top_n=10)
    assert result.cluster == 5
    assert "Spoken-word" in result.cluster_label
    assert result.fallback_used is False
    assert len(result.recommendations) == 10
    assert result.recommendations["similarity"].is_monotonic_decreasing
    assert (result.recommendations["cluster"] == 5).all()


def test_vibe_scaling_uses_the_frozen_preprocessor(
    engine: RecommendationEngine,
) -> None:
    levels = {feature: (index % 5) + 1 for index, feature in enumerate(FEATURES)}
    values = engine.features_from_vibe_levels(levels)
    ordered = [values[feature] for feature in FEATURES]
    expected = engine.preprocessor["scaler"].transform(np.asarray([ordered])).ravel()

    np.testing.assert_allclose(engine.scale_features(values), expected)
    np.testing.assert_allclose(engine.scale_features(ordered), expected)

    raw_seed = engine.sample.iloc[engine.default_seed_index()][FEATURES].to_dict()
    result = engine.recommend_by_features(raw_seed, "kmeans", top_n=5)
    actual_cluster = int(engine.labels_df.iloc[engine.default_seed_index()]["kmeans"])
    assert result.cluster == actual_cluster
    assert len(result.recommendations) == 5


def test_vibe_levels_and_feature_input_validation(engine: RecommendationEngine) -> None:
    with pytest.raises(ValueError, match="Missing vibe levels"):
        engine.features_from_vibe_levels({"valence": 3})
    with pytest.raises(ValueError, match="Expected 10 vibe levels"):
        engine.features_from_vibe_levels([3] * 9)
    with pytest.raises(ValueError, match="must be between 1 and 5"):
        engine.vibe_level_values(0)
    with pytest.raises(ValueError, match="must be between 1 and 5"):
        engine.features_from_vibe_levels({feature: 6 for feature in FEATURES})
    with pytest.raises(ValueError, match="integer from 1 to 5"):
        bad_levels = {feature: 3 for feature in FEATURES}
        bad_levels["energy"] = 2.5
        engine.features_from_vibe_levels(bad_levels)

    with pytest.raises(ValueError, match="Missing training features"):
        engine.recommend_by_features({"energy": 0.5}, "kmeans")
    with pytest.raises(ValueError, match="Expected 10 raw feature values"):
        engine.recommend_by_features([0.5] * 9, "kmeans")
    with pytest.raises(ValueError, match="finite"):
        bad = engine.vibe_level_values(3)
        bad["energy"] = float("nan")
        engine.recommend_by_features(bad, "kmeans")
    with pytest.raises(ValueError, match="Unknown model key"):
        engine.recommend_by_features(engine.vibe_level_values(3), "nope")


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
