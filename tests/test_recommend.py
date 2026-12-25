"""Tests for taste-profile recommendations and playback links."""

from __future__ import annotations

import numpy as np
import pytest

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
