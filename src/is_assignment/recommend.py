"""Seed-song and vibe-profile recommendation logic shared by the app and tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    ARTIFACTS_DIR,
    BENCHMARK_PCA_PATH,
    BENCHMARK_RESULTS_PATH,
    BENCHMARK_SCALED_PATH,
    CLUSTER_PROFILES_PATH,
    FEATURES,
    MODEL_DIR,
    MODEL_LABELS_PATH,
    PREPROCESSOR_PATH,
    VIBE_MEDIAN_COPY,
    VIBE_PRESET_COPY,
    VIBE_SLIDER_SPECS,
)

MODEL_KEYS = ["kmeans", "hierarchical", "dbscan"]
MODEL_NAMES = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical (Ward)",
    "dbscan": "DBSCAN",
}


@dataclass
class RecommendationResult:
    model_key: str
    model_name: str
    cluster: int
    cluster_label: str
    cluster_songs: int
    fallback_used: bool
    fallback_reason: str
    recommendations: pd.DataFrame


@dataclass(frozen=True)
class VibePreset:
    """A plain-language starting point and the training values behind it."""

    key: str
    label: str
    description: str
    source: str
    cluster_label: str
    top_genres: str
    values: dict[str, float]


class RecommendationEngine:
    """Load frozen benchmark artifacts and produce cluster-based playlists."""

    def __init__(
        self,
        artifacts_dir: str | Path = ARTIFACTS_DIR,
        model_dir: str | Path = MODEL_DIR,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model_dir = Path(model_dir)
        self.sample = pd.read_csv(self.artifacts_dir / "benchmark_sample.csv")
        for column in ["track_name", "artists", "album_name", "track_genre"]:
            self.sample[column] = self.sample[column].fillna("Unknown").astype(str)
        self.X_scaled = np.load(self.artifacts_dir / BENCHMARK_SCALED_PATH.name)
        self.X_pca = np.load(self.artifacts_dir / BENCHMARK_PCA_PATH.name)
        self.preprocessor = joblib.load(self.model_dir / PREPROCESSOR_PATH.name)
        self.labels_df = pd.read_csv(self.artifacts_dir / MODEL_LABELS_PATH.name)
        self.profiles = pd.read_csv(self.artifacts_dir / CLUSTER_PROFILES_PATH.name)
        self.results = pd.read_csv(self.artifacts_dir / BENCHMARK_RESULTS_PATH.name)
        if len(self.sample) != len(self.X_scaled) or len(self.sample) != len(self.labels_df):
            raise ValueError("Benchmark artifacts have inconsistent row counts")
        if list(self.preprocessor["features"]) != list(FEATURES):
            raise ValueError("Preprocessor feature order does not match the training features")
        self._centroids: dict[str, dict[int, np.ndarray]] = {}
        self._cluster_profiles: dict[tuple[str, int], dict[str, Any]] = {}
        for model_key in MODEL_KEYS:
            labels = self.labels_df[model_key].to_numpy()
            centroids: dict[int, np.ndarray] = {}
            for cluster in sorted(set(labels.tolist())):
                if cluster == -1:
                    continue
                centroids[int(cluster)] = self.X_scaled[labels == cluster].mean(axis=0)
            self._centroids[model_key] = centroids
        for _, row in self.profiles.iterrows():
            self._cluster_profiles[(row["model"], int(row["cluster"]))] = row.to_dict()
        self._vibe_presets = self._build_vibe_presets()
        self._vibe_presets_by_key = {preset.key: preset for preset in self._vibe_presets}

    def track_label(self, index: int) -> str:
        row = self.sample.iloc[int(index)]
        return f"{row['track_name']} — {row['artists']} ({row['track_genre']})"

    def default_seed_index(self) -> int:
        return int(self.sample["popularity"].idxmax())

    def cluster_profile(self, model_key: str, cluster: int) -> dict[str, Any]:
        return self._cluster_profiles[(model_key, cluster)]

    def nearest_cluster(self, model_key: str, vector: np.ndarray) -> int:
        centroids = self._centroids[model_key]
        clusters = list(centroids)
        matrix = np.vstack([centroids[c] for c in clusters])
        distances = np.linalg.norm(matrix - vector.reshape(1, -1), axis=1)
        return int(clusters[int(np.argmin(distances))])

    @staticmethod
    def _snap_to_slider(feature: str, value: float) -> float:
        spec = VIBE_SLIDER_SPECS[feature]
        step = float(spec["step"])
        low = float(spec["min"])
        high = float(spec["max"])
        snapped = low + round((float(value) - low) / step) * step
        return round(float(np.clip(snapped, low, high)), 2)

    def _build_vibe_presets(self) -> list[VibePreset]:
        """Build the median preset and one starting point per K-Means cluster."""
        raw = self.sample[FEATURES].astype(float)
        median = raw.median()
        presets = [
            VibePreset(
                key="median",
                label=VIBE_MEDIAN_COPY[0],
                description=VIBE_MEDIAN_COPY[1],
                source=f"Library median of the {len(self.sample):,} training songs",
                cluster_label="Library median",
                top_genres="",
                values={
                    feature: self._snap_to_slider(feature, float(median[feature]))
                    for feature in FEATURES
                },
            )
        ]

        kmeans = self.profiles[
            (self.profiles["model"] == "kmeans") & (~self.profiles["is_noise"].astype(bool))
        ].sort_values("cluster")
        for number, (_, row) in enumerate(kmeans.iterrows(), start=1):
            cluster_label = str(row["cluster_label"])
            friendly_label, friendly_description = VIBE_PRESET_COPY.get(
                cluster_label,
                (f"Vibe {number}", "A starting point from the training data."),
            )
            presets.append(
                VibePreset(
                    key=f"kmeans:{int(row['cluster'])}",
                    label=friendly_label,
                    description=friendly_description,
                    source=f"K-Means cluster {int(row['cluster'])} center",
                    cluster_label=cluster_label,
                    top_genres=str(row["top_genres"]),
                    values={
                        feature: self._snap_to_slider(feature, float(row[f"mean_{feature}"]))
                        for feature in FEATURES
                    },
                )
            )
        return presets

    def vibe_presets(self) -> list[VibePreset]:
        """Return the preset starting points in display order."""
        return list(self._vibe_presets)

    def default_vibe_preset_key(self) -> str:
        return "median"

    def vibe_preset(self, key: str) -> VibePreset:
        try:
            return self._vibe_presets_by_key[key]
        except KeyError as exc:
            raise ValueError(f"Unknown vibe preset: {key}") from exc

    def vibe_preset_values(self, key: str) -> dict[str, float]:
        """Return raw feature values for a preset, in canonical feature order."""
        preset = self.vibe_preset(key)
        return {feature: preset.values[feature] for feature in FEATURES}

    @staticmethod
    def _feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
        """Coerce a raw feature mapping or sequence into canonical order."""
        if isinstance(features, Mapping):
            missing = [feature for feature in FEATURES if feature not in features]
            if missing:
                raise ValueError(f"Missing training features: {', '.join(missing)}")
            try:
                values = np.asarray([float(features[feature]) for feature in FEATURES], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Feature values must be numbers") from exc
        else:
            try:
                values = np.asarray(features, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Feature values must be numbers") from exc
            if values.shape != (len(FEATURES),):
                raise ValueError(
                    f"Expected {len(FEATURES)} raw feature values, got shape {values.shape}"
                )
        if not np.all(np.isfinite(values)):
            raise ValueError("Feature values must be finite numbers")
        return values

    def scale_features(self, features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
        """Scale one raw feature profile with the frozen training preprocessor."""
        raw = self._feature_vector(features)
        scaler = self.preprocessor["scaler"]
        return scaler.transform(raw.reshape(1, -1))[0]

    def _pick_cluster(
        self, model_key: str, seed_indices: list[int]
    ) -> tuple[int, bool, str]:
        labels = self.labels_df[model_key].to_numpy()
        seed_vector = self.X_scaled[seed_indices].mean(axis=0)
        if len(seed_indices) == 1:
            actual = int(labels[seed_indices[0]])
            if actual != -1:
                return actual, False, ""
            nearest = self.nearest_cluster(model_key, seed_vector)
            return nearest, True, "The seed song is a DBSCAN noise point; using the nearest real cluster."
        nearest = self.nearest_cluster(model_key, seed_vector)
        return nearest, False, ""

    def recommend(
        self,
        seed_indices: list[int],
        model_key: str,
        top_n: int = 10,
        max_per_artist: int = 2,
        diversify: bool = True,
    ) -> RecommendationResult:
        """Recommend same-cluster songs ranked by cosine similarity to taste."""
        if model_key not in MODEL_KEYS:
            raise ValueError(f"Unknown model key: {model_key}")
        seeds = list(dict.fromkeys(int(i) for i in seed_indices))
        if not seeds:
            raise ValueError("Pick at least one seed song")
        if any(i < 0 or i >= len(self.sample) for i in seeds):
            raise IndexError("Seed song index is outside the benchmark sample")

        seed_vector = self.X_scaled[seeds].mean(axis=0)
        cluster, fallback_used, fallback_reason = self._pick_cluster(model_key, seeds)
        excluded_keys = {self._song_key(self.sample.iloc[i]) for i in seeds}
        return self._recommend_from_vector(
            seed_vector,
            model_key,
            cluster,
            top_n=top_n,
            max_per_artist=max_per_artist,
            diversify=diversify,
            excluded_indices=set(seeds),
            excluded_keys=excluded_keys,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )

    def recommend_by_features(
        self,
        features: Mapping[str, float] | Sequence[float],
        model_key: str,
        top_n: int = 10,
        max_per_artist: int = 2,
        diversify: bool = True,
    ) -> RecommendationResult:
        """Recommend a playlist for a chosen raw audio-feature profile.

        The profile is scaled with the frozen training scaler, assigned to the
        nearest real cluster centroid, then used to rank songs inside that
        cluster. DBSCAN cannot classify unseen points, so it always uses the
        nearest dense group and flags that choice as a fallback.
        """
        if model_key not in MODEL_KEYS:
            raise ValueError(f"Unknown model key: {model_key}")
        vector = self.scale_features(features)
        cluster = self.nearest_cluster(model_key, vector)
        fallback_used = model_key == "dbscan"
        fallback_reason = (
            "DBSCAN does not assign new points to clusters; using the nearest dense group."
            if fallback_used
            else ""
        )
        return self._recommend_from_vector(
            vector,
            model_key,
            cluster,
            top_n=top_n,
            max_per_artist=max_per_artist,
            diversify=diversify,
            excluded_indices=set(),
            excluded_keys=set(),
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )

    def _recommend_from_vector(
        self,
        vector: np.ndarray,
        model_key: str,
        cluster: int,
        *,
        top_n: int,
        max_per_artist: int,
        diversify: bool,
        excluded_indices: set[int],
        excluded_keys: set[tuple[str, str]],
        fallback_used: bool,
        fallback_reason: str,
    ) -> RecommendationResult:
        labels = self.labels_df[model_key].to_numpy()
        candidate_indices = self._cluster_candidates(labels, cluster, excluded_indices)

        if len(candidate_indices) == 0:
            # Extremely small clusters can contain only the excluded song(s).
            # Move to the next closest real cluster so a playlist can still be shown.
            centroids = self._centroids[model_key]
            ordered = sorted(
                centroids,
                key=lambda c: float(np.linalg.norm(centroids[c] - vector)),
            )
            for alternative in ordered:
                if alternative == cluster:
                    continue
                alternative_indices = self._cluster_candidates(
                    labels, alternative, excluded_indices
                )
                if len(alternative_indices):
                    cluster = int(alternative)
                    candidate_indices = alternative_indices
                    fallback_used = True
                    fallback_reason = "The assigned cluster had no other songs; using the next closest cluster."
                    break

        if len(candidate_indices) == 0:
            recs = pd.DataFrame(columns=self._recommendation_columns())
        else:
            sims = cosine_similarity(
                self.X_scaled[candidate_indices], vector.reshape(1, -1)
            ).ravel()
            order = np.argsort(-sims, kind="stable")
            sorted_pairs = [
                (int(candidate_indices[i]), float(sims[i])) for i in order
            ]

            seen_keys = set(excluded_keys)
            artist_counts: dict[str, int] = {}
            chosen_pairs: list[tuple[int, float]] = []

            # First pass: recommendation with a per-artist cap and exact
            # title+artist de-duplication (the raw dataset has some songs
            # listed under more than one track_id).
            for idx, similarity in sorted_pairs:
                record = self.sample.iloc[idx]
                key = self._song_key(record)
                if key in seen_keys:
                    continue
                artist = record["artists"]
                if diversify and max_per_artist > 0 and artist_counts.get(artist, 0) >= max_per_artist:
                    continue
                chosen_pairs.append((idx, similarity))
                seen_keys.add(key)
                artist_counts[artist] = artist_counts.get(artist, 0) + 1
                if len(chosen_pairs) >= top_n:
                    break

            # Second pass: if the artist cap left room, fill with the next
            # most similar unique songs without the cap.
            if len(chosen_pairs) < top_n:
                for idx, similarity in sorted_pairs:
                    record = self.sample.iloc[idx]
                    key = self._song_key(record)
                    if key in seen_keys:
                        continue
                    chosen_pairs.append((idx, similarity))
                    seen_keys.add(key)
                    if len(chosen_pairs) >= top_n:
                        break

            rows = []
            for library_index, similarity in chosen_pairs:
                record = self.sample.iloc[int(library_index)]
                rows.append(
                    {
                        "library_index": int(library_index),
                        "track_id": record["track_id"],
                        "track_name": record["track_name"],
                        "artists": record["artists"],
                        "track_genre": record["track_genre"],
                        "popularity": int(record["popularity"]),
                        "similarity": round(float(similarity), 4),
                        "cluster": int(cluster),
                    }
                )
            recs = pd.DataFrame(rows, columns=self._recommendation_columns())

        profile = self.cluster_profile(model_key, cluster)
        return RecommendationResult(
            model_key=model_key,
            model_name=MODEL_NAMES[model_key],
            cluster=int(cluster),
            cluster_label=str(profile["cluster_label"]),
            cluster_songs=int(profile["songs"]),
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            recommendations=recs,
        )

    @staticmethod
    def _cluster_candidates(
        labels: np.ndarray, cluster: int, excluded_indices: set[int]
    ) -> np.ndarray:
        return np.array(
            [i for i in np.flatnonzero(labels == cluster) if i not in excluded_indices],
            dtype=int,
        )

    @staticmethod
    def _song_key(record: pd.Series) -> tuple[str, str]:
        return (
            str(record["track_name"]).strip().casefold(),
            str(record["artists"]).strip().casefold(),
        )

    @staticmethod
    def _recommendation_columns() -> list[str]:
        return [
            "library_index",
            "track_id",
            "track_name",
            "artists",
            "track_genre",
            "popularity",
            "similarity",
            "cluster",
        ]
