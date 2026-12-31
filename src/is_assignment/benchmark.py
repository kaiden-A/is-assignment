"""Fit the three clustering algorithms and save the common benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from .config import (
    ARTIFACTS_DIR,
    BENCHMARK_METADATA_PATH,
    BENCHMARK_N,
    BENCHMARK_PCA_PATH,
    BENCHMARK_RESULTS_PATH,
    BENCHMARK_SAMPLE_PATH,
    BENCHMARK_SCALED_PATH,
    CLUSTER_PROFILES_PATH,
    DBSCAN_EPS_CANDIDATES,
    DBSCAN_GRID_PATH,
    DBSCAN_MIN_SAMPLES_CANDIDATES,
    DEFAULT_DATA_PATH,
    FEATURE_LABELS,
    FEATURES,
    KMEANS_K_RANGE,
    KMEANS_SELECTION_PATH,
    MODEL_DIR,
    MODEL_LABELS_PATH,
    MODELS_PATH,
    N_CLUSTERS,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
)
from .data import (
    feature_matrix,
    fit_preprocessor,
    load_tracks,
    sample_tracks,
)

MODEL_DISPLAY_NAMES = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical (Ward)",
    "dbscan": "DBSCAN",
}

POSITIVE_PHRASES = {
    "danceability": "danceable",
    "energy": "high-energy",
    "loudness": "loud",
    "speechiness": "spoken-word",
    "acousticness": "acoustic",
    "instrumentalness": "instrumental",
    "liveness": "live-sounding",
    "valence": "upbeat",
    "tempo": "fast",
    "duration_min": "long",
}
NEGATIVE_PHRASES = {
    "danceability": "low danceability",
    "energy": "low energy",
    "loudness": "quiet",
    "speechiness": "low speechiness",
    "acousticness": "low acousticness",
    "instrumentalness": "low instrumentalness",
    "liveness": "studio-sounding",
    "valence": "darker mood",
    "tempo": "slow",
    "duration_min": "short",
}


def _safe_scores(X: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return silhouette, Davies-Bouldin and Calinski-Harabasz, or NaNs."""
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return np.nan, np.nan, np.nan
    try:
        silhouette = float(silhouette_score(X, labels))
        davies = float(davies_bouldin_score(X, labels))
        calinski = float(calinski_harabasz_score(X, labels))
        return silhouette, davies, calinski
    except ValueError:
        return np.nan, np.nan, np.nan


def evaluate_partition(X_scaled: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Score a partition on every row, with a separate non-noise view.

    Primary metrics score all rows. For DBSCAN the ``-1`` noise label is kept
    as its own label, so no song is silently dropped. The ``non_noise_*``
    metrics are a clearly labelled secondary view and are ``NaN`` when fewer
    than two real clusters exist.
    """
    labels = np.asarray(labels)
    n_rows = len(labels)
    noise_mask = labels == -1
    noise_rows = int(noise_mask.sum())
    non_noise_labels = labels[~noise_mask]
    unique_real = np.unique(non_noise_labels)
    n_clusters = int(len(unique_real))
    non_noise_rows = int((~noise_mask).sum())

    sizes = pd.Series(non_noise_labels).value_counts() if n_clusters else pd.Series(dtype=int)
    largest_rows = int(sizes.iloc[0]) if len(sizes) else 0

    sil_all, db_all, ch_all = _safe_scores(X_scaled, labels)
    sil_clean, db_clean, ch_clean = _safe_scores(
        X_scaled[~noise_mask], non_noise_labels
    )

    return {
        "n_rows": n_rows,
        "n_clusters": n_clusters,
        "noise_rows": noise_rows,
        "noise_pct": round(noise_rows / n_rows * 100, 2),
        "largest_cluster_rows": largest_rows,
        "largest_cluster_pct": round(largest_rows / n_rows * 100, 2),
        "non_noise_rows": non_noise_rows,
        "silhouette_all": sil_all,
        "davies_bouldin_all": db_all,
        "calinski_harabasz_all": ch_all,
        "silhouette_non_noise": sil_clean,
        "davies_bouldin_non_noise": db_clean,
        "calinski_harabasz_non_noise": ch_clean,
    }


def kmeans_k_selection(X_scaled: np.ndarray) -> pd.DataFrame:
    """Fit K-Means for K=2..10 on the shared matrix and score every row."""
    rows = []
    for k in KMEANS_K_RANGE:
        started = time.perf_counter()
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "fit_seconds": round(elapsed, 3),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans(X_scaled: np.ndarray, k: int = N_CLUSTERS) -> tuple[KMeans, np.ndarray, float]:
    started = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(X_scaled)
    return model, labels, time.perf_counter() - started


def fit_hierarchical(
    X_scaled: np.ndarray, k: int = N_CLUSTERS
) -> tuple[AgglomerativeClustering, np.ndarray, float]:
    started = time.perf_counter()
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(X_scaled)
    return model, labels, time.perf_counter() - started


def k_distances(
    X_scaled: np.ndarray, min_samples_values: list[int] | None = None
) -> dict[int, np.ndarray]:
    """Sorted k-th neighbour distances used by the DBSCAN elbow plot."""
    values = min_samples_values or DBSCAN_MIN_SAMPLES_CANDIDATES
    curves: dict[int, np.ndarray] = {}
    for min_samples in values:
        nbrs = NearestNeighbors(n_neighbors=min_samples + 1).fit(X_scaled)
        distances, _ = nbrs.kneighbors(X_scaled)
        curves[min_samples] = np.sort(distances[:, min_samples])[::-1]
    return curves


def dbscan_grid(X_scaled: np.ndarray) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate the DBSCAN parameter grid and select a setting.

    Selection rule (fixed before looking at the scores): among settings that
    find at least two non-noise clusters, take the highest full-sample
    silhouette (noise kept as its own label). Ties are broken by lower noise
    percentage, then fewer noise rows.
    """
    rows = []
    for min_samples in DBSCAN_MIN_SAMPLES_CANDIDATES:
        for eps in DBSCAN_EPS_CANDIDATES:
            started = time.perf_counter()
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_scaled)
            elapsed = time.perf_counter() - started
            metrics = evaluate_partition(X_scaled, labels)
            largest = pd.Series(labels[labels != -1]).value_counts()
            largest_real_pct = (
                round(largest.iloc[0] / max(metrics["non_noise_rows"], 1) * 100, 2)
                if len(largest)
                else 0.0
            )
            rows.append(
                {
                    "min_samples": min_samples,
                    "eps": eps,
                    "fit_seconds": round(elapsed, 3),
                    **metrics,
                    "largest_real_cluster_pct_of_clustered": largest_real_pct,
                }
            )
    grid = pd.DataFrame(rows)
    eligible = grid[
        (grid["n_clusters"] >= 2) & grid["silhouette_all"].notna()
    ].copy()
    if eligible.empty:
        raise RuntimeError("No DBSCAN candidate produced at least two real clusters")
    eligible = eligible.sort_values(
        ["silhouette_all", "noise_pct", "noise_rows"],
        ascending=[False, True, True],
    )
    best = eligible.iloc[0]
    grid["selected"] = (
        (grid["min_samples"] == int(best["min_samples"]))
        & (grid["eps"] == float(best["eps"]))
    )
    chosen = {
        "eps": float(best["eps"]),
        "min_samples": int(best["min_samples"]),
        "selection_rule": (
            "Highest full-sample silhouette among settings with at least two "
            "non-noise clusters; noise kept as its own label."
        ),
    }
    return grid, chosen


def fit_dbscan(
    X_scaled: np.ndarray, eps: float, min_samples: int
) -> tuple[DBSCAN, np.ndarray, float]:
    started = time.perf_counter()
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)
    return model, labels, time.perf_counter() - started


def _auto_cluster_label(z_values: pd.Series) -> str:
    ordered = z_values.sort_values(ascending=False)
    positive = [f for f, z in ordered.items() if z > 0.35][:2]
    negative = [f for f, z in ordered.sort_values().items() if z < -0.35][:1]
    parts = [POSITIVE_PHRASES[f] for f in positive]
    parts += [NEGATIVE_PHRASES[f] for f in negative]
    if not parts:
        parts = [POSITIVE_PHRASES[ordered.index[0]]]
    label = ", ".join(parts)
    return label[0].upper() + label[1:]


def build_cluster_profiles(
    sample: pd.DataFrame,
    X_scaled: np.ndarray,
    labels_by_model: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Describe every cluster with raw means, z-scores, genres and a label."""
    rows = []
    raw_features = feature_matrix(sample)
    for model_key, labels in labels_by_model.items():
        for cluster in sorted(np.unique(labels)):
            mask = labels == cluster
            cluster_df = sample.loc[mask]
            raw_mean = raw_features.loc[mask].mean()
            z_mean = pd.Series(X_scaled[mask].mean(axis=0), index=FEATURES)
            genres = cluster_df["track_genre"].value_counts(normalize=True).head(3)
            top_genres = ", ".join(f"{genre} ({share:.0%})" for genre, share in genres.items())
            is_noise = bool(cluster == -1)
            label = "Noise / outliers" if is_noise else _auto_cluster_label(z_mean)
            row: dict[str, Any] = {
                "model": model_key,
                "model_name": MODEL_DISPLAY_NAMES[model_key],
                "cluster": int(cluster),
                "cluster_label": label,
                "is_noise": is_noise,
                "songs": int(mask.sum()),
                "share_pct": round(float(mask.mean() * 100), 2),
                "top_genres": top_genres,
            }
            for feature in FEATURES:
                row[f"mean_{feature}"] = round(float(raw_mean[feature]), 4)
                row[f"z_{feature}"] = round(float(z_mean[feature]), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def _checksum_ids(ids: pd.Series) -> str:
    joined = "\n".join(sorted(map(str, ids.tolist())))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def build_benchmark_artifacts(
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    data_path: str | Path | None = None,
    model_dir: str | Path = MODEL_DIR,
) -> dict[str, Any]:
    """Build every artifact used by the notebooks and the Streamlit app."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    models_dir = Path(model_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    tracks = load_tracks(data_path) if data_path is not None else load_tracks()
    sample = sample_tracks(tracks, n=BENCHMARK_N, random_state=RANDOM_STATE)
    raw_features = feature_matrix(sample)
    scaler, pca, X_scaled, X_pca = fit_preprocessor(raw_features)

    # Persist the frozen benchmark data in artifacts/ and the fitted
    # preprocessor in model/.
    sample.to_csv(artifacts / BENCHMARK_SAMPLE_PATH.name, index=False)
    np.save(artifacts / BENCHMARK_SCALED_PATH.name, X_scaled)
    np.save(artifacts / BENCHMARK_PCA_PATH.name, X_pca)
    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "features": list(FEATURES),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        },
        models_dir / PREPROCESSOR_PATH.name,
    )

    # K-Means: inspect K=2..10, then fit the agreed K=6 for the comparison.
    selection = kmeans_k_selection(X_scaled)
    selection.to_csv(artifacts / KMEANS_SELECTION_PATH.name, index=False)
    kmeans, kmeans_labels, kmeans_seconds = fit_kmeans(X_scaled, N_CLUSTERS)

    # Hierarchical: same rows, same 10 features, same K, fit on all 20,000.
    hierarchical, hierarchical_labels, hierarchical_seconds = fit_hierarchical(
        X_scaled, N_CLUSTERS
    )

    # DBSCAN: tune on the same matrix, select, refit the chosen setting.
    grid, chosen = dbscan_grid(X_scaled)
    grid.to_csv(artifacts / DBSCAN_GRID_PATH.name, index=False)
    dbscan, dbscan_labels, dbscan_seconds = fit_dbscan(
        X_scaled, eps=chosen["eps"], min_samples=chosen["min_samples"]
    )

    labels_by_model = {
        "kmeans": kmeans_labels,
        "hierarchical": hierarchical_labels,
        "dbscan": dbscan_labels,
    }
    timings = {
        "kmeans": kmeans_seconds,
        "hierarchical": hierarchical_seconds,
        "dbscan": dbscan_seconds,
    }
    parameters = {
        "kmeans": f"k={N_CLUSTERS}",
        "hierarchical": f"k={N_CLUSTERS}, linkage=ward",
        "dbscan": f"eps={chosen['eps']}, min_samples={chosen['min_samples']}",
    }

    results = []
    for model_key, labels in labels_by_model.items():
        row: dict[str, Any] = {
            "model": model_key,
            "algorithm": MODEL_DISPLAY_NAMES[model_key],
            "parameters": parameters[model_key],
            "n_features": len(FEATURES),
            "fit_seconds": round(timings[model_key], 3),
        }
        row.update(evaluate_partition(X_scaled, labels))
        results.append(row)
    results_df = pd.DataFrame(results)
    results_df.to_csv(artifacts / BENCHMARK_RESULTS_PATH.name, index=False)

    labels_df = pd.DataFrame(
        {
            "track_id": sample["track_id"],
            "kmeans": kmeans_labels,
            "hierarchical": hierarchical_labels,
            "dbscan": dbscan_labels,
        }
    )
    labels_df.to_csv(artifacts / MODEL_LABELS_PATH.name, index=False)

    profiles = build_cluster_profiles(sample, X_scaled, labels_by_model)
    profiles.to_csv(artifacts / CLUSTER_PROFILES_PATH.name, index=False)

    joblib.dump(
        {
            "kmeans": kmeans,
            "hierarchical": hierarchical,
            "dbscan": dbscan,
            "fit_seconds": timings,
            "parameters": parameters,
        },
        models_dir / MODELS_PATH.name,
    )

    source_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    metadata = {
        "source_rows": int(len(pd.read_csv(source_path))),
        "unique_tracks": int(len(tracks)),
        "benchmark_rows": int(len(sample)),
        "features": list(FEATURES),
        "feature_labels": FEATURE_LABELS,
        "random_state": RANDOM_STATE,
        "sample_sha256": _checksum_ids(sample["track_id"]),
        "kmeans_k": N_CLUSTERS,
        "hierarchical_k": N_CLUSTERS,
        "dbscan": chosen,
        "pca_explained_variance_ratio": [
            float(v) for v in pca.explained_variance_ratio_
        ],
        "primary_metric_scope": "all benchmark rows; DBSCAN noise (-1) kept as its own label",
        "secondary_metric_scope": "non-noise rows only; reported separately with its n",
    }
    (artifacts / BENCHMARK_METADATA_PATH.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return {
        "sample": sample,
        "X_scaled": X_scaled,
        "X_pca": X_pca,
        "labels": labels_by_model,
        "results": results_df,
        "profiles": profiles,
        "kmeans_selection": selection,
        "dbscan_grid": grid,
        "dbscan_choice": chosen,
        "metadata": metadata,
    }


def main() -> None:
    built = build_benchmark_artifacts()
    print("Benchmark artifacts written to:", ARTIFACTS_DIR)
    print("Model artifacts written to:", MODEL_DIR)
    print(
        built["results"][
            [
                "algorithm",
                "parameters",
                "n_rows",
                "n_features",
                "n_clusters",
                "noise_pct",
                "largest_cluster_pct",
                "silhouette_all",
                "davies_bouldin_all",
                "calinski_harabasz_all",
                "fit_seconds",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
