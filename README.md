# Vibe Cluster — Clustering Music by Sound

Unsupervised-learning assignment comparing **K-Means**, **Hierarchical (Ward)** and **DBSCAN** on the same Spotify audio-feature benchmark, plus a Streamlit app for trying the models and previewing the resulting playlist.

## Fair comparison protocol

All three algorithms use the same frozen benchmark:

- **Rows:** 20,000-song random sample (seed 42) from the 89,741 unique `track_id` rows after removing duplicate tracks. The sample is saved, not regenerated separately per notebook.
- **Features (10):** `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_min`.
- **Scaling:** one shared `StandardScaler` fitted on the 20,000 × 10 matrix. PCA is used for plots only; clustering runs on all 10 scaled features.
- **Fit and score scope:** every model is fitted on all 20,000 rows and scored on all 20,000 rows. No train/test split or nearest-centroid prediction is used for the headline comparison.
- **Clusters:** K-Means and Ward use `k = 6`; DBSCAN selects `eps`/`min_samples` from a fixed 15-setting grid.
- **DBSCAN noise:** primary metrics (`*_all`) score all 20,000 rows with noise (`-1`) kept as its own label. Secondary metrics (`*_non_noise`) exclude noise and are reported separately with their smaller row count.

Headline results from `src/is_assignment/artifacts/benchmark_results.csv`:

| Algorithm | Parameters | N | Features | Real clusters | Noise % | Largest cluster % | Silhouette (all rows) | Davies–Bouldin (all rows) | Calinski–Harabasz (all rows) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K-Means | k=6 | 20,000 | 10 | 6 | 0.00 | 32.93 | 0.1692 | 1.5597 | 3204.18 |
| Hierarchical (Ward) | k=6, linkage=ward | 20,000 | 10 | 6 | 0.00 | 55.53 | 0.1731 | 1.5417 | 2632.62 |
| DBSCAN | eps=2.0, min_samples=10 | 20,000 | 10 | 2 | 1.35 | 97.75 | 0.4536 | 1.8958 | 814.85 |

DBSCAN's non-noise-only view (`n = 19,730`) is silhouette **0.5435**, Davies–Bouldin **0.6054**, Calinski–Harabasz **1299.11**. It is not a same-sample comparison and must be read alongside the 1.35% noise rate and 97.75% largest-cluster share. DBSCAN's high score reflects two speed/outlier groups, not six playlist-sized segments.

## Notebooks

| Notebook | Contents |
|---|---|
| `src/is_assignment/ML/k-means.ipynb` | K selection (K=2–10), final K-Means, PCA plots, profiles |
| `src/is_assignment/ML/hierarchical-clustering.ipynb` | Dendrogram illustration, Ward fitted on all 20,000 rows, profiles |
| `src/is_assignment/ML/DBScan.ipynb` | Baseline, k-distance curves, parameter grid, noise-aware evaluation |
| `src/is_assignment/ML/model-comparison.ipynb` | Side-by-side headline table, noise sensitivity, bar charts, grids, cluster profiles |

All four notebooks are stored with executed outputs. The first three use the same package helpers and artifact sample.

## Streamlit app

```powershell
uv sync
uv run streamlit run streamlit_app.py
```

What it does:

1. Inside the request form, pick 1–5 songs you like and choose K-Means, Hierarchical (Ward), DBSCAN, or **Compare all three**.
2. Press **Get playlist**. Recommendations are only computed on this explicit submit; adjusting model, length, diversity or songs does not rebuild anything until you press it.
3. The picked songs become a taste vector (mean of their scaled audio features); the model assigns it to a cluster and recommends same-cluster songs ranked by cosine similarity.
4. Choose a recommended track to preview. Switching previews reuses the saved playlist without recalculating it, and plays through the **official Spotify embed** keyed by the row's `track_id`; **YouTube search** opens the full song.

Playback notes:

- The dataset has audio features, not audio files. The app does not download or store music.
- Spotify embeds usually play a 30-second preview without login; availability depends on region and the track.
- The YouTube button opens a search for the full song. A full in-app YouTube queue would need video-ID mapping and is intentionally not part of this version.
- DBSCAN noise seeds fall back to the nearest real cluster; the app displays a warning. The app also notes when DBSCAN's 97.75% dominant cluster is being used.

## Project layout

```text
streamlit_app.py                  Root Streamlit entry point
src/is_assignment/
  config.py                       Paths, features, constants
  data.py                         Cleaning, frozen sample, shared preprocessor
  benchmark.py                    Fit/evaluate all models, build artifacts
  recommend.py                    Taste-profile matching and ranking
  playback.py                     Spotify embed / YouTube link helpers
  app.py                          Streamlit UI
  artifacts/                      Generated benchmark sample, labels, metrics, models
  ML/                             Four executed notebooks
  dataset/dataset.csv             Source Spotify tracks dataset
scripts/
  generate_notebooks.py           Rebuild notebook source cells
  execute_notebooks.py            Execute all notebooks in place
tests/                            Benchmark, recommendation and app smoke tests
```

## Rebuild and verify

```powershell
# Regenerate shared sample, models, labels, metrics and profiles (a few minutes)
uv run python -m is_assignment.benchmark

# Rebuild notebook source and execute all four notebooks (several minutes)
uv run python scripts/generate_notebooks.py
uv run python scripts/execute_notebooks.py

# Tests
uv run pytest -q
```

Key artifacts are written to `src/is_assignment/artifacts/`:

- `benchmark_sample.csv` — frozen 20,000 rows
- `benchmark_scaled.npy`, `preprocessor.joblib` — shared scaling / PCA
- `model_labels.csv` — cluster label per model for each benchmark track
- `benchmark_results.csv` — headline and non-noise metrics
- `cluster_profiles.csv` — cluster sizes, profiles, top genres and labels
- `kmeans_k_selection.csv`, `dbscan_grid.csv` — tuning evidence
- `models.joblib` — fitted models
- `benchmark_metadata.json` — sample hash, features, chosen settings
