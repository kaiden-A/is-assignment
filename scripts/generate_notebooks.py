"""Generate the four benchmark notebooks from one source of truth.

Run from the project root:
    python scripts/generate_notebooks.py
Then execute the notebooks with nbclient/nbconvert (see README).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "src" / "is_assignment" / "ML"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str):
    return nbf.v4.new_code_cell(source.strip("\n"))


COMMON_SETUP = """
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from is_assignment.benchmark import (
    build_cluster_profiles,
    evaluate_partition,
)
from is_assignment.config import (
    BENCHMARK_METADATA_PATH,
    CLUSTER_PROFILES_PATH,
    FEATURE_LABELS,
    FEATURES,
    N_CLUSTERS,
    RANDOM_STATE,
)
from is_assignment.data import (
    feature_matrix,
    fit_preprocessor,
    load_benchmark_sample,
)

%matplotlib inline
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)
pd.set_option("display.max_columns", 30)
"""


def build_kmeans() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        md(
            """
# K-Means Clustering - Common Benchmark

This notebook is part of the three-algorithm comparison. It uses the **same frozen 20,000-song sample, same 10 features and same scaling** as the Hierarchical and DBSCAN notebooks. Every model is fitted on all 20,000 rows and scored on those same rows.

The workflow is: load the shared sample, inspect K, fit K-Means, then describe and score the clusters.
"""
        ),
        md("## 1. Setup"),
        code(COMMON_SETUP),
        md(
            """
## 2. Load the common benchmark sample

The sample is a fixed random subset of the 89,741 unique `track_id` rows. `duration_min` is derived from `duration_ms`, so the feature list is identical for all three algorithms.
"""
        ),
        code(
            """
sample = load_benchmark_sample()
X_raw = feature_matrix(sample)

scaler, pca, X_scaled, X_pca = fit_preprocessor(X_raw)

print(f"Benchmark rows : {len(sample):,}")
print(f"Unique track_id: {sample['track_id'].nunique():,}")
print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
print(f"PCA variance kept by PC1+PC2: {pca.explained_variance_ratio_.sum():.1%}")
sample[["track_name", "artists", "track_genre", "popularity", "duration_min"]].head()
"""
        ),
        md(
            """
## 3. Before clustering: all songs are one grey group

The left plot shows two raw audio features; the right plot is the shared PCA projection of all 10 features. PCA is used **only for visualization** - K-Means runs on the full scaled 10-dimensional matrix.
"""
        ),
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

axes[0].scatter(
    X_raw["energy"], X_raw["danceability"], s=4, c="#7f8c9b", alpha=0.25,
    linewidths=0, rasterized=True,
)
axes[0].set(xlabel="Energy", ylabel="Danceability", title="Raw feature view", xlim=(0, 1), ylim=(0, 1))

axes[1].scatter(
    X_pca[:, 0], X_pca[:, 1], s=4, c="#7f8c9b", alpha=0.25,
    linewidths=0, rasterized=True,
)
axes[1].set(
    xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
    ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} of variance)",
    title="PCA projection of all 10 features",
)

fig.suptitle(f"Before clustering: all {len(sample):,} benchmark songs", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
plt.show()
"""
        ),
        md(
            """
## 4. Choosing K on the common sample

K-Means needs K in advance. We test K = 2 to 10 with two standard diagnostics, scored on all 20,000 rows:

- **Inertia** always falls as K grows; look for the bend where extra clusters stop buying much separation.
- **Silhouette** measures how well songs match their own cluster versus the next nearest one.

Silhouette is highest at K = 2, but two clusters only split the library into two very broad groups. From K = 3 the score stays in a narrow band and peaks at K = 7. Inertia keeps falling, but the gain from adding a cluster drops from about 8.5k at K = 7 to about 4.7k at K = 8, and silhouette then falls to 0.157. **K = 6** sits at the elbow and gives up only 0.0054 silhouette versus K = 7, so it is kept as the agreed playlist count for both centroid-based models (K-Means and Ward). Both are therefore compared at the same granularity.
"""
        ),
        code(
            """
from is_assignment.benchmark import kmeans_k_selection

selection = kmeans_k_selection(X_scaled)
display(selection.round({"inertia": 0, "silhouette": 4, "fit_seconds": 3}))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].plot(selection["k"], selection["inertia"], "o-", color="#3b6ea5", lw=2)
axes[0].set(xlabel="Number of clusters (K)", ylabel="Inertia (within-cluster SSE)", title="Elbow method", xticks=selection["k"])

axes[1].plot(selection["k"], selection["silhouette"], "o-", color="#c44e52", lw=2)
axes[1].set(xlabel="Number of clusters (K)", ylabel="Silhouette score", title="Silhouette on all 20,000 rows", xticks=selection["k"])

for ax in axes:
    ax.axvline(N_CLUSTERS, color="#d9a441", ls="--", lw=1.4, label=f"chosen K = {N_CLUSTERS}")
    ax.legend(frameon=False)

fig.suptitle("Choosing K on the common benchmark sample", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
plt.show()
"""
        ),
        md("## 5. Fit the final K-Means model"),
        code(
            """
from is_assignment.benchmark import fit_kmeans

kmeans, labels, fit_seconds = fit_kmeans(X_scaled, N_CLUSTERS)
metrics = evaluate_partition(X_scaled, labels)

summary = pd.DataFrame(
    [
        {
            "algorithm": "K-Means",
            "parameters": f"k={N_CLUSTERS}",
            "n_rows": metrics["n_rows"],
            "n_features": len(FEATURES),
            "n_clusters": metrics["n_clusters"],
            "noise_pct": metrics["noise_pct"],
            "largest_cluster_pct": metrics["largest_cluster_pct"],
            "silhouette": metrics["silhouette_all"],
            "davies_bouldin": metrics["davies_bouldin_all"],
            "calinski_harabasz": metrics["calinski_harabasz_all"],
            "fit_seconds": round(fit_seconds, 3),
        }
    ]
)
display(summary.round(4))

print(f"Inertia: {kmeans.inertia_:,.0f}")
print("Primary metrics above use all 20,000 rows. K-Means has no noise points.")
"""
        ),
        md("## 6. Cluster sizes and visual result"),
        code(
            """
profiles = pd.read_csv(CLUSTER_PROFILES_PATH)
km_profiles = profiles[profiles["model"] == "kmeans"].sort_values("cluster").reset_index(drop=True)
names = dict(zip(km_profiles["cluster"], km_profiles["cluster_label"]))

sizes = pd.Series(labels).value_counts().sort_index()
size_table = pd.DataFrame(
    {
        "cluster": sizes.index,
        "profile": [names[c] for c in sizes.index],
        "songs": sizes.values,
        "share_pct": (sizes.values / len(labels) * 100).round(1),
    }
)
display(size_table)
"""
        ),
        code(
            """
cluster_colors = {c: plt.get_cmap("tab10")(i % 10) for i, c in enumerate(sorted(set(labels.tolist())))}
centroids_pca = pca.transform(kmeans.cluster_centers_)

fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
for c in sorted(cluster_colors):
    mask = labels == c
    axes[0].scatter(
        X_raw.loc[mask, "energy"], X_raw.loc[mask, "danceability"], s=4,
        color=cluster_colors[c], alpha=0.35, linewidths=0, rasterized=True,
    )
    axes[1].scatter(
        X_pca[mask, 0], X_pca[mask, 1], s=4,
        color=cluster_colors[c], alpha=0.35, linewidths=0, rasterized=True,
    )

axes[1].scatter(
    centroids_pca[:, 0], centroids_pca[:, 1], marker="X", s=190, c="black",
    edgecolors="white", linewidths=1.2, zorder=5,
)
for c, (x, y) in enumerate(centroids_pca):
    axes[1].annotate(str(c), (x, y), xytext=(7, 7), textcoords="offset points",
                     fontsize=10, fontweight="bold", zorder=6)

axes[0].set(xlabel="Energy", ylabel="Danceability", title="Raw feature view", xlim=(0, 1), ylim=(0, 1))
axes[1].set(
    xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
    ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} of variance)",
    title="PCA projection with K-Means centroids",
)

from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=cluster_colors[c], markersize=8,
           label=f"{c} - {names[c]}")
    for c in sorted(cluster_colors)
]
axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="best", bbox_to_anchor=(1.02, 1.0))
fig.suptitle("After clustering: songs coloured by K-Means group", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 0.88, 0.94))
plt.show()
"""
        ),
        md("## 7. Interpreting the clusters"),
        code(
            """
profile_raw = X_raw.assign(cluster=labels).groupby("cluster").mean()
profile_raw.index = [f"{c} - {names[c]}" for c in profile_raw.index]
display(profile_raw.round(2))
"""
        ),
        code(
            """
z_profile = pd.DataFrame(X_scaled, columns=FEATURES).assign(cluster=labels).groupby("cluster").mean()
z_profile.index = [f"{c} - {names[c]}" for c in z_profile.index]

fig, ax = plt.subplots(figsize=(11.5, 5.2))
image = ax.imshow(z_profile, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(FEATURES)), labels=[FEATURE_LABELS[f] for f in FEATURES], rotation=35, ha="right")
ax.set_yticks(range(len(z_profile)), labels=z_profile.index)
ax.set_title("Cluster profiles: standardized feature means", fontweight="bold")
ax.grid(False)
for i in range(len(z_profile)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{z_profile.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(z_profile.iloc[i, j]) > 1.25 else "#1f2933")
colorbar = fig.colorbar(image, ax=ax, pad=0.02)
colorbar.set_label("Standard deviations from the overall mean")
fig.tight_layout()
plt.show()
"""
        ),
        code(
            """
top_genres = (
    sample.assign(cluster=labels)
    .groupby("cluster")["track_genre"]
    .agg(lambda s: ", ".join(f"{g} ({n / len(s):.0%})" for g, n in s.value_counts().head(3).items()))
    .rename("Top genres (not used for training)")
)
top_genres.index = [f"{c} - {names[c]}" for c in top_genres.index]
display(top_genres.to_frame())
"""
        ),
        md(
            """
## 8. Conclusion

- K-Means grouped the 20,000 benchmark songs into six clusters using all 10 scaled features, without using genre labels.
- The clusters have clear audio identities, and the profile table/heatmap show what each group sounds like.
- The headline metrics in this notebook are directly comparable to the Hierarchical and DBSCAN notebooks because the rows, features, scaling and scoring scope are identical.
"""
        ),
    ]
    return nb


def build_dbscan() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        md(
            """
# DBSCAN Clustering - Common Benchmark

This notebook uses the **same frozen 20,000-song sample, same 10 features and same scaling** as K-Means and Hierarchical. DBSCAN is fitted on all 20,000 rows.

Unlike K-Means/Ward, DBSCAN does not take K: it finds dense groups and labels the rest as noise (`-1`). Both views are reported:

- **Primary metrics (`*_all`)**: all 20,000 rows are scored, with `-1` kept as its own label. No song is silently dropped, so the sample size matches the other algorithms.
- **Secondary metrics (`*_non_noise`)**: scored only on clustered songs, with their actual row count shown.
"""
        ),
        md("## 1. Setup"),
        code(COMMON_SETUP),
        md("## 2. Load the common benchmark sample and scaling"),
        code(
            """
sample = load_benchmark_sample()
X_raw = feature_matrix(sample)
scaler, pca, X_scaled, X_pca = fit_preprocessor(X_raw)

print(f"Benchmark rows : {len(sample):,}")
print(f"Unique track_id: {sample['track_id'].nunique():,}")
print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
print(f"PCA variance kept by PC1+PC2: {pca.explained_variance_ratio_.sum():.1%}")
"""
        ),
        md("## 3. Baseline DBSCAN with default settings"),
        code(
            """
from sklearn.cluster import DBSCAN

started = time.perf_counter()
baseline_labels = DBSCAN().fit_predict(X_scaled)
baseline_seconds = time.perf_counter() - started
baseline_noise = int((baseline_labels == -1).sum())
baseline_real = len(set(baseline_labels.tolist()) - {-1})

print(f"Default DBSCAN (eps=0.5, min_samples=5): {baseline_real:,} real clusters, "
      f"{baseline_noise:,} noise points ({baseline_noise / len(sample):.2%}), {baseline_seconds:.2f}s")
"""
        ),
        md(
            """
The default `eps=0.5` is too small for 10 standardized features: it creates hundreds of tiny groups and wastes points as noise. The next steps look at the k-distance curve and a parameter grid.
"""
        ),
        md("## 4. k-distance curves"),
        code(
            """
from is_assignment.benchmark import k_distances
from is_assignment.config import DBSCAN_MIN_SAMPLES_CANDIDATES

curves = k_distances(X_scaled, DBSCAN_MIN_SAMPLES_CANDIDATES)

fig, ax = plt.subplots(figsize=(9, 4.5))
for min_samples, distances in curves.items():
    ax.plot(distances, label=f"k = {min_samples} (min_samples = {min_samples})", lw=1.8)
ax.set(xlabel="Points sorted by distance (descending)", ylabel="k-th nearest-neighbour distance",
       title="k-distance curves on the common benchmark sample")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
"""
        ),
        md(
            """
## 5. Parameter grid and selection rule

The grid searches `eps` in {1.0, 1.3, 1.5, 1.8, 2.0} and `min_samples` in {5, 10, 15}.

**Selection rule (fixed in advance):** among settings that produce at least **two non-noise clusters**, choose the highest silhouette on **all 20,000 rows** (noise kept as its own label). Noise percentage and largest-cluster share are shown so a setting cannot look good merely because it produced one giant cluster.
"""
        ),
        code(
            """
from is_assignment.benchmark import dbscan_grid

grid, chosen = dbscan_grid(X_scaled)

show_cols = [
    "min_samples", "eps", "n_clusters", "noise_pct", "largest_cluster_pct",
    "silhouette_all", "davies_bouldin_all", "calinski_harabasz_all",
    "silhouette_non_noise", "davies_bouldin_non_noise", "calinski_harabasz_non_noise",
    "fit_seconds", "selected",
]
display(
    grid.sort_values("silhouette_all", ascending=False)[show_cols]
    .round({"noise_pct": 2, "largest_cluster_pct": 2, "silhouette_all": 4, "davies_bouldin_all": 3, "calinski_harabasz_all": 1, "silhouette_non_noise": 4, "davies_bouldin_non_noise": 3, "calinski_harabasz_non_noise": 1, "fit_seconds": 2})
    .reset_index(drop=True)
)
print("Chosen setting:", chosen)
"""
        ),
        md("## 6. Fit the selected DBSCAN model"),
        code(
            """
from is_assignment.benchmark import fit_dbscan

dbscan, labels, fit_seconds = fit_dbscan(X_scaled, eps=chosen["eps"], min_samples=chosen["min_samples"])
metrics = evaluate_partition(X_scaled, labels)

summary = pd.DataFrame(
    [
        {
            "algorithm": "DBSCAN",
            "parameters": f"eps={chosen['eps']}, min_samples={chosen['min_samples']}",
            "n_rows (primary)": metrics["n_rows"],
            "n_features": len(FEATURES),
            "n_real_clusters": metrics["n_clusters"],
            "noise_rows": metrics["noise_rows"],
            "noise_pct": metrics["noise_pct"],
            "largest_cluster_pct": metrics["largest_cluster_pct"],
            "silhouette_all": metrics["silhouette_all"],
            "davies_bouldin_all": metrics["davies_bouldin_all"],
            "calinski_harabasz_all": metrics["calinski_harabasz_all"],
            "non_noise_rows": metrics["non_noise_rows"],
            "silhouette_non_noise": metrics["silhouette_non_noise"],
            "davies_bouldin_non_noise": metrics["davies_bouldin_non_noise"],
            "calinski_harabasz_non_noise": metrics["calinski_harabasz_non_noise"],
            "fit_seconds": round(fit_seconds, 3),
        }
    ]
)
display(summary.round(4))

print("Primary scope: all rows, noise treated as its own label.")
print(f"Secondary scope: {metrics['non_noise_rows']:,} clustered rows only; noise excluded.")
"""
        ),
        md("## 7. Cluster sizes and visual result"),
        code(
            """
profiles = build_cluster_profiles(sample, X_scaled, {"dbscan": labels})
names = dict(zip(profiles["cluster"], profiles["cluster_label"]))
size_table = profiles[["cluster", "cluster_label", "is_noise", "songs", "share_pct", "top_genres"]].copy()
display(size_table)

real_sizes = (
    pd.Series(labels[labels != -1]).value_counts().sort_index()
)
if len(real_sizes):
    print(f"Largest real cluster: {real_sizes.max():,} songs "
          f"({real_sizes.max() / len(labels):.1%} of all 20,000 benchmark rows)")
"""
        ),
        code(
            """
real_clusters = sorted(c for c in set(labels.tolist()) if c != -1)
colors = {c: plt.get_cmap("tab10")(i % 10) for i, c in enumerate(real_clusters)}

fig, ax = plt.subplots(figsize=(10.5, 6.4))
noise_mask = labels == -1
ax.scatter(X_pca[noise_mask, 0], X_pca[noise_mask, 1], s=10, c="#9aa0a6", marker="x",
           alpha=0.8, label=f"Noise (-1): {noise_mask.sum():,}", zorder=4)
for c in real_clusters:
    mask = labels == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=5, color=colors[c], alpha=0.35,
               linewidths=0, rasterized=True, label=f"{c} - {names.get(c, '')} (n={mask.sum():,})")

ax.set(
    xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
    ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} of variance)",
    title="DBSCAN clusters on the shared PCA projection",
)
ax.legend(frameon=False, fontsize=8, loc="best", markerscale=2)
fig.tight_layout()
plt.show()
"""
        ),
        md("## 8. Interpreting the DBSCAN clusters"),
        code(
            """
profile_raw = X_raw.assign(cluster=labels).groupby("cluster").mean().round(2)
profile_raw.index = [f"{c} - {names[c]}" for c in profile_raw.index]
display(profile_raw)
"""
        ),
        code(
            """
top_genres = (
    sample.assign(cluster=labels)
    .groupby("cluster")["track_genre"]
    .agg(lambda s: ", ".join(f"{g} ({n / len(s):.0%})" for g, n in s.value_counts().head(3).items()))
    .rename("Top genres (not used for training)")
)
top_genres.index = [f"{c} - {names[c]}" for c in top_genres.index]
display(top_genres.to_frame())
"""
        ),
        md(
            """
## 9. Conclusion

- DBSCAN used the same 20,000 rows, 10 features and scaler as the other algorithms. It chose its parameters from the same grid shown above.
- Its primary metrics score every row (noise included as its own label), so the row count matches K-Means and Hierarchical. The secondary metrics are only a non-noise view and must always be read with `non_noise_rows`.
- DBSCAN's cluster sizes and largest-cluster share are part of the result: a high score with one dominant cluster is not a fine-grained playlist model. The comparison notebook and Streamlit app show this trade-off directly.
"""
        ),
    ]
    return nb


def build_hierarchical() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        md(
            """
# Hierarchical Clustering (Ward) - Common Benchmark

This notebook replaces the earlier 10,000-row / 9-feature / 80-20 train-test run with the **same frozen 20,000-song sample, same 10 features and same scaling** used by K-Means and DBSCAN.

All three algorithms now cluster the same 20,000 x 10 matrix and are scored on the same 20,000 rows. No centroid-based "test prediction" is used for the headline comparison: that measured a nearest-centroid classifier, not hierarchical clustering. Ward is fitted directly on all 20,000 songs.
"""
        ),
        md("## 1. Setup"),
        code(COMMON_SETUP + "\nfrom scipy.cluster.hierarchy import dendrogram, linkage\n"),
        md("## 2. Load the common benchmark sample and scaling"),
        code(
            """
sample = load_benchmark_sample()
X_raw = feature_matrix(sample)
scaler, pca, X_scaled, X_pca = fit_preprocessor(X_raw)

print(f"Benchmark rows : {len(sample):,}")
print(f"Unique track_id: {sample['track_id'].nunique():,}")
print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
print(f"PCA variance kept by PC1+PC2: {pca.explained_variance_ratio_.sum():.1%}")
"""
        ),
        md(
            """
## 3. Dendrogram (illustration only)

A readable dendrogram needs a small subset. The plot below uses a fixed random subset of 300 songs **only for the picture**; the actual model in the next section is fitted on all 20,000 songs.
"""
        ),
        code(
            """
rng = np.random.default_rng(RANDOM_STATE)
subset_idx = np.sort(rng.choice(len(sample), size=300, replace=False))
Z = linkage(X_scaled[subset_idx], method="ward")

fig, ax = plt.subplots(figsize=(12, 4.8))
dendrogram(
    Z, truncate_mode="lastp", p=30, leaf_rotation=90.0, leaf_font_size=9.0, ax=ax,
    color_threshold=0.7 * max(Z[:, 2]),
)
ax.set(
    title="Ward dendrogram (300-song subset, truncated to the last 30 merges - illustration only)",
    xlabel="Clustered song groups",
    ylabel="Ward linkage distance",
)
ax.grid(False)
fig.tight_layout()
plt.show()
"""
        ),
        md("## 4. Fit Ward on all 20,000 benchmark songs"),
        code(
            """
from is_assignment.benchmark import fit_hierarchical

agg, labels, fit_seconds = fit_hierarchical(X_scaled, N_CLUSTERS)
metrics = evaluate_partition(X_scaled, labels)

summary = pd.DataFrame(
    [
        {
            "algorithm": "Hierarchical (Ward)",
            "parameters": f"k={N_CLUSTERS}, linkage=ward",
            "n_rows": metrics["n_rows"],
            "n_features": len(FEATURES),
            "n_clusters": metrics["n_clusters"],
            "noise_pct": metrics["noise_pct"],
            "largest_cluster_pct": metrics["largest_cluster_pct"],
            "silhouette": metrics["silhouette_all"],
            "davies_bouldin": metrics["davies_bouldin_all"],
            "calinski_harabasz": metrics["calinski_harabasz_all"],
            "fit_seconds": round(fit_seconds, 3),
        }
    ]
)
display(summary.round(4))
print("Primary metrics use all 20,000 rows. Ward produces no noise points.")
"""
        ),
        md("## 5. Cluster sizes and visual result"),
        code(
            """
from is_assignment.benchmark import build_cluster_profiles

profiles = build_cluster_profiles(sample, X_scaled, {"hierarchical": labels})
names = dict(zip(profiles["cluster"], profiles["cluster_label"]))
size_table = profiles[["cluster", "cluster_label", "songs", "share_pct", "top_genres"]].copy()
display(size_table)
"""
        ),
        code(
            """
colors = {c: plt.get_cmap("tab10")(i % 10) for i, c in enumerate(sorted(set(labels.tolist())))}
fig, ax = plt.subplots(figsize=(10.5, 6.4))
for c in sorted(colors):
    mask = labels == c
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1], s=5, color=colors[c], alpha=0.35,
        linewidths=0, rasterized=True, label=f"{c} - {names[c]} (n={mask.sum():,})",
    )
ax.set(
    xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
    ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} of variance)",
    title="Ward clusters on the shared PCA projection (all 20,000 songs)",
)
ax.legend(frameon=False, fontsize=8, loc="best", markerscale=2)
fig.tight_layout()
plt.show()
"""
        ),
        md("## 6. Interpreting the clusters"),
        code(
            """
profile_raw = X_raw.assign(cluster=labels).groupby("cluster").mean()
profile_raw.index = [f"{c} - {names[c]}" for c in profile_raw.index]
display(profile_raw.round(2))
"""
        ),
        code(
            """
z_profile = pd.DataFrame(X_scaled, columns=FEATURES).assign(cluster=labels).groupby("cluster").mean()
z_profile.index = [f"{c} - {names[c]}" for c in z_profile.index]

fig, ax = plt.subplots(figsize=(11.5, 5.2))
image = ax.imshow(z_profile, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(FEATURES)), labels=[FEATURE_LABELS[f] for f in FEATURES], rotation=35, ha="right")
ax.set_yticks(range(len(z_profile)), labels=z_profile.index)
ax.set_title("Ward cluster profiles: standardized feature means", fontweight="bold")
ax.grid(False)
for i in range(len(z_profile)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{z_profile.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(z_profile.iloc[i, j]) > 1.25 else "#1f2933")
colorbar = fig.colorbar(image, ax=ax, pad=0.02)
colorbar.set_label("Standard deviations from the overall mean")
fig.tight_layout()
plt.show()
"""
        ),
        md(
            """
## 7. Conclusion

- Ward hierarchical clustering was fitted on the same 20,000 x 10 standardized matrix as K-Means and DBSCAN, with K = 6 matching K-Means.
- Its headline silhouette, Davies-Bouldin and Calinski-Harabasz scores are computed on all 20,000 rows, so they are directly comparable with the other two notebooks.
- The earlier 10,000-row train/test evaluation and `NearestCentroid` prediction step are intentionally not part of the headline comparison.
"""
        ),
    ]
    return nb


def build_comparison() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        md(
            """
# Model Comparison - K-Means vs Hierarchical (Ward) vs DBSCAN

## Apples-to-apples protocol

- **Same rows:** the frozen random sample of **20,000 unique tracks** (seed 42) from 89,741 deduplicated `track_id` rows.
- **Same features:** 10 features - `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_min`.
- **Same scaling:** one `StandardScaler` fitted on the shared 20,000 x 10 matrix. PCA is display-only.
- **Same fit and scoring scope:** every model fits on all 20,000 rows and is scored on all 20,000 rows.
- **Clusters:** K-Means and Ward use K = 6; DBSCAN selects eps/min_samples from a grid.
- **DBSCAN noise:** primary `*_all` metrics keep noise (-1) as its own label on all 20,000 rows. Secondary `*_non_noise` metrics are explicitly separate and use only the clustered rows.
"""
        ),
        md("## 1. Setup and benchmark metadata"),
        code(
            """
import json

import matplotlib.pyplot as plt
import pandas as pd

from is_assignment.config import ARTIFACTS_DIR

%matplotlib inline
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

results = pd.read_csv(ARTIFACTS_DIR / "benchmark_results.csv")
metadata = json.loads((ARTIFACTS_DIR / "benchmark_metadata.json").read_text())
k_selection = pd.read_csv(ARTIFACTS_DIR / "kmeans_k_selection.csv")
dbscan_grid = pd.read_csv(ARTIFACTS_DIR / "dbscan_grid.csv")
profiles = pd.read_csv(ARTIFACTS_DIR / "cluster_profiles.csv")

print(f"Benchmark rows : {metadata['benchmark_rows']:,}")
print(f"Features ({len(metadata['features'])}): {', '.join(metadata['features'])}")
print(f"Random seed    : {metadata['random_state']}")
print(f"DBSCAN chosen  : {metadata['dbscan']}")
"""
        ),
        md(
            """
## 2. Headline comparison table

Primary metrics below score all 20,000 rows for every algorithm. For DBSCAN, noise is kept as its own label. Higher silhouette and Calinski-Harabasz are better; lower Davies-Bouldin is better.
"""
        ),
        code(
            """
primary_cols = [
    "algorithm", "parameters", "n_rows", "n_features", "n_clusters",
    "noise_pct", "largest_cluster_pct", "silhouette_all",
    "davies_bouldin_all", "calinski_harabasz_all", "fit_seconds",
]
table = results[primary_cols].rename(
    columns={
        "algorithm": "Algorithm",
        "parameters": "Parameters",
        "n_rows": "N",
        "n_features": "Features",
        "n_clusters": "Clusters",
        "noise_pct": "Noise %",
        "largest_cluster_pct": "Largest cluster %",
        "silhouette_all": "Silhouette (all rows) ↑",
        "davies_bouldin_all": "Davies-Bouldin (all rows) ↓",
        "calinski_harabasz_all": "Calinski-Harabasz (all rows) ↑",
        "fit_seconds": "Fit time (s)",
    }
)
display(table.round(4))
assert (table["N"] == metadata["benchmark_rows"]).all()
assert (table["Features"] == len(metadata["features"])).all()
"""
        ),
        md(
            """
## 3. DBSCAN noise sensitivity

The same DBSCAN partition produces two different-looking scores depending on whether noise is included. Both views are shown; only the **all rows** view has the same sample size as K-Means and Ward. The non-noise view must be read with its smaller row count.
"""
        ),
        code(
            """
noise_cols = [
    "algorithm", "parameters", "n_rows", "non_noise_rows", "noise_rows", "noise_pct",
    "silhouette_all", "silhouette_non_noise",
    "davies_bouldin_all", "davies_bouldin_non_noise",
    "calinski_harabasz_all", "calinski_harabasz_non_noise",
]
display(results[noise_cols].round(4))
"""
        ),
        md("## 4. Metric bar charts"),
        code(
            """
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
labels = results["algorithm"].tolist()
colors = ["#3b6ea5", "#d9a441", "#c44e52"]

axes[0].bar(labels, results["silhouette_all"], color=colors)
axes[0].set_title("Silhouette (all rows, higher is better)")
axes[1].bar(labels, results["davies_bouldin_all"], color=colors)
axes[1].set_title("Davies-Bouldin (all rows, lower is better)")
axes[2].bar(labels, results["calinski_harabasz_all"], color=colors)
axes[2].set_title("Calinski-Harabasz (all rows, higher is better)")

for ax in axes:
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
fig.tight_layout()
plt.show()
"""
        ),
        md("## 5. K-Means K selection on the common sample"),
        code(
            """
display(k_selection.round({"inertia": 0, "silhouette": 4, "fit_seconds": 3}))
print(f"Chosen K for K-Means and Ward: {metadata['kmeans_k']}")
"""
        ),
        md("## 6. DBSCAN parameter grid"),
        code(
            """
grid_cols = [
    "min_samples", "eps", "n_clusters", "noise_pct", "largest_cluster_pct",
    "silhouette_all", "davies_bouldin_all", "calinski_harabasz_all",
    "silhouette_non_noise", "selected",
]
display(dbscan_grid.sort_values("silhouette_all", ascending=False)[grid_cols].round(4).reset_index(drop=True))
"""
        ),
        md("## 7. What each cluster looks like"),
        code(
            """
for model_key in ["kmeans", "hierarchical", "dbscan"]:
    part = profiles[profiles["model"] == model_key]
    print(f"\\n=== {model_key.upper()} ===")
    display(part[["cluster", "cluster_label", "is_noise", "songs", "share_pct", "top_genres"]])
"""
        ),
        md("## 8. Cluster-size balance"),
        code(
            """
real_profiles = profiles[~profiles["is_noise"]].copy()
real_profiles["cluster_id"] = real_profiles["cluster"].astype(str)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, model_key in zip(axes, ["kmeans", "hierarchical", "dbscan"]):
    part = real_profiles[real_profiles["model"] == model_key].sort_values("cluster")
    ax.bar(part["cluster_id"], part["songs"], color="#3b6ea5")
    ax.set(title=f"{model_key} - real cluster sizes", xlabel="cluster", ylabel="songs")
    ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
plt.show()
"""
        ),
        md(
            """
## 9. How to read the result

- Internal metrics reward compact, well-separated groups. They do not measure whether a playlist "feels right", so cluster balance and profile meaning matter alongside the scores.
- K-Means and Ward are constrained to six clusters, so their silhouette values are directly comparable to each other. DBSCAN chooses its own number of clusters and may label outliers as noise; its full-sample score must always be read together with cluster count, noise percentage and largest-cluster share.
- The raw values, parameter grids and cluster profiles shown here are the exact artifacts used by the Streamlit app.
"""
        ),
    ]
    return nb


NOTEBOOKS = {
    "k-means.ipynb": build_kmeans,
    "DBScan.ipynb": build_dbscan,
    "hierarchical-clustering.ipynb": build_hierarchical,
    "model-comparison.ipynb": build_comparison,
}


def main() -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    for filename, builder in NOTEBOOKS.items():
        nb = builder()
        path = ML_DIR / filename
        nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
