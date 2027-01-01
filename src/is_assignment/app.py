"""Streamlit GUI for trying the three clustering models and hearing matches."""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from is_assignment.config import (
    BENCHMARK_METADATA_PATH,
    FEATURE_LABELS,
    FEATURES,
    N_CLUSTERS,
    VIBE_FEATURE_COLUMNS,
    VIBE_FEATURE_DATA_NOTES,
    VIBE_FEATURE_LABELS,
    VIBE_FEATURE_SCALES,
    VIBE_VALUE_SPECS,
)
from is_assignment.playback import render_player
from is_assignment.recommend import (
    MODEL_KEYS,
    MODEL_NAMES,
    RecommendationEngine,
    RecommendationResult,
)

MODEL_OPTIONS = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical (Ward)",
    "dbscan": "DBSCAN",
    "all": "Compare all three",
}
MODEL_NOTES = {
    "kmeans": f"Centroid model · k={N_CLUSTERS}",
    "hierarchical": f"Ward linkage · k={N_CLUSTERS}",
    "dbscan": "Density model · finds its own groups + noise",
}
MODEL_SHORT = {"kmeans": "K-Means", "hierarchical": "Ward", "dbscan": "DBSCAN"}
DISCOVERY_MODES = {"song": "Find by song", "vibe": "Build a vibe"}

CSS = """
<style>
:root {
    --vc-accent: #8FB5E8;
    --vc-accent-soft: rgba(143, 181, 232, 0.12);
    --vc-ink: #F4F2EC;
    --vc-muted: #A7B0BB;
    --vc-line: rgba(255, 255, 255, 0.11);
    --vc-panel: rgba(20, 25, 32, 0.82);
}
.stApp {
    background:
        radial-gradient(900px 420px at 8% -5%, rgba(143, 181, 232, 0.10), transparent 62%),
        radial-gradient(800px 380px at 100% 0%, rgba(96, 165, 250, 0.07), transparent 60%),
        #0B0D10;
}
[data-testid="stAppViewContainer"] > .main { background: transparent; }
[data-testid="stHeader"] { background: rgba(11, 13, 16, 0.55); backdrop-filter: blur(10px); }
[data-testid="stSidebar"] {
    background: #0F1318;
    border-right: 1px solid var(--vc-line);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
.block-container { padding-top: 3.75rem; padding-bottom: 3rem; max-width: 1320px; }
.vc-brand {
    color: var(--vc-ink); font-size: 0.98rem; font-weight: 800; letter-spacing: -0.02em;
    padding-top: 0.2rem;
}
.vc-brand span { color: var(--vc-muted); font-weight: 500; letter-spacing: 0.02em; }
.vc-hero { padding: 1.25rem 0 1.7rem; border-bottom: 1px solid var(--vc-line); margin-bottom: 0.6rem; }
.vc-kicker {
    color: var(--vc-accent); letter-spacing: 0.16em; text-transform: uppercase;
    font-size: 0.72rem; font-weight: 700;
}
.vc-title {
    color: var(--vc-ink); font-size: clamp(2.6rem, 5.4vw, 5rem); line-height: 0.94;
    letter-spacing: -0.05em; font-weight: 800; margin: 0.85rem 0 1.05rem 0;
}
.vc-title em { font-family: Georgia, "Times New Roman", serif; font-weight: 400; color: var(--vc-accent); }
.vc-sub { color: var(--vc-muted); max-width: 50rem; font-size: 1.04rem; line-height: 1.65; }
.vc-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.25rem; }
.vc-chip {
    border: 1px solid var(--vc-line); border-radius: 999px; padding: 0.34rem 0.78rem;
    font-size: 0.77rem; color: #CDD4DC; background: rgba(255, 255, 255, 0.03);
}
.vc-section { display: flex; align-items: baseline; gap: 0.7rem; margin: 1.35rem 0 0.55rem 0; }
.vc-step { color: var(--vc-accent); font-family: ui-monospace, "SFMono-Regular", Consolas, monospace; font-size: 0.75rem; letter-spacing: 0.08em; }
.vc-section-title { color: var(--vc-ink); font-size: 1.18rem; font-weight: 750; letter-spacing: -0.015em; }
.vc-pills { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.35rem 0 0.8rem 0; }
.vc-pill {
    display: inline-flex; align-items: center; gap: 0.45rem; max-width: 100%;
    background: var(--vc-accent-soft); border: 1px solid rgba(143, 181, 232, 0.26);
    border-radius: 999px; padding: 0.32rem 0.72rem; color: #DCE8F8; font-size: 0.82rem;
}
.vc-pill b { color: var(--vc-accent); font-weight: 700; }
.vc-result {
    border: 1px solid var(--vc-line); border-radius: 18px; padding: 1.05rem 1.2rem 0.95rem 1.2rem;
    background: linear-gradient(135deg, rgba(23, 29, 37, 0.92), rgba(15, 19, 24, 0.92));
    margin: 0.55rem 0 0.95rem 0;
}
.vc-result-title {
    color: var(--vc-ink); font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(1.45rem, 2.5vw, 2.05rem); line-height: 1.12; margin: 0.35rem 0 0.4rem 0;
}
.vc-result-meta { color: var(--vc-muted); font-size: 0.86rem; line-height: 1.55; }
.vc-footer { color: #7F8995; font-size: 0.78rem; border-top: 1px solid var(--vc-line); padding-top: 1rem; margin-top: 2.2rem; }
.vc-empty {
    border: 1px dashed var(--vc-line); border-radius: 16px; padding: 1rem 1.15rem;
    color: var(--vc-muted); background: rgba(20, 25, 32, 0.45); font-size: 0.9rem;
}
.vc-scale-column-title {
    color: var(--vc-muted); text-transform: uppercase; letter-spacing: 0.13em;
    font-size: 0.72rem; font-weight: 700; margin: 0.1rem 0 0.65rem 0;
    padding-bottom: 0.45rem; border-bottom: 1px solid var(--vc-line);
}
.vc-scale-head { display: flex; justify-content: space-between; align-items: baseline; gap: 0.75rem; }
.vc-scale-name { color: var(--vc-ink); font-size: 0.96rem; font-weight: 700; letter-spacing: -0.005em; }
.vc-scale-pick { color: var(--vc-accent); font-size: 0.78rem; font-weight: 650; white-space: nowrap; }
.vc-scale-legend {
    display: flex; flex-wrap: wrap; gap: 0.08rem 0.62rem; color: var(--vc-muted);
    font-size: 0.72rem; line-height: 1.45; margin: 0.05rem 0 0.8rem 0;
}
.vc-scale-legend b { color: #C9D4E2; font-weight: 700; }
@media (max-width: 720px) {
    .vc-brand { padding-top: 0; }
}
[data-testid="stForm"] {
    border: 1px solid var(--vc-line); border-radius: 18px; padding: 1.05rem 1.2rem 1.15rem 1.2rem;
    background: rgba(15, 19, 24, 0.58);
}
[data-testid="stForm"] .vc-section:first-child { margin-top: 0.2rem; }
div[data-testid="stMetric"] {
    background: var(--vc-panel); border: 1px solid var(--vc-line); border-radius: 14px; padding: 0.7rem 0.85rem;
}
div[data-testid="stMetricLabel"] p { color: var(--vc-muted); }
@media (max-width: 720px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .vc-title { line-height: 1.0; }
}
</style>
"""


@st.cache_resource
def get_engine() -> RecommendationEngine:
    return RecommendationEngine()


@st.cache_data
def get_metadata() -> dict:
    return json.loads(BENCHMARK_METADATA_PATH.read_text(encoding="utf-8"))


def render_topbar() -> str:
    brand_col, mode_col = st.columns([2.2, 1.25], gap="medium", vertical_alignment="center")
    with brand_col:
        st.markdown(
            '<div class="vc-brand">Vibe Cluster <span>/ Music Discovery Lab</span></div>',
            unsafe_allow_html=True,
        )
    with mode_col:
        mode = st.segmented_control(
            "Discovery mode",
            options=list(DISCOVERY_MODES),
            format_func=lambda key: DISCOVERY_MODES[key],
            default="song",
            key="discovery_mode",
            required=True,
            label_visibility="collapsed",
            width="stretch",
        )
    return mode if mode in DISCOVERY_MODES else "song"


def render_hero(metadata: dict, mode: str = "song") -> None:
    if mode == "vibe":
        kicker = "Build a vibe / Feature-first discovery"
        title = "Shape a vibe.<br><em>Hear its playlist.</em>"
        subtitle = (
            "No seed song needed. Rate the sound from 1 to 5 — dark to bright, calm to "
            "intense — and the models translate your answers into a playlist that sits "
            "close to what you described."
        )
        chips = [
            f"{metadata['benchmark_rows']:,} songs",
            f"{len(metadata['features'])} training features",
            "No seed song needed",
            "K-Means · Ward · DBSCAN",
        ]
    else:
        kicker = "Find by song / Seed-based discovery"
        title = "Pick a song.<br><em>Meet its sound-alikes.</em>"
        subtitle = (
            "Choose the songs you already love. Three clustering models group the library by "
            "sound, then rank the closest matches to your taste. Preview the result right here."
        )
        chips = [
            f"{metadata['benchmark_rows']:,} songs",
            f"{len(metadata['features'])} audio features",
            "K-Means · Ward · DBSCAN",
            "Spotify previews · YouTube full songs",
        ]
    chip_html = "".join(f'<span class="vc-chip">{html.escape(chip)}</span>' for chip in chips)
    st.markdown(
        f"""
        <div class="vc-hero">
            <div class="vc-kicker">{html.escape(kicker)}</div>
            <div class="vc-title">{title}</div>
            <div class="vc-sub">{html.escape(subtitle)}</div>
            <div class="vc-chips">{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(step: str, title: str) -> None:
    st.markdown(
        f'<div class="vc-section"><span class="vc-step">{html.escape(step)}</span>'
        f'<span class="vc-section-title">{html.escape(title)}</span></div>',
        unsafe_allow_html=True,
    )


def render_seed_pills(engine: RecommendationEngine, seed_indices: list[int]) -> None:
    pills = []
    for idx in seed_indices:
        row = engine.sample.iloc[idx]
        label = f"{html.escape(str(row['track_name']))} <b>·</b> {html.escape(str(row['artists']))}"
        pills.append(f'<span class="vc-pill">{label}</span>')
    st.markdown(f'<div class="vc-pills">{"".join(pills)}</div>', unsafe_allow_html=True)


def cluster_signature_frame(profile: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in FEATURES],
            "Standard deviations from average": [float(profile[f"z_{f}"]) for f in FEATURES],
        }
    ).set_index("Feature")


def render_model_result(
    engine: RecommendationEngine,
    result: RecommendationResult,
    model_key: str,
    key_prefix: str,
    exclude_seeds_note: bool = True,
) -> None:
    profile = engine.cluster_profile(model_key, result.cluster)
    library_size = len(engine.sample)
    share_pct = result.cluster_songs / library_size * 100

    st.markdown(
        f"""
        <div class="vc-result">
            <div class="vc-kicker">{html.escape(result.model_name)} · {html.escape(MODEL_NOTES[model_key])}</div>
            <div class="vc-result-title">{html.escape(result.cluster_label)}</div>
            <div class="vc-result-meta">
                Cluster {result.cluster} · {result.cluster_songs:,} songs ({share_pct:.1f}% of the library)
                <br>Frequently occurring genres (not used for training): {html.escape(str(profile['top_genres']))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.fallback_used:
        st.warning(result.fallback_reason)

    is_dbscan_dominant = (
        model_key == "dbscan" and share_pct > 80 and not result.fallback_used
    )
    if is_dbscan_dominant:
        st.info(
            f"DBSCAN placed {share_pct:.1f}% of the library in this one cluster. "
            "The ranking below is still cosine similarity to your chosen profile, so the top matches "
            "stay close to what you asked for."
        )

    recs = result.recommendations
    if recs.empty:
        st.warning("No songs were available in this cluster. Try another starting point or model.")
        return

    table = pd.DataFrame(
        {
            "Track": recs["track_name"],
            "Artist": recs["artists"],
            "Genre": recs["track_genre"],
            "Popularity": recs["popularity"],
            "Match %": (recs["similarity"] * 100).clip(lower=0, upper=100).round(1),
        }
    )

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.markdown("##### Recommended next")
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            height=min(500, 44 + 35 * len(table)),
            column_config={
                "Popularity": st.column_config.NumberColumn(
                    "Popularity", help="Dataset popularity score (0-100)", format="%d"
                ),
                "Match %": st.column_config.ProgressColumn(
                    "Match %",
                    help="Cosine similarity to your chosen profile, scaled to 0-100",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
            },
        )
        caption = (
            "Match % ranks the cosine similarity between your chosen profile and every song in the "
            "selected cluster."
        )
        if exclude_seeds_note:
            caption += " The seed songs are excluded."
        st.caption(caption)

    with right:
        rec_by_index = recs.set_index("library_index")

        def preview_label(library_index: int) -> str:
            row = rec_by_index.loc[library_index]
            return f"{row['track_name']} — {row['artists']} · {row['similarity'] * 100:.1f}%"

        picked = st.selectbox(
            "Choose a track to preview",
            options=recs["library_index"].tolist(),
            format_func=preview_label,
            key=f"preview_{key_prefix}_{model_key}",
        )
        render_player(engine.sample.loc[int(picked)])

        with st.expander("What does this cluster sound like?", expanded=False):
            st.bar_chart(
                cluster_signature_frame(profile),
                horizontal=True,
                height=280,
                color="#8FB5E8",
                sort="-Standard deviations from average",
            )
            st.caption(
                "Values are standard deviations from the 20,000-song average. "
                "Audio features only; genre labels are shown for context, not training."
            )


def _vibe_level_key(feature: str) -> str:
    return f"vibe_level_{feature}"


def _ensure_vibe_levels() -> None:
    for feature in FEATURES:
        key = _vibe_level_key(feature)
        if key not in st.session_state or st.session_state[key] not in (1, 2, 3, 4, 5):
            st.session_state[key] = 3


def _format_vibe_value(feature: str, value: float) -> str:
    return VIBE_VALUE_SPECS[feature]["format"] % float(value)


def render_vibe_level_controls() -> dict[str, int]:
    """Render one 1-5 selector per training feature and return the choices."""
    _ensure_vibe_levels()
    section_header("01", "Set each sound from 1 to 5")
    st.caption(
        "1 is the low end of the training library, 5 is the high end, and 3 is the middle. "
        "Choose one number for each feature; the model translates your answers into real "
        "training values behind the scenes."
    )
    columns = st.columns(len(VIBE_FEATURE_COLUMNS), gap="large")
    for column, (column_title, column_features) in zip(columns, VIBE_FEATURE_COLUMNS):
        with column:
            st.markdown(
                f'<div class="vc-scale-column-title">{html.escape(column_title)}</div>',
                unsafe_allow_html=True,
            )
            for feature in column_features:
                scale = VIBE_FEATURE_SCALES[feature]
                key = _vibe_level_key(feature)
                selected = int(st.session_state[key])
                selected_word = scale["levels"][selected - 1]
                st.markdown(
                    f'<div class="vc-scale-head">'
                    f'<span class="vc-scale-name">{html.escape(scale["label"])}</span>'
                    f'<span class="vc-scale-pick">{selected} / 5 · {html.escape(selected_word)}</span>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.segmented_control(
                    scale["label"],
                    options=[1, 2, 3, 4, 5],
                    selection_mode="single",
                    required=True,
                    key=key,
                    label_visibility="collapsed",
                    width="stretch",
                )
                legend_html = "".join(
                    f"<span><b>{number}</b> {html.escape(word)}</span>"
                    for number, word in enumerate(scale["levels"], start=1)
                )
                st.markdown(
                    f'<div class="vc-scale-legend">{legend_html}</div>',
                    unsafe_allow_html=True,
                )
    return {feature: int(st.session_state[_vibe_level_key(feature)]) for feature in FEATURES}


def render_vibe_form() -> tuple[bool, str, int, bool]:
    with st.form("vibe_request", clear_on_submit=False, border=True):
        section_header("02", "Playlist settings")
        control_model, control_length, control_diversity = st.columns(
            [1.35, 1.1, 1.0], gap="large", vertical_alignment="bottom"
        )
        with control_model:
            model_choice = st.selectbox(
                "Clustering model",
                options=list(MODEL_OPTIONS),
                format_func=lambda key: MODEL_OPTIONS[key],
                index=0,
                key="vibe_model",
                help="K-Means and Ward use six clusters. DBSCAN finds dense groups and flags outliers.",
            )
        with control_length:
            top_n = st.slider(
                "Playlist length",
                min_value=5,
                max_value=20,
                value=10,
                step=1,
                key="vibe_length",
            )
        with control_diversity:
            diversify = st.toggle(
                "Limit to 2 songs per artist",
                value=True,
                key="vibe_diversify",
                help="Keeps the playlist varied. Any remaining slots are filled with the next closest unique songs.",
            )
        if model_choice == "all":
            st.caption(
                "Compare all three: your vibe profile is sent to each model and gets its own playlist tab."
            )
        else:
            st.caption(MODEL_NOTES[model_choice])

        submit_left, submit_mid, submit_right = st.columns([1.3, 1, 1.3])
        with submit_mid:
            submitted = st.form_submit_button(
                "Build my playlist",
                type="primary",
                width="stretch",
            )
        st.caption(
            "Changing your 1–5 answers or settings does not rebuild your playlist. "
            "Press Build my playlist when the vibe feels right."
        )

    return submitted, model_choice, int(top_n), bool(diversify)


def render_vibe_page(engine: RecommendationEngine, metadata: dict) -> None:
    render_hero(metadata, mode="vibe")
    levels = render_vibe_level_controls()
    submitted, model_choice, top_n, diversify = render_vibe_form()

    if submitted:
        vibe_values = engine.features_from_vibe_levels(levels)
        model_keys = MODEL_KEYS if model_choice == "all" else [model_choice]
        with st.spinner("Building your playlist..."):
            results = {
                key: engine.recommend_by_features(
                    vibe_values,
                    key,
                    top_n=top_n,
                    max_per_artist=2,
                    diversify=diversify,
                )
                for key in model_keys
            }
        st.session_state["last_vibe_request"] = {
            "levels": levels,
            "features": vibe_values,
            "model_choice": model_choice,
            "top_n": top_n,
            "diversify": diversify,
        }
        st.session_state["last_vibe_results"] = results

    section_header("03", "Your playlist")
    request = st.session_state.get("last_vibe_request")
    results = st.session_state.get("last_vibe_results", {})
    if request is None:
        st.markdown(
            '<div class="vc-empty">Set each sound from 1 to 5 and press '
            "<b>Build my playlist</b>. Your recommendations and preview player will appear here.</div>",
            unsafe_allow_html=True,
        )
        return

    st.caption(
        "Showing your last submitted vibe. Your 1–5 answers are translated into training "
        "data at the bottom of the page."
    )
    if request["model_choice"] == "all":
        tabs = st.tabs([MODEL_SHORT[key] for key in MODEL_KEYS])
        for tab, model_key in zip(tabs, MODEL_KEYS):
            with tab:
                render_model_result(
                    engine,
                    results[model_key],
                    model_key,
                    key_prefix="vibe_compare",
                    exclude_seeds_note=False,
                )
    else:
        model_key = request["model_choice"]
        render_model_result(
            engine,
            results[model_key],
            model_key,
            key_prefix="vibe_single",
            exclude_seeds_note=False,
        )


def render_vibe_data_breakdown(engine: RecommendationEngine) -> None:
    """Show, at the bottom of the page, how each 1-5 answer maps to training data."""
    section_header("04", "What your 1–5 choices mean in the data")
    request = st.session_state.get("last_vibe_request")
    if request is None:
        st.markdown(
            '<div class="vc-empty">Build a playlist above and this table will show how each '
            "1–5 answer maps to the ten training features.</div>",
            unsafe_allow_html=True,
        )
        return

    median = engine.sample[FEATURES].median()
    rows = []
    for feature in FEATURES:
        level = int(request["levels"][feature])
        level_word = VIBE_FEATURE_SCALES[feature]["levels"][level - 1]
        rows.append(
            {
                "Your choice (1–5)": f"{level} — {level_word}",
                "Training feature": VIBE_FEATURE_LABELS[feature],
                "What it captures": VIBE_FEATURE_DATA_NOTES[feature],
                "Mapped value": _format_vibe_value(feature, request["features"][feature]),
                "Library median": _format_vibe_value(feature, float(median[feature])),
            }
        )
    table = pd.DataFrame(rows)

    st.markdown(
        "**How the 1–5 mapping works:** each choice maps to a percentile of that feature's "
        "training data. Most features use 1 = 1st percentile, 2 = 25th, 3 = median, "
        "4 = 75th, and 5 = 99th percentile. Features where most songs sit at one end "
        "(instrumentalness and speechiness) use wider spacing so every level lands on a "
        "different value. Mapped "
        "values are rounded to clean steps, then all ten are standardized with the frozen "
        "scaler before clustering."
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=44 + 35 * len(table),
    )
    st.caption(
        "Library median is the raw middle value of the training sample, shown for context. "
        "Playlist songs are ranked by cosine similarity to this mapped profile inside the "
        "assigned cluster."
    )


def render_benchmark(engine: RecommendationEngine, metadata: dict) -> None:
    with st.expander("The fair comparison behind this app", expanded=False):
        st.markdown(
            f"""
            All three models use the **same {metadata['benchmark_rows']:,} songs**, the **same 10 features**,
            and **one shared `StandardScaler`**. Every model is fitted on all rows and scored on all rows.
            K-Means and Ward use **k = 6**; DBSCAN chooses its own clusters and noise.

            Primary metrics score **all {metadata['benchmark_rows']:,} rows**, keeping DBSCAN noise (`-1`)
            as its own label so no song is silently dropped. DBSCAN's non-noise view is shown separately
            and must be read with its smaller row count.
            """
        )
        primary = engine.results[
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
            ]
        ].rename(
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
            }
        )
        st.dataframe(primary.round(4), hide_index=True, width="stretch")

        db_row = engine.results[engine.results["model"] == "dbscan"].iloc[0]
        st.caption(
            f"DBSCAN secondary metrics (non-noise only, n={int(db_row['non_noise_rows']):,}): "
            f"silhouette {db_row['silhouette_non_noise']:.4f}, "
            f"Davies-Bouldin {db_row['davies_bouldin_non_noise']:.3f}, "
            f"Calinski-Harabasz {db_row['calinski_harabasz_non_noise']:.1f}. "
            "These do not have the same sample size as the primary table."
        )
        st.caption(
            "Full analysis, plots and reproducibility details are in "
            "`src/is_assignment/ML/model-comparison.ipynb`."
        )


def render_song_page(engine: RecommendationEngine, metadata: dict) -> None:
    render_hero(metadata, mode="song")

    if "seed_songs" not in st.session_state:
        st.session_state["seed_songs"] = [engine.default_seed_index()]

    with st.form("playlist_request", clear_on_submit=False, border=True):
        section_header("01", "Tune the experiment")
        control_model, control_length, control_diversity = st.columns(
            [1.35, 1.1, 1.0], gap="large", vertical_alignment="bottom"
        )
        with control_model:
            model_choice = st.selectbox(
                "Clustering model",
                options=list(MODEL_OPTIONS),
                format_func=lambda key: MODEL_OPTIONS[key],
                index=0,
                help="K-Means and Ward use six clusters. DBSCAN finds dense groups and flags outliers.",
            )
        with control_length:
            top_n = st.slider("Playlist length", min_value=5, max_value=20, value=10, step=1)
        with control_diversity:
            diversify = st.toggle(
                "Limit to 2 songs per artist",
                value=True,
                help="Keeps the playlist varied. Any remaining slots are filled with the next closest unique songs.",
            )
        if model_choice == "all":
            st.caption(
                "Compare all three: each model receives the same taste profile and gets its own playlist tab."
            )
        else:
            st.caption(MODEL_NOTES[model_choice])

        section_header("02", "Tell us what you like")
        st.caption(
            "Search by song or artist. Pick 1-5 songs; more songs blend into a broader taste profile. "
            "Only songs in the frozen benchmark library can be selected."
        )
        seed_indices = st.multiselect(
            "Songs you like",
            options=list(range(len(engine.sample))),
            format_func=engine.track_label,
            key="seed_songs",
            max_selections=5,
            placeholder="Search the 20,000-song benchmark library...",
            label_visibility="collapsed",
        )
        submit_left, submit_mid, submit_right = st.columns([1.3, 1, 1.3])
        with submit_mid:
            submitted = st.form_submit_button(
                "Get playlist",
                type="primary",
                width="stretch",
            )
        st.caption(
            "Changing the options above does not rebuild your playlist. "
            "Press Get playlist when you are ready."
        )

    if submitted:
        if not seed_indices:
            st.session_state.pop("last_request", None)
            st.session_state.pop("last_results", None)
            st.session_state["request_error"] = (
                "Pick at least one song you like before getting a playlist."
            )
        else:
            st.session_state.pop("request_error", None)
            model_keys = MODEL_KEYS if model_choice == "all" else [model_choice]
            with st.spinner("Building your playlist..."):
                results = {
                    key: engine.recommend(
                        seed_indices,
                        key,
                        top_n=top_n,
                        max_per_artist=2,
                        diversify=diversify,
                    )
                    for key in model_keys
                }
            st.session_state["last_request"] = {
                "seeds": list(seed_indices),
                "model_choice": model_choice,
                "top_n": top_n,
                "diversify": diversify,
            }
            st.session_state["last_results"] = results

    section_header("03", "Your playlist")
    error = st.session_state.pop("request_error", None)
    if error:
        st.warning(error)

    request = st.session_state.get("last_request")
    results = st.session_state.get("last_results", {})
    if request is None:
        st.markdown(
            '<div class="vc-empty">Choose your songs and press <b>Get playlist</b>. '
            "Your recommendations and preview player will appear here.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("Showing your last submitted request.")
        render_seed_pills(engine, request["seeds"])
        if request["model_choice"] == "all":
            tabs = st.tabs([MODEL_SHORT[key] for key in MODEL_KEYS])
            for tab, model_key in zip(tabs, MODEL_KEYS):
                with tab:
                    render_model_result(
                        engine,
                        results[model_key],
                        model_key,
                        key_prefix="compare",
                    )
        else:
            model_key = request["model_choice"]
            render_model_result(
                engine,
                results[model_key],
                model_key,
                key_prefix="single",
            )


def render_notes(mode: str) -> None:
    notes_left, notes_right = st.columns(2, gap="large")
    with notes_left:
        if mode == "vibe":
            with st.expander("How vibe matching works", expanded=False):
                st.markdown(
                    """
                    1. You rate ten sounds from **1 to 5**. Each rating maps to that feature's training range: 1 = 1st percentile, 2 = 25th, 3 = median, 4 = 75th, 5 = 99th.
                    2. The ten mapped values become one **raw vibe profile**, which is converted with the frozen training `StandardScaler`.
                    3. Your profile is assigned to the **nearest real cluster centroid** (DBSCAN has no prediction step, so it uses the nearest dense group).
                    4. Songs in that cluster are ranked by **cosine similarity** to your chosen vibe profile; duplicate titles by the same artist are removed.
                    """
                )
        else:
            with st.expander("How matching works", expanded=False):
                st.markdown(
                    """
                    1. Your picked songs become one **taste vector** (the average of their scaled audio features).
                    2. The model assigns that vector to a **cluster** (DBSCAN falls back to the nearest real cluster if needed).
                    3. Songs in the same cluster are ranked by **cosine similarity** to your taste vector.
                    4. Exact duplicate titles by the same artist, and the songs you picked, are removed.
                    """
                )
    with notes_right:
        with st.expander("About the playback", expanded=False):
            st.markdown(
                """
                The dataset contains audio features, **not audio files**. Previews use official
                Spotify embeds keyed by each row's `track_id`; the YouTube button searches for the
                full song. No music is downloaded or stored by this app.
                """
            )


def main() -> None:
    st.set_page_config(
        page_title="Vibe Cluster — Find your next favourite song",
        page_icon="🎧",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    engine = get_engine()
    metadata = get_metadata()
    mode = render_topbar()

    if mode == "vibe":
        render_vibe_page(engine, metadata)
        render_vibe_data_breakdown(engine)
        section_header("05", "Under the hood")
        render_benchmark(engine, metadata)
    else:
        render_song_page(engine, metadata)
        section_header("04", "Under the hood")
        render_benchmark(engine, metadata)

    render_notes(mode)

    st.markdown(
        '<div class="vc-footer">Vibe Cluster · Streamlit demo for the three-algorithm clustering comparison. '
        "Audio features come from the Spotify Tracks dataset; playback is provided by official platform players.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
