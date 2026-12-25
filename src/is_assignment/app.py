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
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }
.vc-hero { padding: 1.4rem 0 1.7rem; border-bottom: 1px solid var(--vc-line); margin-bottom: 0.6rem; }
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


def render_hero(metadata: dict) -> None:
    st.markdown(
        f"""
        <div class="vc-hero">
            <div class="vc-kicker">Vibe Cluster / Music Discovery Lab</div>
            <div class="vc-title">Pick a song.<br><em>Meet its sound-alikes.</em></div>
            <div class="vc-sub">
                Choose the songs you already love. Three clustering models group the library by
                sound, then rank the closest matches to your taste. Preview the result right here.
            </div>
            <div class="vc-chips">
                <span class="vc-chip">{metadata['benchmark_rows']:,} songs</span>
                <span class="vc-chip">{len(metadata['features'])} audio features</span>
                <span class="vc-chip">K-Means · Ward · DBSCAN</span>
                <span class="vc-chip">Spotify previews · YouTube full songs</span>
            </div>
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
            "The ranking below is still cosine similarity to your taste, so the top matches stay close to your seed."
        )

    recs = result.recommendations
    if recs.empty:
        st.warning("No other songs were available in this cluster. Try another seed song or model.")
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
                    help="Cosine similarity to your taste profile, scaled to 0-100",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
            },
        )
        st.caption(
            "Match % ranks the cosine similarity between your taste profile and every song in the "
            "selected cluster. The seed songs are excluded."
        )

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

    if "seed_songs" not in st.session_state:
        st.session_state["seed_songs"] = [engine.default_seed_index()]

    render_hero(metadata)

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

    section_header("04", "Under the hood")
    render_benchmark(engine, metadata)

    notes_left, notes_right = st.columns(2, gap="large")
    with notes_left:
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

    st.markdown(
        '<div class="vc-footer">Vibe Cluster · Streamlit demo for the three-algorithm clustering comparison. '
        "Audio features come from the Spotify Tracks dataset; playback is provided by official platform players.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
