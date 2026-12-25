"""Official embed/link helpers for hearing recommended songs.

Playback uses platform players only: no audio is downloaded or stored.
Spotify embeds are keyed by the dataset's own track_id; YouTube opens a
search for the full song because video IDs are not part of the dataset.
"""

from __future__ import annotations

import html
from urllib.parse import quote, quote_plus

import streamlit as st


def spotify_embed_url(track_id: str) -> str:
    return f"https://open.spotify.com/embed/track/{quote(str(track_id))}?utm_source=generator&theme=0"


def spotify_track_url(track_id: str) -> str:
    return f"https://open.spotify.com/track/{quote(str(track_id))}"


def youtube_search_url(track_name: str, artists: str) -> str:
    query = quote_plus(f"{track_name} {artists} official audio")
    return f"https://www.youtube.com/results?search_query={query}"


def render_player(track: dict | object) -> None:
    """Render one Spotify preview and external full-song links."""
    track_name = track["track_name"]
    artists = track["artists"]
    track_id = track["track_id"]

    st.markdown(
        f"**Now previewing:** {html.escape(str(track_name))}  \n{html.escape(str(artists))}"
    )
    st.iframe(
        spotify_embed_url(track_id),
        height=152,
    )
    left, right = st.columns(2)
    with left:
        st.link_button(
            "Search on YouTube ↗",
            youtube_search_url(track_name, artists),
            width="stretch",
        )
    with right:
        st.link_button(
            "Open on Spotify ↗",
            spotify_track_url(track_id),
            width="stretch",
        )
    st.caption(
        "Spotify embeds usually play a 30-second preview without login. "
        "Use YouTube for the full song."
    )
