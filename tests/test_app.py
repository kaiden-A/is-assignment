"""Headless smoke tests for the Streamlit interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from is_assignment.recommend import RecommendationEngine

APP_FILE = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _model_select(at: AppTest):
    return next(box for box in at.selectbox if box.label == "Clustering model")


def _submit(at: AppTest):
    return next(button for button in at.button if button.label == "Get playlist")


def _preview_select(at: AppTest):
    return next(box for box in at.selectbox if box.label == "Choose a track to preview")


def _vibe_submit(at: AppTest):
    return next(button for button in at.button if button.label == "Build my playlist")


def _switch_mode(at: AppTest, mode: str):
    return next(
        control for control in at.segmented_control if control.label == "Discovery mode"
    ).set_value(mode).run()


def _vibe_slider(at: AppTest, label: str):
    return next(box for box in at.slider if box.label == label)


def _vibe_picker(at: AppTest):
    return next(picker for picker in at.pills if picker.label == "Pick a vibe")


def test_initial_load_waits_for_submit() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    assert not at.exception
    assert len(at.multiselect) == 1
    assert len(at.multiselect[0].value) == 1
    assert _submit(at).label == "Get playlist"
    assert len(at.get("iframe")) == 0
    assert len(at.tabs) == 0
    assert any("vc-empty" in block.value for block in at.markdown)


def test_submit_builds_playlist_and_player() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _submit(at).click().run()
    assert not at.exception
    iframes = at.get("iframe")
    assert len(iframes) == 1
    assert "open.spotify.com/embed/track/" in iframes[0].proto.src
    assert len(at.dataframe) >= 2
    assert at.session_state["last_request"]["model_choice"] == "kmeans"
    assert at.session_state["last_request"]["seeds"] == at.multiselect[0].value
    assert any("last submitted request" in caption.value for caption in at.caption)


def test_form_changes_do_not_build_until_submit() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    _model_select(at).set_value("all").run()
    assert not at.exception
    assert len(at.tabs) == 0
    assert len(at.get("iframe")) == 0

    # AppTest does not send an unsubmitted form value across a forced rerun,
    # so set it again immediately before pressing the submit button.
    _model_select(at).set_value("all")
    _submit(at).click().run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["K-Means", "Ward", "DBSCAN"]
    # Three recommendation tables + the benchmark table.
    assert len(at.dataframe) == 4


def test_preview_change_reuses_saved_playlist() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _submit(at).click().run()
    before_src = at.get("iframe")[0].proto.src
    before_request = dict(at.session_state["last_request"])
    before_result = at.session_state["last_results"]["kmeans"]

    options = _preview_select(at).options
    _preview_select(at).set_value(options[1]).run()
    assert not at.exception
    assert at.get("iframe")[0].proto.src != before_src
    assert dict(at.session_state["last_request"]) == before_request
    assert at.session_state["last_results"]["kmeans"] is before_result


def test_dbscan_noise_seed_shows_fallback_message() -> None:
    engine = RecommendationEngine()
    noise_seed = int(np.flatnonzero(engine.labels_df["dbscan"].to_numpy() == -1)[0])
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    at.multiselect[0].set_value([noise_seed])
    _model_select(at).set_value("dbscan")
    _submit(at).click().run()
    assert not at.exception
    assert any("noise point" in warning.value for warning in at.warning)
    assert len(at.get("iframe")) == 1


def test_empty_selection_shows_warning_and_no_player() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    at.multiselect[0].set_value([])
    _submit(at).click().run()
    assert not at.exception
    assert any("Pick at least one song" in warning.value for warning in at.warning)
    assert len(at.get("iframe")) == 0
    assert "last_request" not in at.session_state


def test_vibe_page_loads_with_plain_language_vibes_and_waits_for_submit() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")
    assert not at.exception

    picker = _vibe_picker(at)
    assert picker.value == "median"
    assert picker.options == [
        "Everyday mix",
        "High-voltage",
        "Quiet focus",
        "Feel-good groove",
        "Warm acoustic",
        "Long instrumental flow",
        "Spoken word & live",
    ]
    assert any("Everyday mix" in block.value for block in at.markdown)
    assert any(
        "Balanced and easy-going" in block.value for block in at.markdown
    )

    # The precise feature sliders still exist, but only inside the optional
    # fine-tune expander. Playlist length is the first visible slider.
    labels = [box.label for box in at.slider]
    assert labels == [
        "Playlist length",
        "Mood (valence)",
        "Energy",
        "Danceability",
        "Tempo (BPM)",
        "Acousticness",
        "Instrumentalness",
        "Speechiness",
        "Liveness",
        "Loudness (dB)",
        "Track length (min)",
    ]
    assert any(
        expander.label == "03 · Fine-tune the exact features (optional)"
        for expander in at.expander
    )
    assert len(at.selectbox) == 1
    assert len(at.multiselect) == 0
    assert _vibe_submit(at).label == "Build my playlist"
    assert len(at.get("iframe")) == 0
    assert len(at.tabs) == 0
    assert any("Pick a vibe and press" in block.value for block in at.markdown)
    assert any(
        "What your vibe means in the data" in block.value for block in at.markdown
    )
    assert any(
        "Build a playlist above and this table will show" in block.value
        for block in at.markdown
    )
    assert not any("Training feature" in frame.value.columns for frame in at.dataframe)


def test_choosing_a_vibe_updates_the_description_and_reset_sliders() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")
    before = {box.label: box.value for box in at.slider}

    _vibe_picker(at).set_value("kmeans:1").run()
    assert not at.exception
    after = {box.label: box.value for box in at.slider}

    assert after["Acousticness"] == 0.85
    assert after["Instrumentalness"] == 0.78
    assert after["Energy"] == 0.18
    assert after["Energy"] != before["Energy"]
    assert after["Mood (valence)"] != before["Mood (valence)"]
    assert len(at.tabs) == 0
    assert any("Quiet focus" in block.value for block in at.markdown)
    assert any("Soft, acoustic and mostly instrumental" in block.value for block in at.markdown)
    assert any(
        "Common genres in this training group: sleep, new-age, classical" in block.value
        for block in at.markdown
    )
    assert not any("sleep (13%)" in block.value for block in at.markdown)


def test_building_a_vibe_playlist_uses_the_submitted_sliders_and_shows_data_at_bottom() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")

    _vibe_picker(at).set_value("kmeans:1").run()
    _vibe_slider(at, "Energy").set_value(0.95)
    _vibe_submit(at).click().run()
    assert not at.exception

    request = at.session_state["last_vibe_request"]
    assert request["preset_key"] == "kmeans:1"
    assert request["customized"] is True
    assert request["features"]["energy"] == 0.95
    assert request["features"]["acousticness"] == 0.85
    result = at.session_state["last_vibe_results"]["kmeans"]
    assert len(result.recommendations) == 10
    assert len(at.tabs) == 0
    assert len(at.get("iframe")) == 1
    assert "open.spotify.com/embed/track/" in at.get("iframe")[0].proto.src
    assert any("Showing your last submitted vibe" in caption.value for caption in at.caption)
    assert any("Fine-tuned" in block.value for block in at.markdown)
    assert not any("The seed songs are excluded" in caption.value for caption in at.caption)

    # Recommendation table + bottom translation table + benchmark table.
    assert len(at.dataframe) == 3
    data_table = next(
        frame.value for frame in at.dataframe if "Training feature" in frame.value.columns
    )
    assert list(data_table.columns) == [
        "Training feature",
        "What it captures",
        "Your value",
        "Library median",
    ]
    rows = data_table.set_index("Training feature")
    assert rows.loc["Energy", "Your value"] == "0.95"
    assert rows.loc["Acousticness", "Your value"] == "0.85"
    assert rows.loc["Energy", "What it captures"] == "How calm or intense it feels"
    assert rows.loc["Loudness (dB)", "Your value"] == "-21.5"
    assert len(rows) == 10
    assert any(
        "Some values were changed with the optional fine-tune sliders." in block.value
        for block in at.markdown
    )


def test_vibe_compare_all_and_dbscan_note() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    _switch_mode(at, "vibe")
    model = next(box for box in at.selectbox if box.label == "Clustering model")
    model.set_value("all")
    _vibe_submit(at).click().run()
    assert not at.exception

    assert [tab.label for tab in at.tabs] == ["K-Means", "Ward", "DBSCAN"]
    results = at.session_state["last_vibe_results"]
    assert results["dbscan"].fallback_used is True
    assert at.session_state["last_vibe_request"]["customized"] is False
    assert any("nearest dense group" in warning.value for warning in at.warning)
    assert any(
        "No exact-feature sliders were changed." in block.value for block in at.markdown
    )
    # Three recommendation tables + the translation table + benchmark table.
    assert len(at.dataframe) == 5


def test_switching_modes_keeps_each_pages_last_playlist() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=120).run()
    _submit(at).click().run()
    song_request = dict(at.session_state["last_request"])
    song_result = at.session_state["last_results"]["kmeans"]

    _switch_mode(at, "vibe")
    _vibe_submit(at).click().run()
    assert not at.exception
    assert dict(at.session_state["last_request"]) == song_request
    assert at.session_state["last_results"]["kmeans"] is song_result

    _switch_mode(at, "song")
    assert not at.exception
    assert len(at.get("iframe")) == 1
    assert at.session_state["last_results"]["kmeans"] is song_result
    assert "last_vibe_request" in at.session_state
