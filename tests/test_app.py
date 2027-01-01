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


def _vibe_scale(at: AppTest, label: str):
    return next(box for box in at.segmented_control if box.label == label)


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


def test_vibe_page_shows_ten_one_to_five_scales_and_waits_for_submit() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")
    assert not at.exception

    feature_labels = [
        "Mood",
        "Energy",
        "Dance feel",
        "Pace",
        "Loudness",
        "Acoustic feel",
        "Vocals",
        "Spoken word",
        "Live feel",
        "Track length",
    ]
    controls = {box.label: box for box in at.segmented_control}
    assert set(controls) == {"Discovery mode", *feature_labels}
    for label in feature_labels:
        assert controls[label].value == 3
        assert controls[label].options == ["1", "2", "3", "4", "5"]

    # Every feature explains what its five numbers mean.
    assert any("<b>1</b> Dark" in block.value for block in at.markdown)
    assert any("<b>5</b> Euphoric" in block.value for block in at.markdown)
    assert any("<b>5</b> Spoken word" in block.value for block in at.markdown)
    assert any('3 / 5 · Balanced' in block.value for block in at.markdown)

    # Only the playlist length slider remains; there are no preset pills.
    assert [box.label for box in at.slider] == ["Playlist length"]
    assert len(at.selectbox) == 1
    assert len(at.pills) == 0
    assert len(at.multiselect) == 0
    assert _vibe_submit(at).label == "Build my playlist"
    assert len(at.get("iframe")) == 0
    assert len(at.tabs) == 0
    assert not any(
        "Showing your last submitted vibe" in caption.value for caption in at.caption
    )
    assert any(
        "Set each sound from 1 to 5 and press" in block.value for block in at.markdown
    )
    assert any(
        "What your 1–5 choices mean in the data" in block.value for block in at.markdown
    )
    assert any(
        "Build a playlist above and this table will show" in block.value
        for block in at.markdown
    )
    assert not any(
        "Your choice (1–5)" in frame.value.columns for frame in at.dataframe
    )


def test_changing_a_one_to_five_scale_updates_its_interpretation_without_building() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")

    _vibe_scale(at, "Mood").set_value(4).run()
    _vibe_scale(at, "Energy").set_value(5).run()
    _vibe_scale(at, "Vocals").set_value(1).run()
    assert not at.exception

    assert _vibe_scale(at, "Mood").value == 4
    assert _vibe_scale(at, "Energy").value == 5
    assert _vibe_scale(at, "Vocals").value == 1
    assert any("4 / 5 · Bright" in block.value for block in at.markdown)
    assert any("5 / 5 · Intense" in block.value for block in at.markdown)
    assert any("1 / 5 · Vocals" in block.value for block in at.markdown)
    assert at.session_state["vibe_level_valence"] == 4
    assert at.session_state["vibe_level_energy"] == 5
    assert len(at.tabs) == 0
    assert len(at.get("iframe")) == 0
    assert not any(
        "Showing your last submitted vibe" in caption.value for caption in at.caption
    )


def test_building_a_vibe_maps_each_choice_into_training_data_at_bottom() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    _switch_mode(at, "vibe")

    _vibe_scale(at, "Mood").set_value(4).run()
    _vibe_scale(at, "Energy").set_value(5).run()
    _vibe_submit(at).click().run()
    assert not at.exception

    request = at.session_state["last_vibe_request"]
    assert request["levels"]["valence"] == 4
    assert request["levels"]["energy"] == 5
    assert request["levels"]["loudness"] == 3
    assert request["features"]["valence"] == 0.68
    assert request["features"]["energy"] == 0.99
    assert request["features"]["acousticness"] == 0.19
    assert request["features"]["loudness"] == -7.0

    result = at.session_state["last_vibe_results"]["kmeans"]
    assert len(result.recommendations) == 10
    assert len(at.tabs) == 0
    assert len(at.get("iframe")) == 1
    assert "open.spotify.com/embed/track/" in at.get("iframe")[0].proto.src
    assert any("Showing your last submitted vibe" in caption.value for caption in at.caption)
    assert not any("The seed songs are excluded" in caption.value for caption in at.caption)

    # Recommendation table + bottom translation table + benchmark table.
    assert len(at.dataframe) == 3
    data_table = next(
        frame.value
        for frame in at.dataframe
        if "Your choice (1–5)" in frame.value.columns
    )
    assert list(data_table.columns) == [
        "Your choice (1–5)",
        "Training feature",
        "What it captures",
        "Mapped value",
        "Library median",
    ]
    rows = data_table.set_index("Training feature")
    assert len(rows) == 10
    assert rows.loc["Mood (valence)", "Your choice (1–5)"] == "4 — Bright"
    assert rows.loc["Mood (valence)", "Mapped value"] == "0.68"
    assert rows.loc["Energy", "Your choice (1–5)"] == "5 — Intense"
    assert rows.loc["Energy", "Mapped value"] == "0.99"
    assert rows.loc["Energy", "What it captures"] == "How calm or intense it feels"
    assert rows.loc["Loudness (dB)", "Your choice (1–5)"] == "3 — Balanced"
    assert rows.loc["Loudness (dB)", "Mapped value"] == "-7.0"
    assert rows.loc["Acousticness", "Mapped value"] == "0.19"
    assert any("1 = 1st percentile" in block.value for block in at.markdown)
    assert any("5 = 99th percentile" in block.value for block in at.markdown)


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
    assert at.session_state["last_vibe_request"]["levels"] == {
        feature: 3 for feature in at.session_state["last_vibe_request"]["levels"]
    }
    assert any("nearest dense group" in warning.value for warning in at.warning)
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
