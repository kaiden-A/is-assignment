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
