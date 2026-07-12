"""AppTest-based checks for gui/app.py's UI wiring/logic.

These deliberately avoid clicking "Start" or "Retry" with a real prompt: both
drive MedaOrchestrator against the real `claude` CLI profile (real subprocesses,
real API calls). Genuine end-to-end pipeline behavior is covered by
tests/test_meda_orchestrator.py (via FakeRunner). This file only covers
app.py's own state-machine logic before any orchestrator call happens.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
from streamlit.testing.v1 import AppTest


REPO_DIR = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_DIR / "gui" / "app.py")


@pytest.fixture
def past_session() -> Path:
    """Create an app-visible session without relying on old run artifacts."""
    session_dir = REPO_DIR / "sessions" / "session_test_fixture"
    session_dir.mkdir(parents=True, exist_ok=False)
    (session_dir / "setup.yaml").write_text(
        """mode: constraint_only
weighting_strategy: equi_weighted
time_column: t
population_size: 20
generations: 5
n_workers: 1
poly_max_degree: 2
"""
    )
    (session_dir / "gui_manifest.json").write_text(
        json.dumps(
            {
                "request": {
                    "name": "Test session",
                    "prompt": "Discover a one-variable decay model.",
                    "profile_name": "claude",
                    "model": "sonnet",
                },
                "steps": {},
            }
        )
    )
    try:
        yield session_dir
    finally:
        shutil.rmtree(session_dir)


def test_app_boots_to_composer_view_with_no_active_session() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert at.session_state["active_session"] is None
    assert len(at.text_area) == 2  # composer prompt + ground-truth textarea
    assert any(b.label == "Start" for b in at.button)


def test_settings_panel_exposes_poly_max_degree() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    labels = {w.label: w.value for w in at.number_input}
    assert labels.get("Max polynomial degree") == 2


def test_model_picker_defaults_to_sonnet_and_offers_opus_for_claude() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    model_radio = next(r for r in at.radio if r.label == "Model")
    assert model_radio.value == "sonnet"
    assert list(model_radio.options) == ["sonnet", "opus"]


def test_model_picker_is_absent_for_non_claude_profiles() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    agent_radio = next(r for r in at.radio if r.label == "CLI agent")
    agent_radio.set_value("codex").run()

    assert not any(r.label == "Model" for r in at.radio)


def test_data_anchored_mode_reveals_data_file_inputs() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    at.button_group[0].set_value("data_anchored").run()

    labels = [w.label for w in at.text_input]
    assert "Data CSV path" in labels


def test_data_anchored_mode_offers_time_column_picker_guessed_from_csv_header(
    tmp_path: Path,
) -> None:
    # Regression: time_column used to be a hardcoded, non-editable "t" default
    # — any CSV whose time axis wasn't literally named "t" (e.g. "time")
    # crashed deep inside the Explorer stage instead of failing fast in the UI.
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("time,X\n0,1\n1,2\n")

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.button_group[0].set_value("data_anchored").run()
    data_path_input = next(w for w in at.text_input if w.label == "Data CSV path")
    data_path_input.set_value(str(csv_path)).run()

    time_column = next(w for w in at.selectbox if w.label == "Time column")
    assert list(time_column.options) == ["time", "X"]
    assert time_column.value == "time"


def test_switching_to_a_past_session_renders_its_steps_panel(past_session: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    session_button = next(b for b in at.button if b.label == past_session.name)
    session_button.click().run()

    assert not at.exception
    assert at.session_state["active_session"] == str(past_session)
    # AppTest's query_params proxy stores values as single-item lists
    # (mirroring the raw multi-valued query-string representation); the real
    # st.query_params used inside app.py returns a plain string per key.
    assert at.query_params.get("session") == [past_session.name]
    # Steps panel renders a row per planned step (setup/literature/formalizer/...).
    assert any("literature" in md.value.lower() for md in at.markdown)


def test_page_reload_reattaches_to_session_from_query_param(past_session: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.query_params["session"] = past_session.name
    at.run()

    assert not at.exception
    assert at.session_state["active_session"] == str(past_session)
    assert any("literature" in md.value.lower() for md in at.markdown)


def test_empty_prompt_submission_shows_error_and_does_not_create_session() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    start_button = next(b for b in at.button if b.label == "Start")
    start_button.click().run()

    assert not at.exception
    assert at.session_state["active_session"] is None
    assert any("model" in err.value.lower() for err in at.error)
