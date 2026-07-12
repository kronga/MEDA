from __future__ import annotations

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


_SCRIPT = """
import sys
sys.path.insert(0, {repo_dir!r})
from gui.app import _run_with_live_progress

events = [
    {{"step": "formalizer", "label": "Run Formalizer agent", "status": "running"}},
    {{"step": "formalizer", "label": "Run Formalizer agent", "status": "running", "tick": True}},
    {{"step": "formalizer", "label": "Run Formalizer agent", "status": "running", "tick": True}},
    {{"step": "formalizer", "label": "Run Formalizer agent", "status": "running",
      "activity": "Reading lit_review.md"}},
    {{"step": "formalizer", "label": "Run Formalizer agent", "status": "completed"}},
]

def fake_run(on_progress):
    for event in events:
        on_progress(event)
    return None

_run_with_live_progress(fake_run)
"""


def test_tick_events_update_clock_without_polluting_console() -> None:
    repo_dir = str(Path(__file__).resolve().parents[1])
    at = AppTest.from_string(_SCRIPT.format(repo_dir=repo_dir), default_timeout=30)
    at.run()

    assert not at.exception
    # The clock caption should reflect the *last* rendered state — since the
    # step completed by the end of the event sequence, no "Running:" caption
    # should remain (render_status clears it on completion).
    assert not any("Running:" in c.value for c in at.caption)
    # Only the one real activity line should reach the console — the two
    # bare ticks must not have appended anything.
    console_text = "\\n".join(c.value for c in at.code)
    assert console_text.count("Reading lit_review.md") == 1
    assert "tick" not in console_text.lower()


_SCRIPT_MID_RUN = """
import sys
sys.path.insert(0, {repo_dir!r})
from gui.app import _run_with_live_progress

def fake_run(on_progress):
    on_progress({{"step": "formalizer", "label": "Run Formalizer agent", "status": "running"}})
    on_progress({{"step": "formalizer", "label": "Run Formalizer agent", "status": "running", "tick": True}})
    return None  # simulate: still "running" when this render happens

_run_with_live_progress(fake_run)
"""


def test_clock_shows_running_step_and_elapsed_label() -> None:
    repo_dir = str(Path(__file__).resolve().parents[1])
    at = AppTest.from_string(_SCRIPT_MID_RUN.format(repo_dir=repo_dir), default_timeout=30)
    at.run()

    assert not at.exception
    assert any("Running: Run Formalizer agent" in c.value for c in at.caption)
