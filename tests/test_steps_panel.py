from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.manifest import write_manifest


_STEPS_SCRIPT = """
import sys
sys.path.insert(0, {repo_dir!r})
from pathlib import Path
from gui.components.steps_panel import render_steps_panel

render_steps_panel(
    Path({session_dir!r}),
    ["setup", "formalizer", "ga"],
    {{"setup": "Create session files", "formalizer": "Run Formalizer agent", "ga": "Run genetic search"}},
    {{"formalizer": 1800, "ga": 7200}},
)
"""


def _run(tmp_path: Path, steps: dict) -> AppTest:
    session_dir = tmp_path / "session_1"
    session_dir.mkdir()
    write_manifest(session_dir, {"steps": steps})
    repo_dir = str(Path(__file__).resolve().parents[1])
    at = AppTest.from_string(
        _STEPS_SCRIPT.format(repo_dir=repo_dir, session_dir=str(session_dir)),
        default_timeout=30,
    )
    at.run()
    return at


def test_orphaned_running_step_shows_stuck_label_and_retry_button(tmp_path: Path) -> None:
    stale_start = (datetime.now(timezone.utc) - timedelta(seconds=5000)).isoformat()
    at = _run(
        tmp_path,
        {
            "setup": {"status": "completed"},
            "formalizer": {"status": "running", "started_at": stale_start},
        },
    )

    assert not at.exception
    assert any("[stuck]" in md.value for md in at.markdown)
    assert any("orphaned" in c.value.lower() for c in at.caption)
    assert any(b.label == "Retry" for b in at.button)
    assert any(b.label == "Edit settings" for b in at.button)


def test_genuinely_recent_running_step_shows_no_retry_button(tmp_path: Path) -> None:
    recent_start = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    at = _run(
        tmp_path,
        {
            "setup": {"status": "completed"},
            "formalizer": {"status": "running", "started_at": recent_start},
        },
    )

    assert not at.exception
    assert not any("[stuck]" in md.value for md in at.markdown)
    assert not any(b.label == "Retry" for b in at.button)
    assert any("elapsed" in md.value for md in at.markdown)
