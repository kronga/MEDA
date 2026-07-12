from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def artifact_map(session_dir: Path) -> dict[str, str]:
    names = [
        "setup.yaml",
        "context.md",
        "ground_truth.md",
        "lit_review.md",
        "problem.json",
        "constraints.md",
        "search/results.json",
        "search/checkpoint.json",
        "symbolic_regression.md",
        "report/summary.md",
        "report/diagnostics.json",
        "report/figures/figure_index.md",
        "recap.md",
        "eval_inputs.json",
        "metrics.json",
        "metrics.md",
    ]
    return {name: str(session_dir / name) for name in names if (session_dir / name).exists()}


def read_manifest(session_dir: Path) -> dict[str, Any]:
    path = session_dir / "gui_manifest.json"
    if not path.exists():
        return {"steps": {}, "artifacts": artifact_map(session_dir)}
    try:
        with path.open() as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        # A crash mid-write can leave a truncated manifest; don't let that
        # abort every subsequent step. Start fresh rather than propagate.
        return {"steps": {}, "artifacts": artifact_map(session_dir)}


def write_manifest(session_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = now()
    manifest["artifacts"] = artifact_map(session_dir)
    # Write atomically (temp file + replace) so a crash mid-write can't
    # leave a half-written manifest that later reads choke on.
    path = session_dir / "gui_manifest.json"
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    tmp.replace(path)


def duration_seconds(step_record: dict[str, Any]) -> float | None:
    started_at = step_record.get("started_at")
    finished_at = step_record.get("finished_at")
    if not started_at or not finished_at:
        return None
    started = datetime.fromisoformat(started_at)
    finished = datetime.fromisoformat(finished_at)
    return (finished - started).total_seconds()


def elapsed_seconds(step_record: dict[str, Any]) -> float | None:
    """Live elapsed time for a step that has started but not yet finished.

    `None` once `finished_at` is set — use `duration_seconds` for that case.
    """
    started_at = step_record.get("started_at")
    if not started_at or step_record.get("finished_at"):
        return None
    started = datetime.fromisoformat(started_at)
    return (datetime.now(timezone.utc) - started).total_seconds()


def is_orphaned_running(step_record: dict[str, Any], timeout_seconds: float) -> bool:
    """A "running" step older than its own stage timeout must be orphaned.

    The normal path (`MedaOrchestrator._run_step`) always resolves a
    "running" step to "completed"/"failed"/"timeout" within
    `timeout_seconds` — `stream_subprocess` enforces that wall-clock limit
    itself. The only way a step is still "running" past that window is if
    the process recording it (e.g. the Streamlit server) was killed
    externally — a server restart mid-run, for instance — bypassing that
    bookkeeping entirely and leaving the manifest stuck.
    """
    if step_record.get("status") != "running":
        return False
    elapsed = elapsed_seconds(step_record)
    if elapsed is None:
        return False
    return elapsed > timeout_seconds


def format_duration(seconds: float) -> str:
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
