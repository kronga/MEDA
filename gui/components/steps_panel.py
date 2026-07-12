from __future__ import annotations

from pathlib import Path

import streamlit as st

from ..manifest import (
    duration_seconds,
    elapsed_seconds,
    format_duration,
    is_orphaned_running,
    read_manifest,
)


_STATUS_SYMBOLS = {
    "completed": "[done]",
    "running": "[run]",
    "failed": "[fail]",
    "timeout": "[fail]",
}


def status_symbol(status: str | None) -> str:
    return _STATUS_SYMBOLS.get(status or "", "[wait]")


def render_steps_panel(
    session_dir: Path,
    steps: list[str],
    step_labels: dict[str, str],
    step_timeouts: dict[str, float],
) -> tuple[str, str | None] | None:
    """Render the ordered steps list.

    Returns ("retry", step) when a step's Retry button is clicked, or
    ("edit_settings", None) when the Edit-settings action is clicked;
    None otherwise. `step_timeouts` (step -> its own wall-clock timeout)
    lets a "running" step that's stuck well past that timeout — orphaned by
    e.g. a server restart mid-run, since the normal in-process timeout can
    never fire once the process that would enforce it is gone — surface as
    retryable too, instead of being stuck forever.
    """
    step_records = read_manifest(session_dir).get("steps", {})
    action: tuple[str, str | None] | None = None
    any_actionable = False

    for step in steps:
        record = step_records.get(step, {})
        status = record.get("status", "pending")
        orphaned = is_orphaned_running(record, step_timeouts.get(step, 1800))
        actionable = status in {"failed", "timeout"} or orphaned
        any_actionable = any_actionable or actionable
        label = step_labels.get(step, step.replace("_", " ").title())
        if status == "running" and not orphaned:
            # A live snapshot, not a ticking clock — this only recomputes on
            # the next rerun (a progress event during an active run, or the
            # next interaction when viewing statically). True per-second
            # ticking while *watching* a run happen lives in
            # app.py::_run_with_live_progress, driven by stream_subprocess's
            # on_idle hook.
            live = elapsed_seconds(record)
            suffix = f" — {format_duration(live)} elapsed" if live is not None else ""
        else:
            duration = duration_seconds(record)
            suffix = f" — {format_duration(duration)}" if duration is not None else ""
        symbol = "[stuck]" if orphaned else status_symbol(status)

        row_label, row_action = st.columns([5, 1])
        row_label.markdown(f"{symbol} {label}{suffix}")
        if orphaned:
            row_label.caption("Stuck — likely orphaned by a server restart mid-run.")
        if actionable and row_action.button("Retry", key=f"retry_{step}"):
            action = ("retry", step)

    if any_actionable:
        st.divider()
        if st.button("Edit settings", key="edit_settings_action"):
            action = ("edit_settings", None)

    return action
