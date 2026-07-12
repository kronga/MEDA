from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Callable

import streamlit as st

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from .components.artifact_feed import render_activity_console, render_artifact_feed
    from .components.composer import render_composer
    from .components.settings_panel import render_settings_panel
    from .components.steps_panel import render_steps_panel, status_symbol
    from .manifest import format_duration, read_manifest
    from .naming import derive_session_title
    from .orchestrator import MedaOrchestrator, RunRequest, STEP_LABELS, planned_steps
except ImportError:
    from gui.components.artifact_feed import render_activity_console, render_artifact_feed
    from gui.components.composer import render_composer
    from gui.components.settings_panel import render_settings_panel
    from gui.components.steps_panel import render_steps_panel, status_symbol
    from gui.manifest import format_duration, read_manifest
    from gui.naming import derive_session_title
    from gui.orchestrator import MedaOrchestrator, RunRequest, STEP_LABELS, planned_steps


st.set_page_config(page_title="MEDA", layout="wide")


def main() -> None:
    orchestrator = MedaOrchestrator()
    active = st.session_state.get("active_session") or _resolve_session_from_query(orchestrator.repo_dir)
    st.session_state["active_session"] = active

    _render_header(orchestrator)

    if active is None:
        _render_new_session_view(orchestrator)
    else:
        _render_session_view(orchestrator, Path(active))


def _resolve_session_from_query(repo_dir: Path) -> str | None:
    """Recover the active session after a hard page reload, where st.session_state resets.

    st.query_params survives a reload (it's part of the URL); the session
    directory on disk is the durable source of truth, so reattaching just
    means re-deriving the path from its name.
    """
    name = st.query_params.get("session")
    if not name:
        return None
    candidate = repo_dir / "sessions" / name
    return str(candidate) if candidate.is_dir() else None


def _render_header(orchestrator: MedaOrchestrator) -> None:
    title = st.session_state.get("session_title", "MEDA")
    col_title, col_sessions, col_new = st.columns([6, 2, 1])
    col_title.markdown(f"## {title}")
    with col_sessions:
        with st.popover("Sessions", width="stretch"):
            sessions = _list_sessions(orchestrator.repo_dir)
            if not sessions:
                st.caption("No past sessions yet.")
            for path in sessions:
                if st.button(path.name, key=f"switch_{path.name}", width="stretch"):
                    _go_to_session(path)
    with col_new:
        if st.button("New session", width="stretch"):
            _go_to_session(None)


def _list_sessions(repo_dir: Path) -> list[Path]:
    sessions_root = repo_dir / "sessions"
    return sorted(
        (p for p in sessions_root.glob("session_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _go_to_session(session_dir: Path | None) -> None:
    st.session_state["active_session"] = str(session_dir) if session_dir else None
    if session_dir is not None:
        st.session_state["session_title"] = read_manifest(session_dir).get("request", {}).get(
            "name", session_dir.name
        )
        st.query_params["session"] = session_dir.name
    else:
        st.session_state.pop("session_title", None)
        st.query_params.pop("session", None)
    st.session_state.pop("editing_settings", None)
    st.rerun()


def _render_new_session_view(orchestrator: MedaOrchestrator) -> None:
    form_slot = st.empty()
    with form_slot.container():
        left, center = st.columns([1, 3])
        with left:
            settings = render_settings_panel(orchestrator.profiles)
        with center:
            prompt = render_composer()

    if not prompt:
        return

    # Clear the composer before showing progress so the session view is a
    # deliberate transition, not a form lingering above a growing progress view.
    form_slot.empty()

    title = derive_session_title(prompt)
    request = RunRequest(
        name=title,
        prompt=prompt,
        mode=settings["mode"],
        data_file=settings["data_file"],
        time_column=settings["time_column"],
        weighting_strategy=settings["weighting_strategy"],
        setup_overrides=settings["setup_overrides"],
        ground_truth=settings["ground_truth"],
        profile_name=settings["profile_name"],
        custom_command=settings["custom_command"],
        model=settings["model"],
    )
    session_dir = _run_with_live_progress(
        lambda on_progress: orchestrator.run_pipeline_with_progress(request, progress_callback=on_progress)
    )
    if session_dir is not None:
        st.session_state["active_session"] = str(session_dir)
        st.session_state["session_title"] = title
        st.query_params["session"] = session_dir.name
        st.rerun()


def _render_session_view(orchestrator: MedaOrchestrator, session_dir: Path) -> None:
    request = orchestrator.load_request(session_dir)
    steps = planned_steps(request)
    editing = st.session_state.get("editing_settings", False)

    settings: dict[str, Any] | None = None
    with st.expander("Settings", expanded=editing):
        if editing:
            settings = render_settings_panel(
                orchestrator.profiles,
                prefill=_prefill_from_request(request),
                key_prefix=f"edit_{session_dir.name}",
            )
        else:
            st.json(_prefill_from_request(request), expanded=False)

    profile = orchestrator.profiles[request.profile_name]
    step_timeouts = {step: orchestrator.step_timeout_seconds(step, profile) for step in steps}

    left, right = st.columns([3, 1])
    with left:
        render_artifact_feed(session_dir)
    with right:
        action = render_steps_panel(session_dir, steps, STEP_LABELS, step_timeouts)

    if action is None:
        return
    kind, step = action
    if kind == "edit_settings":
        st.session_state["editing_settings"] = True
        st.rerun()
    elif kind == "retry":
        retry_request = _apply_settings(request, settings) if settings else request
        _run_with_live_progress(
            lambda on_progress: orchestrator.retry_from_step(
                session_dir, step, retry_request, progress_callback=on_progress
            )
        )
        st.session_state.pop("editing_settings", None)
        st.rerun()


def _prefill_from_request(request: RunRequest) -> dict[str, Any]:
    return {
        "mode": request.mode,
        "data_file": request.data_file,
        "time_column": request.time_column,
        "profile_name": request.profile_name,
        "custom_command": request.custom_command,
        "model": request.model,
        "weighting_strategy": request.weighting_strategy,
        "setup_overrides": request.setup_overrides,
        "ground_truth": request.ground_truth,
    }


def _apply_settings(request: RunRequest, settings: dict[str, Any]) -> RunRequest:
    return replace(
        request,
        mode=settings["mode"],
        data_file=settings["data_file"],
        time_column=settings["time_column"],
        profile_name=settings["profile_name"],
        custom_command=settings["custom_command"],
        model=settings["model"],
        weighting_strategy=settings["weighting_strategy"],
        setup_overrides=settings["setup_overrides"],
        ground_truth=settings["ground_truth"],
    )


def _run_with_live_progress(run: Callable[[Callable[[dict], None]], Path]) -> Path | None:
    """Run a pipeline/retry call, rendering live activity + artifacts as it goes.

    Also renders a "Running: <step> — Xs/Xm Ys" clock for the currently
    active step that ticks in real time, including during long silent gaps
    (a web search, a long "thinking" pause) — driven by `stream_subprocess`'s
    `on_idle` hook firing roughly once per second even with no new agent
    output, not just on the next visible activity line.
    """
    activity_lines: list[str] = []
    session_holder: dict[str, Path] = {}
    current_step: dict[str, Any] = {"label": None, "started_at": None}
    status_slot = st.empty()
    console_slot = st.empty()
    feed_slot = st.empty()

    def render_status() -> None:
        label = current_step["label"]
        started_at = current_step["started_at"]
        if label and started_at:
            elapsed = (datetime.now(timezone.utc) - started_at).total_seconds()
            status_slot.caption(f"Running: {label} — {format_duration(elapsed)}")
        else:
            status_slot.empty()

    def render_activity_and_feed() -> None:
        with console_slot.container():
            render_activity_console(activity_lines)
        session_dir = session_holder.get("dir")
        if session_dir is not None:
            with feed_slot.container():
                render_artifact_feed(session_dir)

    def on_progress(event: dict[str, Any]) -> None:
        if event.get("session_dir"):
            session_holder["dir"] = Path(event["session_dir"])
        label = event.get("label", event.get("step", ""))
        status = event.get("status")
        if status == "running" and current_step["label"] != label:
            current_step["label"] = label
            current_step["started_at"] = datetime.now(timezone.utc)
        elif status in {"completed", "failed", "timeout"}:
            current_step["label"] = None
            current_step["started_at"] = None

        if event.get("tick"):
            # Idle heartbeat: only the clock needs to move, not the console.
            render_status()
            return

        activity = event.get("activity")
        if activity:
            activity_lines.append(f"{label}: {activity}")
        else:
            activity_lines.append(f"{status_symbol(status)} {label}: {status}")
        render_status()
        render_activity_and_feed()

    render_status()
    render_activity_and_feed()
    try:
        return run(on_progress)
    except Exception as exc:
        # Top-level UI boundary: surface the failure instead of a raw traceback.
        st.error(str(exc))
        return None


if __name__ == "__main__":
    main()
