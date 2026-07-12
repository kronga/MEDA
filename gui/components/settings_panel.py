from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..agent_profiles import AgentProfile
from ..orchestrator import REPO_DIR


# Preferred guesses for the time column, tried in order against the CSV
# header; falls back to the first column if none match.
_TIME_COLUMN_GUESSES = ("t", "time", "Time", "TIME")


def _guess_time_column(columns: list[str]) -> str:
    for guess in _TIME_COLUMN_GUESSES:
        if guess in columns:
            return guess
    return columns[0]


# Not system temp: the claude profile's bwrap sandbox shadows /tmp with an
# empty tmpfs (see agent_profiles.wrap_in_sandbox), so anything uploaded
# under system temp would be invisible to the sandboxed Explorer stage.
UPLOAD_DIR = REPO_DIR / "sessions" / "_uploads"

# Verbatim from skills/meda/setup.default.yaml's weighting_strategy
# comment block, quoted directly so the two can't drift apart (see the
# matching-keys assertion in tests/test_settings_panel.py against
# validation.py's _ALLOWED_STRATEGIES).
WEIGHTING_STRATEGY_DESCRIPTIONS = {
    "equi_weighted": "every constraint has weight 1.0 (simplest, default).",
    "tiered": (
        'Formalizer assigns each constraint a tier: "hard" → 3.0, '
        '"soft" → 1.0, "optional" → 0.3.'
    ),
    "per_constraint": "Formalizer assigns each constraint an explicit weight.",
}

_MODE_LABELS = {"constraint_only": "Constraint only", "data_anchored": "Data anchored"}

# Only meaningful for the "claude" profile; ignored otherwise. Sonnet is the
# default a bare `claude -p` would resolve to anyway — the picker only needs
# to add Opus as an option, not silently change today's default behavior.
MODEL_OPTIONS = ["sonnet", "opus"]


def render_settings_panel(
    profiles: dict[str, AgentProfile],
    prefill: dict[str, Any] | None = None,
    key_prefix: str = "settings",
) -> dict[str, Any]:
    """Render the left settings panel; returns the raw values needed to build a RunRequest."""
    prefill = prefill or {}

    mode = st.segmented_control(
        "Mode",
        list(_MODE_LABELS),
        format_func=lambda m: _MODE_LABELS[m],
        default=prefill.get("mode", "constraint_only"),
        key=f"{key_prefix}_mode",
    ) or prefill.get("mode", "constraint_only")

    data_file = prefill.get("data_file")
    time_column = prefill.get("time_column", "t")
    if mode == "data_anchored":
        if not data_file:
            st.caption(":red[Required — no data file selected yet]")
        data_path = st.text_input(
            "Data CSV path", value=data_file or "", key=f"{key_prefix}_data_path"
        )
        uploaded = st.file_uploader(
            "Or upload CSV", type=["csv", "tsv", "txt"], key=f"{key_prefix}_upload"
        )
        if uploaded is not None:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            # Basename only: a crafted upload name like "../../etc/foo" would
            # otherwise escape the upload directory.
            target = UPLOAD_DIR / Path(uploaded.name).name
            target.write_bytes(uploaded.getvalue())
            data_file = str(target)
        elif data_path:
            data_file = data_path

        columns: list[str] | None = None
        if data_file and Path(data_file).exists():
            try:
                columns = [str(c) for c in pd.read_csv(data_file, nrows=0).columns]
            except (pd.errors.ParserError, UnicodeDecodeError, OSError):
                columns = None
        if columns:
            default_guess = time_column if time_column in columns else _guess_time_column(columns)
            time_column = st.selectbox(
                "Time column",
                columns,
                index=columns.index(default_guess),
                help="Which CSV column is the time axis.",
                key=f"{key_prefix}_time_column",
            )
        else:
            time_column = st.text_input(
                "Time column",
                value=time_column,
                help="Which CSV column is the time axis — couldn't read the "
                "file's header yet to offer a picklist.",
                key=f"{key_prefix}_time_column_text",
            )
    else:
        data_file = None

    current_profile = st.session_state.get(
        f"{key_prefix}_profile", prefill.get("profile_name", "claude")
    )
    with st.popover(current_profile.title()):
        profile_name = st.radio(
            "CLI agent",
            list(profiles),
            index=list(profiles).index(current_profile),
            key=f"{key_prefix}_profile",
        )
        custom_command = None
        if profile_name == "custom":
            custom_command = st.text_input(
                "Custom command",
                value=prefill.get("custom_command", "") or "",
                placeholder="my-agent --prompt-file {prompt_file}",
                key=f"{key_prefix}_custom_command",
            )
        model = "sonnet"
        if profile_name == "claude":
            default_model = prefill.get("model") or "sonnet"
            model = st.radio(
                "Model",
                MODEL_OPTIONS,
                index=MODEL_OPTIONS.index(default_model) if default_model in MODEL_OPTIONS else 0,
                key=f"{key_prefix}_model",
                horizontal=True,
            )

    weighting_col, help_col = st.columns([5, 1])
    weighting_strategy = weighting_col.selectbox(
        "Weighting",
        list(WEIGHTING_STRATEGY_DESCRIPTIONS),
        index=list(WEIGHTING_STRATEGY_DESCRIPTIONS).index(
            prefill.get("weighting_strategy", "equi_weighted")
        ),
        key=f"{key_prefix}_weighting",
    )
    with help_col.popover("?", help="Weighting strategy definitions"):
        for name, description in WEIGHTING_STRATEGY_DESCRIPTIONS.items():
            st.markdown(f"**{name}** — {description}")

    ga_defaults = prefill.get("setup_overrides", {})
    col_pop, col_gen, col_workers = st.columns(3)
    population_size = col_pop.number_input(
        "Population size",
        min_value=1,
        value=int(ga_defaults.get("population_size", 200)),
        key=f"{key_prefix}_population",
    )
    generations = col_gen.number_input(
        "Generations",
        min_value=1,
        value=int(ga_defaults.get("generations", 100)),
        key=f"{key_prefix}_generations",
    )
    n_workers = col_workers.number_input(
        "GA workers",
        min_value=1,
        value=int(ga_defaults.get("n_workers", 10)),
        key=f"{key_prefix}_workers",
    )
    poly_max_degree = st.number_input(
        "Max polynomial degree",
        min_value=1,
        value=int(ga_defaults.get("poly_max_degree", 2)),
        help="Highest power/term degree the GA may use (e.g. 3 allows cubic terms like X^3 or X^2*Y).",
        key=f"{key_prefix}_poly_max_degree",
    )

    with st.expander("Add ground truth (optional)"):
        ground_truth = st.text_area(
            "Ground truth equations",
            value=prefill.get("ground_truth", "") or "",
            key=f"{key_prefix}_ground_truth",
        )

    return {
        "mode": mode,
        "data_file": data_file,
        "time_column": time_column,
        "profile_name": profile_name,
        "custom_command": custom_command,
        "model": model,
        "weighting_strategy": weighting_strategy,
        "setup_overrides": {
            "population_size": int(population_size),
            "generations": int(generations),
            "n_workers": int(n_workers),
            "poly_max_degree": int(poly_max_degree),
        },
        "ground_truth": ground_truth or None,
    }
