from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


# Artifacts shown live as agents/scripts produce them, in pipeline order.
# kind controls rendering: "markdown" renders prose, "json" pretty-prints
# structured data, "results" additionally renders GA metrics/equations,
# "figures" additionally renders report/figures/*.png.
INTERMEDIATE_ARTIFACTS = [
    ("Data exploration", "eda/data_exploration.md", "markdown"),
    ("Literature review", "lit_review.md", "markdown"),
    ("Constraints", "constraints.md", "markdown"),
    ("Problem specification", "problem.json", "json"),
    ("GA results", "search/results.json", "results"),
    ("Report summary", "report/summary.md", "markdown"),
    ("Report diagnostics", "report/diagnostics.json", "figures"),
    ("Recap", "recap.md", "markdown"),
    ("Metrics notes", "metrics.md", "markdown"),
    ("Metrics", "metrics.json", "json"),
]


def render_artifact_feed(session_dir: Path) -> None:
    existing = [
        (title, session_dir / rel, kind)
        for title, rel, kind in INTERMEDIATE_ARTIFACTS
        if (session_dir / rel).exists() and (session_dir / rel).stat().st_size > 0
    ]
    if not existing:
        st.caption("Artifacts will appear here as the pipeline runs.")
        return
    for title, path, kind in existing:
        # Collapsed by default so a long run doesn't force scrolling past
        # every card to see the newest one — except the recovered-equations
        # result, the pipeline's actual point, which stays open.
        with st.expander(title, expanded=(kind == "results")):
            _render_artifact_body(session_dir, path, kind)


def render_activity_console(activity_lines: list[str], height: int = 240) -> None:
    with st.container(height=height, border=True):
        st.code("\n".join(activity_lines[-500:]) or "Waiting for activity…")


def _render_artifact_body(session_dir: Path, path: Path, kind: str) -> None:
    if kind == "json":
        data = _read_json(path)
        st.json(data, expanded=False) if data is not None else st.code(
            path.read_text(errors="replace")[:12000]
        )
        return
    if kind == "results":
        _render_results(path)
        return
    if kind == "figures":
        _render_diagnostics_and_figures(session_dir, path)
        return
    st.markdown(path.read_text(errors="replace"))


def _render_results(path: Path) -> None:
    results = _read_json(path)
    if not results:
        st.code(path.read_text(errors="replace")[:12000])
        return

    equations = results.get("best_equations") or {}
    if equations:
        st.markdown("##### Recovered equations")
        st.latex(format_equation_system_latex(equations))
        st.caption("Plain text")
        st.code(format_equation_system(equations), language=None, wrap_lines=True)

    cols = st.columns(4)
    cols[0].metric("Fitness", _fmt(results.get("best_fitness")))
    cols[1].metric("Constraints", _fmt(results.get("constraint_score")))
    cols[2].metric("Terms", _fmt(results.get("n_nonzero_terms")))
    cols[3].metric("Hard pass", str(results.get("hard_pass")))

    candidates = results.get("top_candidates") or []
    if candidates:
        st.markdown("Top candidates")
        st.dataframe(pd.DataFrame(candidates), width="stretch")

    if equations:
        st.caption("Raw coefficients")
        st.json(equations, expanded=False)


def format_equation_system(equations: dict[str, dict[str, float]]) -> str:
    """Render `{"dS/dt": {"I*S": -1.3, ...}, ...}` as readable equations.

    e.g. "dS/dt = -1.3·I·S" — the pipeline's actual point (the recovered ODE
    system) shouldn't only be visible as a raw term->coefficient JSON blob.
    """
    return "\n".join(f"{lhs} = {_format_rhs(terms)}" for lhs, terms in equations.items())


def _format_rhs(terms: dict[str, float]) -> str:
    if not terms:
        return "0"
    pieces = []
    for i, (term, coef) in enumerate(terms.items()):
        body = _fmt(abs(coef)) if term == "1" else f"{_fmt(abs(coef))}·{_format_term(term)}"
        if i == 0:
            pieces.append(f"-{body}" if coef < 0 else body)
        else:
            pieces.append(f"- {body}" if coef < 0 else f"+ {body}")
    return " ".join(pieces)


_SUPERSCRIPTS = str.maketrans("23456789", "²³⁴⁵⁶⁷⁸⁹")


def _format_term(term: str) -> str:
    factors = []
    for factor in term.split("*"):
        base, _, power = factor.partition("^")
        factors.append(base + power.translate(_SUPERSCRIPTS) if power else base)
    return "·".join(factors)


def format_equation_system_latex(equations: dict[str, dict[str, float]]) -> str:
    """Render the recovered system as one aligned LaTeX block, all equations at once.

    e.g. \\frac{dS}{dt} &= -1.3\\,IS — KaTeX's `aligned` environment, so every
    equation lines up at "=" instead of scrolling one at a time.
    """
    rows = [f"{_lhs_latex(lhs)} &= {_format_rhs_latex(terms)}" for lhs, terms in equations.items()]
    return r"\begin{aligned}" + r" \\ ".join(rows) + r"\end{aligned}"


def _lhs_latex(lhs: str) -> str:
    var = lhs[1:-3]  # "dS/dt" -> "S"
    return f"\\frac{{d{_format_factor_latex(var)}}}{{dt}}"


def _format_rhs_latex(terms: dict[str, float]) -> str:
    nonzero = [(term, coef) for term, coef in terms.items() if abs(coef) >= 1e-12]
    if not nonzero:
        return "0"
    pieces = []
    for i, (term, coef) in enumerate(nonzero):
        magnitude = _fmt(abs(coef))
        body = magnitude if term == "1" else f"{magnitude}\\,{_format_term_latex(term)}"
        if i == 0:
            pieces.append(f"-{body}" if coef < 0 else body)
        else:
            pieces.append(f"- {body}" if coef < 0 else f"+ {body}")
    return " ".join(pieces)


def _format_term_latex(term: str) -> str:
    return "\\,".join(_format_factor_latex(factor) for factor in term.split("*"))


def _format_factor_latex(factor: str) -> str:
    base, sep, power = factor.partition("^")
    name, has_sub, sub = base.partition("_")
    base_latex = f"{name}_{{{sub}}}" if has_sub else base
    return f"{base_latex}^{{{power}}}" if sep else base_latex


def _render_diagnostics_and_figures(session_dir: Path, diagnostics_path: Path) -> None:
    diagnostics = _read_json(diagnostics_path)
    if diagnostics is not None:
        st.json(diagnostics, expanded=False)
    figures_dir = session_dir / "report" / "figures"
    pngs = sorted(p for p in figures_dir.glob("*.png") if p.is_file())
    for path in pngs:
        st.image(str(path), caption=path.name, width="stretch")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if value is None:
        return "n/a"
    return str(value)
