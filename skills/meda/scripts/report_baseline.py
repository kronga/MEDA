"""
Report baseline tool.

A fixed, callable tool that generates the standard diagnostic figures and
quantitative diagnostics for a completed GA run. It is run as-is by the Report
agent — it has no "configure this block" section and is never edited per
problem.

Mode-dependent figures (all as PNG 300 dpi + PDF):

  data_anchored mode:
    time_series, phase_portrait, residuals, predicted_vs_observed, sensitivity

  constraint_only mode:
    time_series (simulated only), phase_portrait, nullclines (2-var),
    sensitivity, signature_panel

Other outputs:
    figure_index.md   one bullet per produced figure
    diagnostics.json  schema depends on mode (see below)

diagnostics.json schemas:
    data_anchored:
      {
        "rmse_per_variable":      {"V": 0.018, "W": 0.022},
        "residual_lag1_autocorr": {"V": 0.12,  "W": 0.41}
      }
    constraint_only:
      {
        "signature_checks": {
          "<signature_name>": {"passed": true, "value": 0.42, "expected": ">0"},
          ...
        }
      }

Mode is read from setup.yaml `mode` only — the single source of truth.
Previously this had a 4-level fallback (results.json, setup.yaml,
context.md, then inferred from result fields) which made stale or
divergent values silently win. If `setup.yaml` does not declare a valid
mode, the script fails with a clear error.

Usage:
    uv run python report_baseline.py \\
        --setup       <session>/setup.yaml \\
        --results     <session>/search/results.json \\
        --context     <session>/context.md \\
        --lit-review  <session>/lit_review.md \\
        --figures-dir <session>/report/figures \\
        --diagnostics <session>/report/diagnostics.json

`--lit-review` is required in constraint_only mode (signatures parsed from it);
optional in data_anchored mode.
"""

import argparse
import json
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks as _find_peaks


def _count_prominent_peaks(series: np.ndarray, prominence_fraction: float = 0.05) -> int:
    """Count prominent local maxima using a prominence threshold.

    Matches the logic in equations._count_local_maxima so that the report's
    signature checks and the GA's oscillation constraint evaluator agree.
    """
    rng = float(np.ptp(series))
    if not np.isfinite(rng) or rng < 1e-12:
        return 0
    peaks, _ = _find_peaks(series, prominence=prominence_fraction * rng)
    return int(len(peaks))

warnings.filterwarnings("ignore")


# ==========================================================================
# ARGUMENT PARSING
# ==========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Report baseline tool.")
    p.add_argument("--setup", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--context", required=True)
    p.add_argument("--lit-review", default=None,
                   help="Path to lit_review.md (required for constraint_only mode).")
    p.add_argument("--figures-dir", required=True)
    p.add_argument("--diagnostics", required=True)
    p.add_argument("--summary", default=None,
                   help="Optional path to write a human-facing report/summary.md.")
    return p.parse_args()


# ==========================================================================
# TERM PARSING
# ==========================================================================

try:
    from term_parser import parse_term as _parse_term  # type: ignore
    def parse_term_string(term_str):
        return _parse_term(str(term_str).strip())
except Exception:
    def parse_term_string(term_str):
        term_str = str(term_str).strip()
        if term_str in ("1", ""):
            return []
        pairs = []
        for factor in term_str.split("*"):
            factor = factor.strip()
            if "^" in factor:
                var, power = factor.split("^", 1)
                pairs.append((var.strip(), float(power)))
            else:
                pairs.append((factor, 1.0))
        return pairs


def term_label(term_str):
    return term_str if term_str else "1"


def evaluate_term(term_str, state):
    val = 1.0
    for var, power in parse_term_string(term_str):
        v = state.get(var)
        if v is None:
            return 0.0
        val *= v ** power
    return val


def normalize_equation(eq):
    if not isinstance(eq, dict):
        return []
    out = []
    for term_str, coef in eq.items():
        if not isinstance(term_str, str):
            continue
        try:
            c = float(coef)
        except (TypeError, ValueError):
            continue
        if abs(c) < 1e-12:
            continue
        out.append((c, term_str))
    return out


def format_equation_system(best_eqs):
    """Render `{"dS/dt": {"I*S": -1.3, ...}, ...}` as readable equations.

    e.g. "dS/dt = -1.3·I·S" — the recovered system is the pipeline's actual
    output and belongs in plain, complete equations, not a raw JSON dump.
    """
    return "\n".join(f"{lhs} = {_format_rhs(terms)}" for lhs, terms in best_eqs.items())


def _format_rhs(terms):
    normalized = normalize_equation(terms)
    if not normalized:
        return "0"
    pieces = []
    for i, (coef, term) in enumerate(normalized):
        magnitude = f"{abs(coef):.4g}"
        body = magnitude if term == "1" else f"{magnitude}·{_format_term(term)}"
        if i == 0:
            pieces.append(f"-{body}" if coef < 0 else body)
        else:
            pieces.append(f"- {body}" if coef < 0 else f"+ {body}")
    return " ".join(pieces)


def _format_term(term_str):
    factors = []
    for factor in term_str.split("*"):
        base, sep, power = factor.partition("^")
        factors.append(f"{base}^{power}" if sep else base)
    return "·".join(factors)


def write_summary_md(summary_path, session_name, mode, ctx, setup, results,
                      diagnostics, var_names, figures_written):
    """Write a deterministic, human-facing report/summary.md.

    Not an LLM-authored report (unlike the skill's agent-driven `report.md`
    workflow, which writes a richer summary.md with prose model comparison)
    — the GUI pipeline calls this script directly, with no report agent
    stage. This covers what's mechanically computable from results.json/
    diagnostics.json so the GUI always has a summary.md, not just figures.
    """
    problem = ctx.get("problem", {})
    lines = [f"# Report summary — {session_name}", "", "## Problem", ""]

    prompt = problem.get("prompt")
    if prompt:
        lines += [prompt.strip(), ""]
    variables = ", ".join(
        f"{v['name']} ({v.get('description') or 'no description'})"
        for v in setup.get("variables", [])
    )
    lines.append(f"Mode: {mode}. Variables: {variables}.")
    if mode == "data_anchored" and setup.get("data_file"):
        lines.append(f"Data: `{setup['data_file']}`.")
    lines.append("")

    best_eqs = results.get("best_equations") or {}
    lines += ["## Recovered equations", ""]
    lines += (["```", format_equation_system(best_eqs), "```"] if best_eqs
              else ["_No equations recovered._"])
    lines.append("")

    lines += ["## Fitness", "", "| Metric | Value |", "|---|---|"]
    for key in ("best_fitness", "constraint_score", "hard_constraint_score",
                "hard_pass", "regularization_reward", "data_score", "rmse"):
        if key in results and results[key] is not None:
            lines.append(f"| {key} | {results[key]} |")
    lines.append("")

    if mode == "constraint_only" and diagnostics.get("signature_checks"):
        lines += ["## Dynamical signature checks", "",
                   "| Signature | Passed | Value |", "|---|---|---|"]
        for name, check in diagnostics["signature_checks"].items():
            lines.append(f"| {name} | {check.get('passed')} | {check.get('value')} |")
        lines.append("")
    elif mode == "data_anchored" and diagnostics.get("rmse_per_variable"):
        lines += ["## Per-variable fit", "",
                   "| Variable | RMSE (normalized) | Residual lag-1 autocorr |",
                   "|---|---|---|"]
        rmse = diagnostics.get("rmse_per_variable", {})
        autocorr = diagnostics.get("residual_lag1_autocorr", {})
        for v in var_names:
            if v in rmse:
                lines.append(f"| {v} | {rmse[v]:.4g} | {autocorr.get(v, 'n/a')} |")
        lines.append("")

    candidates = results.get("top_candidates") or []
    if len(candidates) > 1:
        lines += ["## Candidate comparison", "",
                   "| Label | Total terms | Constraint score |", "|---|---|---|"]
        for c in candidates:
            lines.append(
                f"| {c.get('label', '?')} | {c.get('total_terms', '?')} | "
                f"{c.get('constraint_score', '?')} |"
            )
        lines.append("")

    if figures_written:
        lines += ["## Figures", ""]
        lines += [f"- `{name}.png`: {caption}" for name, caption in figures_written]
        lines.append("")

    with open(summary_path, "w") as f:
        f.write("\n".join(lines))


def build_rhs(best_eqs, var_names):
    parsed = {}
    for dv_key, eq in best_eqs.items():
        var = dv_key[1:-3]
        parsed[var] = normalize_equation(eq)
    if not any(parsed.get(v) for v in var_names):
        raise ValueError(
            "build_rhs: every equation is empty after normalization. "
            "Refusing to integrate a flat trajectory."
        )
    def rhs(_t, y):
        state = {v: y[i] for i, v in enumerate(var_names)}
        out = []
        for v in var_names:
            val = 0.0
            for coef, term_str in parsed.get(v, []):
                val += coef * evaluate_term(term_str, state)
            out.append(val)
        return out
    return rhs


# ==========================================================================
# HELPERS
# ==========================================================================

def resolve_data_file(setup_path, data_file_field):
    if not data_file_field:
        return None
    if os.path.isabs(data_file_field):
        return data_file_field
    return os.path.abspath(os.path.join(os.path.dirname(setup_path), data_file_field))


def safe_integrate(rhs, t_span, y0, t_eval):
    """Integrate with span-scaled max_step.

    Previously max_step was hardcoded to 0.5: wildly wrong for spans >> 1
    (effectively unbounded, often diverged) and overly fine for spans << 1.

    Uses LSODA, not RK45: fig_sensitivity perturbs each discovered
    coefficient by up to +-50% and integrates each variant, and some
    perturbations push the system into a regime RK45 (explicit, non-stiff)
    handles by shrinking its step size toward zero — not erroring out, just
    taking an enormous number of steps, which manifested as a multi-hour
    hang (confirmed live: an age-structured SIR sensitivity sweep stuck for
    over an hour on exactly this). LSODA auto-switches to an implicit
    stiff method when needed and resolved the same cases in well under a
    second, with matching results on the non-stiff cases.
    """
    span = float(t_span[1] - t_span[0])
    max_step = span / 200.0 if span > 0 else np.inf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval,
                            method="LSODA", max_step=max_step,
                            rtol=1e-4, atol=1e-6)
        if sol.success and sol.y.shape[1] == len(t_eval) and np.all(np.isfinite(sol.y)):
            return True, sol.y
    except Exception as e:
        print(f"  Integration error: {e}", file=sys.stderr)
    return False, None


def parse_context_md(path):
    """Extract a `problem:` block from context.md.

    The file is Markdown but the orchestrator embeds a YAML-shaped problem
    section. Try: whole-file YAML parse, then fenced ```yaml blocks. Returns
    {} on failure — caller falls back to setup.yaml.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        text = f.read()
    try:
        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict) and "problem" in loaded:
            return loaded
    except yaml.YAMLError:
        pass
    fence_re = re.compile(r"```ya?ml\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    for match in fence_re.finditer(text):
        try:
            loaded = yaml.safe_load(match.group(1))
            if isinstance(loaded, dict) and "problem" in loaded:
                return loaded
        except yaml.YAMLError:
            continue
    return {}


# ==========================================================================
# BASIC DYNAMICAL CHECKS
# ==========================================================================

def _compute_basic_checks(traj: np.ndarray, var_names: list) -> dict:
    """Unconditional dynamical diagnostics from an integrated trajectory.

    Returns a dict with three checks:
      bounded   — no variable exceeded 1e6 or went non-finite
      positive  — all variables stayed >= -1e-6 (non-negative to float tolerance)
      oscillates — at least one variable has >= 2 local maxima (pass/fail + count)
    """
    bounded = bool(np.all(np.isfinite(traj)) and np.all(np.abs(traj) < 1e6))
    positive = bool(np.all(traj >= -1e-6))

    max_peaks = 0
    for i in range(traj.shape[0]):
        max_peaks = max(max_peaks, _count_prominent_peaks(traj[i]))

    return {
        "bounded":    {"passed": bounded,         "value": None},
        "positive":   {"passed": positive,         "value": None},
        "oscillates": {"passed": max_peaks >= 2,   "value": max_peaks},
    }


# ==========================================================================
# SIGNATURE PARSING + CHECKING
# ==========================================================================

def parse_signatures(lit_review_path):
    """Pull signature entries from the Dynamical signatures section.

    Each entry: {"name": str, "expected": str, "source": str}.
    Entries without an `Signature:` line are skipped — they're prose.
    """
    if not lit_review_path or not os.path.exists(lit_review_path):
        return []
    with open(lit_review_path) as f:
        text = f.read()

    sig_header = re.compile(
        r"(?im)^[#]{2,3}\s*(?:Required:\s*)?Dynamical signatures\s*$",
    )
    m = sig_header.search(text)
    if not m:
        return []
    start = m.end()
    end_header = re.compile(r"(?m)^[#]{2,3}\s+\S")
    m_end = end_header.search(text, pos=start)
    section = text[start: m_end.start() if m_end else len(text)]

    signatures = []
    current = None
    for raw_line in section.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if current is not None:
                signatures.append(current)
                current = None
            continue
        if line.startswith("- "):
            if current is not None:
                signatures.append(current)
            header = line[2:].strip()
            name = header.rstrip(":").split(":", 1)[0].strip()
            current = {"name": name, "expected": "", "source": ""}
        elif current is not None:
            stripped = line.strip()
            low = stripped.lower()
            if low.startswith("signature:"):
                current["expected"] = stripped[len("signature:"):].strip()
            elif low.startswith("source:"):
                current["source"] = stripped[len("source:"):].strip()
    if current is not None:
        signatures.append(current)
    return [s for s in signatures if s["expected"]]


def check_signature(expected, t, traj, var_names):
    """Heuristic pass/fail check against a simulated trajectory.

    Supported patterns (case-insensitive, in priority order):
      1b. lim_{t→∞} <var>(t) <op> <num>  — evaluates at trajectory end
      1.  <var>(<t>) <op> <num>           where <t> is a number, 0, or ∞/inf
      3.  interior peak: "exists t* with d<var>/dt(t*) = 0 and <var>(t*) <op> <num>"
      4.  "<var>(t) has at least <N> local maxima"

    Unmatched signatures return {"passed": None, ...} with a reason. The check
    is intentionally narrow; the goal is pass/fail on common literature
    phrasings, not to interpret arbitrary natural language.
    """
    expr = expected.strip()
    var_to_idx = {v: i for i, v in enumerate(var_names)}

    def value_at(idx, where):
        where = where.strip()
        if where == "0":
            return float(traj[idx, 0])
        if where.lower() in ("inf", "infinity", "∞", "infty"):
            return float(traj[idx, -1])
        try:
            t_target = float(where)
        except ValueError:
            return None
        j = int(np.argmin(np.abs(t - t_target)))
        return float(traj[idx, j])

    # Pattern 1b: explicit asymptotic form — lim_{t→∞} var(t) op num
    # Must come before Pattern 1/2 so the lim prefix is consumed here rather
    # than silently dropped by the optional group below (which would then
    # capture "lim" as the variable name and fail).
    m = re.match(
        r"lim[_\s]*\{?\s*t\s*(?:→|->)\s*(?:∞|inf(?:inity)?)\s*\}?\s*"
        r"([A-Za-z_]\w*)\s*\(\s*t\s*\)\s*([<>=]=?)\s*([-\d.eE+]+)\s*$",
        expr, re.IGNORECASE,
    )
    if m:
        var, op, num_str = m.groups()
        if var in var_to_idx:
            try:
                num = float(num_str)
                v = float(traj[var_to_idx[var], -1])
                if op == ">":     passed = v > num
                elif op == "<":   passed = v < num
                elif op == ">=":  passed = v >= num
                elif op == "<=":  passed = v <= num
                else:             passed = abs(v - num) < 1e-6
                return {"passed": bool(passed), "value": v, "expected": expected}
            except ValueError:
                pass

    # Pattern 1c: asymptotic sum-of-two-variables — lim_{t→∞} var1(t) + var2(t) op num
    # Handles signatures like "lim_{t→∞} P1(t) + P2(t) > 0" where neither variable
    # alone may persist but their sum must exceed the threshold.
    m = re.match(
        r"lim[_\s]*\{?\s*t\s*(?:→|->)\s*(?:∞|inf(?:inity)?)\s*\}?\s*"
        r"([A-Za-z_]\w*)\s*(?:\(\s*t\s*\))?\s*\+\s*([A-Za-z_]\w*)\s*(?:\(\s*t\s*\))?"
        r"\s*([<>=]=?)\s*([-\d.eE+]+)\s*$",
        expr, re.IGNORECASE,
    )
    if m:
        var1, var2, op, num_str = m.groups()
        if var1 in var_to_idx and var2 in var_to_idx:
            try:
                num = float(num_str)
                v1 = float(traj[var_to_idx[var1], -1])
                v2 = float(traj[var_to_idx[var2], -1])
                total = v1 + v2
                if op == ">":     passed = total > num
                elif op == "<":   passed = total < num
                elif op == ">=":  passed = total >= num
                elif op == "<=":  passed = total <= num
                else:             passed = abs(total - num) < 1e-6
                return {"passed": bool(passed), "value": total, "expected": expected}
            except ValueError:
                pass

    # Pattern 1/2: scalar comparison at a named or numeric time point (possibly ∞/inf).
    # The optional lim prefix uses (?:→|->) to match either the Unicode arrow or ASCII
    # arrow, followed by an explicit ∞/inf token — NOT [→\-]> which incorrectly
    # requires the Unicode arrow to be followed by a literal '>'.
    m = re.match(
        r"(?:lim[_\s]*\{?\s*t\s*(?:→|->)\s*(?:∞|inf(?:inity)?)?\s*\}?\s*)?"
        r"([A-Za-z_]\w*)\s*\(\s*([^)]+)\s*\)\s*([<>=]=?)\s*([-\d.eE+]+)\s*$",
        expr,
    )
    if m:
        var, where, op, num_str = m.groups()
        if var in var_to_idx:
            try:
                num = float(num_str)
                if where.strip().lower() == "t":
                    # "VAR(t) op num" — variable stays above/below threshold for all t.
                    series = traj[var_to_idx[var]]
                    if op in (">", ">="):
                        v = float(np.min(series))
                    elif op in ("<", "<="):
                        v = float(np.max(series))
                    else:
                        return {"passed": None, "value": None, "expected": expected,
                                "reason": "trajectory-wide equality check not supported"}
                    if op == ">":     passed = v > num
                    elif op == "<":   passed = v < num
                    elif op == ">=":  passed = v >= num
                    else:             passed = v <= num
                    return {"passed": bool(passed), "value": v, "expected": expected}
                v = value_at(var_to_idx[var], where)
                if v is None:
                    return {"passed": None, "value": None, "expected": expected,
                            "reason": f"could not evaluate {var} at t={where}"}
                if op == ">":     passed = v > num
                elif op == "<":   passed = v < num
                elif op == ">=":  passed = v >= num
                elif op == "<=":  passed = v <= num
                else:             passed = abs(v - num) < 1e-6
                return {"passed": bool(passed), "value": v, "expected": expected}
            except ValueError:
                pass

    # Pattern 3: interior peak via sign change in derivative.
    # Phrasing: "... d<var>/dt(...) = 0 and <var>(...) <op> <num>"
    # The peak variable is the one in the second parenthesized term; we anchor
    # on "(" right after the variable name to avoid grabbing connector words
    # like "and" / "with" as the peak variable.
    m = re.search(
        r"d\s*([A-Za-z_]\w*)\s*/\s*dt\s*\([^)]*\)\s*=\s*0"
        r".*?([A-Za-z_]\w*)\s*\([^)]*\)\s*([<>]=?)\s*([-\d.eE+]+)",
        expr, re.IGNORECASE | re.DOTALL,
    )
    if m:
        rate_var, peak_var, op, num_str = m.groups()
        if rate_var in var_to_idx and peak_var in var_to_idx:
            try:
                num = float(num_str)
                # Sign change of the rate variable's derivative locates a peak
                # or trough of the rate variable itself. The peak variable in
                # the second clause might differ from the rate variable
                # (e.g. "dI/dt = 0 and I(t*) > ..."); evaluate the peak
                # variable at the same index.
                series = traj[var_to_idx[rate_var]]
                dseries = np.gradient(series, t)
                sign = np.sign(dseries[1:-1])
                changes = np.where(np.diff(sign) != 0)[0]
                if len(changes) > 0:
                    j = changes[0] + 1
                    v = float(traj[var_to_idx[peak_var], j])
                    if op == ">":     passed = v > num
                    elif op == "<":   passed = v < num
                    elif op == ">=":  passed = v >= num
                    elif op == "<=":  passed = v <= num
                    else:             passed = abs(v - num) < 1e-6
                    return {"passed": bool(passed), "value": v, "expected": expected}
                return {"passed": False, "value": None, "expected": expected,
                        "reason": f"no interior critical point of {rate_var}"}
            except ValueError:
                pass

    # Pattern 4: local maxima count — "(t)" is optional to match both
    # "R1(t) has at least 3 local maxima" and "R1 has at least 3 local maxima"
    m = re.search(
        r"([A-Za-z_]\w*)(?:\s*\(\s*t\s*\))?[^0-9]+at\s+least\s+(\d+)\s+local\s+maxima",
        expr, re.IGNORECASE,
    )
    if m:
        var, n_str = m.groups()
        if var in var_to_idx:
            n_required = int(n_str)
            n_maxima = _count_prominent_peaks(traj[var_to_idx[var]])
            return {"passed": n_maxima >= n_required, "value": n_maxima,
                    "expected": expected}

    # Pattern 5: convergence-to-zero — "lim_{t→∞} VAR(t) → 0" or "VAR(t) → 0" or "VAR → 0"
    m = re.match(
        r"(?:lim[_\s]*\{?\s*t\s*(?:→|->)\s*(?:∞|inf(?:inity)?)\s*\}?\s*)?"
        r"([A-Za-z_]\w*)\s*(?:\(\s*t\s*\))?\s*(?:→|->)\s*0\s*$",
        expr, re.IGNORECASE,
    )
    if m:
        var = m.group(1)
        if var in var_to_idx:
            v_final = float(traj[var_to_idx[var], -1])
            v_init  = float(traj[var_to_idx[var], 0])
            ref = max(abs(v_init), 1e-10)
            passed = (v_final / ref) < 0.01
            return {"passed": bool(passed), "value": v_final, "expected": expected}

    return {"passed": None, "value": None, "expected": expected,
            "reason": "expression not recognized by baseline checker"}


# ==========================================================================
# FIGURES
# ==========================================================================

def fig_time_series(t_data, pred, var_names, data, integration_ok,
                    figures_dir, colors):
    fig, axes = plt.subplots(len(var_names), 1, figsize=(10, 3 * len(var_names)), sharex=True)
    if len(var_names) == 1:
        axes = [axes]
    for i, v in enumerate(var_names):
        ax = axes[i]
        if data is not None and v in data:
            ax.plot(t_data, data[v], "o", ms=2, color=colors[i % len(colors)],
                    alpha=0.6, label=f"{v} (observed)")
        if integration_ok:
            ax.plot(t_data, pred[v], "-", color=colors[i % len(colors)],
                    lw=1.5, label=f"{v} (model)")
        ax.set_ylabel(v)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time")
    title = "Time Series: Observed vs Model" if data is not None else "Simulated Time Series"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "time_series.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "time_series.pdf"), bbox_inches="tight")
    plt.close(fig)
    caption = ("Observed and predicted time series per variable."
               if data is not None
               else "Simulated trajectories per variable (no observed data).")
    return ("time_series", caption)


def fig_phase_portrait(pred, var_names, data, integration_ok, figures_dir, colors):
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    v1, v2 = var_names[0], var_names[1]
    if data is not None and v1 in data and v2 in data:
        ax.plot(data[v1], data[v2], "o-", ms=2, alpha=0.5, color=colors[0], label="observed")
    if integration_ok:
        ax.plot(pred[v1], pred[v2], "-", lw=1.5, color=colors[1], label="model")
    ax.set_xlabel(v1); ax.set_ylabel(v2)
    ax.set_title(f"Phase Portrait: {v1} vs {v2}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "phase_portrait.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "phase_portrait.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ("phase_portrait", f"Phase portrait for {v1} versus {v2}.")


def fig_residuals(t_data, pred, data, var_names, figures_dir, colors):
    # Only compute residuals for observed variables (those present in data dict).
    observed_var_names = [v for v in var_names if v in data]
    rmse_per_variable = {}
    autocorr_per_variable = {}
    n_panels = max(len(observed_var_names), 1)
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    for i, v in enumerate(observed_var_names):
        residuals = data[v] - pred[v]
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        if len(residuals) > 2:
            r_mean = float(np.mean(residuals))
            denom = float(np.sum((residuals - r_mean) ** 2))
            autocorr = float(
                np.sum((residuals[:-1] - r_mean) * (residuals[1:] - r_mean)) / denom
            ) if denom > 0 else 0.0
        else:
            autocorr = 0.0
        rmse_per_variable[v] = round(rmse, 6)
        autocorr_per_variable[v] = round(autocorr, 4)
        ax = axes[i]
        ax.plot(t_data, residuals, "-", color=colors[i % len(colors)], lw=0.8)
        ax.axhline(0, ls="-", color="gray", alpha=0.3)
        ax.set_ylabel(f"{v} residual")
        ax.set_title(f"{v}: RMSE={rmse:.4f}, lag-1 autocorr={autocorr:.3f}", fontsize=9)
    axes[-1].set_xlabel("Time")
    fig.suptitle("Residuals: Observed − Model", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "residuals.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "residuals.pdf"), bbox_inches="tight")
    plt.close(fig)
    return (
        ("residuals", "Observed minus predicted residuals over time."),
        {"rmse_per_variable": rmse_per_variable,
         "residual_lag1_autocorr": autocorr_per_variable},
    )


def fig_predicted_vs_observed(t_data, pred, data, var_names, figures_dir, colors):
    # data may contain only observed variables; latent variables appear as prediction only.
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    for i, v in enumerate(var_names):
        color = colors[i % len(colors)]
        if v in data:
            ax.plot(t_data, data[v], "-", color=color, lw=1.7, alpha=0.9)
        ax.plot(t_data, pred[v], "--", color=color, lw=1.5, alpha=0.9)
    variable_handles = [
        Line2D([0], [0], color=colors[i % len(colors)], lw=2, label=v)
        for i, v in enumerate(var_names)
    ]
    style_handles = [
        Line2D([0], [0], color="black", lw=1.8, linestyle="-", label="observed"),
        Line2D([0], [0], color="black", lw=1.8, linestyle="--", label="predicted"),
    ]
    var_legend = ax.legend(handles=variable_handles, title="Variable",
                            loc="upper right", fontsize=8)
    ax.add_artist(var_legend)
    ax.legend(handles=style_handles, title="Line style",
              loc="center right", fontsize=8)
    ax.set_xlabel("Time"); ax.set_ylabel("Value")
    ax.set_title("Predicted vs Observed: All Variables (latent shown as prediction only)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "predicted_vs_observed.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "predicted_vs_observed.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ("predicted_vs_observed",
            "Single time-axis overlay; observed solid, predicted dashed. Latent variables shown as prediction only.")


def fig_nullclines(best_eqs, var_names, traj, figures_dir, colors):
    """Two-variable null sets of d<v1>/dt = 0 and d<v2>/dt = 0."""
    v1, v2 = var_names[0], var_names[1]
    mins = traj.min(axis=1); maxs = traj.max(axis=1)
    widths = np.maximum(maxs - mins, 1e-3)
    x_lo, x_hi = mins[0] - 0.1 * widths[0], maxs[0] + 0.1 * widths[0]
    y_lo, y_hi = mins[1] - 0.1 * widths[1], maxs[1] + 0.1 * widths[1]
    xs = np.linspace(x_lo, x_hi, 200)
    ys = np.linspace(y_lo, y_hi, 200)
    X, Y = np.meshgrid(xs, ys)
    parsed = {
        var_names[i]: normalize_equation(best_eqs.get(f"d{var_names[i]}/dt", {}))
        for i in (0, 1)
    }

    def eval_grid(eq_var):
        Z = np.zeros_like(X)
        for c, term_str in parsed[eq_var]:
            term_val = np.ones_like(X)
            for var, power in parse_term_string(term_str):
                if var == v1:    term_val = term_val * X ** power
                elif var == v2:  term_val = term_val * Y ** power
                # Otherwise: term references a variable not in our 2D slice.
                # We can't draw the nullcline in that case — treat as constant
                # (multiply by 1).
            Z = Z + c * term_val
        return Z

    Z1 = eval_grid(v1); Z2 = eval_grid(v2)
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    ax.contour(X, Y, Z1, levels=[0], colors=colors[0], linewidths=1.8)
    ax.contour(X, Y, Z2, levels=[0], colors=colors[1], linewidths=1.8)
    ax.plot(traj[0], traj[1], "-", color="black", lw=0.8, alpha=0.5)
    handles = [
        Line2D([0], [0], color=colors[0], lw=2, label=f"d{v1}/dt = 0"),
        Line2D([0], [0], color=colors[1], lw=2, label=f"d{v2}/dt = 0"),
        Line2D([0], [0], color="black", lw=1, label="trajectory"),
    ]
    ax.legend(handles=handles, loc="best", fontsize=9)
    ax.set_xlabel(v1); ax.set_ylabel(v2)
    ax.set_title("Nullclines")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "nullclines.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "nullclines.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ("nullclines",
            f"Nullclines of d{v1}/dt and d{v2}/dt over the trajectory's box, with trajectory overlaid.")


def fig_sensitivity(best_eqs, var_names, y0, t_data, data, figures_dir, colors):
    all_coeffs = []
    for dv_key, eq in best_eqs.items():
        if not isinstance(eq, dict):
            continue
        for term_str, coef in eq.items():
            try:
                c = float(coef)
            except (TypeError, ValueError):
                continue
            if abs(c) > 1e-12:
                all_coeffs.append((dv_key, term_str, c))
    if not all_coeffs:
        return None
    t_span = (float(t_data[0]), float(t_data[-1]))
    n_coeffs = min(len(all_coeffs), 6)
    fig, axes = plt.subplots(
        n_coeffs, len(var_names),
        figsize=(4 * len(var_names), 3 * n_coeffs),
        squeeze=False,
    )
    for ci, (dv_key, term_str, base_coef) in enumerate(all_coeffs[:n_coeffs]):
        for scale in [0.5, 0.75, 1.0, 1.25, 1.5]:
            perturbed = {dk: dict(eq) for dk, eq in best_eqs.items()
                         if isinstance(eq, dict)}
            perturbed[dv_key][term_str] = base_coef * scale
            try:
                rhs_p = build_rhs(perturbed, var_names)
                ok, sol_y = safe_integrate(rhs_p, t_span, y0, t_data)
                if ok:
                    for vi, v in enumerate(var_names):
                        alpha = 0.3 if scale != 1.0 else 1.0
                        lw = 0.8 if scale != 1.0 else 1.5
                        axes[ci][vi].plot(t_data, sol_y[vi], lw=lw, alpha=alpha,
                                          label=f"×{scale}")
            except Exception:
                pass
        for vi, v in enumerate(var_names):
            if data is not None:
                axes[ci][vi].plot(t_data, data[v], "o", ms=1, alpha=0.3, color="black")
            axes[ci][vi].set_ylabel(v)
            if ci == 0:
                axes[ci][vi].set_title(v)
        axes[ci][0].set_ylabel(f"{dv_key}\n{term_label(term_str)}={base_coef:.4g}")
    for vi in range(len(var_names)):
        axes[-1][vi].set_xlabel("Time")
    axes[0][-1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Parameter Sensitivity (±50%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "sensitivity.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "sensitivity.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ("sensitivity",
            "Predicted trajectories under coefficient perturbations.")


def fig_signature_panel(signatures, signature_results, figures_dir):
    if not signatures:
        return None
    n = len(signatures)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 2.5 * rows), squeeze=False)
    for i, sig in enumerate(signatures):
        ax = axes[i // cols][i % cols]
        r = signature_results.get(sig["name"], {})
        passed = r.get("passed")
        if passed is True:    status, color = "PASS", "#00aa00"
        elif passed is False: status, color = "FAIL", "#cc3311"
        else:                 status, color = "UNCHECKED", "#888888"
        ax.text(0.05, 0.85, sig["name"], fontsize=11, weight="bold",
                transform=ax.transAxes)
        ax.text(0.05, 0.65, f"Expected: {sig['expected']}", fontsize=8,
                transform=ax.transAxes, wrap=True)
        v = r.get("value")
        if isinstance(v, (int, float)):
            ax.text(0.05, 0.45, f"Measured: {v:.4g}", fontsize=8,
                    transform=ax.transAxes)
        ax.text(0.05, 0.25, status, fontsize=14, weight="bold", color=color,
                transform=ax.transAxes)
        if "reason" in r and passed is None:
            ax.text(0.05, 0.1, f"({r['reason']})", fontsize=7,
                    transform=ax.transAxes, color="gray")
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Dynamical Signature Checks", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "signature_panel.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figures_dir, "signature_panel.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ("signature_panel",
            "Pass/fail summary of each dynamical signature from lit_review.md.")


# ==========================================================================
# MAIN
# ==========================================================================

def main():
    args = parse_args()
    setup_path = os.path.abspath(args.setup)
    results_path = os.path.abspath(args.results)
    context_path = os.path.abspath(args.context)
    lit_review_path = os.path.abspath(args.lit_review) if args.lit_review else None
    figures_dir = os.path.abspath(args.figures_dir)
    diagnostics_path = os.path.abspath(args.diagnostics)

    for p in (setup_path, results_path):
        if not os.path.exists(p):
            print(f"ERROR: input not found: {p}", file=sys.stderr)
            return 2

    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(os.path.dirname(diagnostics_path) or ".", exist_ok=True)

    with open(setup_path) as f:
        setup = yaml.safe_load(f)
    with open(results_path) as f:
        results = json.load(f)
    ctx = parse_context_md(context_path)

    mode = setup.get("mode")
    if mode not in ("data_anchored", "constraint_only"):
        print(
            f"ERROR: setup.yaml must declare mode as 'data_anchored' or "
            f"'constraint_only' (got {mode!r}). The report no longer falls "
            f"back to results.json or context.md — mode is a single source "
            f"of truth in setup.yaml.",
            file=sys.stderr,
        )
        return 2
    print(f"Mode: {mode}")

    var_names = [v["name"] for v in setup["variables"]]
    best_eqs = results.get("best_equations") or {}

    data = None
    if mode == "data_anchored":
        data_file = resolve_data_file(setup_path, setup.get("data_file"))
        if not data_file or not os.path.exists(data_file):
            print(f"ERROR: data file missing for data_anchored mode: {data_file}",
                  file=sys.stderr)
            return 2
        time_col = setup.get("time_column", "t")
        df = pd.read_csv(data_file, sep=None, engine="python")
        t_data = df[time_col].values.astype(float)
        t_data = t_data - t_data[0]
        observed_names = [v for v in var_names if v in df.columns]
        latent_names = [v for v in var_names if v not in df.columns]
        if latent_names:
            print(f"  Latent variables (not in CSV): {latent_names}")
        data = {v: df[v].values.astype(float) for v in observed_names}
        # For figures, only observed variables appear as data overlays.
        # Latent variables are shown only as model predictions.
        y0_sim = setup.get("simulation", {}) or {}
        y0_configured = y0_sim.get("y0")
        if y0_configured and len(y0_configured) == len(var_names):
            y0 = [float(x) for x in y0_configured]
        else:
            y0 = [
                float(data[v][0]) if v in data else 0.1
                for v in var_names
            ]
    else:
        sim = setup.get("simulation", {}) or {}
        t_start = float(sim.get("t_start", 0.0))
        t_end = float(sim.get("t_end", 50.0))
        n_points = int(sim.get("n_points", 200))
        t_data = np.linspace(t_start, t_end, n_points)
        y0_vals = sim.get("y0")
        if y0_vals is None:
            y0 = [1.0] * len(var_names)
        else:
            if len(y0_vals) != len(var_names):
                print(f"ERROR: simulation.y0 has {len(y0_vals)} entries, "
                      f"expected {len(var_names)}", file=sys.stderr)
                return 2
            y0 = [float(x) for x in y0_vals]

    t_span = (float(t_data[0]), float(t_data[-1]))
    integration_ok = False
    rhs = None
    pred = {v: np.full_like(t_data, np.nan, dtype=float) for v in var_names}
    try:
        rhs = build_rhs(best_eqs, var_names)
        ok, sol_y = safe_integrate(rhs, t_span, y0, t_data)
        if ok:
            pred = {v: sol_y[i] for i, v in enumerate(var_names)}
            integration_ok = True
    except Exception as e:
        print(f"  build_rhs / integration failed: {e}")

    colors = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE", "#EE3377"]
    figures_written = []
    diagnostics = {}

    figures_written.append(
        fig_time_series(t_data, pred, var_names, data, integration_ok,
                        figures_dir, colors)
    )

    if len(var_names) >= 2:
        figures_written.append(
            fig_phase_portrait(pred, var_names, data, integration_ok,
                               figures_dir, colors)
        )

    if mode == "data_anchored":
        if integration_ok:
            entry, diag = fig_residuals(t_data, pred, data, var_names,
                                        figures_dir, colors)
            figures_written.append(entry)
            diagnostics.update(diag)
            figures_written.append(
                fig_predicted_vs_observed(t_data, pred, data, var_names,
                                          figures_dir, colors)
            )
    else:
        traj = np.array([pred[v] for v in var_names])

        # Basic checks always run; integration failure produces None values.
        if integration_ok:
            diagnostics["basic_checks"] = _compute_basic_checks(traj, var_names)
        else:
            diagnostics["basic_checks"] = {
                "bounded":    {"passed": None, "value": None, "reason": "integration failed"},
                "positive":   {"passed": None, "value": None, "reason": "integration failed"},
                "oscillates": {"passed": None, "value": None, "reason": "integration failed"},
            }

        if integration_ok and len(var_names) == 2:
            try:
                figures_written.append(
                    fig_nullclines(best_eqs, var_names, traj, figures_dir, colors)
                )
            except Exception as e:
                print(f"  nullclines failed: {e}")

        # Named signature checks — conditional on lit_review.md having the section.
        signatures = parse_signatures(lit_review_path)
        if not signatures and lit_review_path:
            print(f"  WARNING: no Dynamical signatures section found in {lit_review_path}")

        # For convergence-to-zero signatures the default t_end may be too short.
        # Re-integrate to 10× t_end (capped at 5000) for signature checking only;
        # figures still use the original trajectory.
        sig_t, sig_traj = t_data, traj
        if integration_ok and rhs is not None and mode == "constraint_only":
            t_end_ext = min(max(10.0 * float(t_data[-1]), 500.0), 5000.0)
            if t_end_ext > float(t_data[-1]):
                t_ext = np.linspace(float(t_data[0]), t_end_ext, 500)
                ok_ext, sol_ext = safe_integrate(
                    rhs, (float(t_data[0]), t_end_ext), y0, t_ext
                )
                if ok_ext:
                    sig_t, sig_traj = t_ext, sol_ext
                    print(f"  Extended integration to t={t_end_ext:.0f} for signature checks.")

        signature_results = {}
        if integration_ok and signatures:
            for sig in signatures:
                signature_results[sig["name"]] = check_signature(
                    sig["expected"], sig_t, sig_traj, var_names,
                )
        elif signatures:
            for sig in signatures:
                signature_results[sig["name"]] = {
                    "passed": None, "value": None,
                    "expected": sig["expected"], "reason": "integration failed",
                }
        if signatures:
            entry = fig_signature_panel(signatures, signature_results, figures_dir)
            if entry is not None:
                figures_written.append(entry)
        diagnostics["signature_checks"] = signature_results

    if integration_ok and best_eqs:
        try:
            entry = fig_sensitivity(best_eqs, var_names, y0, t_data,
                                    data, figures_dir, colors)
            if entry is not None:
                figures_written.append(entry)
        except Exception as e:
            print(f"  sensitivity failed: {e}")

    # Coefficient sign audit — systematic sign report for every discovered term.
    # Enables downstream detection of sign flips without reading raw coefficients.
    if best_eqs:
        diagnostics["coefficient_signs"] = {
            eq_key: {
                term: ("positive" if coeff > 1e-10 else "negative" if coeff < -1e-10 else "zero")
                for term, coeff in terms.items()
            }
            for eq_key, terms in best_eqs.items()
        }

    # Always write diagnostics.json so downstream agents can rely on it.
    if mode == "data_anchored" and not diagnostics:
        diagnostics = {
            "rmse_per_variable": {},
            "residual_lag1_autocorr": {},
            "_status": "integration_failed",
        }
    with open(diagnostics_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"Wrote: {diagnostics_path}")

    index_path = os.path.join(figures_dir, "figure_index.md")
    with open(index_path, "w") as f:
        f.write("# Figure Index\n\n")
        for name, caption in figures_written:
            f.write(f"- `{name}.png` / `{name}.pdf`: {caption}\n")
    print(f"Wrote: {index_path}")
    print(f"Figures saved to: {figures_dir}/")

    if args.summary:
        session_name = os.path.basename(os.path.dirname(setup_path)) or "session"
        write_summary_md(args.summary, session_name, mode, ctx, setup, results,
                          diagnostics, var_names, figures_written)
        print(f"Wrote: {args.summary}")

    if not integration_ok and mode == "constraint_only":
        print("ERROR: ODE integration failed — discovered system is numerically unstable.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())