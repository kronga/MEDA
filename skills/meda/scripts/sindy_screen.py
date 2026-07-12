"""
sindy_screen.py — SINDy derivative screening for ODE structure identification.

Identifies which polynomial terms best explain the observed derivatives using
Sequential Thresholded Least Squares (STRidge, Brunton et al. 2016). Produces
a data-driven seed for the GA when confidence is sufficient, without
requiring domain knowledge.

Usage (CLI):
    python sindy_screen.py --data DATA.csv --vars x1 x2 x3 \\
        --time-col time --max-degree 2 --threshold 0.05 \\
        --output sindy_screen.json

Usage (library, from main.py):
    from sindy_screen import run_sindy
    result = run_sindy(data_file, time_col, var_names, max_degree=2)

Algorithm:
    1. Load data, normalize each variable to [0, 1].
    2. Estimate derivatives via Savitzky-Golay filter.
    3. Build polynomial feature library (shared with equations.generate_terms).
    4. Run STRidge per variable to identify sparse active terms.
    5. Rescale coefficients back to original units.
    6. Report R² per equation and assign overall confidence.
"""

from __future__ import annotations
import argparse
import json
import sys
import os
import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
    from sklearn.metrics import r2_score
except ImportError as e:
    print(f"Missing dependency: {e}. Install scipy and scikit-learn.", file=sys.stderr)
    sys.exit(1)

from term_parser import parse_term, generate_terms, denormalize_coefficient


# Threshold defaults — aligned across CLI and library use.
DEFAULT_THRESHOLD = 0.05
DEFAULT_SMOOTHING_WINDOW = 7


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_data(data_file: str, time_col: str, var_names: list[str]):
    df = pd.read_csv(data_file, sep=None, engine="python")
    required = [time_col] + var_names
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Error: columns {missing} not in {data_file}", file=sys.stderr)
        print(f"  Available: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)
    df = df[required].dropna()
    t = df[time_col].values.astype(float)
    t = t - t[0]
    y = df[var_names].values.T.astype(float)
    return t, y


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

def normalize(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales = y.max(axis=1).copy()
    scales[scales < 1e-10] = 1.0
    return y / scales[:, np.newaxis], scales


def rescale_coefficient(coeff: float, term: str, eq_var: str,
                        scale_map: dict[str, float]) -> float:
    """Convert a coefficient from normalized space back to original units.

    Thin wrapper over term_parser.denormalize_coefficient (the shared inverse).
    """
    return denormalize_coefficient(coeff, term, eq_var, scale_map)


# --------------------------------------------------------------------------
# Derivative estimation
# --------------------------------------------------------------------------

def estimate_derivatives(y_norm: np.ndarray, t: np.ndarray,
                         smoothing_window: int = DEFAULT_SMOOTHING_WINDOW) -> np.ndarray:
    diffs = np.diff(t)
    dt = np.median(diffs)
    step_cv = np.std(diffs) / max(dt, 1e-10)

    n_pts = y_norm.shape[1]
    window = smoothing_window if smoothing_window % 2 == 1 else smoothing_window + 1
    window = min(window, n_pts if n_pts % 2 == 1 else n_pts - 1)
    window = max(window, 5)

    dydt = np.zeros_like(y_norm)
    for i in range(y_norm.shape[0]):
        if step_cv < 0.05 and window <= n_pts:
            dydt[i] = savgol_filter(y_norm[i], window_length=window,
                                    polyorder=3, deriv=1, delta=dt)
        else:
            dydt[i] = np.gradient(y_norm[i], t)
    return dydt


# --------------------------------------------------------------------------
# Feature matrix
# --------------------------------------------------------------------------

def build_feature_matrix(y_norm: np.ndarray, var_names: list[str],
                         terms: list[str]) -> np.ndarray:
    """Build Theta of shape (n_pts, n_terms) from (n_vars, n_pts) state."""
    n_pts = y_norm.shape[1]
    state = {v: y_norm[i] for i, v in enumerate(var_names)}
    Theta = np.zeros((n_pts, len(terms)))
    for j, term in enumerate(terms):
        if term == "1":
            Theta[:, j] = 1.0
            continue
        col = np.ones(n_pts)
        for var, power in parse_term(term):
            col = col * (state[var] ** power)
        Theta[:, j] = col
    return Theta


# --------------------------------------------------------------------------
# Sequential Thresholded Least Squares (STRidge)
# --------------------------------------------------------------------------

def stridge(Theta: np.ndarray, target: np.ndarray,
            threshold: float = DEFAULT_THRESHOLD, max_iter: int = 20) -> np.ndarray:
    """Sequential Thresholded Least Squares (Brunton et al. 2016).

    More robust than LASSO for recovering bilinear interaction terms — it
    does unconstrained least squares then hard-thresholds, rather than L1
    shrinkage that can preferentially zero out cross-product terms.
    """
    n_terms = Theta.shape[1]
    coef = np.linalg.lstsq(Theta, target, rcond=None)[0]

    for _ in range(max_iter):
        active = np.abs(coef) >= threshold
        if not np.any(active):
            break
        coef_new = np.zeros(n_terms)
        coef_new[active] = np.linalg.lstsq(
            Theta[:, active], target, rcond=None
        )[0]
        if np.allclose(coef_new, coef, atol=1e-10):
            break
        coef = coef_new

    return coef


# --------------------------------------------------------------------------
# Conservation-aware feature reduction
# --------------------------------------------------------------------------

def detect_conserved_sum(y: np.ndarray, tol: float = 0.02) -> bool:
    total = y.sum(axis=0)
    return float(np.std(total)) / max(float(np.mean(total)), 1e-10) < tol


def independent_variables(y_norm: np.ndarray, var_names: list[str],
                          conserved: bool) -> list[str]:
    """Drop the last variable from the feature library if total is conserved."""
    if conserved and len(var_names) > 1:
        return var_names[:-1]
    return var_names


# --------------------------------------------------------------------------
# Main SINDy routine (library entry point)
# --------------------------------------------------------------------------

def run_sindy(data_file: str, time_col: str, var_names: list[str],
              max_degree: int = 2, threshold: float = DEFAULT_THRESHOLD,
              smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
              conservation_tolerance: float = 0.02) -> dict:
    """Full SINDy pipeline using STRidge.

    Returns a result dict with:
        variables, terms, equations (original-scale coefficients),
        r2_scores, confidence, notes.

    The `equations` field is directly usable as a GA seed.
    """
    t, y = load_data(data_file, time_col, var_names)
    y_norm, scales = normalize(y)
    scale_map = {v: float(scales[i]) for i, v in enumerate(var_names)}

    dydt_norm = estimate_derivatives(y_norm, t, smoothing_window)

    conserved = detect_conserved_sum(y, tol=conservation_tolerance)
    feature_vars = independent_variables(y_norm, var_names, conserved)
    notes_prefix = []
    if conserved and len(feature_vars) < len(var_names):
        notes_prefix.append(f"Conserved sum detected — dropping '{var_names[-1]}' "
                            f"from feature library to avoid rank deficiency")

    terms = generate_terms(feature_vars, max_degree)
    Theta = build_feature_matrix(y_norm, feature_vars, terms)

    equations = {}
    r2_scores = {}
    notes = list(notes_prefix)

    for i, var in enumerate(var_names):
        target = dydt_norm[i]
        coef = stridge(Theta, target, threshold=threshold)
        pred = Theta @ coef
        r2 = float(r2_score(target, pred))
        r2_scores[f"d{var}/dt"] = round(r2, 4)

        eq = {}
        for j, term in enumerate(terms):
            c_norm = coef[j]
            if abs(c_norm) > 1e-12:
                c_orig = rescale_coefficient(c_norm, term, var, scale_map)
                if abs(c_orig) > 1e-15:
                    eq[term] = round(float(c_orig), 8)
        equations[f"d{var}/dt"] = eq

        if not eq:
            notes.append(f"d{var}/dt: no active terms found — threshold may be too high")
        if r2 < 0.5:
            notes.append(f"d{var}/dt: low R²={r2:.2f} — derivative estimate may be noisy")

    for eq_key, eq in equations.items():
        bilinear = [t for t in eq if "*" in t]
        if bilinear:
            notes.append(f"{eq_key}: bilinear term(s) detected: {bilinear}")

    r2_vals = list(r2_scores.values())
    median_r2 = float(np.median(r2_vals))
    all_nonempty = all(len(eq) > 0 for eq in equations.values())

    if median_r2 >= 0.85 and all_nonempty:
        confidence = "high"
    elif median_r2 >= 0.60 and all_nonempty:
        confidence = "medium"
    else:
        confidence = "low"
        notes.append(f"Low confidence (median R²={median_r2:.2f}) — "
                     "SINDy seed may not be reliable; use literature seed instead")

    return {
        "variables": var_names,
        "max_degree": max_degree,
        "threshold": threshold,
        "smoothing_window": smoothing_window,
        "terms": terms,
        "equations": equations,
        "r2_scores": r2_scores,
        "median_r2": round(median_r2, 4),
        "confidence": confidence,
        "notes": notes,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _tuning_from_setup(setup_path: str | None) -> tuple[int, float]:
    """Return (smoothing_window, conservation_tolerance) from setup.yaml's
    tuning block, falling back to module defaults."""
    if not setup_path:
        return DEFAULT_SMOOTHING_WINDOW, 0.02
    try:
        import yaml
        with open(setup_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, ImportError):
        return DEFAULT_SMOOTHING_WINDOW, 0.02
    block = cfg.get("tuning") or {}
    return (
        int(block.get("sindy_smoothing_window", DEFAULT_SMOOTHING_WINDOW)),
        float(block.get("sindy_conservation_tolerance", 0.02)),
    )


def main():
    ap = argparse.ArgumentParser(description="SINDy derivative screening")
    ap.add_argument("--data", required=True, help="CSV data file")
    ap.add_argument("--vars", nargs="+", required=True, help="Variable names")
    ap.add_argument("--time-col", default="time", help="Time column name")
    ap.add_argument("--max-degree", type=int, default=2, help="Max polynomial degree")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="STRidge hard-threshold on normalized coefficients")
    ap.add_argument("--smoothing-window", type=int, default=None,
                    help="Savitzky-Golay window length (odd, >= 5); "
                         "defaults from --setup tuning block or 7")
    ap.add_argument("--conservation-tolerance", type=float, default=None,
                    help="Relative tolerance for detect_conserved_sum; "
                         "defaults from --setup tuning block or 0.02")
    ap.add_argument("--setup", default=None,
                    help="Optional path to setup.yaml — populates defaults "
                         "for --smoothing-window and --conservation-tolerance "
                         "from its 'tuning' block")
    ap.add_argument("--output", required=True, help="Output JSON path")
    args = ap.parse_args()

    default_window, default_cons_tol = _tuning_from_setup(args.setup)
    smoothing_window = args.smoothing_window if args.smoothing_window is not None else default_window
    conservation_tol = args.conservation_tolerance if args.conservation_tolerance is not None else default_cons_tol

    result = run_sindy(
        data_file=args.data,
        time_col=args.time_col,
        var_names=args.vars,
        max_degree=args.max_degree,
        threshold=args.threshold,
        smoothing_window=smoothing_window,
        conservation_tolerance=conservation_tol,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"SINDy screening complete — confidence: {result['confidence']} "
          f"(median R²: {result['median_r2']})")
    for eq_key, eq in result["equations"].items():
        terms_str = " + ".join(f"{c:+.6f}*{t}" for t, c in eq.items()) or "0"
        print(f"  {eq_key} = {terms_str}")
    for note in result["notes"]:
        print(f"  NOTE: {note}")


if __name__ == "__main__":
    main()
