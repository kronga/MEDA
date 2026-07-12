"""
data_fit.py — Integrate a candidate ODE and compare to observed data.

Convention: sol_y shape is (n_vars, n_points) to match scipy.

Integrators return a `status` string ("ok" on success, an error category on
failure) so the GA can aggregate failure modes across the run and surface
them in results.json. The previous behavior — silently returning None and
zero-scoring the candidate — masked correctness bugs (e.g., a model the GA
discovered always diverges; users could not tell from the score alone).
"""

from __future__ import annotations
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate import IntegrationWarning
from equations import compile_system, eval_compiled


# ==========================================================================
# ODE INTEGRATION
# ==========================================================================

def integrate_system(system, variables, y0, t_span, t_eval, max_step=None):
    """
    Integrate an ODE system forward in time using RK45.

    max_step: if None, scale to the data's time span (span/100). Previously
    hardcoded to 1.0, which was pathologically slow for t spans >> 1 and
    effectively unbounded for t spans << 1.

    Uses per-variable absolute tolerances scaled to each variable's initial
    magnitude to handle high-dynamic-range systems.

    Returns:
        t:      1D array of time points (None on failure)
        sol_y:  2D array (n_vars, n_points) (None on failure)
        status: "ok" on success, otherwise one of
                "diverged", "step_limit", "unsuccessful",
                "shape_mismatch", "exception:<msg>"
    """
    compiled = compile_system(system, variables)
    atol = np.maximum(np.abs(y0) * 1e-4, 1e-5)

    if max_step is None:
        span = float(t_span[1] - t_span[0])
        max_step = span / 100.0 if span > 0 else np.inf

    step_count = [0]

    def ode_func(t, y):
        if np.any(np.abs(y) > 1e8):
            raise RuntimeError("trajectory diverged")
        step_count[0] += 1
        if step_count[0] > 50_000:
            raise RuntimeError("step limit exceeded")
        return eval_compiled(compiled, y)

    try:
        # Only scipy's IntegrationWarning is noise here; other warnings
        # (numerical, division-by-zero, etc.) should surface in the log.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            sol = solve_ivp(
                ode_func, t_span, y0,
                t_eval=t_eval, method='RK45',
                max_step=max_step, rtol=1e-3, atol=atol
            )
        if sol.success and sol.y.shape[1] == len(t_eval):
            return sol.t, sol.y, "ok"
        if not sol.success:
            return None, None, "unsuccessful"
        return None, None, "shape_mismatch"
    except RuntimeError as e:
        msg = str(e)
        if "diverged" in msg:
            return None, None, "diverged"
        if "step limit" in msg:
            return None, None, "step_limit"
        return None, None, f"exception:{type(e).__name__}"
    except Exception as e:
        return None, None, f"exception:{type(e).__name__}"


# ==========================================================================
# SHARED SCORING UTILITIES
# ==========================================================================

def _validate_prediction(predicted, observed):
    """Check that a prediction is usable: finite, not exploded."""
    if predicted is None:
        return False
    if np.any(~np.isfinite(predicted)):
        return False
    data_scale = np.max(np.abs(observed)) + 1.0
    if np.max(np.abs(predicted)) > data_scale * 100:
        return False
    return True


def _compute_prediction_scores(predicted, observed):
    """Smooth fit-quality score, normalized-RMSE score, and raw RMSE.

    Both inputs have shape (n_vars, n_points).

    Scoring choices:
    - "r2_score" name is historical — it's actually a smooth 1/(1 + ss_res/ss_tot)
      mapping, not the textbook R². True R² can be negative; this stays in (0, 1]
      and gives the GA a usable gradient even when ss_res > ss_tot (predictions
      worse than the mean baseline). Renaming would break checkpoints, so the
      name is kept but documented.
    - RMSE: normalized by a *robust* scale (median |y| plus range),
      so a single transient spike doesn't dominate the normalizer.
    """
    rmse_per_var = np.sqrt(np.mean((predicted - observed) ** 2, axis=1))
    rmse = float(np.mean(rmse_per_var))

    # Smooth fit-quality per variable — no negative-R² floor
    ss_res = np.sum((predicted - observed) ** 2, axis=1)
    mean_obs = np.mean(observed, axis=1, keepdims=True)
    ss_tot = np.sum((observed - mean_obs) ** 2, axis=1) + 1e-10
    r2_score = float(np.mean(1.0 / (1.0 + ss_res / ss_tot)))

    # Robust scale: max(median |y|, range). Resistant to spikes.
    median_abs = np.median(np.abs(observed), axis=1)
    var_range = np.max(observed, axis=1) - np.min(observed, axis=1)
    robust_scale = np.maximum(median_abs, var_range * 0.1) + 1e-10
    rmse_norm = rmse_per_var / robust_scale
    rmse_score = float(np.mean(1.0 / (1.0 + rmse_norm)))

    return r2_score, rmse_score, rmse


# ==========================================================================
# DATA FIT (training)
# ==========================================================================

def compute_data_fit(system, variables, t_data, observed_y, w_r2=0.5, w_rmse=0.5,
                     y0=None, obs_indices=None):
    """
    Integrate from y0 and score against observations.

    observed_y: shape (n_obs, n_points) where n_obs <= len(variables).
                When obs_indices is None, n_obs must equal len(variables)
                and scoring covers all variables (original behaviour).

    y0: initial state for all variables, shape (len(variables),).
        If None, inferred from observed_y[:, 0] (requires obs_indices is None
        and n_obs == len(variables)).

    obs_indices: list of int — which rows of the integrated trajectory
        (indexed into `variables`) correspond to the rows of `observed_y`.
        When provided, only those rows are scored against observed_y.
        The full trajectory is still returned.

    Returns:
        score:     float 0..1  (1 = perfect)
        rmse:      float
        predicted: (len(variables), n_points) or None
        status:    "ok" on success; "validation_failed" if the trajectory was
                   integrated but failed the finiteness/scale check;
                   otherwise the underlying integrator status.
    """
    if y0 is None:
        # Legacy path: observed_y must cover all variables, in variable order.
        # With obs_indices set, observed_y has only n_obs < len(variables) rows,
        # so inferring y0 from it would build a wrong-shaped initial state and
        # silently corrupt the integration. Require an explicit y0 instead.
        if obs_indices is not None:
            raise ValueError(
                "y0 must be provided when obs_indices is set: observed_y does "
                "not cover all variables, so the initial state cannot be inferred."
            )
        if observed_y.shape[0] != len(variables):
            raise ValueError(
                f"cannot infer y0: observed_y has {observed_y.shape[0]} rows but "
                f"there are {len(variables)} variables; pass y0 explicitly."
            )
        y0 = observed_y[:, 0]
    t_span = (float(t_data[0]), float(t_data[-1]))

    _, predicted, status = integrate_system(system, variables, y0, t_span, t_data)

    # When obs_indices is given, extract only those rows for validation and scoring.
    # This supports partially-observed systems where latent variables are not in the data.
    if obs_indices is not None and predicted is not None:
        predicted_obs = predicted[obs_indices, :]
    else:
        predicted_obs = predicted

    if not _validate_prediction(predicted_obs, observed_y):
        # Distinguish "integrator returned a trajectory that failed our
        # finiteness/scale check" from "integrator itself failed."
        return 0.0, float('inf'), None, (
            "validation_failed" if status == "ok" else status
        )

    r2_score, rmse_score, rmse = _compute_prediction_scores(predicted_obs, observed_y)

    total_w = w_r2 + w_rmse
    if total_w <= 0:
        return 0.0, rmse, predicted, status
    score = (w_r2 * r2_score + w_rmse * rmse_score) / total_w

    return score, rmse, predicted, status


# ==========================================================================
# SIMULATE-ONLY (constraint_only mode)
# ==========================================================================

def simulate_system(system, variables, y0, t_eval):
    """Integrate the system from y0 over t_eval, with no observed data.

    Used in constraint_only mode: constraints need a trajectory to evaluate
    against, but there is no observed data to compare to. This is the
    minimal forward simulation.

    Returns:
        sol:    trajectory (n_vars, n_points), or None on failure
        status: "ok" on success; "non_finite" if any value is non-finite;
                "absolute_cap" if any |value| > 1e10; otherwise the
                underlying integrator status.
    """
    t_eval = np.asarray(t_eval, dtype=float)
    t_span = (float(t_eval[0]), float(t_eval[-1]))
    _, sol, status = integrate_system(system, variables,
                                      np.asarray(y0, dtype=float),
                                      t_span, t_eval)
    if sol is None:
        return None, status
    if np.any(~np.isfinite(sol)):
        return None, "non_finite"
    if np.max(np.abs(sol)) > 1e10:
        return None, "absolute_cap"
    return sol, status
