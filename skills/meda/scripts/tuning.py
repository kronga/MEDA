"""
tuning.py — Run-time tunables shared across the pipeline.

Defaults are the values the system was originally tuned on, so leaving the
`tuning:` block out of setup.yaml keeps existing behavior. The loader in
`main.load_setup` reads `setup.yaml:tuning:` and replaces the active values
once at startup. Consumers (constraint evaluators in equations.py, the
adaptive-weight loop in ga.py, the SINDy and explorer scripts) call
`tuning.get()` at evaluation time.

Module-level mutable state is the simplest plumbing for "configured once,
read in many leaf functions" — passing the dataclass through every
constraint evaluator would be intrusive without buying anything.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Tuning:
    # Fraction of the trajectory tail used by `c_value_converges_to` and
    # `c_value_converges_to_finite_positive` to judge whether a trajectory
    # has settled. Lower → more sensitive to late dynamics.
    convergence_tail_fraction: float = 0.2

    # Sensitivity-test thresholds used by rate-`increases_with` /
    # `decreases_with` constraints. A perturbation is considered meaningful
    # only when (a) the local rate scale exceeds `sensitivity_min_scale`
    # AND (b) the bump from the perturbation exceeds
    # `sensitivity_min_relative` of that scale. Prevents near-zero
    # coefficients from gaming the test.
    sensitivity_min_relative: float = 1e-3
    sensitivity_min_scale: float = 1e-3

    # Default minimum local-maxima count when an "oscillates" constraint
    # does not specify a target.
    oscillation_min_peaks_default: int = 2

    # Number of standard deviations beyond which `explore_baseline` flags
    # a derivative spike as an outlier.
    outlier_std_threshold: float = 5.0

    # Savitzky–Golay window length for `sindy_screen` derivative smoothing.
    # Must be odd; the script clamps to its valid range.
    sindy_smoothing_window: int = 7

    # Tolerance for `sindy_screen.detect_conserved_sum` — fraction of the
    # initial sum that the running sum may drift before conservation is
    # rejected.
    sindy_conservation_tolerance: float = 0.02

    # Lower and upper bounds for `ga.adapt_constraint_weights`. Per-run
    # adaptation never pushes a constraint weight outside this range.
    adaptive_weight_min: float = 0.1
    adaptive_weight_max: float = 5.0

    # Minimum |coefficient| for a term to satisfy a `subject: term` sign
    # constraint ("positive", "negative", or "nonzero"). Coefficients below
    # this floor earn no constraint credit even if their sign is correct.
    # In abs_max-normalized space a coefficient of 1e-3 contributes ≤0.1%
    # of typical dominant terms and is dynamically negligible.
    term_presence_min_magnitude: float = 1e-3

    # `ga.adapt_constraint_weights`: a non-term constraint whose population-mean
    # satisfaction exceeds `adaptive_weight_relax_above` has its weight scaled
    # by `adaptive_weight_relax_factor` (<1, relaxed); below
    # `adaptive_weight_boost_below` it is scaled by `adaptive_weight_boost_factor`
    # (>1, reinforced). Results stay within [adaptive_weight_min, _max].
    adaptive_weight_relax_above: float = 0.9
    adaptive_weight_boost_below: float = 0.3
    adaptive_weight_relax_factor: float = 0.9
    adaptive_weight_boost_factor: float = 1.1

    # `c_value_converges_to_finite_positive`: the settled tail mean must be at
    # least this fraction of the trajectory's max value to count as a meaningful
    # positive equilibrium rather than a decay toward zero.
    equilibrium_min_fraction: float = 0.05

    # `_count_local_maxima` (oscillation constraints): scipy `find_peaks`
    # prominence as a fraction of the trajectory range. Larger → only stronger
    # peaks are counted.
    oscillation_peak_prominence: float = 0.05

    # `ga` constraint-stall warning (diagnostic only — does not change the
    # search): every `stall_check_every` generations, warn if the best
    # constraint score is below `stall_constraint_threshold`.
    stall_constraint_threshold: float = 0.6
    stall_check_every: int = 20


_active = Tuning()


def get() -> Tuning:
    return _active


def set_active(t: Tuning) -> None:
    global _active
    _active = t


def from_setup(cfg: dict) -> Tuning:
    """Build a Tuning from the `tuning:` block of a setup.yaml dict.

    Unknown keys raise so a typo doesn't silently fall back to defaults.
    """
    block = cfg.get("tuning") or {}
    if not isinstance(block, dict):
        raise ValueError(
            f"setup: 'tuning' must be a mapping, got {type(block).__name__}."
        )
    defaults = Tuning()
    known = set(defaults.__dataclass_fields__.keys())
    # accept legacy nested name for adaptive weight bounds
    if "adaptive_weight_bounds" in block:
        bounds = block.pop("adaptive_weight_bounds")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(isinstance(x, (int, float)) for x in bounds)):
            raise ValueError(
                f"setup: tuning.adaptive_weight_bounds must be [min, max], "
                f"got {bounds!r}."
            )
        block["adaptive_weight_min"], block["adaptive_weight_max"] = bounds
    unknown = set(block) - known
    if unknown:
        raise ValueError(
            f"setup: unknown tuning key(s) {sorted(unknown)}. "
            f"Known: {sorted(known)}."
        )
    merged = {**defaults.__dict__, **block}
    return Tuning(**merged)
