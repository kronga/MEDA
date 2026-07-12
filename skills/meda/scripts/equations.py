"""
equations.py — Equation representation and constraint evaluation.

An equation is a dict: term_string -> coefficient
    {"H": 1.2, "H*P": -0.5}

A system is a dict: "d<var>/dt" -> equation
    {"dH/dt": {"H": 1.2, "H*P": -0.5}, "dP/dt": {"P": -0.8}}

Constraint grammar (mirrors formalizer.md):
    subject: "value"   relations: gt, gt_or_eq, lt, lt_or_eq, converges_to,
                                  converges_to_finite_positive
    subject: "rate"    relations: gt, gt_or_eq, lt, lt_or_eq, eq,
                                  increases_with, decreases_with, changes_sign
                                  changes_sign checks the rate takes both signs
                                  as `target` (a variable name) is swept — the
                                  threshold-crossing signature of Allee/bistable
                                  systems, which one-sided inequalities can't
                                  express.
    subject: "ratio"   relations: gt, gt_or_eq, lt, lt_or_eq,
                                  increases_with, decreases_with
    subject: "special" relations: sum_conserved, sum_rate_conserved, oscillates
    subject: "term"    relations: present
                                  Checks that a specific monomial has the required
                                  sign in the named equation. Fields: variable
                                  (which d<var>/dt to inspect), term (monomial
                                  string), sign ("positive", "negative", "nonzero").

Note: gt_or_eq / lt_or_eq are supported here for completeness but the
formalizer.md grammar lists only the strict variants. For continuous
quantities the strict and non-strict checks agree everywhere except on a
measure-zero set; downstream agents prefer the strict form for simplicity.
The non-strict evaluators are kept so old problem.json files keep working.

Design:
- Term parsing lives in term_parser.py. Evaluators here work with compiled
  (index-based) instructions for speed.
- Each constraint evaluator is called with a pre-compiled system; the caller
  (evaluate_all_constraints) is responsible for compiling once.
- Constraint scores are continuous in [0, 1] wherever possible — binary
  cliff-style scores are smoothed where it gives the GA a usable gradient.
- Sensitivity analysis samples from a grid over the observed state-space box
  as well as from the trajectory, so constraints discriminate equations that
  agree on the observed manifold but disagree off it.
"""

from __future__ import annotations
import operator
import re
import numpy as np
from dataclasses import dataclass, field
from typing import Union

from term_parser import parse_term, generate_terms as _generate_terms, canonicalize_term_string
from constants import ACTIVE_COEFF_THRESHOLD, SENSITIVITY_MIN_SCALE, SENSITIVITY_MIN_RELATIVE
import tuning


# Re-export for callers that historically imported it from here
generate_terms = _generate_terms


# A derivative key has the form "d<var>/dt" where <var> matches the same
# identifier grammar as term_parser. Centralized here so every caller —
# normalization, denormalization, equation-term-exclude, GA mutation —
# parses the key the same way.
_EQ_KEY_RE = re.compile(r"^d([A-Za-z_][A-Za-z0-9_]*)/dt$")


def parse_equation_key(key: str) -> str | None:
    """Return the state variable name inside a "d<var>/dt" key, or None.

    Rejects malformed keys like "doh/dt" (which a naive startswith/endswith
    check would accept as variable "oh"). Callers that expect a derivative
    key should raise on None — silently dropping bad keys hides bugs.
    """
    m = _EQ_KEY_RE.match(key)
    return m.group(1) if m else None


# ==========================================================================
# DATA CLASSES
# ==========================================================================

@dataclass
class Variable:
    name: str
    description: str = ""


@dataclass
class Constraint:
    """A single constraint on the ODE system.

    Field usage by subject:
      value:   variable, target (numeric), when?
      rate:    variable, target (numeric or variable name), when?
      special: variables (list), target (numeric), tolerance
      ratio:   numerator ("rate:VAR" or "value:VAR"), denominator (variable name),
               target (variable name for monotonicity), when?

    Weighting (only one of `tier` or `weight` is meaningful per Constraint;
    `tier` wins if both are set):
      - `weight` is the numeric weight used in the GA's constraint score.
      - `tier` is a string ("hard"/"soft"/"optional") that the loader maps
        to a numeric weight via TIER_WEIGHTS. The Formalizer agent uses
        `tier` under the `tiered` weighting strategy; `weight` is used
        under `equi_weighted` (always 1.0) and `per_constraint` (numeric).
    """
    subject: str                              # "value", "rate", "special", or "ratio"
    relation: str                             # e.g. "gt", "increases_with", "decreases_with"
    weight: float = 1.0
    tier: str = ""                            # "", "hard", "soft", or "optional"
    variable: str = ""                        # value/rate: target variable
    target: Union[float, str] = 0             # numeric or variable name
    when: dict = field(default_factory=dict)  # conditional state
    variables: list = field(default_factory=list)  # for special constraints
    tolerance: float = 0.05                   # for conserved-quantity constraints
    id: str = ""                              # stable Formalizer-assigned id, e.g. "C1"
    numerator: str = ""                       # ratio only: "rate:VAR" or "value:VAR"
    denominator: str = ""                     # ratio only: variable name for the divisor
    hardness: str = "soft"                    # "hard" gates invalid models; "soft" only scores
    term: str = ""                            # term only: monomial string, e.g. "L" or "H*L"
    sign: str = ""                            # term only: "positive", "negative", or "nonzero"


@dataclass
class ModelFamily:
    """A group of compatible seeds — reporting/grouping metadata only."""
    id: str
    description: str = ""
    seed_indices: list[int] = field(default_factory=list)


@dataclass
class SeedMetadata:
    """Optional protected mechanism metadata for a seed."""
    seed_index: int | None = None           # primary key: zero-based index into seeds[]
    core_terms: dict = field(default_factory=dict)
    family_id: str = ""                     # descriptive label only; not used for routing


@dataclass
class ProblemSpec:
    """Parsed problem.json with backward-compatible defaults applied."""
    constraints: list[Constraint]
    seeds_term_lists: list[dict]
    ode_variables: list[str]
    weighting_strategy: str
    model_families: list[ModelFamily] = field(default_factory=list)
    seed_metadata: list[SeedMetadata] = field(default_factory=list)
    equation_term_exclude: dict = field(default_factory=dict)
    # Keys: "d<var>/dt", values: list of term strings to exclude from that equation's
    # candidate pool during GA mutation (e.g. resource-only monomials in predator equations).
    poly_max_degree: int | None = None
    # Max polynomial degree for the candidate term library. When set, overrides
    # setup.yaml's poly_max_degree — the Formalizer sets it from the degree of the
    # canonical model in the literature (e.g. a cubic Allee model needs degree 3).
    # None means defer to setup.yaml.


# Mapping from confidence tier to numeric weight in the fitness sum.
# These map roughly to "must satisfy / should satisfy / nice to have".
# Adjust here if you want to shift the relative pressure.
TIER_WEIGHTS = {
    "hard":     3.0,
    "soft":     1.0,
    "optional": 0.3,
}


def resolve_weight(tier: str, weight: float) -> float:
    """Resolve the effective numeric weight for a constraint.

    Tier wins when set; otherwise the explicit `weight` is used. Unknown
    tiers raise ValueError loudly so a typo in problem.json fails fast
    rather than silently defaulting.
    """
    if tier:
        if tier not in TIER_WEIGHTS:
            raise ValueError(
                f"unknown tier {tier!r}. Allowed: {sorted(TIER_WEIGHTS)}"
            )
        return TIER_WEIGHTS[tier]
    return float(weight)


@dataclass
class DataFitConfig:
    """Weights for combining R² and normalized-RMSE within the data-fit score."""
    weight_r2: float = 0.5
    weight_rmse: float = 0.5


@dataclass
class GaConfig:
    # Population / evolution
    population_size: int = 200
    generations: int = 100
    mutation_rate: float = 0.05
    crossover_rate: float = 0.6
    elitism_count: int = 5
    royalty_size: int = 10

    # Fitness weighting (outer: data vs. constraints vs. regularization)
    weight_constraints: float = 0.7
    weight_data: float = 0.5
    weight_regularization: float = 0.3

    # Inner: R² vs. RMSE weighting within the data-fit score
    weight_data_r2: float = 0.5
    weight_data_rmse: float = 0.5

    # Checkpointing / resumption
    checkpoint_file: str = "checkpoint.json"
    checkpoint_every: int = 50
    resume: bool = False

    # Early stopping
    patience: int = 100             # 0 disables
    min_improvement: float = 1e-4

    # Parallelism
    n_workers: int = 1

    # Seed behavior
    seed_reinject_generations: int = 20   # stop re-inserting unchanged seeds after N gens

    # Adaptive constraint weights.
    # Opt-in: a declared weighting_strategy (equi_weighted / tiered /
    # per_constraint) is a deliberate weight assignment, and adaptation would
    # silently override it. Enable explicitly via adapt_weights_enabled: true.
    adapt_weights_every: int = 10
    adapt_weights_enabled: bool = False

    # Family/seed-aware selection safeguards
    hard_constraint_min_score: float = 0.8
    conservation_min_score: float = 0.95
    regularization_min_constraint_score: float = 0.8
    constraint_improvement_to_drop_core: float = 0.05


# ==========================================================================
# COMPILED (FAST) EVALUATION
# ==========================================================================

def _compile_term(term_str: str, var_index: dict[str, int]) -> list[tuple[int, float]]:
    """Convert "x*y^2" into [(idx_x, 1.0), (idx_y, 2.0)] for fast evaluation."""
    return [(var_index[v], p) for v, p in parse_term(term_str)]


def compile_system(system: dict, variables: list[str]):
    """Pre-parse a string-based ODE system into index-based instructions.

    Returns a list (one per variable) of lists of (coeff, factors) where
    factors = [(var_index, power), ...].
    """
    var_index = {v: i for i, v in enumerate(variables)}
    compiled = []
    for v in variables:
        eq_dict = system.get(f"d{v}/dt", {})
        compiled_eq = [(coeff, _compile_term(term_str, var_index))
                       for term_str, coeff in eq_dict.items()]
        compiled.append(compiled_eq)
    return compiled


def eval_compiled(compiled_sys, state_array) -> np.ndarray:
    """Evaluate a compiled system — no strings, no dicts, just array math."""
    rates = np.zeros(len(compiled_sys))
    for i, eq in enumerate(compiled_sys):
        for coeff, factors in eq:
            val = coeff
            for var_idx, power in factors:
                val *= state_array[var_idx] ** power
            rates[i] = rates[i] + val
    return rates


# ==========================================================================
# STRING-BASED EVALUATION (slow path, used by unit tests / diagnostics)
# ==========================================================================

def eval_term(term: str, state: dict[str, float]) -> float:
    if term == "1":
        return 1.0
    result = 1.0
    for v, p in parse_term(term):
        result *= state[v] ** p
    return result


def eval_eq(equation: dict, state: dict[str, float]) -> float:
    return sum(c * eval_term(t, state) for t, c in equation.items())


def eval_system(system: dict, variables: list[str], state_array) -> np.ndarray:
    state = dict(zip(variables, state_array))
    return np.array([eval_eq(system.get(f"d{v}/dt", {}), state) for v in variables])


# ==========================================================================
# CONSTRAINT HELPERS
# ==========================================================================

def _apply_when(state: dict, when: dict) -> None:
    """Mutate `state` to enforce the conditions in `when` in place.

    Supported conditions (per formalizer.md):
        "positive"      -> max(|current|, 0.1)
        "negative"      -> -max(|current|, 0.1)
        "gt:<value>"    -> <value> + 1.0
        "lt:<value>"    -> <value> - 1.0
        "eq:<value>"    -> <value>
        <numeric>       -> the numeric value, treated as equality

    Raises ValueError on unknown conditions so a typo in problem.json fails
    loudly instead of being silently ignored.
    """
    for var, cond in when.items():
        if cond == "positive":
            state[var] = max(abs(state.get(var, 1.0)), 0.1)
        elif cond == "negative":
            state[var] = -max(abs(state.get(var, 1.0)), 0.1)
        elif isinstance(cond, str) and cond.startswith("gt:"):
            state[var] = float(cond[3:]) + 1.0
        elif isinstance(cond, str) and cond.startswith("lt:"):
            state[var] = float(cond[3:]) - 1.0
        elif isinstance(cond, str) and cond.startswith("eq:"):
            state[var] = float(cond[3:])
        elif isinstance(cond, (int, float)):
            state[var] = float(cond)
        else:
            raise ValueError(
                f"Unknown 'when' condition {cond!r} for variable {var!r}. "
                f"Supported: positive, negative, gt:<value>, lt:<value>, "
                f"eq:<value>, or a numeric value"
            )


def _build_test_states(variables: list[str], sol_y: np.ndarray, when: dict) -> list[dict]:
    """Build state dicts from trajectory data, applying 'when' overrides."""
    n_vars, n_pts = sol_y.shape
    states = []
    for i in range(n_pts):
        s = {v: sol_y[j, i] for j, v in enumerate(variables)}
        _apply_when(s, when)
        states.append(s)

    if not states:
        base = {v: 1.0 for v in variables}
        _apply_when(base, when)
        states.append(base)
    return states


def _box_sample_states(variables: list[str], sol_y: np.ndarray,
                       when: dict, n_samples: int = 20,
                       rng: np.random.Generator | None = None) -> list[dict]:
    """Sample states uniformly from the observed box [min, max] per variable.

    Sensitivity tests that pull from the trajectory alone live on a 1D curve
    through state space; off-manifold sensitivities go unchecked. Sampling
    the box in addition gives the constraint real discriminating power.
    """
    if rng is None:
        rng = np.random.default_rng()
    n_vars = sol_y.shape[0]
    mins = sol_y.min(axis=1)
    maxs = sol_y.max(axis=1)
    widths = np.maximum(maxs - mins, 1e-6)
    states = []
    for _ in range(n_samples):
        draw = mins + rng.random(n_vars) * widths
        s = {v: float(draw[i]) for i, v in enumerate(variables)}
        _apply_when(s, when)
        states.append(s)
    return states


def _mixed_states(variables: list[str], sol_y: np.ndarray, when: dict,
                  n_box: int = 20) -> list[dict]:
    """Trajectory states plus box-sampled states."""
    trajectory = _build_test_states(variables, sol_y, when)
    box = _box_sample_states(variables, sol_y, when, n_samples=n_box)
    return trajectory + box


def _sweep_states(variables: list[str], sol_y: np.ndarray, when: dict,
                  sweep_var: str, n: int = 41) -> list[dict]:
    """States sweeping `sweep_var` across [0, hi], other variables held fixed.

    Unlike the trajectory- and box-samplers, this evaluates the RHS at states
    the candidate may never visit: a decaying trajectory only covers the decline
    regime, so a sign-change check that read the trajectory alone could never see
    the growth regime. The sweep upper bound extends past the observed maximum so
    a threshold crossing above the trajectory's range is still tested. Other
    variables are held at their max observed magnitude ("present" level) unless
    overridden by `when`.
    """
    n_pts = sol_y.shape[1]
    idx = {v: j for j, v in enumerate(variables)}
    si = idx[sweep_var]
    observed_hi = float(np.max(np.abs(sol_y[si]))) if n_pts else 1.0
    hi = max(observed_hi, 1.0) * 1.2
    held = {}
    for j, v in enumerate(variables):
        if v == sweep_var:
            continue
        held[v] = float(np.max(np.abs(sol_y[j]))) if n_pts else 1.0
    states = []
    for x in np.linspace(0.0, hi, n):
        s = dict(held)
        s[sweep_var] = float(x)
        _apply_when(s, when)
        states.append(s)
    return states


def _rates_at_states(compiled, variables: list[str],
                     states: list[dict]) -> list[tuple[dict, dict]]:
    """Compute derivatives at each state given a pre-compiled system."""
    out = []
    for s in states:
        d = eval_compiled(compiled, [s[v] for v in variables])
        out.append((s, {v: d[i] for i, v in enumerate(variables)}))
    return out


def _sensitivity(compiled, variables: list[str], states: list[dict],
                 var: str, coupled: str, expected: str) -> float:
    """Measure how d(var)/dt responds to bumping 'coupled'.

    expected: "up" (rate increases with coupled) or "down" (rate decreases).
    """
    vi = variables.index(var)

    coupled_max = max((abs(s.get(coupled, 0)) for s in states), default=1.0)
    min_meaningful = max(coupled_max * 0.01, 1e-4)
    active = [s for s in states if abs(s.get(coupled, 0)) >= min_meaningful]
    if not active:
        active = states

    n = min(len(active), 30)
    votes = 0
    t_cfg = tuning.get()
    for s in active[:n]:
        delta = max(abs(s.get(coupled, 1.0)) * 0.1, 0.1)
        lo, hi = dict(s), dict(s)
        lo[coupled] = s.get(coupled, 0) - delta
        hi[coupled] = s.get(coupled, 0) + delta
        d_lo = eval_compiled(compiled, [lo[v] for v in variables])
        d_hi = eval_compiled(compiled, [hi[v] for v in variables])
        diff = d_hi[vi] - d_lo[vi]
        scale = max(abs(d_lo[vi]), abs(d_hi[vi]), 1e-8)
        meaningful = (scale > t_cfg.sensitivity_min_scale and
                      abs(diff) > t_cfg.sensitivity_min_relative * scale)
        if expected == "up" and meaningful and diff > 0:
            votes += 1
        elif expected == "down" and meaningful and diff < 0:
            votes += 1
    return votes / max(n, 1)


# ==========================================================================
# VALUE CONSTRAINTS
# ==========================================================================

def c_value_gt(compiled, system, variables, c, t, y):
    return float(np.mean(y[variables.index(c.variable)] > float(c.target)))


def c_value_gt_or_eq(compiled, system, variables, c, t, y):
    return float(np.mean(y[variables.index(c.variable)] >= float(c.target)))


def c_value_lt(compiled, system, variables, c, t, y):
    return float(np.mean(y[variables.index(c.variable)] < float(c.target)))


def c_value_lt_or_eq(compiled, system, variables, c, t, y):
    return float(np.mean(y[variables.index(c.variable)] <= float(c.target)))


def c_value_converges_to(compiled, system, variables, c, t, y):
    vals = y[variables.index(c.variable)]
    if len(vals) < 10:
        return 0.0
    tail_frac = tuning.get().convergence_tail_fraction
    tail = vals[int((1.0 - tail_frac) * len(vals)):]
    rng = np.ptp(vals)
    if not np.isfinite(rng) or rng < 1e-6:
        rng = 1e-6
    tail_dev = np.mean(np.abs(tail - float(c.target)))
    if not np.isfinite(tail_dev):
        return 0.0
    return max(0.0, 1.0 - tail_dev / rng)


def c_value_converges_to_finite_positive(compiled, system, variables, c, t, y):
    """Variable settles to some finite positive value — no numeric target needed.

    Passes when: (a) trajectory is finite, (b) tail mean is positive,
    (c) tail is nearly flat relative to total excursion, AND
    (d) the rate at the end of the trajectory is small relative to the
        peak rate (true convergence requires dV/dt → 0).
    """
    vi = variables.index(c.variable)
    vals = y[vi]
    if len(vals) < 10:
        return 0.0
    if not np.all(np.isfinite(vals)):
        return 0.0
    tail_frac = tuning.get().convergence_tail_fraction
    tail_start = int((1.0 - tail_frac) * len(vals))
    tail = vals[tail_start:]
    tail_mean = float(np.mean(tail))
    max_val = float(np.max(vals))
    # Require the equilibrium to be meaningfully positive, not just N→0+
    min_frac = tuning.get().equilibrium_min_fraction
    if tail_mean <= 0 or (max_val > 1e-9 and tail_mean < min_frac * max_val):
        return 0.0
    total_range = float(np.ptp(vals))
    if total_range < 1e-9:
        return 0.5 if tail_mean > 0 else 0.0

    # Flatness of value trajectory in the tail
    tail_std = float(np.std(tail))
    flatness = max(0.0, 1.0 - tail_std / total_range)

    # Rate decay: terminal |dV/dt| should be small relative to peak |dV/dt|
    # A diverging system keeps accelerating; a converging one decelerates to ~0.
    peak_rate = max(
        abs(eval_compiled(compiled, y[:, 0])[vi]),
        abs(eval_compiled(compiled, y[:, y.shape[1] // 2])[vi]),
        1e-9,
    )
    terminal_rates = np.array([
        abs(eval_compiled(compiled, y[:, i])[vi])
        for i in range(tail_start, y.shape[1])
    ])
    terminal_rate = float(np.mean(terminal_rates))
    rate_decay = max(0.0, 1.0 - terminal_rate / peak_rate)

    return flatness * rate_decay


# ==========================================================================
# RATE CONSTRAINTS
# ==========================================================================

def _rate_comparison(compiled, variables, c, y, op):
    """Fraction of test states where d(c.variable)/dt compares to c.target via op."""
    states = _build_test_states(variables, y, c.when)
    results = _rates_at_states(compiled, variables, states)
    tgt = float(c.target)
    return float(np.mean([op(d[c.variable], tgt) for _, d in results]))


def c_rate_gt(compiled, system, variables, c, t, y):
    return _rate_comparison(compiled, variables, c, y, operator.gt)


def c_rate_gt_or_eq(compiled, system, variables, c, t, y):
    return _rate_comparison(compiled, variables, c, y, operator.ge)


def c_rate_lt(compiled, system, variables, c, t, y):
    return _rate_comparison(compiled, variables, c, y, operator.lt)


def c_rate_lt_or_eq(compiled, system, variables, c, t, y):
    return _rate_comparison(compiled, variables, c, y, operator.le)


def c_rate_eq(compiled, system, variables, c, t, y):
    states = _build_test_states(variables, y, c.when)
    results = _rates_at_states(compiled, variables, states)
    tgt = float(c.target)
    return float(np.mean([max(0, 1 - abs(d[c.variable] - tgt) / max(abs(tgt), 1))
                          for _, d in results]))


def c_rate_increases_with(compiled, system, variables, c, t, y):
    states = _mixed_states(variables, y, c.when)
    return _sensitivity(compiled, variables, states, c.variable, str(c.target), "up")


def c_rate_decreases_with(compiled, system, variables, c, t, y):
    states = _mixed_states(variables, y, c.when)
    return _sensitivity(compiled, variables, states, c.variable, str(c.target), "down")


def c_rate_changes_sign(compiled, system, variables, c, t, y):
    """Check that d(c.variable)/dt takes both signs as c.target is swept.

    The defining feature of a threshold / bistable system — the Allee effect,
    excitable dynamics — is a sign reversal: the rate is negative in one regime
    of the driving variable and positive in another. A monotone always-negative
    (pure decay) or always-positive (unbounded growth) rate has no sign change.
    This is the discriminator that one-sided inequality constraints cannot
    express: a `rate lt 0` set admits the trivial all-decline solution, while a
    sign-change requirement rejects it.

    `c.target` names the variable to sweep (like increases_with/decreases_with).
    Score: 1.0 if the rate is negative somewhere and positive somewhere across
    the sweep; 0.0 otherwise.
    """
    states = _sweep_states(variables, y, c.when, str(c.target))
    results = _rates_at_states(compiled, variables, states)
    rates = [d[c.variable] for _, d in results]
    has_neg = any(r < 0 for r in rates)
    has_pos = any(r > 0 for r in rates)
    return 1.0 if (has_neg and has_pos) else 0.0


# ==========================================================================
# RATIO CONSTRAINTS  (subject: "ratio")
# ==========================================================================

def _eval_ratio_at_state(compiled, variables: list[str], state: dict,
                         numerator: str, denominator: str) -> float | None:
    """Evaluate numerator/denominator at a single state.

    numerator: "rate:VAR" — d(VAR)/dt evaluated at state
               "value:VAR" — current value of VAR in state
    denominator: variable name — current value used as divisor

    Returns None when denominator is near zero (caller skips the state).
    """
    denom = state.get(denominator, 0.0)
    if abs(denom) < 1e-9:
        return None
    state_array = [state[v] for v in variables]
    if numerator.startswith("rate:"):
        var = numerator[5:]
        vi = variables.index(var)
        num = eval_compiled(compiled, state_array)[vi]
    elif numerator.startswith("value:"):
        var = numerator[6:]
        vi = variables.index(var)
        num = state_array[vi]
    else:
        raise ValueError(
            f"Unknown ratio numerator {numerator!r}. Use 'rate:VAR' or 'value:VAR'."
        )
    return num / denom


def _ratio_sensitivity(compiled, variables: list[str], states: list[dict],
                       numerator: str, denominator: str,
                       coupled: str, expected: str) -> float:
    """Measure how numerator/denominator responds to bumping 'coupled'."""
    coupled_max = max((abs(s.get(coupled, 0)) for s in states), default=1.0)
    min_meaningful = max(coupled_max * 0.01, 1e-4)
    active = [s for s in states if abs(s.get(coupled, 0)) >= min_meaningful]
    if not active:
        active = states

    n = min(len(active), 30)
    votes = 0
    tested = 0
    for s in active[:n]:
        delta = max(abs(s.get(coupled, 1.0)) * 0.1, 0.1)
        lo, hi = dict(s), dict(s)
        lo[coupled] = s.get(coupled, 0) - delta
        hi[coupled] = s.get(coupled, 0) + delta
        r_lo = _eval_ratio_at_state(compiled, variables, lo, numerator, denominator)
        r_hi = _eval_ratio_at_state(compiled, variables, hi, numerator, denominator)
        if r_lo is None or r_hi is None:
            continue
        diff = r_hi - r_lo
        scale = max(abs(r_lo), abs(r_hi), 1e-8)
        meaningful = (scale > SENSITIVITY_MIN_SCALE and
                      abs(diff) > SENSITIVITY_MIN_RELATIVE * scale)
        tested += 1
        if expected == "up" and meaningful and diff > 0:
            votes += 1
        elif expected == "down" and meaningful and diff < 0:
            votes += 1
    return votes / max(tested, 1)


def c_ratio_increases_with(compiled, system, variables, c, t, y):
    states = _mixed_states(variables, y, c.when)
    return _ratio_sensitivity(compiled, variables, states,
                              c.numerator, c.denominator, str(c.target), "up")


def c_ratio_decreases_with(compiled, system, variables, c, t, y):
    states = _mixed_states(variables, y, c.when)
    return _ratio_sensitivity(compiled, variables, states,
                              c.numerator, c.denominator, str(c.target), "down")


def _ratio_comparison(compiled, variables, c, y, op):
    """Evaluate ratio numerator/denominator at each trajectory state and apply op."""
    states = _build_test_states(variables, y, c.when)
    tgt = float(c.target)
    valid = []
    for s in states:
        r = _eval_ratio_at_state(compiled, variables, s, c.numerator, c.denominator)
        if r is not None:
            valid.append(op(r, tgt))
    return float(np.mean(valid)) if valid else 0.5


def c_ratio_gt(compiled, system, variables, c, t, y):
    return _ratio_comparison(compiled, variables, c, y, lambda r, tgt: r > tgt)


def c_ratio_gt_or_eq(compiled, system, variables, c, t, y):
    return _ratio_comparison(compiled, variables, c, y, lambda r, tgt: r >= tgt)


def c_ratio_lt(compiled, system, variables, c, t, y):
    return _ratio_comparison(compiled, variables, c, y, lambda r, tgt: r < tgt)


def c_ratio_lt_or_eq(compiled, system, variables, c, t, y):
    return _ratio_comparison(compiled, variables, c, y, lambda r, tgt: r <= tgt)


# ==========================================================================
# SPECIAL (GROUP) CONSTRAINTS
# ==========================================================================

def c_sum_conserved(compiled, system, variables, c, t, y, scales_dict=None):
    """Sum of named state variables stays at target (within tolerance).

    With scales_dict, the check is done in original (denormalized) space:
        sum(s_i * h_i)  vs  target
    Otherwise it's done in whatever space `y` is in.
    """
    idxs = [variables.index(v) for v in c.variables]
    if scales_dict is not None:
        weights = np.array([scales_dict.get(v, 1.0) for v in c.variables])
        sums = np.sum(y[idxs] * weights[:, np.newaxis], axis=0)
    else:
        sums = np.sum(y[idxs], axis=0)
    target = float(c.target)
    return float(np.mean(np.abs(sums - target) / max(abs(target), 1e-6) < c.tolerance))


def c_sum_rate_conserved(compiled, system, variables, c, t, y, scales_dict=None):
    """Sum of rates of the named variables stays at target.

    Per formalizer.md: "sum of the rates of the named variables stays at target".
    Target is numeric; the common case is target=0 (true conservation).

    With scales_dict, rates are converted to original (denormalized) space:
        d(y_i)/dt = s_i * d(h_i)/dt
    so we evaluate sum(s_i * dh_i/dt) and compare to target. Without it, the
    check is in whatever space the integration was done in.

    Score: fraction of trajectory points where the deviation from target,
    normalized by a typical rate magnitude in the group, is below `tolerance`.
    """
    var_idxs = [variables.index(v) for v in c.variables]
    derivs = [eval_compiled(compiled, y[:, i]) for i in range(y.shape[1])]
    if not derivs:
        return 0.5

    if scales_dict is not None:
        weights = np.array([scales_dict.get(v, 1.0) for v in c.variables])
    else:
        weights = np.ones(len(c.variables))

    target = float(c.target)
    tol = c.tolerance

    # Reference scale: typical magnitude of the largest weighted rate in the group
    group_mags = [max(abs(d[idx] * w) for idx, w in zip(var_idxs, weights))
                  for d in derivs]
    ref_scale = max(float(np.mean(group_mags)), abs(target), 1e-6)

    # Smooth score: 1 if exactly on target, decays toward 0 as deviation grows
    # past `tolerance * ref_scale`. Using fraction-within-tolerance gives a
    # binary feel; instead use a graded score so the GA gets a usable gradient.
    sums = np.array([sum(d[idx] * w for idx, w in zip(var_idxs, weights))
                     for d in derivs])
    rel_dev = np.abs(sums - target) / (tol * ref_scale)
    scores = 1.0 / (1.0 + rel_dev)
    return float(np.mean(scores))


# ==========================================================================
# TERM CONSTRAINTS  (subject: "term")
# ==========================================================================

def c_term_present(compiled, system, variables, c, t, y):
    """Check that a named monomial is present with the required sign in d(c.variable)/dt.

    A "present" constraint requires the term to actually appear — absence is a
    miss for every sign and every hardness. Scoring 1.0 on an absent term would
    let sparsity pressure silently drop a mandatory mechanism while the
    constraint still reported satisfied, and would make the hard-contradiction
    check in validation.py guard a requirement the evaluator never enforced.

      - "positive": 1.0 iff coeff >= floor.
      - "negative": 1.0 iff coeff <= -floor.
      - "nonzero":  1.0 iff |coeff| >= floor.
    """
    eq = system.get(f"d{c.variable}/dt", {})
    coeff = float(eq.get(canonicalize_term_string(c.term), 0.0))
    floor = tuning.get().term_presence_min_magnitude
    if c.sign == "positive":
        return 1.0 if coeff >= floor else 0.0
    if c.sign == "negative":
        return 1.0 if coeff <= -floor else 0.0
    if c.sign == "nonzero":
        return 1.0 if abs(coeff) >= floor else 0.0
    return 0.0


# ==========================================================================
# OSCILLATION CONSTRAINTS  (subject: "special", relation: "oscillates")
# ==========================================================================

def _count_local_maxima(series: np.ndarray) -> int:
    """Count prominent local maxima in a 1-D array.

    Uses scipy.signal.find_peaks with a prominence threshold proportional
    to the trajectory's total range, so a single noise spike won't be
    counted as a peak. A flat or near-constant series produces zero peaks.
    """
    rng = float(np.ptp(series))
    if not np.isfinite(rng) or rng < 1e-12:
        return 0
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(series, prominence=tuning.get().oscillation_peak_prominence * rng)
    return int(len(peaks))


def c_special_oscillates(compiled, system, variables, c, t, y):
    """Check that listed variables oscillate with at least c.target local maxima each.

    First scores against the already-integrated trajectory. If the short window
    doesn't show min_peaks, extends the integration up to max(10*t[-1], 500)
    (capped at 5000) — the same horizon used by report_baseline for signature
    checks — before returning the score.
    Score is linear in the minimum peak count across c.variables, capped at 1.0.
    """
    default_peaks = tuning.get().oscillation_min_peaks_default
    min_peaks = max(1, int(c.target) if c.target else default_peaks)

    def _count_for_vars(traj):
        counts = []
        for var in c.variables:
            if var not in variables:
                continue
            vi = variables.index(var)
            counts.append(_count_local_maxima(traj[vi]))
        return counts

    counts = _count_for_vars(y)
    if not counts:
        return 0.0
    actual = min(counts)
    if actual >= min_peaks:
        return min(1.0, float(actual) / float(min_peaks))

    # Short trajectory didn't show enough peaks — extend integration once.
    t_end_ext = min(max(10.0 * float(t[-1]), 500.0), 5000.0)
    if t_end_ext > float(t[-1]):
        try:
            from data_fit import simulate_system
            t_ext = np.linspace(float(t[0]), t_end_ext, 500)
            y_ext, _status = simulate_system(system, variables, y[:, 0], t_ext)
            if y_ext is not None:
                ext_counts = _count_for_vars(y_ext)
                if ext_counts:
                    actual = min(ext_counts)
        except Exception:
            pass

    return min(1.0, float(actual) / float(min_peaks))


# ==========================================================================
# DISPATCHER
# ==========================================================================

EVALUATORS = {
    ("value", "gt"):                           c_value_gt,
    ("value", "gt_or_eq"):                     c_value_gt_or_eq,
    ("value", "lt"):                           c_value_lt,
    ("value", "lt_or_eq"):                     c_value_lt_or_eq,
    ("value", "converges_to"):                 c_value_converges_to,
    ("value", "converges_to_finite_positive"): c_value_converges_to_finite_positive,
    ("rate", "gt"):                            c_rate_gt,
    ("rate", "gt_or_eq"):                      c_rate_gt_or_eq,
    ("rate", "lt"):                            c_rate_lt,
    ("rate", "lt_or_eq"):                      c_rate_lt_or_eq,
    ("rate", "eq"):                            c_rate_eq,
    ("rate", "increases_with"):                c_rate_increases_with,
    ("rate", "decreases_with"):                c_rate_decreases_with,
    ("rate", "changes_sign"):                  c_rate_changes_sign,
    ("ratio", "gt"):                            c_ratio_gt,
    ("ratio", "gt_or_eq"):                     c_ratio_gt_or_eq,
    ("ratio", "lt"):                           c_ratio_lt,
    ("ratio", "lt_or_eq"):                     c_ratio_lt_or_eq,
    ("ratio", "increases_with"):               c_ratio_increases_with,
    ("ratio", "decreases_with"):               c_ratio_decreases_with,
    ("special", "sum_conserved"):              c_sum_conserved,
    ("special", "sum_rate_conserved"):         c_sum_rate_conserved,
    ("special", "oscillates"):                 c_special_oscillates,
    ("term",    "present"):                    c_term_present,
}


# ==========================================================================
# WARNING DEDUPLICATION
# ==========================================================================

_warned: set[tuple] = set()


def _warn_once(key: tuple, message: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    print(f"  WARNING: {message}")


def reset_warnings() -> None:
    """Clear the warning registry — call once at the start of a run."""
    _warned.clear()


# ==========================================================================
# TOP-LEVEL EVALUATION
# ==========================================================================

# Evaluators that benefit from normalization scales to check constraints in
# original (denormalized) space. They accept an optional scales_dict kwarg.
# Mutable set + `register_scale_aware` so a new constraint relation defined
# outside this module can opt in without editing this file.
_SCALE_AWARE: set[tuple[str, str]] = {
    ("special", "sum_conserved"),
    ("special", "sum_rate_conserved"),
}


def register_scale_aware(subject: str, relation: str) -> None:
    """Mark a (subject, relation) pair as scale-aware.

    Scale-aware evaluators receive an additional `scales_dict` argument with
    the per-variable normalization scales so the constraint can be checked
    in original (denormalized) space rather than normalized space.
    """
    _SCALE_AWARE.add((subject, relation))


def evaluate_all_constraints(system: dict, variables: list[str],
                             constraints: list[Constraint], sol_t, sol_y,
                             return_breakdown: bool = False,
                             scales: "np.ndarray | None" = None):
    """Score all constraints. Returns float in [0, 1].

    Compiles the system ONCE and passes the compiled form to every evaluator.
    When `scales` (a per-variable normalization array) is provided, scale-aware
    evaluators receive a scales_dict so they can check constraints in original
    (denormalized) space rather than normalized space.
    """
    if not constraints:
        return (1.0, []) if return_breakdown else 1.0

    compiled = compile_system(system, variables)
    scales_dict = dict(zip(variables, scales.tolist())) if scales is not None else None

    total_score, total_weight = 0.0, 0.0
    breakdown = []
    for c in constraints:
        key = (c.subject, c.relation)
        total_weight += c.weight
        if key not in EVALUATORS:
            _warn_once(("unknown", key), f"unknown constraint {key}")
            breakdown.append(0.0)
            continue
        try:
            if key in _SCALE_AWARE and scales_dict is not None:
                raw = EVALUATORS[key](compiled, system, variables, c, sol_t, sol_y, scales_dict)
            else:
                raw = EVALUATORS[key](compiled, system, variables, c, sol_t, sol_y)
            total_score += c.weight * raw
            breakdown.append(raw)
        except Exception as e:
            _warn_once(("error", key, type(e).__name__),
                       f"constraint {key} error: {e} (further identical errors suppressed)")
            breakdown.append(0.0)
    final = total_score / total_weight if total_weight > 0 else 1.0
    return (final, breakdown) if return_breakdown else final


def score_from_breakdown(breakdown: list[float], constraints: list[Constraint]) -> float:
    """Recompute the weighted-average constraint score from a stored breakdown.

    Used by the GA to refresh hall-of-fame scores after adaptive weight
    updates, without re-running expensive evaluators.
    """
    if not constraints or not breakdown:
        return 1.0
    total_w = sum(c.weight for c in constraints)
    if total_w <= 0:
        return 1.0
    return sum(c.weight * raw for c, raw in zip(constraints, breakdown)) / total_w
