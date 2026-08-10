"""
main.py — ODE Discovery via Genetic Algorithm.

Pipeline:
    setup.yaml  +  problem.json  +  data.csv
        │
        ├── load + parse
        ├── normalize data per-variable to [0, 1]
        ├── fit seed coefficients via least-squares on numerical derivatives
        ├── filter diverging seeds
        ├── run GA in normalized space
        ├── denormalize best system back to original units
        └── write results.json

Seeds on disk specify *terms only*; coefficients are fit from data:

    seeds:
      - dV/dt: ["V", "V*W"]
        dW/dt: ["W", "V*W"]

Per formalizer.md, this is the contract: the seed expresses a structural
hypothesis about which polynomial terms appear, and the GA (after a
least-squares warm start) refines the coefficients.

Usage:
    python main.py --data data.csv --setup setup.yaml --problem problem.json
    python main.py --data data.csv --setup setup.yaml --problem problem.json --resume
"""

from __future__ import annotations
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter

from term_parser import (
    canonicalize_term_string,
    eval_term_at_state,
    denormalize_coefficient,
)
from equations import (
    Variable,
    Constraint,
    GaConfig,
    ModelFamily,
    SeedMetadata,
    ProblemSpec,
    generate_terms,
    parse_equation_key,
    resolve_weight,
)
from regularization import RegularizationConfig
from ga import run_ga, load_checkpoint
from validation import validate_session, ValidationError
from constants import ACTIVE_COEFF_THRESHOLD
import tuning


# ==========================================================================
# NORMALIZATION
# ==========================================================================

def normalize_data(obs_y: np.ndarray, var_names: list[str],
                   mode: str = "abs_max") -> tuple[np.ndarray, np.ndarray]:
    """Normalize each variable by max(|·|) so values lie in [-1, 1].

    Using max-absolute-value instead of plain max handles signed state
    variables (e.g., the velocity of an oscillator) correctly while
    preserving the polynomial-term scaling math: the denormalization
    factor is prod(s_i^p_i) / s_k regardless of sign, and the scales
    themselves are always non-negative.

    A degenerate variable (max(|·|) below ACTIVE_COEFF_THRESHOLD) is a
    real input problem — the variable carries no signal and no scale can
    be assigned. Raise rather than silently set scale=1.0 (which would
    mask the issue downstream).

    mode:
      "abs_max" (default) — scale by max(|y_i|).
      "none"              — pass data through unchanged with scales=1.
                            Useful when the user has pre-scaled the data.
    """
    if mode == "none":
        scales = np.ones(obs_y.shape[0], dtype=float)
        return obs_y.copy(), scales
    if mode != "abs_max":
        raise ValueError(
            f"unknown normalization mode {mode!r}; expected 'abs_max' or 'none'."
        )

    scales = np.max(np.abs(obs_y), axis=1)
    degenerate = [var_names[i] for i, s in enumerate(scales)
                  if s < ACTIVE_COEFF_THRESHOLD]
    if degenerate:
        raise ValueError(
            f"variable(s) {degenerate} have max(|value|) below "
            f"{ACTIVE_COEFF_THRESHOLD:g} — they carry no signal and cannot "
            f"be normalized. Drop them from the model, fix the data, or set "
            f"normalization: none in setup.yaml."
        )
    return obs_y / scales[:, np.newaxis], scales


def denormalize_system(system: dict, var_names: list[str], scales: np.ndarray) -> dict:
    """Convert a system from normalized space back to original units."""
    scale_map = {v: float(scales[i]) for i, v in enumerate(var_names)}
    out = {}
    for key, eq in system.items():
        eq_var = parse_equation_key(key)
        if eq_var is None or eq_var not in scale_map:
            out[key] = eq
            continue
        out[key] = {
            t: denormalize_coefficient(c, t, eq_var, scale_map)
            for t, c in eq.items()
        }
    return out


# ==========================================================================
# SEED COEFFICIENT FITTING
# ==========================================================================

def _smooth_for_fit(obs_y: np.ndarray) -> np.ndarray:
    """Savitzky–Golay smoothing of each variable's trajectory before seed fitting.

    Numerical derivatives amplify measurement noise; an unsmoothed least-squares
    fit on noisy dy/dt can yield coefficients whose ODE diverges on integration,
    causing the seed to be dropped (and, if all seeds drop, the GA to run blind).
    Smoothing the trajectory first denoises both the regression target (dy/dt) and
    the design matrix, producing stable coefficients. On clean / lightly-noisy data
    the low-order polynomial fit is near-identity, so recovered structure is
    unchanged. Window scales with series length; short series are left untouched.
    """
    n = obs_y.shape[1]
    if n < 11:
        return obs_y
    win = max(11, n // 25)
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    poly = min(3, win - 1)
    return savgol_filter(obs_y, window_length=win, polyorder=poly, axis=1)


def _numerical_derivatives(t_data: np.ndarray, obs_y: np.ndarray) -> np.ndarray:
    """Estimate dy/dt at each sample point.

    np.gradient does central differences in the interior and one-sided at the
    endpoints, accommodating non-uniform spacing.
    Returns array of shape (n_vars, n_pts).
    """
    return np.gradient(obs_y, t_data, axis=1)


def _design_matrix(terms: list[str], var_names: list[str],
                   obs_y: np.ndarray) -> np.ndarray:
    """Build the regression design matrix: rows = time points, cols = terms.

    Slow path is fine here — this runs once per equation per seed at startup.
    """
    n_pts = obs_y.shape[1]
    n_terms = len(terms)
    X = np.zeros((n_pts, n_terms))
    for pi in range(n_pts):
        state = {v: obs_y[i, pi] for i, v in enumerate(var_names)}
        for ti, term in enumerate(terms):
            X[pi, ti] = eval_term_at_state(term, state)
    return X


def fit_seed_coefficients(seed_terms: dict, var_names: list[str],
                          t_data: np.ndarray, obs_y: np.ndarray) -> dict:
    """Fit a coefficient for each term in the seed via OLS on dy/dt.

    Input:  {"dV/dt": ["V", "V*W"], ...}
    Output: {"dV/dt": {"V": 0.32, "V*W": -0.018}, ...}

    The fit is per-equation: for each derivative d v_k / dt, we solve
        argmin_c || sum_i c_i * f_i(y(t)) - dy_k/dt(t) ||²
    where f_i are the user-listed term functions and dy_k/dt is the numerical
    derivative of variable k.

    Notes on the choice:
    - This is plain linear regression with a fixed term library — no
      thresholding, no model selection, no sparsity step. The structural
      decision (which terms to include) was already made by the formalizer
      agent; this step only fits coefficients.
    - Numerical derivatives amplify noise; the trajectory is Savitzky–Golay
      smoothed first (see _smooth_for_fit) so the fit stays stable under
      measurement noise instead of producing a divergent seed.
    """
    obs_y = _smooth_for_fit(obs_y)
    dy = _numerical_derivatives(t_data, obs_y)
    out = {}
    for v_idx, v in enumerate(var_names):
        key = f"d{v}/dt"
        raw_terms = seed_terms.get(key, [])
        terms = [canonicalize_term_string(t) for t in raw_terms]
        # Deduplicate while preserving order
        seen, deduped = set(), []
        for t in terms:
            if t not in seen:
                seen.add(t)
                deduped.append(t)
        terms = deduped

        if not terms:
            out[key] = {}
            continue

        X = _design_matrix(terms, var_names, obs_y)
        target = dy[v_idx]
        try:
            coeffs, *_ = np.linalg.lstsq(X, target, rcond=None)
        except np.linalg.LinAlgError:
            print(f"  WARNING: lstsq failed for {key} — falling back to zeros")
            coeffs = np.zeros(len(terms))

        out[key] = {term: float(coeffs[ti]) for ti, term in enumerate(terms)}
    return out


def fit_all_seeds(seeds_term_lists: list[dict], var_names: list[str],
                  t_data: np.ndarray, obs_y: np.ndarray) -> list[dict]:
    return [fit_seed_coefficients(s, var_names, t_data, obs_y)
            for s in seeds_term_lists]


# ==========================================================================
# SEED SIGN INFERENCE (constraint_only mode)
# ==========================================================================

def _vars_in_term(term: str) -> frozenset:
    """Variable names in a polynomial term: 'H*L'→{'H','L'}, 'H^2'→{'H'}, '1'→{}."""
    if term == "1":
        return frozenset()
    return frozenset(p.split("^")[0] for p in term.split("*"))


def _degree_of_var_in_term(var: str, term: str) -> int:
    """Degree of `var` in `term`: degree_H('H^2') = 2, degree_H('H*L') = 1, etc."""
    if term == "1":
        return 0
    total = 0
    for factor in term.split("*"):
        parts = factor.split("^")
        if parts[0] == var:
            total += int(parts[1]) if len(parts) > 1 else 1
    return total


def _infer_seed_sign(term: str, eq_var: str,
                     constraints: list) -> float | None:
    """Return +1.0 or -1.0 for the coefficient of `term` in d(eq_var)/dt
    inferred from the constraint set, or None when no hint can be derived.

    Rules:
      term present sign=X                → direct sign for that exact term
      rate increases/decreases_with X    → term containing X gets ±1, but only
                                           if term contains no zeroed when-variable
                                           (a zeroed term contributes 0 to the rate
                                           under the constraint's condition)
      ratio rate:V/D increases/decreases_with X
                                         → term gets ±1 only when
                                           degree_X(term) > degree_X(D),
                                           i.e. dividing by D leaves X in play;
                                           same zeroed-variable filter applies
      rate gt/gt_or_eq 0 when {X: eq:0} → the linear self-term (term == eq_var)
                                           gets +1, but only when every non-self
                                           when-variable is zeroed (isolation
                                           condition); invasion constraints that
                                           also have non-self active variables
                                           fire on multiple terms simultaneously
                                           and cannot determine any single sign
      rate lt/lt_or_eq 0 when {X: eq:0} → same logic, hint -1

    Conflicting hints (tie) → None so the caller falls back to random.
    """
    term_vars = _vars_in_term(term)
    hints: list[float] = []

    for c in constraints:
        is_rate  = (c.subject == "rate"  and c.variable == eq_var)
        is_ratio = (c.subject == "ratio" and c.numerator == f"rate:{eq_var}")
        is_term  = (c.subject == "term"  and c.variable == eq_var)

        if is_term:
            # Direct structural hint: the constraint specifies the required sign
            # of this exact term. Use it unconditionally.
            if canonicalize_term_string(c.term) == term and c.sign in ("positive", "negative"):
                hints.append(+1.0 if c.sign == "positive" else -1.0)
            continue

        if not (is_rate or is_ratio):
            continue

        rel    = c.relation
        target = c.target

        if rel in ("increases_with", "decreases_with") and isinstance(target, str):
            sign = +1.0 if rel == "increases_with" else -1.0
            # When a `when` condition exists, only apply the hint to terms that do
            # NOT contain any zeroed variable. A term containing a zeroed variable
            # evaluates to 0 under the condition's state and contributes nothing
            # to the rate — so the constraint says nothing about its coefficient.
            if c.when:
                zeroed_when = frozenset(v for v, cond in c.when.items()
                                        if str(cond) == "eq:0")
                if term_vars & zeroed_when:
                    continue
            if is_rate:
                if target in term_vars:
                    hints.append(sign)
            else:
                # Ratio rate:V/D: only terms where degree_target(term) > degree_target(D).
                denom = c.denominator or ""
                if target in term_vars:
                    if _degree_of_var_in_term(target, term) > _degree_of_var_in_term(target, denom):
                        hints.append(sign)

        elif is_rate and rel in ("gt", "gt_or_eq") and c.when:
            zeroed = frozenset(v for v, cond in c.when.items()
                               if str(cond) == "eq:0")
            # Only fire on the self-term when the constraint is an isolation
            # condition (all non-self when-variables are zeroed). Invasion
            # constraints that set other variables to "positive" or numeric
            # thresholds have multiple active terms; no single term sign can
            # be inferred from such a constraint.
            non_self_active = frozenset(v for v, cond in c.when.items()
                                        if v != eq_var and str(cond) != "eq:0")
            if term == eq_var and not (term_vars & zeroed) and not non_self_active:
                hints.append(+1.0)

        elif is_rate and rel in ("lt", "lt_or_eq") and c.when:
            zeroed = frozenset(v for v, cond in c.when.items()
                               if str(cond) == "eq:0")
            non_self_active = frozenset(v for v, cond in c.when.items()
                                        if v != eq_var and str(cond) != "eq:0")
            if term == eq_var and not (term_vars & zeroed) and not non_self_active:
                hints.append(-1.0)

    if not hints:
        return None
    pos = sum(1 for h in hints if h > 0)
    neg = len(hints) - pos
    if pos > neg:
        return +1.0
    if neg > pos:
        return -1.0
    return None  # tied → caller uses random


# ==========================================================================
# CONFIG LOADING
# ==========================================================================

def _build_reg_config(cfg: dict) -> RegularizationConfig:
    """Build RegularizationConfig from the setup YAML.

    Accepts a nested block:
        regularization:
          kind: l1
          scale: 5.0
          alpha: 0.5
          eps: 0.05
          couple_to_data: true
          data_floor: 0.3

    or flat top-level keys:
        regularization_kind: l1
        regularization_scale: 5.0
        ...

    Defaults keep "count nonzero" behavior (kind=l0).
    """
    if "regularization" in cfg and isinstance(cfg["regularization"], dict):
        rc = cfg["regularization"]
        return RegularizationConfig(
            kind=rc.get("kind", "l0"),
            scale=rc.get("scale"),
            alpha=rc.get("alpha", 0.5),
            eps=rc.get("eps", 0.05),
            couple_to_data=rc.get("couple_to_data", True),
            data_floor=rc.get("data_floor", 0.3),
            gate_shape=rc.get("gate_shape", "linear"),
        )
    return RegularizationConfig(
        kind=cfg.get("regularization_kind", "l0"),
        scale=cfg.get("regularization_scale"),
        alpha=cfg.get("regularization_alpha", 0.5),
        eps=cfg.get("regularization_eps", 0.05),
        couple_to_data=cfg.get("regularization_couple_to_data", True),
        data_floor=cfg.get("regularization_data_floor", 0.3),
    )


def load_setup(path: str):
    """Load setup YAML.

    Returns (variables, default_data_file, time_col, max_deg, ga_cfg, reg_cfg, sim_cfg).
    `default_data_file` is the path read from setup; the CLI `--data` flag
    overrides it. `sim_cfg` is the simulation block used in constraint_only
    mode (t_start, t_end, n_points, y0).
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)

    variables = [Variable(name=v["name"], description=v.get("description", ""))
                 for v in cfg["variables"]]

    raw_data_file = cfg.get("data_file")
    if raw_data_file:
        setup_dir = os.path.dirname(os.path.abspath(path))
        default_data_file = os.path.join(setup_dir, raw_data_file)
    else:
        default_data_file = None

    time_col = cfg.get("time_column", "t")
    max_deg = cfg.get("poly_max_degree", 2)

    pop_size = cfg.get("population_size", 200)
    # Resolve royalty_size: explicit setting wins, then fraction, then default
    if "royalty_size" in cfg:
        royalty_size = int(cfg["royalty_size"])
    elif "royalty_fraction" in cfg:
        royalty_size = max(1, round(pop_size * cfg["royalty_fraction"]))
    else:
        royalty_size = 10

    ga_cfg = GaConfig(
        population_size=pop_size,
        generations=cfg.get("generations", 100),
        mutation_rate=cfg.get("mutation_rate", 0.05),
        crossover_rate=cfg.get("crossover_rate", 0.6),
        elitism_count=cfg.get("elitism_count", 5),
        weight_constraints=cfg.get("weight_constraints", 0.7),
        weight_data=cfg.get("weight_data", 0.5),
        weight_regularization=cfg.get("weight_regularization", 0.3),
        weight_data_r2=cfg.get("weight_data_r2", 0.5),
        weight_data_rmse=cfg.get("weight_data_rmse", 0.5),
        checkpoint_file=cfg.get("checkpoint_file", "checkpoint.json"),
        checkpoint_every=cfg.get("checkpoint_every", 50),
        n_workers=cfg.get("n_workers", 1),
        royalty_size=royalty_size,
        patience=cfg.get("patience", 100),
        min_improvement=cfg.get("min_improvement", 1e-4),
        seed_reinject_generations=cfg.get("seed_reinject_generations", 20),
        adapt_weights_every=cfg.get("adapt_weights_every", 10),
        adapt_weights_enabled=cfg.get("adapt_weights_enabled", False),
        hard_constraint_min_score=cfg.get("hard_constraint_min_score", 0.8),
        conservation_min_score=cfg.get("conservation_min_score", 0.95),
        regularization_min_constraint_score=cfg.get(
            "regularization_min_constraint_score", 0.8
        ),
        constraint_improvement_to_drop_core=cfg.get(
            "constraint_improvement_to_drop_core", 0.05
        ),
    )

    # Simulation block — used only in constraint_only mode. All keys optional.
    sim_block = cfg.get("simulation", {}) or {}
    norm_mode = str(cfg.get("normalization", "abs_max"))
    if norm_mode not in ("abs_max", "none"):
        raise ValueError(
            f"setup: normalization is {norm_mode!r}; expected 'abs_max' or 'none'."
        )
    sim_cfg = {
        "t_start":  float(sim_block.get("t_start", 0.0)),
        "t_end":    float(sim_block.get("t_end", 50.0)),
        "n_points": int(sim_block.get("n_points", 200)),
        "y0":       sim_block.get("y0"),  # list or None
        "candidate_soft_floor": float(cfg.get("candidate_soft_floor", 0.7)),
        "normalization": norm_mode,
    }

    exclude_terms = list(cfg.get("exclude_terms", []))
    reg_cfg = _build_reg_config(cfg)
    tuning.set_active(tuning.from_setup(cfg))
    return variables, default_data_file, time_col, max_deg, ga_cfg, reg_cfg, sim_cfg, exclude_terms


def _read_problem_file(path: str) -> dict:
    """Read problem.json (preferred) or problem.yaml (legacy)."""
    with open(path) as f:
        text = f.read()
    if path.endswith(".json"):
        return json.loads(text)
    # .yaml or .yml or unknown extension — yaml.safe_load handles JSON too
    return yaml.safe_load(text)


_ALLOWED_STRATEGIES = ("equi_weighted", "tiered", "per_constraint")


def _resolve_constraint_weight(raw: dict, strategy: str) -> tuple[float, str]:
    """Resolve (numeric weight, tier-string-for-the-record) from a raw entry.

    The strategy decides which fields are authoritative:

      equi_weighted   — every constraint weight = 1.0; tier and weight are
                        ignored (logged if present).
      tiered          — `tier` is authoritative; mapped to a numeric weight
                        via TIER_WEIGHTS. Missing tier defaults to "soft".
      per_constraint  — `weight` is authoritative. Default 1.0 if missing.

    Returns the resolved numeric weight and the tier string ("" for the
    non-tiered strategies). Storing the tier on the Constraint preserves
    provenance for diagnostics.
    """
    if strategy == "equi_weighted":
        return 1.0, ""
    if strategy == "tiered":
        tier = raw.get("tier") or "soft"
        return resolve_weight(tier, 1.0), tier
    if strategy == "per_constraint":
        return float(raw.get("weight", 1.0)), ""
    raise ValueError(
        f"unknown weighting_strategy {strategy!r}. "
        f"Allowed: {_ALLOWED_STRATEGIES}"
    )


def _as_str_list(value, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    raise ValueError(f"{field_name} must be a string list, got {value!r}")


def _parse_model_families(raw_families, n_seeds: int) -> list[ModelFamily]:
    if not raw_families:
        return [
            ModelFamily(
                id="default",
                description="implicit default family",
                seed_indices=list(range(n_seeds)),
            )
        ]
    families = []
    for i, raw in enumerate(raw_families):
        if not isinstance(raw, dict):
            raise ValueError(f"model_families[{i}] must be an object")
        fid = raw.get("id") or f"family_{i + 1}"
        seed_indices = raw.get("seed_indices", list(range(n_seeds)))
        if not isinstance(seed_indices, list) or not all(
            isinstance(x, int) for x in seed_indices
        ):
            raise ValueError(f"model_families[{i}].seed_indices must be a list of integers")
        families.append(ModelFamily(
            id=str(fid),
            description=raw.get("description", ""),
            seed_indices=list(seed_indices),
        ))
    return families


def _warn_degenerate_seeds(seeds_term_lists, all_terms_set, max_deg):
    """Warn when two seeds become identical after filtering to the GA's term vocabulary."""
    seen = []
    for idx, seed in enumerate(seeds_term_lists):
        fingerprint = {eq: frozenset(t for t in terms if t in all_terms_set)
                       for eq, terms in seed.items()}
        if fingerprint in seen:
            print(
                f"  WARNING: seed {idx} has the same effective term set as an earlier seed "
                f"after poly_max_degree={max_deg} filtering. It contributes no unique "
                f"structure. Consider removing it from problem.json or raising poly_max_degree."
            )
        else:
            seen.append(fingerprint)


def _parse_seed_metadata(raw_metadata) -> list[SeedMetadata]:
    metadata = []
    for i, raw in enumerate(raw_metadata or []):
        if not isinstance(raw, dict):
            raise ValueError(f"seed_metadata[{i}] must be an object")
        core_terms = {}
        for eq_key, terms in (raw.get("core_terms", {}) or {}).items():
            if not isinstance(terms, list):
                raise ValueError(
                    f"seed_metadata[{i}].core_terms[{eq_key!r}] must be a list"
                )
            core_terms[eq_key] = [canonicalize_term_string(t) for t in terms]
        metadata.append(SeedMetadata(
            seed_index=raw.get("seed_index"),
            core_terms=core_terms,
            family_id=raw.get("family_id", ""),
        ))
    return metadata


def _normalize_constraint_variable(v: str) -> str:
    """Strip accidental d<var>/dt notation from a term-constraint variable field.

    The Formalizer may write "dT/dt" when the evaluator expects "T".
    The evaluator constructs the system key as f"d{variable}/dt", so passing
    "dT/dt" produces "d(dT/dt)/dt", which never matches.  Strip the wrapper
    so both forms ("T" and "dT/dt") resolve to "T".
    """
    if v.startswith("d") and v.endswith("/dt") and len(v) > 4:
        return v[1:-3]
    return v


def load_problem_spec(path: str) -> ProblemSpec:
    """Load problem.json with model-family defaults applied.

    Per formalizer.md, seeds map each derivative `d<var>/dt` to a *list of
    term strings*:

        "seeds": [
          {"dV/dt": ["V", "V*W"], "dW/dt": ["W", "V*W"]}
        ]

    Multiple seeds are supported and encouraged — the Formalizer typically
    picks several candidate models from the literature.

    The constraint weighting strategy comes from `weighting_strategy` in
    problem.json (default: `equi_weighted`). See _resolve_constraint_weight
    for what each strategy does.

    For backward compatibility, a dict-of-coefficients seed form is still
    accepted but its coefficients will be discarded (and re-fit from data
    in data_anchored mode, or replaced by random ±1 in constraint_only).
    """
    cfg = _read_problem_file(path)

    strategy = cfg.get("weighting_strategy", "equi_weighted")
    if strategy not in _ALLOWED_STRATEGIES:
        raise ValueError(
            f"weighting_strategy in {path} is {strategy!r}; "
            f"must be one of {_ALLOWED_STRATEGIES}"
        )

    constraints = []
    for i, raw in enumerate(cfg.get("constraints", [])):
        w, tier_str = _resolve_constraint_weight(raw, strategy)
        hardness = str(raw.get("hardness", "soft") or "soft").lower()
        if hardness not in ("hard", "soft"):
            raise ValueError(
                f"constraint {raw.get('id', i + 1)!r} has invalid hardness "
                f"{hardness!r}; expected 'hard' or 'soft'"
            )
        constraints.append(Constraint(
            subject=raw["subject"],
            relation=raw["relation"],
            weight=w,
            tier=tier_str,
            variable=_normalize_constraint_variable(raw.get("variable", "")),
            target=raw.get("target", 0),
            when=raw.get("when", {}),
            variables=raw.get("variables", []),
            tolerance=raw.get("tolerance", 0.05),
            id=raw.get("id", f"C{i+1}"),
            numerator=raw.get("numerator", ""),
            denominator=raw.get("denominator", ""),
            hardness=hardness,
            term=raw.get("term", ""),
            sign=raw.get("sign", ""),
        ))

    raw_seeds = cfg.get("seeds", [])
    seeds_term_lists = [_normalize_seed_terms(s) for s in raw_seeds]
    ode_variables = cfg.get("ode_variables", [])
    model_families = _parse_model_families(
        cfg.get("model_families", []), len(seeds_term_lists)
    )
    seed_metadata = _parse_seed_metadata(cfg.get("seed_metadata", []))
    poly_max_degree = cfg.get("poly_max_degree")
    if poly_max_degree is not None and (
        not isinstance(poly_max_degree, int) or isinstance(poly_max_degree, bool)
        or poly_max_degree < 1
    ):
        raise ValueError(
            f"poly_max_degree in {path} is {poly_max_degree!r}; "
            f"must be a positive integer or absent."
        )
    return ProblemSpec(
        constraints=constraints,
        seeds_term_lists=seeds_term_lists,
        ode_variables=ode_variables,
        weighting_strategy=strategy,
        model_families=model_families,
        seed_metadata=seed_metadata,
        equation_term_exclude=cfg.get("equation_term_exclude", {}),
        poly_max_degree=poly_max_degree,
    )


def load_problem(path: str):
    """Legacy loader returning the original four-tuple."""
    spec = load_problem_spec(path)
    return (
        spec.constraints,
        spec.seeds_term_lists,
        spec.ode_variables,
        spec.weighting_strategy,
    )


def _normalize_seed_terms(seed: dict) -> dict:
    """Validate and canonicalize a seed's term lists.

    Each value under a `d<var>/dt` key must be either:
      - a list of term strings:  ["V", "V*W"]              ← canonical form
      - a dict of term → coeff:  {"V": 0.5, "V*W": -0.01}  ← legacy; coefficients dropped

    Term strings are canonicalized so author order in source files doesn't
    change the key ("B*A" → "A*B"). Non-derivative keys are passed through
    unchanged for forward-compat. Anything else raises ValueError so the
    user gets a clear failure.
    """
    out = {}
    for key, eq in seed.items():
        if not (isinstance(key, str) and key.startswith("d") and key.endswith("/dt")):
            out[key] = eq
            continue

        if isinstance(eq, list):
            term_list = eq
        elif isinstance(eq, dict):
            # Legacy coefficient-bearing form — extract just the keys
            term_list = list(eq.keys())
        else:
            raise ValueError(
                f"Malformed seed under {key}: expected a list of term strings, "
                f"got {type(eq).__name__}. Per formalizer.md, seeds map each "
                f"derivative to a list of terms (coefficients are fit from data)."
            )

        canonical = []
        seen = set()
        for term_str in term_list:
            if not isinstance(term_str, str):
                raise ValueError(
                    f"Malformed seed entry under {key}: term must be a string, "
                    f"got {term_str!r} ({type(term_str).__name__})"
                )
            ct = canonicalize_term_string(term_str)
            if ct not in seen:
                seen.add(ct)
                canonical.append(ct)
        out[key] = canonical
    return out


# ==========================================================================
# DATA LOADING
# ==========================================================================

def _check_time_gaps(t_data: np.ndarray, threshold_factor: int = 5,
                     max_warnings: int = 5) -> None:
    """Warn if the time series has gaps that will likely cause divergence."""
    if len(t_data) < 2:
        return
    diffs = np.diff(t_data)
    median_dt = np.median(diffs)
    if median_dt <= 0:
        return
    gap_indices = np.where(diffs > threshold_factor * median_dt)[0]
    for i in gap_indices[:max_warnings]:
        print(f"  WARNING: large time gap between t={t_data[i]:.4g} and "
              f"t={t_data[i+1]:.4g} "
              f"(gap={diffs[i]:.4g}, median_dt={median_dt:.4g})")
    if len(gap_indices) > max_warnings:
        print(f"  WARNING: {len(gap_indices) - max_warnings} additional time gaps suppressed")


def load_data(data_file: str, time_col: str, var_names: list[str]):
    """Load CSV. Returns (t_data, obs_y, observed_names).

    Only columns that are actually present in the CSV are loaded.
    Latent variables (declared in var_names but absent from CSV) are skipped.

    Returns:
        t_data:         1D float array, zeroed at start
        obs_y:          (n_observed, n_points) array — only observed variables
        observed_names: list of variable names that were actually loaded
    """
    df = pd.read_csv(data_file, sep=None, engine="python")

    if time_col not in df.columns:
        raise ValidationError(
            f"time column {time_col!r} not in {data_file}; "
            f"available columns: {list(df.columns)}"
        )

    observed_names = [v for v in var_names if v in df.columns]
    latent_names = [v for v in var_names if v not in df.columns]
    if latent_names:
        print(f"  Latent variables (not in CSV, treated as hidden states): {latent_names}")

    required_cols = [time_col] + observed_names
    df = df[required_cols].dropna()

    t_data = df[time_col].values.astype(float)
    t_data = t_data - t_data[0]
    obs_y = df[observed_names].values.T.astype(float) if observed_names else np.zeros((0, len(df)))
    _check_time_gaps(t_data)
    return t_data, obs_y, observed_names


# ==========================================================================
# DATA PREPARATION
# ==========================================================================

def prepare_data(setup_path: str, problem_path: str,
                 data_file_override: str | None = None,
                 mode: str = "constraint_only"):
    """Load configs (and data, if mode allows). Returns the run context dict.

    mode:
      "data_anchored"   — requires a data file. Normalizes data, fits seeds
                          via OLS on numerical derivatives, filters diverging
                          seeds.
      "constraint_only" — no data. Builds a synthetic t grid from setup's
                          `simulation` block (or defaults to t in [0, 50],
                          200 points). Seeds are taken with unit coefficients.
                          Scales are unit; the GA runs in original units.
    """
    print(f"Setup:   {setup_path}")
    print(f"Problem: {problem_path}")
    print(f"Mode:    {mode}")

    # Validate inputs at the boundary so bad CSV columns / mismatched y0 /
    # malformed seed terms / deprecated fields fail here with a clear
    # message, not cryptically deep in the GA.
    candidate_data_file = data_file_override
    if candidate_data_file is None and mode == "data_anchored":
        with open(setup_path) as _f:
            _setup_peek = yaml.safe_load(_f) or {}
        candidate_data_file = _setup_peek.get("data_file")
        if candidate_data_file and not os.path.isabs(candidate_data_file):
            candidate_data_file = os.path.join(
                os.path.dirname(os.path.abspath(setup_path)),
                candidate_data_file,
            )
    try:
        validate_session(setup_path, problem_path, candidate_data_file)
    except ValidationError as e:
        print(f"Validation error: {e}", file=sys.stderr)
        sys.exit(2)

    variables, default_data_file, time_col, max_deg, ga_cfg, reg_cfg, sim_cfg, exclude_terms = load_setup(setup_path)
    problem_spec = load_problem_spec(problem_path)
    if problem_spec.poly_max_degree is not None and problem_spec.poly_max_degree != max_deg:
        print(f"  poly_max_degree override from problem.json: "
              f"{max_deg} (setup.yaml) -> {problem_spec.poly_max_degree} (Formalizer)")
        max_deg = problem_spec.poly_max_degree
    constraints = problem_spec.constraints
    seeds_term_lists = problem_spec.seeds_term_lists
    ode_variables = problem_spec.ode_variables
    weighting_strategy = problem_spec.weighting_strategy
    print(f"  Weighting strategy: {weighting_strategy}")
    print(f"  Constraints: {len(constraints)}  Seeds: {len(seeds_term_lists)}  "
          f"Families: {len(problem_spec.model_families)}")

    # In constraint_only mode the data term is dropped from fitness, so the
    # regularization weight bears the entire load of pushing toward sparse
    # models. The dataclass default (0.03) is tuned for data_anchored use;
    # warn if it looks too low for constraint-only sparse search.
    if mode == "constraint_only" and ga_cfg.weight_regularization < 0.1:
        print(f"  NOTE: weight_regularization={ga_cfg.weight_regularization} "
              f"is low for constraint_only mode. "
              f"Consider 0.2–0.5 in setup.yaml to favor sparse models.")

    var_names = [v.name for v in variables]

    # simulation.y0 (setup.yaml) is declared one entry per setup variable, in
    # setup order (validation.py enforces the length). Map it by name here —
    # before ode_variables filtering reorders/subsets var_names — so each
    # modeled variable's initial condition is looked up by name, not by a
    # positional index into a list whose length/order may have changed.
    setup_y0_cfg = sim_cfg.get("y0")
    y0_by_name = (
        {name: float(val) for name, val in zip(var_names, setup_y0_cfg)}
        if setup_y0_cfg is not None else None
    )

    if ode_variables:
        missing = [v for v in ode_variables if v not in var_names]
        if missing:
            raise ValidationError(
                f"ode_variables {missing} not found in setup ({var_names})"
            )
        variables = [v for v in variables if v.name in ode_variables]
        var_names = [v.name for v in variables]
        print(f"  ode_variables filter applied: modeling {var_names}")

    all_terms = generate_terms(var_names, max_deg, exclude=exclude_terms)
    if exclude_terms:
        print(f"  Excluded terms: {exclude_terms}")
    print(f"  {len(all_terms)} terms/eq: {all_terms}")

    # Detect seeds whose distinguishing terms collapse to duplicates after
    # poly_max_degree filtering. Warns so the Formalizer can be corrected;
    # seeds are kept in place to avoid misaligning seed_metadata indices.
    _warn_degenerate_seeds(problem_spec.seeds_term_lists, set(all_terms), max_deg)

    # Per-equation term exclusions (Fix 4): Formalizer may write equation_term_exclude
    # in problem.json to block biologically invalid terms from specific equations
    # (e.g. resource-only monomials in predator equations). GA mutation respects this.
    eq_term_exclude = problem_spec.equation_term_exclude or {}
    per_eq_terms: dict | None = None
    if eq_term_exclude:
        per_eq_terms = {}
        for v in var_names:
            key = f"d{v}/dt"
            excluded = set(eq_term_exclude.get(key, []))
            per_eq_terms[key] = [t for t in all_terms if t not in excluded]
        excluded_counts = {k: len(all_terms) - len(v) for k, v in per_eq_terms.items() if len(v) < len(all_terms)}
        if excluded_counts:
            print(f"  Per-equation exclusions: { {k: f'-{n}' for k, n in excluded_counts.items()} }")

    if mode == "constraint_only":
        # No data file. Build a synthetic time grid for forward simulation.
        t_start, t_end, n_points = sim_cfg["t_start"], sim_cfg["t_end"], sim_cfg["n_points"]
        t_data = np.linspace(t_start, t_end, n_points)
        if y0_by_name is None:
            y0 = np.ones(len(var_names))
        else:
            y0 = np.array([y0_by_name[v] for v in var_names], dtype=float)
        print(f"  Simulation: t∈[{t_start}, {t_end}], {n_points} points, y0={y0.tolist()}")

        # Seeds: use term lists with unit coefficients. The GA will refine them
        # but there's no data to fit against, so we don't OLS-fit.
        # Sign of each coefficient is inferred from the constraint set;
        # terms with no applicable constraint get a random sign.
        seeds = []
        for seed_terms in seeds_term_lists:
            sys_d = {}
            for v in var_names:
                key = f"d{v}/dt"
                eq_terms = {}
                for t in seed_terms.get(key, []):
                    sign = _infer_seed_sign(t, v, constraints)
                    if sign is None:
                        sign = np.random.choice([-1.0, 1.0])
                    eq_terms[t] = sign
                sys_d[key] = eq_terms
            seeds.append(sys_d)
        for i, s in enumerate(seeds):
            n_total = sum(len(eq) for eq in s.values() if isinstance(eq, dict))
            print(f"  Seed {i}: {n_total} unit-coefficient terms")

        return {
            "mode": mode,
            "var_names": var_names,
            "all_terms": all_terms,
            "poly_max_degree": max_deg,
            "per_eq_terms": per_eq_terms,
            "seeds": seeds,
            "active_seed_indices": list(range(len(seeds))),
            "constraints": constraints,
            "t_data": t_data,
            "obs_y": None,
            "obs_y_orig": None,
            "scales": None,
            "y0": y0,
            "obs_indices": None,
            "ga_cfg": ga_cfg,
            "reg_cfg": reg_cfg,
            "weighting_strategy": weighting_strategy,
            "problem_spec": problem_spec,
            "model_families": problem_spec.model_families,
            "seed_metadata": problem_spec.seed_metadata,
            "candidate_soft_floor": sim_cfg.get("candidate_soft_floor", 0.7),
        }

    # data_anchored mode below
    data_file = data_file_override or default_data_file
    if data_file is None:
        raise ValidationError(
            "no data file provided in data_anchored mode. Pass --data or set "
            "'data_file' in setup.yaml, or use --mode constraint_only."
        )
    print(f"Data:    {data_file}")
    t_data, obs_y, observed_names = load_data(data_file, time_col, var_names)
    latent_names = [v for v in var_names if v not in observed_names]
    obs_indices = [var_names.index(v) for v in observed_names]  # rows in full trajectory
    print(f"  {obs_y.shape[1]} points, {len(observed_names)} observed variable(s): {observed_names}")
    if latent_names:
        print(f"  {len(latent_names)} latent variable(s): {latent_names}")

    # Normalize first, then fit seed coefficients on normalized data.
    # Only observed variables are normalized; normalization is over observed rows only.
    obs_y_norm, obs_scales = normalize_data(obs_y, observed_names,
                                            mode=sim_cfg.get("normalization", "abs_max"))
    print(f"  Normalization ({sim_cfg.get('normalization', 'abs_max')}) scales "
          f"(observed only): {dict(zip(observed_names, obs_scales.tolist()))}")

    # Full scales array (n_vars): 1.0 for latent variables (they start at their IC).
    scales = np.ones(len(var_names))
    for i, v in enumerate(observed_names):
        scales[var_names.index(v)] = obs_scales[i]

    # Build full normalized obs_y (n_vars, n_points) for seed OLS fitting.
    # Latent variable rows are filled with zeros (not used in OLS for their equations).
    obs_y_norm_full = np.zeros((len(var_names), obs_y_norm.shape[1]))
    for obs_i, vi in enumerate(obs_indices):
        obs_y_norm_full[vi, :] = obs_y_norm[obs_i, :]

    # Build full y0 (n_vars): observed vars from data, latent vars from simulation.y0 or 1.0
    y0_full = np.zeros(len(var_names))
    for obs_i, vi in enumerate(obs_indices):
        y0_full[vi] = obs_y_norm[obs_i, 0]  # normalized observed IC
    for v in latent_names:
        vi = var_names.index(v)
        if y0_by_name is not None and v in y0_by_name:
            y0_full[vi] = y0_by_name[v] / scales[vi]  # normalize user-supplied IC
        else:
            y0_full[vi] = 1.0 / scales[vi]  # default: unit in original space, normalized

    # Fit seed coefficients via OLS on numerical derivatives.
    # For observed equations: OLS against actual data derivatives.
    # For latent equations: OLS on zeros (latent trajectory unknown) — gives a near-zero
    # coefficient warm start; the GA will refine them via constraint scoring.
    if seeds_term_lists:
        print(f"  Fitting coefficients for {len(seeds_term_lists)} seed(s) "
              f"via least-squares on numerical derivatives...")
    fitted_seeds = fit_all_seeds(seeds_term_lists, var_names, t_data, obs_y_norm_full)
    for i, s in enumerate(fitted_seeds):
        n_total = sum(len(eq) for eq in s.values() if isinstance(eq, dict))
        print(f"  Seed {i}: {n_total} fitted terms across {len(var_names)} equations")

    # Drop seeds whose forward integration diverges (scoring only observed rows).
    from data_fit import compute_data_fit
    seed_records = []
    for i, seed in enumerate(fitted_seeds):
        score, _, _, status = compute_data_fit(
            seed, var_names, t_data, obs_y_norm,
            y0=y0_full, obs_indices=obs_indices,
        )
        if score >= 0.2:
            seed_records.append((i, seed))
        else:
            reason = f"data_score={score:.3f} < 0.2"
            if status != "ok":
                reason += f" (integration: {status})"
            print(f"  WARNING: seed {i} {reason} — dropping.")
    if not seed_records and fitted_seeds:
        # Every seed's data-fit-derived coefficients diverge (common under heavy
        # noise). Running from random init throws away the formalizer's structural
        # hypothesis — the entire premise of knowledge-informed search. Keep the
        # seeds as warm starts: the GA mutates their coefficients toward stable,
        # data-consistent values from the correct term structure.
        print("  WARNING: all seeds diverge on the fitted coefficients — keeping "
              "them as structural warm starts (the GA will refit coefficients).")
        seed_records = list(enumerate(fitted_seeds))
    seeds = [seed for _, seed in seed_records]
    active_seed_indices = [idx for idx, _ in seed_records]

    return {
        "mode": mode,
        "var_names": var_names,
        "all_terms": all_terms,
        "poly_max_degree": max_deg,
        "per_eq_terms": per_eq_terms,
        "seeds": seeds,
        "active_seed_indices": active_seed_indices,
        "constraints": constraints,
        "t_data": t_data,
        "obs_y": obs_y_norm,
        "obs_y_orig": obs_y,
        "scales": scales,
        "y0": y0_full,
        "obs_indices": obs_indices,
        "ga_cfg": ga_cfg,
        "reg_cfg": reg_cfg,
        "weighting_strategy": weighting_strategy,
        "problem_spec": problem_spec,
        "model_families": problem_spec.model_families,
        "seed_metadata": problem_spec.seed_metadata,
        "candidate_soft_floor": sim_cfg.get("candidate_soft_floor", 0.7),
    }


# ==========================================================================
# OUTPUT FORMATTING
# ==========================================================================

def format_equation(eq: dict) -> str:
    parts = []
    for term in sorted(eq, key=lambda t: (len(t), t)):
        c = eq[term]
        if abs(c) < 1e-10:
            continue
        parts.append(f"{c:+.4f}" if term == "1" else f"{c:+.4f}*{term}")
    return " ".join(parts) if parts else "0"


def print_results(best_sys, best_det, var_names, mode):
    print("\n" + "=" * 60)
    print(f"BEST ODE SYSTEM FOUND  (mode={mode})")
    print("=" * 60)
    for v in var_names:
        key = f"d{v}/dt"
        print(f"  {key} = {format_equation(best_sys.get(key, {}))}")
    print()
    print(f"  Fitness:               {best_det['fitness']:.4f}")
    print(f"  Constraint score:      {best_det['constraint_score']:.4f}")
    print(f"  Regularization reward: {best_det['regularization_reward']:.4f}")
    if mode == "data_anchored":
        print(f"  Data fit score:        {best_det['data_score']:.4f}")
        print(f"  RMSE:                  {best_det['rmse']:.4f}")
    print("=" * 60)


def _constraint_id(c: Constraint, idx: int) -> str:
    """Stable per-constraint identifier for the results breakdown.

    Prefers the Formalizer-assigned `id` field (e.g. "C1"). Falls back to
    a synthesized id built from subject/relation/variable/etc. for legacy
    problem.json files without explicit ids. The constraint_scores key in
    results.json uses this id so downstream agents can pair scores with
    the original constraint definitions.
    """
    if c.id:
        return c.id
    if c.subject == "special":
        var_part = "+".join(c.variables) if c.variables else "_"
    else:
        var_part = c.variable or "_"
    base = f"{c.subject}_{c.relation}_{var_part}"
    if c.target not in (0, "", None):
        base += f"_tgt_{c.target}"
    if c.when:
        base += "_when_" + "_".join(f"{k}_{v}" for k, v in sorted(c.when.items()))
    return f"{idx}_{base}"


def _safe_float(v):
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _json_safe(value):
    if isinstance(value, float):
        return _safe_float(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _constraint_subset_score(breakdown: list[float], constraints: list[Constraint],
                             want_hard: bool) -> float:
    selected = [
        (float(score), c.weight)
        for score, c in zip(breakdown or [], constraints or [])
        if (getattr(c, "hardness", "soft") == "hard") == want_hard
    ]
    if not selected:
        return 1.0
    total_w = sum(w for _, w in selected)
    if total_w <= 0:
        return 1.0
    return sum(score * w for score, w in selected) / total_w


def _hard_failed_constraint_ids(breakdown: list[float], constraints: list[Constraint],
                                threshold: float) -> list[str]:
    return [
        _constraint_id(c, i)
        for i, (c, score) in enumerate(zip(constraints or [], breakdown or []))
        if getattr(c, "hardness", "soft") == "hard" and float(score) < threshold
    ]


def _family_seed_subset(family: ModelFamily, seeds: list[dict],
                        active_seed_indices: list[int]) -> tuple[list[int], list[dict]]:
    active = dict(zip(active_seed_indices, seeds))
    wanted = family.seed_indices if family.seed_indices else list(active_seed_indices)
    indices = [idx for idx in wanted if idx in active]
    return indices, [deepcopy(active[idx]) for idx in indices]


def _core_terms_for_seeds(seed_metadata: list[SeedMetadata],
                          seed_indices: list[int]) -> dict:
    """Merge core_terms from seed_metadata entries matching the given seed indices.

    Matches by seed_index. Entries with seed_index=None are included unconditionally
    for backward compatibility with old problem.json files that used family_id routing.
    """
    wanted = set(seed_indices)
    merged = {}
    for item in seed_metadata or []:
        if item.seed_index is None or item.seed_index in wanted:
            for eq_key, terms in (item.core_terms or {}).items():
                slot = merged.setdefault(eq_key, [])
                for term in terms:
                    ct = canonicalize_term_string(term)
                    if ct not in slot:
                        slot.append(ct)
    return merged


def _model_family_dict(family: ModelFamily) -> dict:
    return {
        "id": family.id,
        "description": family.description,
        "seed_indices": list(family.seed_indices),
    }


def _selection_reason(family_id: str, run: dict, mode: str) -> str:
    det = run["best_det"]
    if mode == "data_anchored":
        return (
            f"selected family {family_id!r} by priority "
            f"hard_pass={det.get('hard_pass', True)}, "
            f"data_score={det.get('data_score', 0.0):.4f}, "
            f"constraint_score={det.get('constraint_score', 0.0):.4f}, "
            f"regularization_reward={det.get('regularization_reward', 0.0):.4f}"
        )
    return (
        f"selected family {family_id!r} by priority "
        f"hard_pass={det.get('hard_pass', True)}, "
        f"constraint_score={det.get('constraint_score', 0.0):.4f}, "
        f"regularization_reward={det.get('regularization_reward', 0.0):.4f}"
    )


def _clean_equations(system: dict, var_names: list[str]) -> dict:
    cleaned = {}
    for v in var_names:
        key = f"d{v}/dt"
        cleaned[key] = {
            t: round(float(c), 6)
            for t, c in system.get(key, {}).items()
            if abs(c) > 1e-10
        }
    return cleaned


def save_results(best_sys, best_det, var_names, path,
                 constraints: list[Constraint] | None = None,
                 mode: str = "data_anchored",
                 weighting_strategy: str = "equi_weighted",
                 seed_baseline_scores: list[dict] | None = None,
                 initial_constraint_weights: dict | None = None,
                 model_families: list[ModelFamily] | None = None,
                 seed_feasibility: list[dict] | None = None,
                 family_results: dict | None = None,
                 selected_family_id: str | None = None,
                 selection_reason: str | None = None,
                 hard_constraint_min_score: float = 0.8,
                 top_candidates: list[dict] | None = None,
                 poly_max_degree: int | None = None):
    """Write the GA result to JSON.

    Schema (consumed by the Runner agent):
      mode:                "data_anchored" or "constraint_only"
      weighting_strategy:  "equi_weighted" / "tiered" / "per_constraint"
      best_equations:      d<var>/dt -> {term: coefficient}
      n_nonzero_terms:     d<var>/dt -> int
      best_fitness, constraint_score, regularization_reward
      data_score, rmse                                  (data_anchored only)
      constraint_scores:   constraint_id -> score in [0, 1]   (if constraints given)
      constraint_weights:  constraint_id -> {weight, tier}    post-adaptation effective weights
      initial_constraint_weights: constraint_id -> float      Formalizer-assigned weights before adaptation
      failed_constraints:  list of constraint_ids with score < 0.5
      seed_baseline_scores: list of {seed_index, fitness, constraint_score, ...}
                            — each seed's score before evolution
    """
    # Equations + per-equation term counts
    best_equations = {}
    n_nonzero_terms = {}
    for v in var_names:
        key = f"d{v}/dt"
        eq = {
            t: round(float(c), 6)
            for t, c in best_sys.get(key, {}).items()
            if abs(c) > 1e-10
        }
        best_equations[key] = eq
        n_nonzero_terms[key] = len(eq)

    out = {
        "mode":                  mode,
        "weighting_strategy":    weighting_strategy,
        "best_equations":        best_equations,
        "n_nonzero_terms":       n_nonzero_terms,
        "best_fitness":          round(best_det["fitness"], 4),
        "constraint_score":      round(best_det["constraint_score"], 4),
        "regularization_reward": round(best_det["regularization_reward"], 4),
        "hard_constraint_score": round(best_det.get("hard_constraint_score", 1.0), 4),
        "hard_pass":             bool(best_det.get("hard_pass", True)),
        "core_penalty":          round(best_det.get("core_penalty", 0.0), 4),
        "dropped_core_terms":    list(best_det.get("dropped_core_terms", [])),
    }
    if poly_max_degree is not None:
        out["poly_max_degree"] = poly_max_degree
    if selected_family_id is not None:
        out["selected_family_id"] = selected_family_id
    if selection_reason is not None:
        out["selection_reason"] = selection_reason

    if mode == "data_anchored":
        out["data_score"] = round(best_det["data_score"], 4)
        out["rmse"] = round(best_det["rmse"], 4)

    if best_det.get("integration_failures"):
        out["integration_failures"] = dict(best_det["integration_failures"])

    if constraints and best_det.get("constraint_breakdown"):
        ids = [_constraint_id(c, i) for i, c in enumerate(constraints)]
        scores = {
            cid: round(float(s), 4)
            for cid, s in zip(ids, best_det["constraint_breakdown"])
        }
        weights = {
            cid: {"weight": round(float(c.weight), 4),
                  "tier":   c.tier or None,
                  "hardness": c.hardness}
            for cid, c in zip(ids, constraints)
        }
        out["constraint_scores"] = scores
        out["constraint_weights"] = weights
        if initial_constraint_weights is not None:
            out["initial_constraint_weights"] = initial_constraint_weights
        out["failed_constraints"] = [k for k, s in scores.items() if s < 0.5]
        out["hard_failed_constraints"] = [
            cid
            for cid, c, s in zip(ids, constraints, best_det["constraint_breakdown"])
            if getattr(c, "hardness", "soft") == "hard"
            and float(s) < hard_constraint_min_score
        ]

    if model_families is not None:
        out["model_families"] = [_model_family_dict(f) for f in model_families]

    if seed_baseline_scores is not None:
        out["seed_baseline_scores"] = seed_baseline_scores
    if seed_feasibility is not None:
        out["seed_feasibility"] = seed_feasibility
    if family_results is not None:
        out["family_results"] = family_results

    if top_candidates:
        out["top_candidates"] = top_candidates

    out = _json_safe(out)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {path}")


# ==========================================================================
# ENTRY POINT
# ==========================================================================

def _score_each_seed(seeds, var_names, all_terms, constraints,
                     t_data, obs_y, ga_cfg, reg_cfg, scales, mode, y0,
                     seed_indices: list[int] | None = None,
                     seed_core_terms: dict | None = None,
                     obs_indices: list[int] | None = None):
    """Score each seed in isolation before the GA runs.

    Records each seed's standalone fitness so the report can tell the
    user which structural hypothesis was strongest at the start. The
    main GA loop scores them internally too, but only keeps the best;
    this helper preserves the per-seed numbers for downstream analysis.
    """
    from ga import score_one
    out = []
    seed_indices = seed_indices or list(range(len(seeds)))
    for i, seed in enumerate(seeds):
        f, d = score_one(
            seed, var_names, all_terms, constraints, t_data, obs_y,
            ga_cfg.weight_constraints,
            ga_cfg.weight_data if mode == "data_anchored" else 0.0,
            ga_cfg.weight_regularization,
            reg_cfg,
            w_data_r2=ga_cfg.weight_data_r2,
            w_data_rmse=ga_cfg.weight_data_rmse,
            scales=scales, mode=mode, y0=y0,
            hard_constraint_min_score=ga_cfg.hard_constraint_min_score,
            regularization_min_constraint_score=ga_cfg.regularization_min_constraint_score,
            seed_core_terms=seed_core_terms,
            seed_constraint_score=None,
            constraint_improvement_to_drop_core=ga_cfg.constraint_improvement_to_drop_core,
            obs_indices=obs_indices,
        )
        breakdown = list(d.constraint_breakdown)
        out.append({
            "seed_index":           seed_indices[i],
            "fitness":              round(float(f), 4),
            "constraint_score":     round(float(d.constraint_score), 4),
            "hard_constraint_score": round(float(d.hard_constraint_score), 4),
            "soft_constraint_score": round(
                _constraint_subset_score(breakdown, constraints, want_hard=False), 4
            ),
            "hard_pass":            bool(d.hard_pass),
            "hard_failed_constraints": _hard_failed_constraint_ids(
                breakdown, constraints, ga_cfg.hard_constraint_min_score
            ),
            "regularization_reward": round(float(d.regularization_reward), 4),
            "data_score":           (round(float(d.data_score), 4)
                                     if mode == "data_anchored" else None),
            "core_penalty":         round(float(d.core_penalty), 4),
            "dropped_core_terms":    list(d.dropped_core_terms),
            "n_terms":              sum(len(eq) for eq in seed.values()
                                        if isinstance(eq, dict)),
        })
    return out


def _build_seed_feasibility(ctx) -> list[dict]:
    """Score every active seed against all constraints, grouped by family."""
    all_constraints = ctx["constraints"]
    all_constraint_ids = [_constraint_id(c, i) for i, c in enumerate(all_constraints)]
    out = []
    for family in ctx["model_families"]:
        seed_indices, fam_seeds = _family_seed_subset(
            family, ctx["seeds"], ctx["active_seed_indices"]
        )
        core_terms = _core_terms_for_seeds(ctx["seed_metadata"], seed_indices)
        scores = _score_each_seed(
            fam_seeds, ctx["var_names"], ctx["all_terms"], all_constraints,
            ctx["t_data"], ctx["obs_y"], ctx["ga_cfg"], ctx["reg_cfg"],
            ctx["scales"], ctx["mode"], ctx["y0"],
            seed_indices=seed_indices,
            seed_core_terms=core_terms,
            obs_indices=ctx.get("obs_indices"),
        ) if fam_seeds else []
        hard_pass_count = sum(1 for s in scores if s["hard_pass"])
        if fam_seeds and hard_pass_count == 0:
            print(f"  WARNING: no seed in family {family.id!r} passes hard constraints.")
        out.append({
            "family_id": family.id,
            "description": family.description,
            "seed_indices": seed_indices,
            "constraint_ids": all_constraint_ids,
            "hard_pass_count": hard_pass_count,
            "seed_scores": scores,
        })
    return out


def _format_family_result(run: dict, var_names: list[str],
                          hard_constraint_min_score: float) -> dict:
    constraints = run["constraints"]
    det = run["best_det"]
    ids = [_constraint_id(c, i) for i, c in enumerate(constraints)]
    breakdown = det.get("constraint_breakdown", [])
    constraint_scores = {
        cid: round(float(score), 4)
        for cid, score in zip(ids, breakdown)
    }
    return {
        "family_id": run["family"].id,
        "description": run["family"].description,
        "seed_indices": run["seed_indices"],
        "constraint_ids": ids,
        "best_equations": _clean_equations(run["best_sys"], var_names),
        "best_fitness": round(float(det.get("fitness", 0.0)), 4),
        "data_score": (
            round(float(det.get("data_score", 0.0)), 4)
            if run["mode"] == "data_anchored" else None
        ),
        "constraint_score": round(float(det.get("constraint_score", 0.0)), 4),
        "hard_constraint_score": round(float(det.get("hard_constraint_score", 1.0)), 4),
        "hard_pass": bool(det.get("hard_pass", True)),
        "regularization_reward": round(float(det.get("regularization_reward", 0.0)), 4),
        "core_penalty": round(float(det.get("core_penalty", 0.0)), 4),
        "dropped_core_terms": list(det.get("dropped_core_terms", [])),
        "constraint_scores": constraint_scores,
        "failed_constraints": [cid for cid, score in constraint_scores.items() if score < 0.5],
        "hard_failed_constraints": _hard_failed_constraint_ids(
            breakdown, constraints, hard_constraint_min_score
        ),
        "seed_baseline_scores": run["seed_baseline_scores"],
        "checkpoint_file": run["ga_cfg"].checkpoint_file,
    }


def _extract_top_candidates(checkpoint_path, constraints, var_names,
                             soft_floor, mode) -> list[dict]:
    """Extract balanced / sparse / constraint-rich candidates from the HoF.

    All returned candidates satisfy hard_pass=True and constraint_score >= soft_floor
    so they are all biologically reasonable. Returns 1–3 distinct candidates;
    fewer if the HoF has less diversity after filtering.
    """
    try:
        cp = load_checkpoint(checkpoint_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        return []

    hof_entries = cp.get("hall_of_fame", [])
    if not hof_entries:
        return []

    candidates = []
    for entry in hof_entries:
        det = entry.get("details", {})
        if not det.get("hard_pass", True):
            continue
        constraint_score = float(det.get("constraint_score", 0.0))
        if constraint_score < soft_floor:
            continue
        system = entry.get("system")
        if system is None:
            continue
        n_terms = sum(len(eq) for eq in system.values() if isinstance(eq, dict))
        candidates.append({
            "system": system,
            "fitness": float(det.get("fitness", 0.0)),
            "constraint_score": constraint_score,
            "regularization_reward": float(det.get("regularization_reward", 0.0)),
            "constraint_breakdown": det.get("constraint_breakdown", []),
            "hard_constraint_score": float(det.get("hard_constraint_score", 1.0)),
            "dropped_core_terms": list(det.get("dropped_core_terms", [])),
            "data_score": float(det.get("data_score", 0.0)),
            "rmse": det.get("rmse", None),
            "n_terms": n_terms,
        })

    if not candidates:
        return []

    balanced       = max(candidates, key=lambda c: c["fitness"])
    sparse         = min(candidates, key=lambda c: (c["n_terms"], -c["constraint_score"]))
    constr_rich    = max(candidates, key=lambda c: (c["constraint_score"], -c["n_terms"]))

    def _fingerprint(c):
        return tuple(sorted(
            (k, tuple(sorted((t, round(v, 4)) for t, v in eq.items())))
            for k, eq in c["system"].items()
        ))

    seen = set()
    result = []
    for label, cand in [("balanced", balanced), ("sparse", sparse),
                        ("constraint_rich", constr_rich)]:
        fp = _fingerprint(cand)
        if fp in seen:
            continue
        seen.add(fp)

        equations = _clean_equations(cand["system"], var_names)
        n_nonzero = {f"d{v}/dt": len(equations.get(f"d{v}/dt", {})) for v in var_names}

        entry = {
            "label": label,
            "equations": equations,
            "n_nonzero_terms": n_nonzero,
            "total_terms": cand["n_terms"],
            "fitness": round(cand["fitness"], 4),
            "constraint_score": round(cand["constraint_score"], 4),
            "regularization_reward": round(cand["regularization_reward"], 4),
            "hard_constraint_score": round(cand["hard_constraint_score"], 4),
            "hard_pass": True,
            "dropped_core_terms": cand["dropped_core_terms"],
        }

        if constraints and cand["constraint_breakdown"]:
            ids = [_constraint_id(c, i) for i, c in enumerate(constraints)]
            entry["constraint_scores"] = {
                cid: round(float(s), 4)
                for cid, s in zip(ids, cand["constraint_breakdown"])
            }
            entry["failed_constraints"] = [
                cid for cid, s in entry["constraint_scores"].items() if s < 0.5
            ]

        if mode == "data_anchored":
            entry["data_score"] = round(cand["data_score"], 4)
            rmse = cand["rmse"]
            entry["rmse"] = round(float(rmse), 4) if rmse is not None and rmse != float("inf") else None

        result.append(entry)

    return result


def _run_single_search(ctx) -> dict:
    """Single GA run: all seeds together with all constraints applied universally."""
    all_seeds = ctx["seeds"]
    all_indices = ctx["active_seed_indices"]
    all_constraints = ctx["constraints"]
    core_terms = _core_terms_for_seeds(ctx["seed_metadata"], all_indices)
    ga_cfg = ctx["ga_cfg"]
    seed_baseline = _score_each_seed(
        all_seeds, ctx["var_names"], ctx["all_terms"], all_constraints,
        ctx["t_data"], ctx["obs_y"], ga_cfg, ctx["reg_cfg"],
        ctx["scales"], ctx["mode"], ctx["y0"],
        seed_indices=all_indices,
        seed_core_terms=core_terms,
        obs_indices=ctx.get("obs_indices"),
    ) if all_seeds else []
    print(f"\nRunning single GA: {len(all_seeds)} seed(s), "
          f"{len(all_constraints)} constraint(s), "
          f"{ga_cfg.population_size} population, "
          f"{ga_cfg.generations} generations")
    if core_terms:
        protected = sum(len(v) for v in core_terms.values())
        print(f"  Protected seed core terms: {protected}")
    best_sys, best_det = run_ga(
        ctx["var_names"], ctx["all_terms"], all_seeds, all_constraints,
        ctx["t_data"], ctx["obs_y"], ga_cfg, ctx["reg_cfg"],
        scales=ctx["scales"], mode=ctx["mode"], y0=ctx["y0"],
        seed_core_terms=core_terms,
        per_eq_terms=ctx.get("per_eq_terms"),
        obs_indices=ctx.get("obs_indices"),
    )
    top_candidates = _extract_top_candidates(
        ga_cfg.checkpoint_file,
        all_constraints,
        ctx["var_names"],
        ctx.get("candidate_soft_floor", 0.7),
        ctx["mode"],
    )
    if len(top_candidates) > 1:
        print(f"\nTop candidates ({len(top_candidates)} distinct): "
              + ", ".join(f"{c['label']}({c['total_terms']} terms, "
                          f"constr={c['constraint_score']:.3f})"
                          for c in top_candidates))

    merged_family = ModelFamily(
        id="all",
        description="all seeds, universal constraints",
        seed_indices=list(all_indices),
    )
    return {
        "family": merged_family,
        "mode": ctx["mode"],
        "constraints": all_constraints,
        "seed_indices": list(all_indices),
        "seeds": all_seeds,
        "core_terms": core_terms,
        "ga_cfg": ga_cfg,
        "best_sys": best_sys,
        "best_det": best_det,
        "seed_baseline_scores": seed_baseline,
        "top_candidates": top_candidates,
    }


def _session_dir_from_output(output: str) -> Path:
    """Return the session directory implied by the results output path.

    The pipeline writes results to ``SESSION_DIR/search/results.json``, so the
    session root is two levels up. Direct CLI use with an arbitrary ``--output``
    falls back to the output's own directory.
    """
    out = Path(output)
    if out.parent.name == "search":
        return out.parent.parent
    return out.parent


def write_symbolic_regression_summary(
    session_dir: Path,
    ctx: dict,
    run: dict,
    selected_family,
    selection_reason: str,
    seed_feasibility: list,
) -> Path:
    """Write the human-readable symbolic-regression summary (Step 4 artifact).

    The agent contracts (runner.md Step 3, report.md, recapper.md) and the
    session manifest all expect ``symbolic_regression.md`` at the session root,
    but the script stage never produced it: downstream agents could not cite
    relaxations or run details, and the artifact map promised a file that did
    not exist. This renders the same information the runner agent was
    contracted to write, straight from the search results, so the audit trail
    is complete without an extra agent call.
    """
    mode = ctx["mode"]
    lines = [
        "# Symbolic regression summary",
        "",
        "## Mode",
        f"`{mode}`."
        + (" Time-series data used for scoring."
           if mode == "data_anchored"
           else " No data; constraint satisfaction and sparsity only."),
        "",
        "## Families tested",
    ]

    families = ctx["model_families"] or []
    if families:
        plural = "family" if len(families) == 1 else "families"
        lines.append(f"{len(families)} model {plural} tested:")
        for fam in families:
            lines.append(f"- `{fam.id}` - {fam.description}")
    else:
        lines.append("No model families recorded; all seeds treated as one group.")
    lines.append(f"- Selected family: `{selected_family.id}`")
    lines.append(f"- Selection reason: {selection_reason}")
    lines.append("")

    lines.append("## Seeds tested")
    baselines = run.get("seed_baseline_scores") or []
    seeds = run.get("seeds") or []
    if baselines:
        lines.append("Baseline fitness before evolution:")
        for entry in baselines:
            idx = entry["seed_index"]
            eq = seeds[idx] if idx < len(seeds) else {}
            terms = "; ".join(f"{k}: {len(v)} terms" for k, v in eq.items())
            lines.append(
                f"- Seed {idx}: fitness {entry['fitness']:.4f}, "
                f"constraint {entry['constraint_score']:.4f}, "
                f"hard_pass {entry['hard_pass']}, "
                f"regularization {entry['regularization_reward']:.4f} "
                f"({terms})"
            )
        best = max(baselines, key=lambda e: e["fitness"])
        lines.append(
            f"Strongest baseline: seed {best['seed_index']} "
            f"(fitness {best['fitness']:.4f})."
        )
    else:
        lines.append("No seeds; search ran from random initialization.")
    if seed_feasibility:
        lines.append("Family-level feasibility:")
        for fam in seed_feasibility:
            n_seeds = len(fam.get("seed_scores") or [])
            lines.append(
                f"- `{fam['family_id']}`: "
                f"{fam['hard_pass_count']}/{n_seeds or 0} seeds pass hard constraints"
            )
    lines.append("")

    lines.append("## Best equation")
    best_sys = run.get("best_sys") or {}
    for key in sorted(best_sys):
        eq = best_sys[key]
        if eq:
            terms = " ".join(
                f"{'+' if c >= 0 else '-'} {abs(c):.4f}*{t}"
                for t, c in sorted(eq.items(), key=lambda kv: -abs(kv[1]))
            )
        else:
            terms = "0"
        lines.append(f"{key} = {terms}")
    lines.append("")

    lines.append("## Fitness")
    det = run.get("best_det")
    if det is not None:
        lines.append(f"- best_fitness: {det['fitness']:.4f}")
        lines.append(f"- constraint_score: {det['constraint_score']:.4f}")
        lines.append(f"- hard_constraint_score: {det['hard_constraint_score']:.4f}")
        lines.append(f"- hard_pass: {det['hard_pass']}")
        lines.append(f"- regularization_reward: {det['regularization_reward']:.4f}")
        if mode == "data_anchored":
            lines.append(f"- data_score: {det['data_score']:.4f}")
            lines.append(f"- rmse: {det['rmse']:.4f}")
        dropped = list(det.get("dropped_core_terms") or [])
        if dropped:
            lines.append("")
            lines.append("## Relaxations")
            lines.append("Protected seed core terms dropped during the search:")
            for term in dropped:
                lines.append(f"- {term}")
    lines.append("")

    path = session_dir / "symbolic_regression.md"
    path.write_text("\n".join(lines))
    return path


def main():
    ap = argparse.ArgumentParser(description="ODE Discovery via GA")
    ap.add_argument("--mode", choices=["data_anchored", "constraint_only"],
                    default="constraint_only",
                    help="Run mode. constraint_only (default) needs no data; "
                         "data_anchored requires --data.")
    ap.add_argument("--data", default=None,
                    help="Path to data CSV. Required for data_anchored mode; "
                         "overrides 'data_file' in setup.yaml. "
                         "Ignored in constraint_only mode.")
    ap.add_argument("--setup", required=True,
                    help="Setup YAML (variables, GA settings)")
    ap.add_argument("--problem", required=True,
                    help="Problem JSON (constraints, seed term lists)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from checkpoint")
    ap.add_argument("--output", default="results.json",
                    help="Output JSON file")
    args = ap.parse_args()

    if args.mode == "constraint_only" and args.data:
        print("  NOTE: --data ignored in constraint_only mode")

    try:
        ctx = prepare_data(args.setup, args.problem,
                           data_file_override=args.data, mode=args.mode)
    except ValidationError as e:
        print(f"Validation error: {e}", file=sys.stderr)
        sys.exit(2)
    ctx["ga_cfg"].resume = args.resume

    seed_feasibility = _build_seed_feasibility(ctx)

    # Capture Formalizer-assigned weights before the GA's adaptive mechanism mutates them.
    initial_weights = {_constraint_id(c, i): round(float(c.weight), 4)
                       for i, c in enumerate(ctx["constraints"])}

    run = _run_single_search(ctx)
    if run["seed_baseline_scores"]:
        print("\nPer-seed baseline (before evolution):")
        for entry in run["seed_baseline_scores"]:
            print(f"  Seed {entry['seed_index']}: "
                  f"fit={entry['fitness']:.4f}  "
                  f"constr={entry['constraint_score']:.4f}  "
                  f"hard_pass={entry['hard_pass']}  "
                  f"reg={entry['regularization_reward']:.4f}  "
                  f"n_terms={entry['n_terms']}")

    selected_family = run["family"]
    selection_reason = _selection_reason(selected_family.id, run, ctx["mode"])
    print(f"\nSelection: {selection_reason}")

    best_sys = run["best_sys"]
    best_det = run["best_det"]
    selected_constraints = run["constraints"]

    if ctx["scales"] is not None:
        # Only denormalize when we actually normalized (data_anchored mode).
        best_sys = denormalize_system(best_sys, ctx["var_names"], ctx["scales"])
        run["best_sys"] = denormalize_system(run["best_sys"], ctx["var_names"], ctx["scales"])
        for cand in run.get("top_candidates") or []:
            if cand.get("equations"):
                cand["equations"] = _clean_equations(
                    denormalize_system(cand["equations"], ctx["var_names"], ctx["scales"]),
                    ctx["var_names"],
                )

    family_results = {
        selected_family.id: _format_family_result(
            run, ctx["var_names"], ctx["ga_cfg"].hard_constraint_min_score
        )
    }

    print_results(best_sys, best_det, ctx["var_names"], ctx["mode"])
    save_results(
        best_sys, best_det, ctx["var_names"], args.output,
        constraints=selected_constraints, mode=ctx["mode"],
        weighting_strategy=ctx["weighting_strategy"],
        seed_baseline_scores=run["seed_baseline_scores"],
        initial_constraint_weights=initial_weights,
        model_families=ctx["model_families"],
        seed_feasibility=seed_feasibility,
        family_results=family_results,
        selected_family_id=selected_family.id,
        selection_reason=selection_reason,
        hard_constraint_min_score=ctx["ga_cfg"].hard_constraint_min_score,
        top_candidates=run.get("top_candidates"),
        poly_max_degree=ctx["poly_max_degree"],
    )

    summary_path = write_symbolic_regression_summary(
        _session_dir_from_output(args.output),
        ctx,
        run,
        selected_family,
        selection_reason,
        seed_feasibility,
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()