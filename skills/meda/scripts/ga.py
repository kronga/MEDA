"""
ga.py — Genetic algorithm for ODE discovery.

Each individual = one complete ODE system (dict of equations).
Fitness = w_constr * constraint_score
        + w_data   * data_score
        + w_reg    * regularization_reward

Seeds: by the time they reach this module they are dicts of the form
    {"dV/dt": {"V": 0.32, "V*W": -0.018}, ...}
i.e. fully fitted (term, coefficient) pairs. Seed *files* on disk store
term lists only; coefficient fitting happens in main.fit_seed_coefficients
before run_ga is called.

Key design notes:
- Caching (hall of fame): we cache the per-individual *constraint breakdown*
  (unweighted per-constraint scores) and *data_score* / *regularization_reward*,
  NOT the final fitness. When adaptive weights modify `c.weight`, we recompute
  the final fitness from the stored breakdown without re-running evaluators.
- Parallel workers: `constraints`, `variables`, `all_terms`, `t_data`,
  `obs_y`, and the regularization config are broadcast to workers via
  initializer — only the candidate system and current weights are sent
  per-task.
"""

from __future__ import annotations
import numpy as np
import json
import os
import time
import multiprocessing
from copy import deepcopy

from equations import (GaConfig, Constraint, evaluate_all_constraints,
                       score_from_breakdown, reset_warnings)
from data_fit import compute_data_fit
from regularization import RegularizationConfig, compute_reward


# ==========================================================================
# INDIVIDUAL CREATION
# ==========================================================================

def empty_system(variables):
    return {f"d{v}/dt": {} for v in variables}


def random_system(variables, all_terms, density=0.2, scale=2.0, per_eq_terms=None):
    sys = empty_system(variables)
    for v in variables:
        key = f"d{v}/dt"
        terms = per_eq_terms.get(key, all_terms) if per_eq_terms else all_terms
        for term in terms:
            if np.random.random() < density:
                sys[key][term] = np.random.uniform(-scale, scale)
    return sys


def from_seed(seed, variables, noise=0.1):
    """Perturb a fitted seed with multiplicative noise on each coefficient."""
    sys = empty_system(variables)
    for v in variables:
        key = f"d{v}/dt"
        if key in seed:
            for term, coeff in seed[key].items():
                sys[key][term] = coeff + np.random.normal(0, abs(coeff * noise) + 0.01)
    return sys


def initial_population(variables, all_terms, seeds, pop_size, per_eq_terms=None):
    pop = [deepcopy(s) for s in seeds]

    if seeds:
        n_vars = max(1, (pop_size * 4 // 10) // len(seeds))
        for s in seeds:
            for _ in range(n_vars):
                pop.append(from_seed(s, variables, noise=0.3))

    while len(pop) < pop_size:
        pop.append(random_system(variables, all_terms, per_eq_terms=per_eq_terms))

    return pop[:pop_size]


# ==========================================================================
# MUTATION & CROSSOVER
# ==========================================================================

def mutate(system, variables, all_terms, rate=0.3, per_eq_terms=None):
    child = deepcopy(system)
    if np.random.random() > rate:
        return child

    var = np.random.choice(variables)
    key = f"d{var}/dt"
    eq = child.get(key, {})

    eq_terms = per_eq_terms.get(key, all_terms) if per_eq_terms else all_terms
    active = [t for t in eq_terms if abs(eq.get(t, 0)) > 1e-10]
    inactive = [t for t in eq_terms if abs(eq.get(t, 0)) < 1e-10]

    choice = np.random.choice(["tweak", "add", "remove"], p=[0.5, 0.3, 0.2])

    if choice == "tweak" and active:
        t = np.random.choice(active)
        eq[t] += np.random.normal(0, abs(eq[t]) * 0.2 + 0.05)
    elif choice == "add" and inactive:
        t = np.random.choice(inactive)
        eq[t] = np.random.uniform(-1.0, 1.0)
    elif choice == "remove" and active:
        t = np.random.choice(active)
        del eq[t]

    child[key] = {t: c for t, c in eq.items() if abs(c) > 1e-10}
    return child


def crossover(parent_a, parent_b, variables):
    child = {}
    for v in variables:
        key = f"d{v}/dt"
        src = parent_a if np.random.random() < 0.5 else parent_b
        child[key] = deepcopy(src.get(key, {}))
    return child


# ==========================================================================
# SELECTION
# ==========================================================================

def tournament(pop, scores, k=5):
    idx = np.random.choice(len(pop), size=min(k, len(pop)), replace=False)
    best = idx[np.argmax(scores[idx])]
    return pop[best]


def _argmax_random_tie(scores: np.ndarray) -> int:
    """argmax that breaks ties uniformly at random.

    Plain np.argmax always picks the first match, which systematically
    biases elitism toward early-listed individuals when many share the
    max score (common in late GA when the population converges).
    """
    max_val = scores.max()
    candidates = np.flatnonzero(scores >= max_val - 1e-15)
    return int(np.random.choice(candidates))


def _breed_one(pop, scores, variables, all_terms, cross_rate, mut_rate, per_eq_terms=None):
    if np.random.random() < cross_rate:
        a = tournament(pop, scores)
        b = tournament(pop, scores)
        child = crossover(a, b, variables)
    else:
        child = deepcopy(tournament(pop, scores))
    return mutate(child, variables, all_terms, mut_rate, per_eq_terms=per_eq_terms)


def build_next_generation(pop, scores, seeds, hall_of_fame, variables, all_terms,
                          pop_size, n_elite, cross_rate, mut_rate,
                          include_seeds: bool, per_eq_terms=None):
    """Assemble next generation.

    Slot allocation:
      1. Elites — top n_elite individuals, unchanged
      2. Seeds — only if include_seeds (early generations only)
      3. Hall of fame — best-ever individuals
      4. Bred children — tournament + crossover/mutation
    """
    new_pop = []

    # 1. Elites
    if n_elite > 0:
        for ei in np.argsort(scores)[-n_elite:]:
            new_pop.append(deepcopy(pop[ei]))

    # 2. Seed preservation (gated — prevents stale seeds from dragging back progress)
    if include_seeds:
        for seed in (seeds or []):
            if len(new_pop) < pop_size:
                new_pop.append(deepcopy(seed))

    # 3. Hall of fame injection
    for entry in hall_of_fame:
        if len(new_pop) < pop_size:
            new_pop.append(deepcopy(entry.system))

    # 4. Breed the rest
    while len(new_pop) < pop_size:
        new_pop.append(_breed_one(pop, scores, variables, all_terms,
                                  cross_rate, mut_rate, per_eq_terms=per_eq_terms))

    return new_pop[:pop_size]


# ==========================================================================
# SCORING RESULT CONTAINER
# ==========================================================================

class ScoreDetails:
    """Mutable score record. Stores weight-independent raw measurements
    (breakdown, data_score, regularization_reward) so the fitness can be
    recomputed under updated weights without re-running evaluators.
    """
    __slots__ = ("fitness", "data_score", "rmse", "constraint_score",
                 "regularization_reward", "constraint_breakdown",
                 "hard_constraint_score", "hard_pass",
                 "core_penalty", "dropped_core_terms",
                 "integration_status")

    def __init__(self, fitness, data_score, rmse, constraint_score,
                 regularization_reward, constraint_breakdown,
                 hard_constraint_score=1.0, hard_pass=True,
                 core_penalty=0.0, dropped_core_terms=None,
                 integration_status="ok"):
        self.fitness = fitness
        self.data_score = data_score
        self.rmse = rmse
        self.constraint_score = constraint_score
        self.regularization_reward = regularization_reward
        self.constraint_breakdown = constraint_breakdown
        self.hard_constraint_score = hard_constraint_score
        self.hard_pass = hard_pass
        self.core_penalty = core_penalty
        self.dropped_core_terms = dropped_core_terms or []
        self.integration_status = integration_status

    def as_dict(self):
        return {
            "fitness": float(self.fitness),
            "data_score": float(self.data_score),
            "rmse": float(self.rmse),
            "constraint_score": float(self.constraint_score),
            "regularization_reward": float(self.regularization_reward),
            "constraint_breakdown": list(self.constraint_breakdown),
            "hard_constraint_score": float(self.hard_constraint_score),
            "hard_pass": bool(self.hard_pass),
            "core_penalty": float(self.core_penalty),
            "dropped_core_terms": list(self.dropped_core_terms),
            "integration_status": str(self.integration_status),
        }


class HallOfFameEntry:
    """Records an individual plus everything needed to re-score it under new weights."""
    __slots__ = ("fitness", "system", "details")

    def __init__(self, fitness, system, details: ScoreDetails):
        self.fitness = fitness
        self.system = system
        self.details = details


# ==========================================================================
# FITNESS COMPOSITION
# ==========================================================================

def _compose_fitness_from(constraint_score, data_score, regularization_reward,
                          w_constr, w_data, w_reg):
    """Weighted sum of the three fitness components."""
    return (w_constr * constraint_score
            + w_data * data_score
            + w_reg * regularization_reward)


def _compose_fitness(details: ScoreDetails, w_constr, w_data, w_reg):
    """Combine current weights with stored per-component scores."""
    return _compose_fitness_from(
        details.constraint_score, details.data_score,
        details.regularization_reward, w_constr, w_data, w_reg,
    )


def _apply_gating(raw_fitness, hard_score, hard_pass, core_penalty):
    """Gate raw fitness. Hard-fail candidates are scaled down by their hard
    score; hard-pass candidates pay the protected-core-drop penalty."""
    if not hard_pass:
        return hard_score * raw_fitness
    return max(0.0, raw_fitness - core_penalty)


def _constraint_id(c: Constraint, idx: int) -> str:
    return c.id or f"C{idx + 1}"


def _hard_constraint_status(breakdown, constraints, threshold,
                            conservation_min_score=None):
    """Return (minimum hard score, hard-pass bool) for one score breakdown.

    If conservation_min_score is supplied, sum_conserved and
    sum_rate_conserved constraints are additionally checked against that
    stricter threshold — a conservation violation cannot be bought off by
    gains on soft dynamical constraints.
    """
    if not constraints or not breakdown:
        return 1.0, True
    hard_scores = [
        float(score)
        for c, score in zip(constraints, breakdown)
        if getattr(c, "hardness", "soft") == "hard"
    ]
    if not hard_scores:
        return 1.0, True
    min_score = min(hard_scores)
    if not (min_score >= threshold):
        return min_score, False
    if conservation_min_score is not None:
        conservation_scores = [
            float(score)
            for c, score in zip(constraints, breakdown)
            if getattr(c, "subject", "") in ("sum_conserved", "sum_rate_conserved")
        ]
        if conservation_scores:
            min_conservation = min(conservation_scores)
            if min_conservation < conservation_min_score:
                return min_conservation, False
    return min_score, True


def _missing_core_terms(system, seed_core_terms):
    """List protected core terms absent from the candidate system."""
    missing = []
    if not seed_core_terms:
        return missing
    for eq_key, terms in seed_core_terms.items():
        eq = system.get(eq_key, {})
        if not isinstance(eq, dict):
            eq = {}
        for term in terms:
            if abs(float(eq.get(term, 0.0))) <= 1e-10:
                missing.append(f"{eq_key}:{term}")
    return missing


def _core_drop_penalty(missing_terms, constraint_score,
                       seed_constraint_score, improvement_threshold):
    """Small penalty for dropping protected mechanism terms without evidence.

    The reference score is floored at 0.5 so that seeds which start at near-zero
    fitness (e.g. due to hard-constraint failure) don't make the improvement
    threshold trivially easy to pass.
    """
    if not missing_terms or seed_constraint_score is None:
        return 0.0
    reference = max(float(seed_constraint_score), 0.5)
    improved = constraint_score >= reference + improvement_threshold
    if improved:
        return min(0.05, 0.01 * len(missing_terms))
    return min(0.20, 0.04 * len(missing_terms))


def _finalize_details(system, details: ScoreDetails, constraints,
                      w_constr, w_data, w_reg,
                      hard_constraint_min_score,
                      seed_core_terms=None,
                      seed_constraint_score=None,
                      constraint_improvement_to_drop_core=0.05,
                      conservation_min_score=0.95) -> ScoreDetails:
    """Apply hard-constraint gating and protected-core penalties."""
    hard_score, hard_pass = _hard_constraint_status(
        details.constraint_breakdown, constraints, hard_constraint_min_score,
        conservation_min_score=conservation_min_score,
    )
    missing_core = _missing_core_terms(system, seed_core_terms)
    core_penalty = _core_drop_penalty(
        missing_core,
        details.constraint_score,
        seed_constraint_score,
        constraint_improvement_to_drop_core,
    )
    raw_fitness = _compose_fitness(details, w_constr, w_data, w_reg)
    details.hard_constraint_score = hard_score
    details.hard_pass = hard_pass
    details.dropped_core_terms = missing_core
    details.core_penalty = core_penalty
    details.fitness = _apply_gating(raw_fitness, hard_score, hard_pass, core_penalty)
    return details


def score_one(system, variables, all_terms, constraints,
              t_data, obs_y, w_constr, w_data, w_reg,
              reg_cfg: RegularizationConfig,
              w_data_r2=0.5, w_data_rmse=0.5,
              scales=None,
              mode: str = "data_anchored",
              y0: "np.ndarray | None" = None,
              hard_constraint_min_score: float = 0.8,
              conservation_min_score: float = 0.95,
              regularization_min_constraint_score: float = 0.0,
              seed_core_terms: dict | None = None,
              seed_constraint_score: float | None = None,
              constraint_improvement_to_drop_core: float = 0.05,
              obs_indices: "list[int] | None" = None) -> tuple[float, ScoreDetails]:
    """Score one individual. Returns (fitness, ScoreDetails).

    mode:
      "data_anchored"  — integrate from obs_y[:,0], score against obs_y,
                         evaluate constraints on the predicted trajectory.
      "constraint_only" — no observed data. Integrate from y0 over t_data,
                         evaluate constraints on the simulated trajectory.
                         data_score and rmse are 0.0 and inf placeholders.

    On integration failure in data_anchored mode, the previous implementation
    evaluated constraints on the *observed* data — silently rewarding broken
    systems whose constraints happened to be satisfied by the data itself.
    Now: on failure, constraints get a 0 breakdown.
    """
    if mode == "constraint_only":
        from data_fit import simulate_system
        if y0 is None:
            # Caller didn't supply an initial condition. Default to ones —
            # a reasonable, non-degenerate starting point in normalized space.
            y0 = np.ones(len(variables))
        traj, integration_status = simulate_system(system, variables, y0, t_data)
        data_sc = 0.0
        rmse = float("inf")
        if traj is None:
            # Integration failed — give a zero constraint breakdown rather
            # than fabricating a trajectory.
            n_c = len(constraints) if constraints else 0
            details = ScoreDetails(
                fitness=0.0,
                data_score=0.0,
                rmse=float("inf"),
                constraint_score=0.0,
                regularization_reward=0.0,
                constraint_breakdown=[0.0] * n_c,
                integration_status=integration_status,
            )
            details = _finalize_details(
                system, details, constraints, w_constr, w_data, w_reg,
                hard_constraint_min_score,
                seed_core_terms=seed_core_terms,
                seed_constraint_score=seed_constraint_score,
                constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
                conservation_min_score=conservation_min_score,
            )
            return details.fitness, details
        constr_sc, breakdown = evaluate_all_constraints(
            system, variables, constraints, t_data, traj,
            return_breakdown=True, scales=scales,
        )
        reg_reward = compute_reward(system, variables, reg_cfg,
                                    data_score=None,
                                    constraint_score=constr_sc,
                                    min_constraint_score=regularization_min_constraint_score)
    else:
        data_sc, rmse, predicted, integration_status = compute_data_fit(
            system, variables, t_data, obs_y,
            w_r2=w_data_r2, w_rmse=w_data_rmse,
            y0=y0, obs_indices=obs_indices,
        )

        if predicted is not None:
            constr_sc, breakdown = evaluate_all_constraints(
                system, variables, constraints, t_data, predicted,
                return_breakdown=True, scales=scales,
            )
        else:
            # Integration failed. Previously this fell back to obs_y, which
            # evaluated constraints on the data itself — a silent bug that
            # rewarded broken systems whose constraints were satisfied by
            # the data. Now: zero breakdown.
            n_c = len(constraints) if constraints else 0
            constr_sc, breakdown = 0.0, [0.0] * n_c

        reg_reward = compute_reward(system, variables, reg_cfg,
                                    data_score=data_sc,
                                    constraint_score=constr_sc,
                                    min_constraint_score=regularization_min_constraint_score)

    details = ScoreDetails(
        fitness=0.0,
        data_score=data_sc,
        rmse=rmse,
        constraint_score=constr_sc,
        regularization_reward=reg_reward,
        constraint_breakdown=breakdown,
        integration_status=integration_status,
    )
    details = _finalize_details(
        system, details, constraints, w_constr, w_data, w_reg,
        hard_constraint_min_score,
        seed_core_terms=seed_core_terms,
        seed_constraint_score=seed_constraint_score,
        constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
        conservation_min_score=conservation_min_score,
    )
    return details.fitness, details


# ==========================================================================
# PARALLEL WORKER HARNESS
# ==========================================================================

_worker_data = {}


def _init_worker(variables, all_terms, t_data, obs_y, constraints, reg_cfg,
                 scales=None, mode="data_anchored", y0=None,
                 hard_constraint_min_score=0.8,
                 conservation_min_score=0.95,
                 regularization_min_constraint_score=0.0,
                 seed_core_terms=None,
                 seed_constraint_score=None,
                 constraint_improvement_to_drop_core=0.05,
                 obs_indices=None):
    """Initializer broadcasts read-only data to each worker exactly once.

    constraints are sent here too — they only change when weights adapt,
    and weights are re-broadcast via the per-task payload.

    mode and y0 are broadcast here since they are run-level constants:
    mode never changes within a run, and y0 (used only in constraint_only
    mode) is fixed once at GA setup.

    obs_indices: list of int mapping observed rows in obs_y to variable
    indices in the full system. None means all variables are observed.
    """
    _worker_data["variables"] = variables
    _worker_data["all_terms"] = all_terms
    _worker_data["t_data"] = t_data
    _worker_data["obs_y"] = obs_y
    _worker_data["constraints"] = constraints
    _worker_data["reg_cfg"] = reg_cfg
    _worker_data["scales"] = scales
    _worker_data["mode"] = mode
    _worker_data["y0"] = y0
    _worker_data["hard_constraint_min_score"] = hard_constraint_min_score
    _worker_data["conservation_min_score"] = conservation_min_score
    _worker_data["obs_indices"] = obs_indices
    _worker_data["regularization_min_constraint_score"] = regularization_min_constraint_score
    _worker_data["seed_core_terms"] = seed_core_terms
    _worker_data["seed_constraint_score"] = seed_constraint_score
    _worker_data["constraint_improvement_to_drop_core"] = constraint_improvement_to_drop_core


def _score_one_worker(task):
    """Per-task payload: system + current weights.

    Weights are re-sent each call (cheap — seven floats) so adaptive weight
    updates propagate without re-initializing the pool.
    """
    system, w_constr, w_data, w_reg, w_data_r2, w_data_rmse, cur_weights = task

    # Apply current weights to the constraint list (copies to avoid mutating workers' shared state)
    constraints = _worker_data["constraints"]
    if cur_weights is not None:
        for c, w in zip(constraints, cur_weights):
            c.weight = w

    return score_one(
        system,
        _worker_data["variables"],
        _worker_data["all_terms"],
        constraints,
        _worker_data["t_data"],
        _worker_data["obs_y"],
        w_constr, w_data, w_reg,
        _worker_data["reg_cfg"],
        w_data_r2=w_data_r2,
        w_data_rmse=w_data_rmse,
        scales=_worker_data.get("scales"),
        mode=_worker_data.get("mode", "data_anchored"),
        y0=_worker_data.get("y0"),
        hard_constraint_min_score=_worker_data.get("hard_constraint_min_score", 0.8),
        conservation_min_score=_worker_data.get("conservation_min_score", 0.95),
        regularization_min_constraint_score=_worker_data.get("regularization_min_constraint_score", 0.0),
        seed_core_terms=_worker_data.get("seed_core_terms"),
        seed_constraint_score=_worker_data.get("seed_constraint_score"),
        constraint_improvement_to_drop_core=_worker_data.get("constraint_improvement_to_drop_core", 0.05),
        obs_indices=_worker_data.get("obs_indices"),
    )


# ==========================================================================
# HALL OF FAME
# ==========================================================================

def _sys_key(system):
    """Hashable key for deduplication of ODE systems."""
    return tuple(
        (eq_name, tuple(sorted((t, round(c, 6)) for t, c in terms.items())))
        for eq_name, terms in sorted(system.items())
    )


def _rescore_details(details: ScoreDetails, constraints,
                     w_constr, w_data, w_reg,
                     hard_constraint_min_score=0.8,
                     seed_constraint_score=None,
                     constraint_improvement_to_drop_core=0.05,
                     conservation_min_score=0.95) -> ScoreDetails:
    """Recompute fitness and constraint_score under current weights.

    data_score, rmse, regularization_reward, and the per-constraint breakdown
    are weight-independent — they stay as-is. Only the weighted aggregates
    change.
    """
    new_constraint_score = score_from_breakdown(details.constraint_breakdown, constraints)
    hard_score, hard_pass = _hard_constraint_status(
        details.constraint_breakdown, constraints, hard_constraint_min_score,
        conservation_min_score=conservation_min_score,
    )
    core_penalty = _core_drop_penalty(
        details.dropped_core_terms,
        new_constraint_score,
        seed_constraint_score,
        constraint_improvement_to_drop_core,
    )
    raw_fitness = _compose_fitness_from(
        new_constraint_score, details.data_score,
        details.regularization_reward, w_constr, w_data, w_reg,
    )
    new_fitness = _apply_gating(raw_fitness, hard_score, hard_pass, core_penalty)
    return ScoreDetails(
        fitness=new_fitness,
        data_score=details.data_score,
        rmse=details.rmse,
        constraint_score=new_constraint_score,
        regularization_reward=details.regularization_reward,
        constraint_breakdown=details.constraint_breakdown,
        hard_constraint_score=hard_score,
        hard_pass=hard_pass,
        core_penalty=core_penalty,
        dropped_core_terms=details.dropped_core_terms,
    )


def _n_terms(system) -> int:
    return sum(len(eq) for eq in system.values() if isinstance(eq, dict))


def _update_hall_of_fame(hall, new_entries, royalty_size,
                         constraints, w_constr, w_data, w_reg,
                         hard_constraint_min_score=0.8,
                         seed_constraint_score=None,
                         constraint_improvement_to_drop_core=0.05,
                         conservation_min_score=0.95):
    """Merge new entries, re-score everything under current weights, keep top.

    Returns the top-royalty_size entries by fitness PLUS one representative
    per distinct term count (the best-fitness entry at each count). The extra
    diversity entries are appended beyond the royalty_size slice so they do
    not displace the elite individuals but are available for post-run analysis
    via _extract_top_candidates.
    """
    seen: dict = {}
    for entry in hall + new_entries:
        key = _sys_key(entry.system)
        fresh_details = _rescore_details(entry.details, constraints,
                                         w_constr, w_data, w_reg,
                                         hard_constraint_min_score,
                                         seed_constraint_score,
                                         constraint_improvement_to_drop_core,
                                         conservation_min_score=conservation_min_score)
        fresh_entry = HallOfFameEntry(fresh_details.fitness, entry.system, fresh_details)
        if key not in seen or fresh_entry.fitness > seen[key].fitness:
            seen[key] = fresh_entry

    merged = sorted(seen.values(), key=lambda e: e.fitness, reverse=True)
    top_n = merged[:royalty_size]

    # Diversity layer: best entry per distinct term count not already in top_n
    top_n_keys = {_sys_key(e.system) for e in top_n}
    best_per_nterms: dict[int, HallOfFameEntry] = {}
    for entry in merged:
        n = _n_terms(entry.system)
        if n not in best_per_nterms or entry.fitness > best_per_nterms[n].fitness:
            best_per_nterms[n] = entry
    diversity = [e for e in best_per_nterms.values()
                 if _sys_key(e.system) not in top_n_keys]

    return top_n + diversity


# ==========================================================================
# POPULATION SCORING
# ==========================================================================

def _score_population(pop, hall_of_fame, variables, all_terms, constraints,
                      t_data, obs_y, w_constr, w_data, w_reg,
                      w_data_r2, w_data_rmse, reg_cfg, pool, scales=None,
                      mode="data_anchored", y0=None,
                      hard_constraint_min_score=0.8,
                      conservation_min_score=0.95,
                      regularization_min_constraint_score=0.0,
                      seed_core_terms=None,
                      seed_constraint_score=None,
                      constraint_improvement_to_drop_core=0.05,
                      obs_indices=None):
    """Score all individuals.

    Hall-of-fame cache stores RAW (weight-independent) measurements, so
    re-scoring under updated weights is just a weighted sum — no evaluator
    calls. Cache hits are still exact under adaptive weights.

    Returns (scores_array, details_list).
    """
    # Build cache from HoF: key -> ScoreDetails (weight-independent raws are current)
    cache: dict = {_sys_key(e.system): e.details for e in hall_of_fame}

    scores = np.zeros(len(pop))
    details: list[ScoreDetails] = [None] * len(pop)
    to_eval_indices: list[int] = []
    to_eval_tasks: list = []

    cur_weights = [c.weight for c in constraints] if constraints else None

    for i, ind in enumerate(pop):
        key = _sys_key(ind)
        if key in cache:
            # Rescore cached details under current weights — cheap, no evaluators
            d = _rescore_details(
                cache[key], constraints, w_constr, w_data, w_reg,
                hard_constraint_min_score,
                seed_constraint_score,
                constraint_improvement_to_drop_core,
                conservation_min_score=conservation_min_score,
            )
            scores[i] = d.fitness
            details[i] = d
        else:
            to_eval_indices.append(i)
            to_eval_tasks.append((ind, w_constr, w_data, w_reg,
                                  w_data_r2, w_data_rmse, cur_weights))

    if not to_eval_indices:
        return scores, details

    if pool is not None:
        results = pool.map(_score_one_worker, to_eval_tasks)
    else:
        results = []
        for task in to_eval_tasks:
            system, w_c, w_d, w_r, w_r2, w_rm, _ = task
            results.append(score_one(
                system, variables, all_terms, constraints, t_data, obs_y,
                w_c, w_d, w_r, reg_cfg,
                w_data_r2=w_r2, w_data_rmse=w_rm,
                scales=scales, mode=mode, y0=y0,
                hard_constraint_min_score=hard_constraint_min_score,
                conservation_min_score=conservation_min_score,
                regularization_min_constraint_score=regularization_min_constraint_score,
                seed_core_terms=seed_core_terms,
                seed_constraint_score=seed_constraint_score,
                constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
                obs_indices=obs_indices,
            ))

    for idx, (s, d) in zip(to_eval_indices, results):
        scores[idx] = s
        details[idx] = d

    return scores, details


# ==========================================================================
# BEST-INDIVIDUAL TRACKING
# ==========================================================================

def _update_best(pop, scores, details, best_fit, best_sys, best_det,
                 stagnant, min_improvement):
    """Track global best individual with random tie-breaking."""
    gi = _argmax_random_tie(scores)
    if scores[gi] > best_fit + min_improvement:
        stagnant = 0
    else:
        stagnant += 1
    if scores[gi] > best_fit:
        return scores[gi], deepcopy(pop[gi]), details[gi], stagnant
    return best_fit, best_sys, best_det, stagnant


# ==========================================================================
# ADAPTIVE CONSTRAINT WEIGHTS
# ==========================================================================

def adapt_constraint_weights(constraints, details, generation, adapt_every=10):
    """Adjust per-constraint weights based on population-level satisfaction.

    Returns True if any weights were modified (caller can then invalidate
    caches / re-broadcast to workers).
    """
    if generation % adapt_every != 0 or not constraints:
        return False

    breakdowns = [d.constraint_breakdown for d in details
                  if d is not None and d.constraint_breakdown]
    if not breakdowns:
        return False

    import tuning
    t_cfg = tuning.get()
    w_min = float(t_cfg.adaptive_weight_min)
    w_max = float(t_cfg.adaptive_weight_max)

    changed = False
    for i, c in enumerate(constraints):
        if c.subject == "term":
            continue  # structural sign constraints are fixed-weight; trajectory scoring cannot resolve them
        per_constraint = [b[i] for b in breakdowns if i < len(b)]
        if not per_constraint:
            continue
        avg = float(np.mean(per_constraint))
        old = c.weight
        if avg > t_cfg.adaptive_weight_relax_above:
            c.weight = max(w_min, c.weight * t_cfg.adaptive_weight_relax_factor)
        elif avg < t_cfg.adaptive_weight_boost_below:
            c.weight = min(w_max, c.weight * t_cfg.adaptive_weight_boost_factor)
        if c.weight != old:
            changed = True
    return changed


# ==========================================================================
# DIVERSITY INJECTION
# ==========================================================================

def _inject_diversity(pop, scores, variables, all_terms, fraction=0.2):
    n_inject = max(1, int(len(pop) * fraction))
    for i in np.argsort(scores)[:n_inject]:
        pop[i] = random_system(variables, all_terms)
    return n_inject


# ==========================================================================
# SEED BASELINE
# ==========================================================================

def _score_seeds(seeds, variables, all_terms, constraints, t_data, obs_y,
                 w_constr, w_data, w_reg, w_data_r2, w_data_rmse,
                 reg_cfg: RegularizationConfig, scales=None,
                 mode="data_anchored", y0=None,
                 hard_constraint_min_score=0.8,
                 conservation_min_score=0.95,
                 regularization_min_constraint_score=0.0,
                 seed_core_terms=None,
                 constraint_improvement_to_drop_core=0.05,
                 obs_indices=None):
    best_fit, best_sys, best_det = -1.0, None, None
    max_constraint_score = 0.0
    for seed in seeds:
        f, d = score_one(seed, variables, all_terms, constraints, t_data, obs_y,
                         w_constr, w_data, w_reg, reg_cfg,
                         w_data_r2=w_data_r2, w_data_rmse=w_data_rmse,
                         scales=scales, mode=mode, y0=y0,
                         hard_constraint_min_score=hard_constraint_min_score,
                         conservation_min_score=conservation_min_score,
                         regularization_min_constraint_score=regularization_min_constraint_score,
                         seed_core_terms=seed_core_terms,
                         seed_constraint_score=None,
                         constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
                         obs_indices=obs_indices)
        if d.constraint_score > max_constraint_score:
            max_constraint_score = d.constraint_score
        if f > best_fit:
            best_fit, best_sys, best_det = f, deepcopy(seed), d
    return best_fit, best_sys, best_det, max_constraint_score


# ==========================================================================
# CHECKPOINT
# ==========================================================================

def _clean(system):
    return {k: {t: float(c) for t, c in eq.items()} for k, eq in system.items()}


def save_checkpoint(path, gen, pop, scores, best_sys, best_det, hall_of_fame=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = {
        "generation": gen,
        "best_system": _clean(best_sys),
        "best_fitness": best_det.fitness,
        "best_data_score": best_det.data_score,
        "best_rmse": best_det.rmse,
        "best_constraint_score": best_det.constraint_score,
        "best_regularization_reward": best_det.regularization_reward,
        "best_constraint_breakdown": list(best_det.constraint_breakdown),
        "best_hard_constraint_score": best_det.hard_constraint_score,
        "best_hard_pass": best_det.hard_pass,
        "best_core_penalty": best_det.core_penalty,
        "best_dropped_core_terms": list(best_det.dropped_core_terms),
        "population": [_clean(ind) for ind in pop],
        "fitness_scores": [float(s) for s in scores],
    }
    if hall_of_fame is not None:
        data["hall_of_fame"] = [
            {
                "fitness": float(e.fitness),
                "system": _clean(e.system),
                "details": e.details.as_dict(),
            }
            for e in hall_of_fame
        ]
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_checkpoint(path):
    with open(path) as f:
        return json.load(f)


def _restore_from_checkpoint(ckpt_file):
    cp = load_checkpoint(ckpt_file)
    if "best_regularization_reward" not in cp and "best_sparsity_score" in cp:
        raise ValueError(
            f"{ckpt_file}: checkpoint uses the legacy key 'best_sparsity_score' "
            f"(renamed to 'best_regularization_reward'). Delete this checkpoint "
            f"and rerun the session — the schema changed and resuming silently "
            f"could corrupt the run's regularization tracking."
        )
    pop = cp["population"]
    start_gen = cp["generation"] + 1
    scores = np.array(cp.get("fitness_scores", [0.0] * len(pop)))
    best_sys = cp["best_system"]
    reg_reward = cp.get("best_regularization_reward", 0.0)
    best_det = ScoreDetails(
        fitness=cp["best_fitness"],
        data_score=cp.get("best_data_score", 0.0),
        rmse=cp["best_rmse"],
        constraint_score=cp["best_constraint_score"],
        regularization_reward=reg_reward,
        constraint_breakdown=cp.get("best_constraint_breakdown", []),
        hard_constraint_score=cp.get("best_hard_constraint_score", 1.0),
        hard_pass=cp.get("best_hard_pass", True),
        core_penalty=cp.get("best_core_penalty", 0.0),
        dropped_core_terms=cp.get("best_dropped_core_terms", []),
        integration_status=cp.get("best_integration_status", "ok"),
    )
    best_fit = best_det.fitness

    hall_of_fame = []
    for entry in cp.get("hall_of_fame", []):
        det_dict = entry.get("details", {})
        details = ScoreDetails(
            fitness=det_dict.get("fitness", entry["fitness"]),
            data_score=det_dict.get("data_score", 0.0),
            rmse=det_dict.get("rmse", 0.0),
            constraint_score=det_dict.get("constraint_score", 0.0),
            regularization_reward=det_dict.get(
                "regularization_reward",
                det_dict.get("sparsity_score", 0.0),
            ),
            constraint_breakdown=det_dict.get("constraint_breakdown", []),
            hard_constraint_score=det_dict.get("hard_constraint_score", 1.0),
            hard_pass=det_dict.get("hard_pass", True),
            core_penalty=det_dict.get("core_penalty", 0.0),
            dropped_core_terms=det_dict.get("dropped_core_terms", []),
            integration_status=det_dict.get("integration_status", "ok"),
        )
        hall_of_fame.append(HallOfFameEntry(entry["fitness"], entry["system"], details))

    return pop, start_gen, scores, best_fit, best_sys, best_det, hall_of_fame


# ==========================================================================
# PROGRESS DISPLAY
# ==========================================================================

def show_progress(gen, total, best: ScoreDetails, elapsed):
    pct = (gen + 1) / total * 100
    n = 30
    filled = int(n * (gen + 1) / total)
    bar = "=" * filled + "-" * (n - filled)
    print(f"  [{bar}] {pct:5.1f}%  gen {gen+1}/{total}"
          f"  fit={best.fitness:.4f}"
          f"  data={best.data_score:.4f}"
          f"  constr={best.constraint_score:.4f}"
          f"  rmse={best.rmse:.4f}"
          f"  reg={best.regularization_reward:.4f}"
          f"  [{elapsed:.1f}s]")


# ==========================================================================
# SEED DETERIORATION GUARD
# ==========================================================================

def _maybe_return_seed(best_fit, best_sys, best_det, seed_fit, seed_sys, seed_det,
                       mode="data_anchored",
                       constraint_improvement_to_drop_core=0.05):
    if seed_sys is None or seed_det is None or best_det is None:
        return best_sys, best_det
    if not getattr(best_det, "hard_pass", True) and getattr(seed_det, "hard_pass", False):
        print("  WARNING: GA best fails hard constraints while the best seed passes. "
              "Returning best seed.")
        return seed_sys, seed_det
    if getattr(best_det, "dropped_core_terms", []):
        constraint_better = (
            best_det.constraint_score
            >= seed_det.constraint_score + constraint_improvement_to_drop_core
        )
        data_better = (
            mode == "data_anchored"
            and best_det.data_score > seed_det.data_score + 1e-6
        )
        if not (constraint_better or data_better):
            print("  WARNING: GA best dropped protected seed core terms without "
                  "better data or constraint evidence. Returning best seed.")
            return seed_sys, seed_det
    if best_fit < seed_fit:
        print(f"  WARNING: GA fitness ({best_fit:.4f}) < best seed "
              f"({seed_fit:.4f}). Returning best seed.")
        return seed_sys, seed_det
    # When both have equal fitness (e.g. both zero due to hard-constraint gating),
    # fall back to the seed if it has meaningfully better component scores.
    # This handles the case where hard-constraint gating collapses all fitnesses to 0
    # and the GA never finds a better candidate than the seed, but the fitness
    # comparison alone cannot detect this.
    if abs(best_fit - seed_fit) < 1e-9:
        seed_quality = seed_det.constraint_score + (
            seed_det.data_score if mode == "data_anchored" else 0.0
        )
        best_quality = best_det.constraint_score + (
            best_det.data_score if mode == "data_anchored" else 0.0
        )
        if seed_quality > best_quality + 0.05:
            print(f"  WARNING: GA best quality ({best_quality:.4f}) < seed quality "
                  f"({seed_quality:.4f}) despite equal fitness. Returning best seed.")
            return seed_sys, seed_det
    return best_sys, best_det


# ==========================================================================
# MAIN GA LOOP
# ==========================================================================

def run_ga(variables: list[str], all_terms: list[str], seeds: list[dict],
           constraints: list[Constraint], t_data, obs_y,
           config: GaConfig, reg_cfg: RegularizationConfig | None = None,
           scales=None, mode: str = "data_anchored",
           y0: "np.ndarray | None" = None,
           seed_core_terms: dict | None = None,
           per_eq_terms: dict | None = None,
           obs_indices: "list[int] | None" = None):
    """Run the genetic algorithm. Returns (best_system, best_details_dict).

    mode:
      "data_anchored"   — full fitness with data, constraints, regularization.
      "constraint_only" — no data. data_score is reported as 0.0;
                          fitness = w_constr * constraint_score
                                  + w_reg   * regularization_reward.
                          Constraints are evaluated on a forward simulation
                          from y0 (default: ones in normalized space).
    """
    if reg_cfg is None:
        reg_cfg = RegularizationConfig()
    reg_cfg.validate()

    if mode not in ("data_anchored", "constraint_only"):
        raise ValueError(f"unknown mode: {mode!r}")

    reset_warnings()

    # Unpack config
    pop_size    = config.population_size
    n_gen       = config.generations
    mut_rate    = config.mutation_rate
    cross_rate  = config.crossover_rate
    n_elite     = config.elitism_count
    w_constr    = config.weight_constraints
    w_data      = config.weight_data if mode == "data_anchored" else 0.0
    w_reg       = config.weight_regularization
    # Flat landscape in constraint_only: halve mutation rate to reduce seed drift.
    if mode == "constraint_only":
        mut_rate *= 0.5
    w_data_r2   = config.weight_data_r2
    w_data_rmse = config.weight_data_rmse
    hard_constraint_min_score = config.hard_constraint_min_score
    conservation_min_score = config.conservation_min_score
    regularization_min_constraint_score = config.regularization_min_constraint_score
    constraint_improvement_to_drop_core = config.constraint_improvement_to_drop_core
    ckpt_file   = config.checkpoint_file
    ckpt_every  = config.checkpoint_every
    n_workers   = config.n_workers
    royalty_size = config.royalty_size

    # Default IC for constraint_only mode: ones (variables are in normalized space,
    # so this corresponds to "near typical observed magnitudes" at t=0).
    if mode == "constraint_only" and y0 is None:
        y0 = np.ones(len(variables))

    # Initialize or resume
    best_fit = -1.0
    best_sys = None
    best_det: ScoreDetails | None = None
    hall_of_fame: list[HallOfFameEntry] = []

    if config.resume and os.path.exists(ckpt_file):
        print(f"Resuming from {ckpt_file}...")
        pop, start_gen, scores, best_fit, best_sys, best_det, hall_of_fame = \
            _restore_from_checkpoint(ckpt_file)
        print(f"  Loaded gen {start_gen - 1}, fitness={best_fit:.4f}")
    else:
        print("Creating initial population...")
        pop = initial_population(variables, all_terms, seeds, pop_size,
                                 per_eq_terms=per_eq_terms)
        start_gen = 0
        scores = np.zeros(pop_size)

    print(f"\nGA: {n_gen} generations, pop={pop_size}, mode={mode}")
    print(f"  Variables: {variables}")
    print(f"  Terms/eq:  {len(all_terms)}")
    print(f"  Constraints: {len(constraints)}")
    print(f"  Regularization: kind={reg_cfg.kind} scale={reg_cfg.resolved_scale()}")
    print(f"  Gates: hard_constraint_min_score={hard_constraint_min_score} "
          f"conservation_min_score={conservation_min_score} "
          f"regularization_min_constraint_score={regularization_min_constraint_score}")
    print(f"  Weights: data={w_data} constr={w_constr} reg={w_reg}\n")

    # Aggregate count of integration outcomes across every individual scored
    # during this run. Surfaced in results.json so users can see e.g. "60% of
    # candidates diverged" — a structural signal the score alone hides.
    integration_failures: dict[str, int] = {}

    def _attach_run_stats(det, failures):
        if det is None:
            return None
        out = det.as_dict()
        if failures:
            out["integration_failures"] = dict(failures)
        return out

    if start_gen >= n_gen:
        print(f"  Already completed {n_gen} generations. Returning loaded best.")
        return best_sys, _attach_run_stats(best_det, integration_failures)

    # Score seeds as baseline. seed_constraint_score = max across all seeds so that
    # seeds which start at fitness=0 (hard-constraint failure) don't make the core-term
    # improvement threshold trivially easy to pass.
    seed_fit, seed_sys, seed_det, seed_constraint_score = _score_seeds(
        seeds, variables, all_terms, constraints, t_data, obs_y,
        w_constr, w_data, w_reg, w_data_r2, w_data_rmse, reg_cfg,
        scales=scales, mode=mode, y0=y0,
        hard_constraint_min_score=hard_constraint_min_score,
        conservation_min_score=conservation_min_score,
        regularization_min_constraint_score=regularization_min_constraint_score,
        seed_core_terms=seed_core_terms,
        constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
        obs_indices=obs_indices,
    ) if seeds else (-1.0, None, None, None)

    stagnant = 0
    t0 = time.time()

    # Multiprocessing pool with full data broadcast
    pool = None
    if n_workers > 1:
        pool = multiprocessing.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(variables, all_terms, t_data, obs_y, constraints,
                      reg_cfg, scales, mode, y0,
                      hard_constraint_min_score,
                      conservation_min_score,
                      regularization_min_constraint_score,
                      seed_core_terms,
                      seed_constraint_score,
                      constraint_improvement_to_drop_core,
                      obs_indices),
        )

    try:
        for gen in range(start_gen, n_gen):

            scores, details = _score_population(
                pop, hall_of_fame, variables, all_terms, constraints,
                t_data, obs_y, w_constr, w_data, w_reg,
                w_data_r2, w_data_rmse, reg_cfg, pool, scales=scales,
                mode=mode, y0=y0,
                hard_constraint_min_score=hard_constraint_min_score,
                conservation_min_score=conservation_min_score,
                regularization_min_constraint_score=regularization_min_constraint_score,
                seed_core_terms=seed_core_terms,
                seed_constraint_score=seed_constraint_score,
                constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
                obs_indices=obs_indices,
            )

            for d in details:
                if d is None:
                    continue
                key = getattr(d, "integration_status", "ok") or "ok"
                integration_failures[key] = integration_failures.get(key, 0) + 1

            best_fit, best_sys, best_det, stagnant = _update_best(
                pop, scores, details, best_fit, best_sys, best_det,
                stagnant, config.min_improvement,
            )

            # Update hall of fame — entries re-scored under current weights
            gen_entries = [
                HallOfFameEntry(scores[i], deepcopy(pop[i]), details[i])
                for i in range(len(pop))
                if details[i] is not None
            ]
            hall_of_fame = _update_hall_of_fame(
                hall_of_fame, gen_entries, royalty_size,
                constraints, w_constr, w_data, w_reg,
                hard_constraint_min_score,
                seed_constraint_score,
                constraint_improvement_to_drop_core,
                conservation_min_score=conservation_min_score,
            )

            show_progress(gen, n_gen, best_det, time.time() - t0)

            # Constraint-stall detection: warn when constraint satisfaction is
            # low and has not improved in the last 20 generations. This surfaces
            # structural search failures early so the user can act (increase
            # generations, adjust weights, or relax constraints) rather than
            # discovering the failure only in the Recapper.
            import tuning
            _stall = tuning.get()
            if (gen > 0 and gen % _stall.stall_check_every == 0
                    and best_det.constraint_score < _stall.stall_constraint_threshold):
                failed = []
                if constraints and best_det.constraint_breakdown:
                    failed = [
                        constraints[i].id or f"C{i+1}"
                        for i, s in enumerate(best_det.constraint_breakdown)
                        if s < 0.5
                    ]
                print(
                    f"  STALL WARNING gen {gen+1}: "
                    f"constraint_score={best_det.constraint_score:.3f} "
                    f"below {_stall.stall_constraint_threshold}. "
                    f"Failing: {failed or 'none (breakdown unavailable)'}. "
                    f"Consider increasing generations, tightening weight_regularization, "
                    f"or relaxing failing constraints."
                )

            # Diversity injection at mid-patience
            if config.patience > 0 and stagnant == config.patience // 2:
                n_replaced = _inject_diversity(pop, scores, variables, all_terms)
                print(f"  Diversity injection at gen {gen+1}: replaced {n_replaced} worst individuals.")

            # Early stopping
            if config.patience > 0 and stagnant >= config.patience:
                print(f"  Early stop at gen {gen+1}: no improvement for {stagnant} gens.")
                save_checkpoint(ckpt_file, gen, pop, scores, best_sys, best_det, hall_of_fame)
                best_sys, best_det = _maybe_return_seed(
                    best_fit, best_sys, best_det, seed_fit, seed_sys, seed_det,
                    mode=mode,
                    constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
                )
                return best_sys, _attach_run_stats(best_det, integration_failures)

            # Adaptive constraint weights
            if config.adapt_weights_enabled:
                adapt_constraint_weights(constraints, details, gen,
                                         adapt_every=config.adapt_weights_every)

            # Checkpoint
            if (gen + 1) % ckpt_every == 0:
                save_checkpoint(ckpt_file, gen, pop, scores, best_sys, best_det, hall_of_fame)
                print(f"  >> Saved {ckpt_file}")

            # Build next generation (seeds only re-injected during early generations)
            if gen < n_gen - 1:
                # constraint_only: extend seed reinject to half the run (flat landscape
                # needs anchoring longer to prevent population drift away from seed).
                if mode == "constraint_only":
                    include_seeds = gen < n_gen // 2
                else:
                    include_seeds = gen < config.seed_reinject_generations
                pop = build_next_generation(
                    pop, scores, seeds, hall_of_fame, variables, all_terms,
                    pop_size, n_elite, cross_rate, mut_rate,
                    include_seeds=include_seeds,
                    per_eq_terms=per_eq_terms,
                )

    finally:
        if pool is not None:
            pool.close()
            pool.join()

    save_checkpoint(ckpt_file, n_gen - 1, pop, scores, best_sys, best_det, hall_of_fame)
    best_sys, best_det = _maybe_return_seed(
        best_fit, best_sys, best_det, seed_fit, seed_sys, seed_det,
        mode=mode,
        constraint_improvement_to_drop_core=constraint_improvement_to_drop_core,
    )
    return best_sys, _attach_run_stats(best_det, integration_failures)
