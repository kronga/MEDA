"""
validation.py — Boundary validation for setup.yaml, problem.json, and the data CSV.

One function, `validate_session`, runs at the start of `main.prepare_data`. It
fails fast with a message that names the offending file, field, and value when
the inputs are inconsistent (wrong CSV columns, mismatched y0 length, malformed
seed terms, deprecated fields, unknown constraint relations, etc.).

The goal is to convert cryptic downstream failures (KeyError deep inside the
GA, silent dropna() row misalignment, all-zero coefficients from an invalid
seed) into a single explicit error at the right place. The validator reuses
the same parsers and dispatch tables the rest of the pipeline uses, so the
checks cannot drift from runtime behavior.
"""

from __future__ import annotations
import json
import os

import pandas as pd
import yaml

from equations import EVALUATORS
from term_parser import parse_term


class ValidationError(ValueError):
    """Raised by validate_session when an input artifact is invalid."""


_ALLOWED_MODES = ("constraint_only", "data_anchored")
_ALLOWED_STRATEGIES = ("equi_weighted", "tiered", "per_constraint")
_ALLOWED_HARDNESS = ("hard", "soft")
_ALLOWED_TIERS = ("hard", "soft", "optional")
_ALLOWED_SIGNS = ("positive", "negative", "nonzero")
_MIN_DATA_ROWS = 10


def validate_session(setup_path: str,
                     problem_path: str,
                     data_file: str | None = None) -> None:
    """Validate setup, problem, and (optionally) the data file together.

    Raises ValidationError on the first inconsistency. Performs no I/O on the
    pipeline's state; intended to be called once at the start of a run before
    any expensive work begins.
    """
    setup_cfg = _read_yaml(setup_path, "setup.yaml")
    problem_cfg = _read_problem(problem_path)

    _validate_setup(setup_cfg, setup_path)
    var_names = [v["name"] for v in setup_cfg["variables"]]
    mode = setup_cfg.get("mode", "constraint_only")

    _validate_problem(problem_cfg, problem_path, var_names)
    _check_constant_exclusion_conflict(setup_cfg, problem_cfg, setup_path, problem_path)

    if data_file is not None:
        _validate_csv(data_file, setup_cfg.get("time_column", "t"), var_names)
    elif mode == "data_anchored":
        # data_anchored requires either an explicit data_file arg or one in
        # setup; if neither is present, fail here rather than at load_data.
        if not setup_cfg.get("data_file"):
            raise ValidationError(
                f"{setup_path}: mode is 'data_anchored' but no 'data_file' "
                f"is set and none was passed on the command line."
            )


# --------------------------------------------------------------------------
# Setup validation
# --------------------------------------------------------------------------

def _validate_setup(cfg: dict, path: str) -> None:
    if not isinstance(cfg, dict):
        raise ValidationError(f"{path}: top-level YAML must be a mapping.")

    mode = cfg.get("mode", "constraint_only")
    if mode not in _ALLOWED_MODES:
        raise ValidationError(
            f"{path}: mode is {mode!r}; must be one of {_ALLOWED_MODES}."
        )

    strategy = cfg.get("weighting_strategy", "equi_weighted")
    if strategy not in _ALLOWED_STRATEGIES:
        raise ValidationError(
            f"{path}: weighting_strategy is {strategy!r}; "
            f"must be one of {_ALLOWED_STRATEGIES}."
        )

    variables = cfg.get("variables")
    if not isinstance(variables, list) or not variables:
        raise ValidationError(
            f"{path}: 'variables' must be a non-empty list of "
            f"{{name, description}} entries."
        )
    seen: set[str] = set()
    for i, v in enumerate(variables):
        if not isinstance(v, dict) or "name" not in v:
            raise ValidationError(
                f"{path}: variables[{i}] must be a mapping with a 'name' field."
            )
        name = v["name"]
        if not isinstance(name, str) or not name:
            raise ValidationError(
                f"{path}: variables[{i}].name must be a non-empty string."
            )
        if name in seen:
            raise ValidationError(
                f"{path}: variable name {name!r} is duplicated."
            )
        seen.add(name)

    poly_max_degree = cfg.get("poly_max_degree", 2)
    if (not isinstance(poly_max_degree, int) or isinstance(poly_max_degree, bool)
            or poly_max_degree < 1):
        raise ValidationError(
            f"{path}: poly_max_degree must be a positive integer, "
            f"got {poly_max_degree!r}."
        )

    sim_block = cfg.get("simulation") or {}
    y0 = sim_block.get("y0")
    if y0 is not None:
        if not isinstance(y0, list) or not all(isinstance(x, (int, float)) for x in y0):
            raise ValidationError(
                f"{path}: simulation.y0 must be a list of numbers or null, "
                f"got {y0!r}."
            )
        if len(y0) != len(variables):
            raise ValidationError(
                f"{path}: simulation.y0 has {len(y0)} entries but "
                f"{len(variables)} variables are declared."
            )


# --------------------------------------------------------------------------
# Problem validation
# --------------------------------------------------------------------------

def _validate_problem(cfg: dict, path: str, setup_var_names: list[str]) -> None:
    if not isinstance(cfg, dict):
        raise ValidationError(f"{path}: top-level must be a mapping.")

    strategy = cfg.get("weighting_strategy", "equi_weighted")
    if strategy not in _ALLOWED_STRATEGIES:
        raise ValidationError(
            f"{path}: weighting_strategy is {strategy!r}; "
            f"must be one of {_ALLOWED_STRATEGIES}."
        )

    ode_variables = cfg.get("ode_variables") or setup_var_names
    if ode_variables:
        missing = [v for v in ode_variables if v not in setup_var_names]
        if missing:
            raise ValidationError(
                f"{path}: ode_variables {missing} are not declared in setup.yaml "
                f"(setup vars: {setup_var_names})."
            )
    var_names = list(ode_variables)

    poly_max_degree = cfg.get("poly_max_degree")
    if poly_max_degree is not None and (
        not isinstance(poly_max_degree, int) or isinstance(poly_max_degree, bool)
        or poly_max_degree < 1
    ):
        raise ValidationError(
            f"{path}: poly_max_degree must be a positive integer or absent, "
            f"got {poly_max_degree!r}."
        )

    _validate_constraints(cfg.get("constraints", []), path, strategy, var_names)

    seeds = cfg.get("seeds", [])
    if not isinstance(seeds, list):
        raise ValidationError(f"{path}: 'seeds' must be a list.")
    for si, seed in enumerate(seeds):
        if not isinstance(seed, dict):
            raise ValidationError(
                f"{path}: seeds[{si}] must be a mapping of "
                f"'d<var>/dt' → term list."
            )
        for eq_key, terms in seed.items():
            if not (isinstance(eq_key, str)
                    and eq_key.startswith("d") and eq_key.endswith("/dt")):
                continue
            eq_var = eq_key[1:-3]
            if eq_var not in var_names:
                raise ValidationError(
                    f"{path}: seeds[{si}] has equation {eq_key!r} but {eq_var!r} "
                    f"is not in ode_variables {var_names}."
                )
            if isinstance(terms, dict):
                term_list = list(terms.keys())
            elif isinstance(terms, list):
                term_list = terms
            else:
                raise ValidationError(
                    f"{path}: seeds[{si}][{eq_key!r}] must be a list of term "
                    f"strings (or legacy dict), got {type(terms).__name__}."
                )
            for term in term_list:
                if not isinstance(term, str):
                    raise ValidationError(
                        f"{path}: seeds[{si}][{eq_key!r}] contains non-string "
                        f"term {term!r}."
                    )
                _check_term_syntax(term, var_names, path,
                                   f"seeds[{si}][{eq_key!r}]")

    _validate_model_families(cfg.get("model_families", []), path, len(seeds))


def _check_constant_exclusion_conflict(
    setup_cfg: dict, problem_cfg: dict, path_setup: str, path_problem: str
) -> None:
    """Raise if '1' is excluded but any constraint requires finite positive convergence.

    A positive steady state for a variable with a negative self-term requires a
    constant source term. Excluding '1' from the term library makes such a
    constraint structurally unsatisfiable — no polynomial in the search space can
    satisfy it, and the GA wastes all compute with fitness=0.

    In data_anchored mode the actual data trajectory provides direct evidence that
    convergence is achievable. Cross-variable terms (e.g. b*C) can sustain a
    positive steady state in a coupled system without a constant, so skip the check.
    """
    if "1" not in setup_cfg.get("exclude_terms", []):
        return
    if setup_cfg.get("mode") == "data_anchored":
        return
    for c in problem_cfg.get("constraints", []):
        rel = c.get("relation", "")
        target = c.get("target", 0)
        needs_constant = (
            rel == "converges_to_finite_positive"
            or (rel == "converges_to" and isinstance(target, (int, float)) and target > 0)
        )
        if needs_constant:
            cid = c.get("id", "?")
            var = c.get("variable", "?")
            raise ValidationError(
                f"{path_problem}: constraint {cid!r} requires {var!r} to converge to a "
                f"finite positive value, but {path_setup} has exclude_terms containing '1'. "
                f"A positive steady state with a negative self-term requires a constant "
                f"source term — remove '1' from exclude_terms or revise the constraint."
            )


def _check_field_names(raw: dict, path: str) -> None:
    """Detect field names that are silently ignored by the loader.

    The loader uses ``raw.get("target", 0)`` exclusively. Aliases like
    ``"value"``, ``"with_variable"``, or ``"reference"`` are never read, so
    a constraint that uses them will always evaluate against the default
    target of 0 — producing wrong scores with no warning.
    """
    cid = raw.get("id", "?")
    subject = raw.get("subject", "")
    relation = raw.get("relation", "")

    # "with_variable" and "reference" are never valid field names.
    if "with_variable" in raw:
        raise ValidationError(
            f"{path}: constraint {cid!r} has field 'with_variable'. "
            f"The loader reads 'target', not 'with_variable'. "
            f"Replace with \"target\": \"{raw['with_variable']}\"."
        )
    if "reference" in raw:
        raise ValidationError(
            f"{path}: constraint {cid!r} has field 'reference'. "
            f"The loader reads 'target' (numeric) or relation "
            f"'converges_to_finite_positive' (no target needed). "
            f"Remove 'reference' and use one of those forms."
        )

    # "value" is valid JSON but is never read by the loader for rate/special.
    # For subject:value it happens to be the right field name in prose, but
    # the loader still reads 'target' — so flag it on rate/special where the
    # confusion is definitive.
    if "value" in raw and subject in ("rate", "special", "ratio"):
        raise ValidationError(
            f"{path}: constraint {cid!r} (subject={subject!r}) has field "
            f"'value' but the loader reads 'target'. "
            f"Replace 'value' with 'target'."
        )

    # For relations that sweep a driving variable (increases_with,
    # decreases_with, changes_sign), target must be a variable name string. A
    # missing target defaults to 0 (int), which will silently compare against a
    # variable named "0" — always absent.
    if relation in ("increases_with", "decreases_with", "changes_sign") and "target" not in raw:
        raise ValidationError(
            f"{path}: constraint {cid!r} with relation={relation!r} requires "
            f"'target' to name the driving variable (e.g. \"target\": \"P\"). "
            f"Field is absent — did you mean to write 'with_variable'?"
        )


def _check_hard_contradictions(raw_constraints: list, path: str) -> None:
    """Detect pairs of hard constraints that are logically mutually exclusive.

    Specifically flags the sign-flip pattern:

      - A hard ``term`` constraint requiring the linear self-term of V
        (term == variable) to be positive in d(V)/dt.
      - A hard ``rate`` constraint requiring d(V)/dt < 0 when V > 0 and
        every other variable is zero.

    These two conditions cannot be simultaneously satisfied: a positive
    linear self-term implies d(V)/dt > 0 near the origin (small V, all
    others absent).  The symmetric case (negative self-term + rate > 0
    in isolation) is also flagged.
    """
    # Gather hard term-sign requirements for linear self-terms.
    # hard_self_sign[var] = [(constraint_id, sign), ...]
    hard_self_sign: dict[str, list[tuple[str, str]]] = {}
    # Gather hard isolated-rate-sign requirements.
    # hard_isolated_rate[var] = [(constraint_id, relation), ...]
    hard_isolated_rate: dict[str, list[tuple[str, str]]] = {}

    for raw in raw_constraints:
        if not isinstance(raw, dict) or raw.get("hardness") != "hard":
            continue
        cid = raw.get("id", "?")
        subject = raw.get("subject", "")
        relation = raw.get("relation", "")
        var = raw.get("variable", "")

        if subject == "term" and relation == "present":
            term = raw.get("term", "")
            sign = raw.get("sign", "")
            # Linear self-term: the term string equals the variable name.
            if term == var and sign in ("positive", "negative"):
                hard_self_sign.setdefault(var, []).append((cid, sign))

        if subject == "rate" and relation in ("lt", "gt"):
            target = raw.get("target", None)
            when = raw.get("when", {})
            # Target must be 0 (or coercible to 0.0).
            try:
                target_f = float(target)
            except (TypeError, ValueError):
                continue
            if target_f != 0.0:
                continue
            # The "when" clause must isolate var: every other variable = 0,
            # and var itself is positive.
            if when.get(var) != "positive":
                continue
            others_zeroed = all(
                cond in ("eq:0", 0, 0.0, "eq:0.0")
                for v, cond in when.items()
                if v != var
            )
            if others_zeroed:
                hard_isolated_rate.setdefault(var, []).append((cid, relation))

    # Cross-check: positive self-term + isolated rate < 0 → contradiction.
    for var in set(hard_self_sign) & set(hard_isolated_rate):
        for term_cid, term_sign in hard_self_sign[var]:
            for rate_cid, rate_rel in hard_isolated_rate[var]:
                if term_sign == "positive" and rate_rel == "lt":
                    raise ValidationError(
                        f"{path}: hard constraints {term_cid!r} and {rate_cid!r} "
                        f"are mutually exclusive for variable '{var}': "
                        f"{term_cid!r} requires a positive linear self-term in "
                        f"d{var}/dt (so d{var}/dt > 0 near the origin when others = 0), "
                        f"but {rate_cid!r} requires d{var}/dt < 0 in that same state. "
                        f"Demote one constraint to soft, or drop the one that does not "
                        f"apply universally across all seed families."
                    )
                if term_sign == "negative" and rate_rel == "gt":
                    raise ValidationError(
                        f"{path}: hard constraints {term_cid!r} and {rate_cid!r} "
                        f"are mutually exclusive for variable '{var}': "
                        f"{term_cid!r} requires a negative linear self-term in "
                        f"d{var}/dt (so d{var}/dt < 0 near the origin when others = 0), "
                        f"but {rate_cid!r} requires d{var}/dt > 0 in that same state. "
                        f"Demote one constraint to soft, or drop the one that does not "
                        f"apply universally across all seed families."
                    )


def _validate_constraints(constraints, path: str, strategy: str,
                          var_names: list[str]) -> None:
    if not isinstance(constraints, list):
        raise ValidationError(f"{path}: 'constraints' must be a list.")

    # Whole-set checks (run before per-constraint loop so errors are reported
    # before any partial scoring happens).
    _check_hard_contradictions(constraints, path)

    for i, raw in enumerate(constraints):
        if not isinstance(raw, dict):
            raise ValidationError(
                f"{path}: constraints[{i}] must be a mapping."
            )
        cid = raw.get("id", f"index {i}")

        # Deprecated fields — hard-fail with the constraint id.
        if "families" in raw:
            raise ValidationError(
                f"{path}: constraint {cid!r} has deprecated field 'families'. "
                f"All constraints now apply universally; remove this field "
                f"(see formalizer.md Step 4)."
            )

        # Field-name correctness — must run before (subject, relation) dispatch
        # so misnamed fields are caught before the GA silently reads target=0.
        _check_field_names(raw, path)

        subject = raw.get("subject")
        relation = raw.get("relation")
        if not subject or not relation:
            raise ValidationError(
                f"{path}: constraint {cid!r} is missing 'subject' or 'relation'."
            )
        if (subject, relation) not in EVALUATORS:
            allowed = sorted({f"{s}/{r}" for s, r in EVALUATORS})
            raise ValidationError(
                f"{path}: constraint {cid!r} uses unknown (subject, relation) "
                f"= ({subject!r}, {relation!r}). Allowed: {allowed}."
            )

        hardness = raw.get("hardness", "soft")
        if hardness not in _ALLOWED_HARDNESS:
            raise ValidationError(
                f"{path}: constraint {cid!r} hardness is {hardness!r}; "
                f"must be one of {_ALLOWED_HARDNESS}."
            )

        # Strategy / tier / weight consistency
        tier = raw.get("tier")
        weight = raw.get("weight")
        if tier and tier not in _ALLOWED_TIERS:
            raise ValidationError(
                f"{path}: constraint {cid!r} tier is {tier!r}; "
                f"must be one of {_ALLOWED_TIERS}."
            )
        if strategy == "equi_weighted" and (tier or weight is not None):
            # Not an error — equi_weighted ignores both — but warn via
            # exception only if the user clearly meant to use a different
            # strategy. We choose to allow it silently to keep migrations easy.
            pass
        if strategy == "tiered" and weight is not None:
            raise ValidationError(
                f"{path}: constraint {cid!r} has 'weight' under "
                f"weighting_strategy='tiered'. Use 'tier' instead."
            )
        if strategy == "per_constraint" and tier:
            raise ValidationError(
                f"{path}: constraint {cid!r} has 'tier' under "
                f"weighting_strategy='per_constraint'. Use 'weight' instead."
            )

        # Subject-specific field checks
        if subject == "term":
            term = raw.get("term", "")
            sign = raw.get("sign", "")
            if not term:
                raise ValidationError(
                    f"{path}: constraint {cid!r} (subject='term') requires "
                    f"a 'term' field."
                )
            if sign not in _ALLOWED_SIGNS:
                raise ValidationError(
                    f"{path}: constraint {cid!r} (subject='term') sign is "
                    f"{sign!r}; must be one of {_ALLOWED_SIGNS}."
                )
            _check_term_syntax(term, var_names, path,
                               f"constraint {cid!r}.term")
        elif subject == "special":
            vars_field = raw.get("variables", [])
            if not isinstance(vars_field, list) or not vars_field:
                raise ValidationError(
                    f"{path}: constraint {cid!r} (subject='special') requires "
                    f"a non-empty 'variables' list."
                )
            for v in vars_field:
                if v not in var_names:
                    raise ValidationError(
                        f"{path}: constraint {cid!r} references variable "
                        f"{v!r} which is not in ode_variables {var_names}."
                    )
        else:
            v = raw.get("variable", "")
            if v and v not in var_names:
                raise ValidationError(
                    f"{path}: constraint {cid!r} references variable "
                    f"{v!r} which is not in ode_variables {var_names}."
                )


def _validate_model_families(raw_families, path: str, n_seeds: int) -> None:
    if not isinstance(raw_families, list):
        raise ValidationError(f"{path}: 'model_families' must be a list.")
    for i, raw in enumerate(raw_families):
        if not isinstance(raw, dict):
            raise ValidationError(f"{path}: model_families[{i}] must be a mapping.")
        fid = raw.get("id", f"index {i}")
        if "constraint_ids" in raw:
            raise ValidationError(
                f"{path}: model_families[{i}] (id={fid!r}) has deprecated "
                f"field 'constraint_ids'. All constraints now apply universally; "
                f"remove this field (see formalizer.md Step 4)."
            )
        seed_indices = raw.get("seed_indices", [])
        if not isinstance(seed_indices, list) or not all(
                isinstance(x, int) for x in seed_indices):
            raise ValidationError(
                f"{path}: model_families[{i}].seed_indices must be a list of integers."
            )
        for idx in seed_indices:
            if idx < 0 or idx >= n_seeds:
                raise ValidationError(
                    f"{path}: model_families[{i}] (id={fid!r}) references "
                    f"seed index {idx}, but only {n_seeds} seed(s) are defined."
                )


def _check_term_syntax(term: str, var_names: list[str], path: str,
                       location: str) -> None:
    """Parse a term string and verify every variable in it is declared."""
    try:
        factors = parse_term(term)
    except Exception as e:
        raise ValidationError(
            f"{path}: {location} term {term!r} is not a valid polynomial term "
            f"(parse error: {e})."
        ) from None
    for var, _ in factors:
        if var not in var_names:
            raise ValidationError(
                f"{path}: {location} term {term!r} references variable "
                f"{var!r} which is not in ode_variables {var_names}."
            )


# --------------------------------------------------------------------------
# CSV validation
# --------------------------------------------------------------------------

def _validate_csv(data_file: str, time_col: str, var_names: list[str]) -> None:
    if not os.path.exists(data_file):
        raise ValidationError(f"data_file does not exist: {data_file}")
    try:
        df = pd.read_csv(data_file, sep=None, engine="python")
    except Exception as e:
        raise ValidationError(
            f"{data_file}: could not read CSV ({e})."
        ) from None

    # Time column must be present.
    if time_col not in df.columns:
        raise ValidationError(
            f"{data_file}: missing time column {time_col!r}. "
            f"Available columns: {list(df.columns)}."
        )

    # Variables may be partially observed (latent variables are absent from the CSV
    # and will be integrated as hidden states with initial conditions from setup.yaml).
    observed = [v for v in var_names if v in df.columns]
    latent = [v for v in var_names if v not in df.columns]
    if latent:
        import warnings
        warnings.warn(
            f"{data_file}: variable(s) {latent} are not in the CSV and will be "
            f"treated as latent (hidden states). Data scoring applies only to "
            f"observed variable(s) {observed}."
        )
    if not observed:
        raise ValidationError(
            f"{data_file}: none of the declared variables {var_names} are present "
            f"in the CSV. Available columns: {list(df.columns)}."
        )

    if df[time_col].isna().any():
        n_nan = int(df[time_col].isna().sum())
        raise ValidationError(
            f"{data_file}: time column {time_col!r} contains {n_nan} NaN value(s)."
        )
    n_complete = df[[time_col] + observed].dropna().shape[0]
    if n_complete < _MIN_DATA_ROWS:
        raise ValidationError(
            f"{data_file}: only {n_complete} complete row(s) across the "
            f"observed columns {observed}; need at least {_MIN_DATA_ROWS}."
        )


# --------------------------------------------------------------------------
# File readers
# --------------------------------------------------------------------------

def _read_yaml(path: str, label: str) -> dict:
    if not os.path.exists(path):
        raise ValidationError(f"{label} not found: {path}")
    with open(path) as f:
        try:
            return yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValidationError(f"{path}: invalid YAML ({e}).") from None


def _read_problem(path: str) -> dict:
    if not os.path.exists(path):
        raise ValidationError(f"problem.json not found: {path}")
    with open(path) as f:
        text = f.read()
    if path.endswith(".json"):
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValidationError(f"{path}: invalid JSON ({e}).") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValidationError(f"{path}: invalid YAML ({e}).") from None


# --------------------------------------------------------------------------
# Standalone entry point
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Validate setup.yaml and problem.json before running the GA."
    )
    parser.add_argument("--setup",   required=True, help="Path to setup.yaml")
    parser.add_argument("--problem", required=True, help="Path to problem.json")
    parser.add_argument("--data",    default=None,  help="Path to data CSV (data_anchored only)")
    args = parser.parse_args()

    try:
        validate_session(args.setup, args.problem, args.data)
        print("Validation passed.")
        sys.exit(0)
    except ValidationError as e:
        print(f"VALIDATION ERROR: {e}", file=sys.stderr)
        sys.exit(1)
