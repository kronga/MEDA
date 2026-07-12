"""
term_parser.py — Single source of truth for polynomial term strings.

A "term" is a string encoding a product of variables with integer or fractional
exponents, e.g. "1", "x", "x*y", "x^2", "x*y^2". This module owns the grammar;
every other module should import from here rather than re-parse strings.

Grammar:
    term    := "1" | factor ("*" factor)*
    factor  := var | var "^" power
    var     := [A-Za-z_][A-Za-z0-9_]*
    power   := integer | float
"""

from __future__ import annotations
from itertools import combinations_with_replacement
from typing import Mapping


# ==========================================================================
# PARSING
# ==========================================================================

def parse_term(term: str) -> list[tuple[str, float]]:
    """Parse a term string into a list of (variable, power) pairs.

    "1"      -> []
    "x"      -> [("x", 1.0)]
    "x*y"    -> [("x", 1.0), ("y", 1.0)]
    "x^2"    -> [("x", 2.0)]
    "x*y^3"  -> [("x", 1.0), ("y", 3.0)]

    Powers are returned as floats so fractional exponents (e.g. Hill functions)
    are supported transparently. Integer-valued powers round-trip correctly.
    """
    if term == "1":
        return []
    out = []
    for factor in term.split("*"):
        if "^" in factor:
            var, power = factor.split("^")
            out.append((var, float(power)))
        else:
            out.append((factor, 1.0))
    return out


def canonicalize_term_string(term: str) -> str:
    """Return the canonical string key for a term.

    Factors are sorted alphabetically and repeated variables are combined, so
    "y*x" and "x*y" both become "x*y", and "x*x" becomes "x^2".
    """
    powers: dict[str, float] = {}
    for var, power in parse_term(str(term).strip()):
        powers[var] = powers.get(var, 0.0) + power
    if not powers:
        return "1"

    parts = []
    for var in sorted(powers):
        power = powers[var]
        if abs(power) < 1e-12:
            continue
        if float(power).is_integer():
            power = int(power)
        if power == 1:
            parts.append(var)
        else:
            parts.append(f"{var}^{power}")
    return "*".join(parts) if parts else "1"


def term_variables(term: str) -> set[str]:
    """Variables appearing in the term (with any power)."""
    return {v for v, _ in parse_term(term)}


# ==========================================================================
# SCALING (used by normalization in main and sindy_screen)
# ==========================================================================

def term_factor_for_scaling(term: str, eq_var: str,
                            scale_map: Mapping[str, float]) -> float:
    """Multiplicative factor applied to a coefficient when normalizing.

    In normalized space h_i = y_i / s_i, the coefficient c_orig for term t in
    equation d y_k / dt maps to c_norm = c_orig * factor, where
        factor = prod(s_i ** p_i) / s_k

    So c_orig = c_norm / factor for denormalization.

    Fractional powers work as long as all relevant scales are non-negative
    (they are, since scales come from `max` of non-negative data).

    Raises KeyError with a clear message if the term references a variable
    that isn't in scale_map — this typically signals an orphan term in a seed
    after an ode_variables filter, and silently dropping it would corrupt the
    seed's coefficients.
    """
    if eq_var not in scale_map:
        raise KeyError(
            f"term_factor_for_scaling: equation variable {eq_var!r} not found "
            f"in scale_map (known: {sorted(scale_map.keys())})"
        )
    if term == "1":
        return 1.0 / scale_map[eq_var]
    numerator = 1.0
    for var, power in parse_term(term):
        if var not in scale_map:
            raise KeyError(
                f"term_factor_for_scaling: term {term!r} (in equation "
                f"d{eq_var}/dt) references variable {var!r} not in scale_map "
                f"(known: {sorted(scale_map.keys())}). This usually means a "
                f"seed contains a term referring to a variable that was "
                f"filtered out by ode_variables; remove that term from the seed."
            )
        numerator *= scale_map[var] ** power
    return numerator / scale_map[eq_var]


def denormalize_coefficient(coeff: float, term: str, eq_var: str,
                            scale_map: Mapping[str, float]) -> float:
    """Invert `term_factor_for_scaling`: map a coefficient from normalized
    space back to original units (c_orig = c_norm / factor).

    Returns 0.0 when the factor underflows toward zero, so a vanishing scale
    can't blow the denormalized coefficient up to inf. Single source of truth
    for denormalization, shared by main.denormalize_system and sindy_screen.
    """
    factor = term_factor_for_scaling(term, eq_var, scale_map)
    return coeff / factor if abs(factor) > 1e-30 else 0.0


# ==========================================================================
# EVALUATION HELPERS (compiled form is in equations.py for speed-critical path)
# ==========================================================================

def eval_term_at_state(term: str, state: Mapping[str, float]) -> float:
    """Evaluate one term at a named state. Slow path — use compiled form in hot loops."""
    if term == "1":
        return 1.0
    result = 1.0
    for var, power in parse_term(term):
        result *= state[var] ** power
    return result


# ==========================================================================
# TERM LIBRARY GENERATION
# ==========================================================================

def generate_terms(variables: list[str], max_degree: int = 2,
                   exclude: tuple[str, ...] | list[str] = ()) -> list[str]:
    """All polynomial terms up to max_degree (integer powers).

    ["x","y"], degree=2 -> ["1","x","y","x^2","x*y","y^2"]

    `exclude` is an optional list of term strings to omit from the output
    (e.g. ["1"] to drop the constant immigration term).

    For non-integer-power term libraries, construct by hand.
    """
    excluded = set(exclude)
    terms: list[str] = []
    if "1" not in excluded:
        terms.append("1")
    for deg in range(1, max_degree + 1):
        for combo in combinations_with_replacement(variables, deg):
            combo_sorted = tuple(sorted(combo))
            if len(set(combo_sorted)) == 1 and deg > 1:
                term = f"{combo_sorted[0]}^{deg}"
            else:
                term = "*".join(combo_sorted)
            if term not in terms and term not in excluded:
                terms.append(term)
    return terms
