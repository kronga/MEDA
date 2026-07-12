"""
evaluation_metrics.py — Deterministic scoring of a discovered ODE system
against a ground-truth reference.

Implements the quantitative metrics defined in metrics_description.md:

  1. Variable recovery      — precision / recall / F1 over state variables.
  2. Term-level performance — precision / recall / F1 over additive terms,
                              plus accuracy over an admissible term universe.
  3. Equation recovery      — mean normalized tree-edit distance (D_TED) and
                              an inclusion score (S_incl) per state equation.
  4. Constraint performance — precision / recall / F1 / accuracy from
                              expert-judged TP/FP/FN labels.
  5. Biological plausibility — mean of five expert sub-scores.

Split of responsibility (see agents/evaluator.md):
  - The predicted equation terms are read straight from search/results.json
    (best_equations), so no transcription by the agent is possible.
  - Everything that requires reading free-form ground truth or expert
    judgment — the reference term sets, semantic variable matching, the
    constraint TP/FP/FN labels, and the plausibility sub-scores — is
    supplied by the evaluator agent in eval_inputs.json. This script only
    does arithmetic and tree algorithms on those structured inputs.

All term-string handling defers to term_parser (the single source of truth
for the polynomial term grammar); this module never re-parses term strings.

Tree model for D_TED / S_incl
------------------------------
Each right-hand side is an additive sum of monomials. We model it as:

    EQ                         (root, one per equation)
     ├── term                  (one per monomial)
     │    ├── M                (a factor leaf; "var" if power 1)
     │    └── T
     ├── term
     │    └── M^2              (power encoded in the leaf label)
     └── term
          └── const            (the constant "1" monomial)

Scalar coefficients are normalized away (ignored), matching the metric
definition. Powers are kept in leaf labels, so x^2 and x*y are distinct
terms while a*x*y and b*x*y collapse to the same structure.

D_TED uses the Zhang-Shasha tree-edit distance (zss.simple_distance) with
unit insertion / deletion / substitution costs, normalized per equation by
max(|pred_tree|, |ref_tree|) and averaged over reference equations.

S_incl (inclusion score) measures the largest portion of the reference
equation contained in the prediction. For additive polynomial equations the
largest shared fragment is the sub-forest of monomials that appear
(canonically) in both, re-rooted at the shared EQ node:

    L = (sum of node counts of matched reference monomials) + 1   if >= 1
        match exists, else 0

and S_incl_v = L / |ref_tree_v|, averaged over reference equations. A
perfect recovery gives S_incl = 1.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable

import zss

from term_parser import canonicalize_term_string, parse_term
from constants import ACTIVE_COEFF_THRESHOLD


# ==========================================================================
# TERM / EQUATION HELPERS
# ==========================================================================

def canonical_term_set(terms: Iterable[str]) -> set[str]:
    """Canonicalize a collection of term strings into a set of unique keys."""
    return {canonicalize_term_string(t) for t in terms}


def predicted_terms_by_equation(results: dict) -> dict[str, set[str]]:
    """Canonical predicted term sets, one per equation, from best_equations.

    best_equations is `{ "d<var>/dt": { term: coefficient, ... }, ... }`.
    Terms with a zero coefficient are not predicted and are dropped.
    """
    best = results.get("best_equations")
    if not isinstance(best, dict):
        raise ValueError("results.json missing a 'best_equations' object")
    out: dict[str, set[str]] = {}
    for eq, term_map in best.items():
        if not isinstance(term_map, dict):
            raise ValueError(f"best_equations[{eq!r}] is not an object")
        out[eq] = canonical_term_set(
            t for t, coef in term_map.items()
            if abs(float(coef)) > ACTIVE_COEFF_THRESHOLD
        )
    return out


def reference_terms_by_equation(eval_inputs: dict) -> dict[str, set[str]]:
    """Canonical reference term sets, one per equation, from eval_inputs."""
    ref = eval_inputs.get("terms", {}).get("reference")
    if not isinstance(ref, dict):
        raise ValueError("eval_inputs.json missing terms.reference object")
    return {eq: canonical_term_set(terms) for eq, terms in ref.items()}


def admissible_terms_by_equation(eval_inputs: dict) -> dict[str, set[str]]:
    """Canonical admissible-but-not-required term sets, one per equation.

    Optional. These are biologically admissible terms (from expert
    constraints) used only to size the term-accuracy universe and its true
    negatives. Absent → no extra admissible terms.
    """
    extra = eval_inputs.get("terms", {}).get("admissible_extra", {})
    if not extra:
        return {}
    if not isinstance(extra, dict):
        raise ValueError("eval_inputs.json terms.admissible_extra must be an object")
    return {eq: canonical_term_set(terms) for eq, terms in extra.items()}


# ==========================================================================
# 1. VARIABLE RECOVERY
# ==========================================================================

def variable_recovery(eval_inputs: dict) -> dict:
    """Precision / recall / F1 over state variables.

    The intersection size is the agent-supplied `matched` set, because
    matching requires semantic judgment (e.g. N, P, X may all denote the
    same population). |predicted| and |reference| are plain set sizes.
    """
    v = eval_inputs.get("variables")
    if not isinstance(v, dict):
        raise ValueError("eval_inputs.json missing 'variables' object")
    predicted = set(v.get("predicted", []))
    reference = set(v.get("reference", []))
    matched = set(v.get("matched", []))
    if not predicted or not reference:
        raise ValueError("variables.predicted and variables.reference must be non-empty")
    if not matched <= predicted:
        raise ValueError("variables.matched must be a subset of variables.predicted")

    tp = len(matched)
    return _prf(tp, fp=len(predicted) - tp, fn=len(reference) - tp,
                extra={"predicted": sorted(predicted),
                       "reference": sorted(reference),
                       "matched": sorted(matched)})


# ==========================================================================
# 2. TERM-LEVEL PERFORMANCE
# ==========================================================================

def term_level(predicted: dict[str, set[str]],
               reference: dict[str, set[str]],
               admissible: dict[str, set[str]]) -> dict:
    """Term precision / recall / F1 (over predicted vs reference) and
    accuracy over the admissible term universe.

    A term is matched only if it appears in the *same* equation, so a correct
    term placed in the wrong differential equation counts as a miss + a
    spurious add (per the metric definition).
    """
    tp = fp = fn = tn = 0
    per_eq: dict[str, dict] = {}
    for eq in sorted(set(predicted) | set(reference)):
        pred = predicted.get(eq, set())
        ref = reference.get(eq, set())
        adm = admissible.get(eq, set())

        eq_tp = len(pred & ref)
        eq_fp = len(pred - ref)
        eq_fn = len(ref - pred)
        # Universe = required ∪ predicted ∪ admissible. True negatives are
        # admissible terms correctly absent from both predicted and reference.
        eq_tn = len(adm - pred - ref)

        tp += eq_tp
        fp += eq_fp
        fn += eq_fn
        tn += eq_tn
        per_eq[eq] = {"tp": eq_tp, "fp": eq_fp, "fn": eq_fn, "tn": eq_tn}

    result = _prf(tp, fp, fn, extra={"per_equation": per_eq})
    denom = tp + tn + fp + fn
    result["true_negatives"] = tn
    result["accuracy"] = (tp + tn) / denom if denom else 0.0
    return result


# ==========================================================================
# 3. EQUATION RECOVERY (tree-edit distance + inclusion)
# ==========================================================================

def _term_leaf_labels(term: str) -> list[str]:
    """Factor-leaf labels for one canonical monomial.

    "1"     -> ["const"]
    "M"     -> ["M"]
    "M*T"   -> ["M", "T"]
    "M^2"   -> ["M^2"]
    """
    if term == "1":
        return ["const"]
    labels = []
    for var, power in parse_term(term):
        if float(power).is_integer():
            power = int(power)
        labels.append(var if power == 1 else f"{var}^{power}")
    return sorted(labels)


def _build_term_node(term: str) -> zss.Node:
    node = zss.Node("term")
    for label in _term_leaf_labels(term):
        node.addkid(zss.Node(label))
    return node


def _build_equation_tree(terms: Iterable[str]) -> zss.Node:
    root = zss.Node("EQ")
    for term in sorted(set(terms)):
        root.addkid(_build_term_node(term))
    return root


def _count_nodes(node: zss.Node) -> int:
    return 1 + sum(_count_nodes(c) for c in node.children)


def _term_node_size(term: str) -> int:
    """Node count of a single monomial subtree: the term node + its leaves."""
    return 1 + len(_term_leaf_labels(term))


def equation_recovery(predicted: dict[str, set[str]],
                      reference: dict[str, set[str]]) -> dict:
    """Mean normalized tree-edit distance and mean inclusion score, averaged
    over the *reference* equations (V*)."""
    per_eq: dict[str, dict] = {}
    ted_values: list[float] = []
    incl_values: list[float] = []

    for eq in sorted(reference):
        ref_terms = reference[eq]
        pred_terms = predicted.get(eq, set())

        ref_tree = _build_equation_tree(ref_terms)
        pred_tree = _build_equation_tree(pred_terms)
        ref_size = _count_nodes(ref_tree)
        pred_size = _count_nodes(pred_tree)

        distance = zss.simple_distance(pred_tree, ref_tree)
        norm = max(ref_size, pred_size)
        ted = distance / norm if norm else 0.0

        matched = ref_terms & pred_terms
        shared_nodes = sum(_term_node_size(t) for t in matched)
        largest_fragment = shared_nodes + 1 if matched else 0
        incl = largest_fragment / ref_size if ref_size else 0.0

        ted_values.append(ted)
        incl_values.append(incl)
        per_eq[eq] = {
            "tree_edit_distance": distance,
            "normalized_ted": ted,
            "inclusion": incl,
            "ref_tree_size": ref_size,
            "pred_tree_size": pred_size,
            "matched_terms": sorted(matched),
        }

    return {
        "mean_normalized_ted": _mean(ted_values),
        "mean_inclusion": _mean(incl_values),
        "per_equation": per_eq,
    }


# ==========================================================================
# 4. CONSTRAINT PERFORMANCE
# ==========================================================================

def constraint_performance(eval_inputs: dict) -> dict:
    """Precision / recall / F1 / accuracy from expert-judged labels.

    eval_inputs.constraint_eval:
      - labels: one entry per *generated* constraint, each
        {constraint_id, label: "TP"|"FP", reason}
      - false_negatives: reference constraints the system failed to generate
    """
    ce = eval_inputs.get("constraint_eval")
    if not isinstance(ce, dict):
        raise ValueError("eval_inputs.json missing 'constraint_eval' object")
    labels = ce.get("labels", [])
    false_negatives = ce.get("false_negatives", [])

    valid = {"TP", "FP"}
    label_values = [str(item.get("label", "")).upper() for item in labels]
    bad = [lv for lv in label_values if lv not in valid]
    if bad:
        raise ValueError(f"constraint_eval.labels has invalid label(s): {bad}; "
                         f"each must be 'TP' or 'FP'")

    tp = label_values.count("TP")
    fp = label_values.count("FP")
    fn = len(false_negatives)
    generated = tp + fp

    result = _prf(tp, fp, fn)
    result["generated"] = generated
    result["accuracy"] = tp / generated if generated else 0.0  # = #correct / #generated
    return result


# ==========================================================================
# 5. BIOLOGICAL PLAUSIBILITY
# ==========================================================================

PLAUSIBILITY_COMPONENTS = (
    "sign", "constraint", "mechanism", "interpretability", "behavior",
)


def biological_plausibility(eval_inputs: dict) -> dict:
    """Mean of the five expert plausibility sub-scores, each in [0, 1]."""
    plaus = eval_inputs.get("plausibility")
    if not isinstance(plaus, dict):
        raise ValueError("eval_inputs.json missing 'plausibility' object")

    components: dict[str, float] = {}
    for name in PLAUSIBILITY_COMPONENTS:
        entry = plaus.get(name)
        if not isinstance(entry, dict) or "score" not in entry:
            raise ValueError(f"plausibility.{name} must be an object with a 'score'")
        score = float(entry["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"plausibility.{name}.score = {score} is outside [0, 1]")
        components[name] = score

    return {
        "components": components,
        "score": sum(components.values()) / len(PLAUSIBILITY_COMPONENTS),
    }


# ==========================================================================
# SHARED ARITHMETIC
# ==========================================================================

def _prf(tp: int, fp: int, fn: int, extra: dict | None = None) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    out = {"tp": tp, "fp": fp, "fn": fn,
           "precision": precision, "recall": recall, "f1": f1}
    if extra:
        out.update(extra)
    return out


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ==========================================================================
# DRIVER
# ==========================================================================

def compute_metrics(results: dict, eval_inputs: dict) -> dict:
    predicted = predicted_terms_by_equation(results)
    reference = reference_terms_by_equation(eval_inputs)
    admissible = admissible_terms_by_equation(eval_inputs)

    return {
        "setting": eval_inputs.get("setting"),
        "variable_recovery": variable_recovery(eval_inputs),
        "term_level": term_level(predicted, reference, admissible),
        "equation_recovery": equation_recovery(predicted, reference),
        "constraint_performance": constraint_performance(eval_inputs),
        "biological_plausibility": biological_plausibility(eval_inputs),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True,
                        help="path to search/results.json (predicted terms)")
    parser.add_argument("--eval-inputs", required=True,
                        help="path to eval_inputs.json (agent-supplied reference + judgments)")
    parser.add_argument("--out", required=True,
                        help="path to write metrics.json")
    args = parser.parse_args(argv)

    with open(args.results) as fh:
        results = json.load(fh)
    with open(args.eval_inputs) as fh:
        eval_inputs = json.load(fh)

    metrics = compute_metrics(results, eval_inputs)

    with open(args.out, "w") as fh:
        json.dump(metrics, fh, indent=2)
        fh.write("\n")

    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
