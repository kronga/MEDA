"""
Unit tests for evaluation_metrics.py.

Run with:  python -m pytest tests/test_evaluation_metrics.py -v
"""

import os
import sys
import unittest

# ---------------------------------------------------------------------------
# Path setup — scripts live in the skill directory, not installed as a package
# ---------------------------------------------------------------------------
SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..", "skills", "meda", "scripts",
)
sys.path.insert(0, os.path.abspath(SCRIPTS_DIR))

from evaluation_metrics import (
    compute_metrics,
    variable_recovery,
    term_level,
    equation_recovery,
    constraint_performance,
    biological_plausibility,
    predicted_terms_by_equation,
    reference_terms_by_equation,
    admissible_terms_by_equation,
)


# ---------------------------------------------------------------------------
# Fixtures — the misinformation system, which the GA recovered exactly.
# Ground truth (expanded): dM/dt = aM - aMT - bCM
#                          dT/dt = e - eT - gMT
#                          dC/dt = r - mC - dCM
# ---------------------------------------------------------------------------
TRUE_TERMS = {
    "dM/dt": ["M", "M*T", "C*M"],
    "dT/dt": ["1", "T", "M*T"],
    "dC/dt": ["1", "C", "C*M"],
}

PERFECT_RESULTS = {
    "best_equations": {
        "dM/dt": {"M": 0.12, "M*T": -0.12, "C*M": -0.05},
        "dT/dt": {"1": 0.01, "T": -0.01, "M*T": -0.01},
        "dC/dt": {"1": 0.02, "C": -0.01, "C*M": -0.02},
    }
}


def base_eval_inputs():
    return {
        "setting": "information_retrieval",
        "variables": {
            "predicted": ["M", "T", "C"],
            "reference": ["M", "T", "C"],
            "matched": ["M", "T", "C"],
        },
        "terms": {
            "predicted": {  # echoed by the agent; the script reads results instead
                "dM/dt": ["M", "M*T", "C*M"],
                "dT/dt": ["1", "T", "M*T"],
                "dC/dt": ["1", "C", "C*M"],
            },
            "reference": {k: list(v) for k, v in TRUE_TERMS.items()},
            "admissible_extra": {},
        },
        "constraint_eval": {
            "labels": [],
            "false_negatives": [],
        },
        "plausibility": {
            "sign": {"score": 1.0},
            "constraint": {"score": 1.0},
            "mechanism": {"score": 1.0},
            "interpretability": {"score": 1.0},
            "behavior": {"score": 1.0},
        },
    }


# ==========================================================================
# Term-string extraction
# ==========================================================================

class TestExtraction(unittest.TestCase):
    def test_predicted_drops_zero_coefficients(self):
        results = {"best_equations": {"dM/dt": {"M": 0.5, "M^2": 0.0}}}
        pred = predicted_terms_by_equation(results)
        self.assertEqual(pred["dM/dt"], {"M"})

    def test_predicted_drops_near_zero_coefficients(self):
        # A residual coefficient below ACTIVE_COEFF_THRESHOLD (1e-10) is treated
        # as absent everywhere else in the pipeline; the metric must agree so it
        # doesn't score a term the discovered system doesn't actually report.
        results = {"best_equations": {"dM/dt": {"M": 0.5, "M^2": 1e-14}}}
        pred = predicted_terms_by_equation(results)
        self.assertEqual(pred["dM/dt"], {"M"})

    def test_canonicalization_orders_factors(self):
        # C*M in results, M*C in reference — must canonicalize to the same key
        results = {"best_equations": {"dM/dt": {"C*M": -0.05}}}
        ei = {"terms": {"reference": {"dM/dt": ["M*C"]}}}
        self.assertEqual(predicted_terms_by_equation(results)["dM/dt"],
                         reference_terms_by_equation(ei)["dM/dt"])

    def test_admissible_optional(self):
        self.assertEqual(admissible_terms_by_equation({"terms": {}}), {})


# ==========================================================================
# 1. Variable recovery
# ==========================================================================

class TestVariableRecovery(unittest.TestCase):
    def test_perfect(self):
        r = variable_recovery(base_eval_inputs())
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))

    def test_missing_and_spurious(self):
        ei = base_eval_inputs()
        ei["variables"] = {
            "predicted": ["M", "T", "X"],   # X spurious
            "reference": ["M", "T", "C"],   # C missing
            "matched": ["M", "T"],
        }
        r = variable_recovery(ei)
        self.assertEqual(r["tp"], 2)
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["fn"], 1)
        self.assertAlmostEqual(r["precision"], 2 / 3)
        self.assertAlmostEqual(r["recall"], 2 / 3)

    def test_matched_must_be_subset(self):
        ei = base_eval_inputs()
        ei["variables"]["matched"] = ["M", "T", "Z"]
        with self.assertRaises(ValueError):
            variable_recovery(ei)


# ==========================================================================
# 2. Term-level performance
# ==========================================================================

class TestTermLevel(unittest.TestCase):
    def setUp(self):
        self.pred = predicted_terms_by_equation(PERFECT_RESULTS)
        self.ref = reference_terms_by_equation(base_eval_inputs())

    def test_perfect_recovery(self):
        r = term_level(self.pred, self.ref, {})
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (9, 0, 0))
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (1.0, 1.0, 1.0))
        self.assertEqual(r["accuracy"], 1.0)

    def test_missing_term(self):
        pred = {k: set(v) for k, v in self.pred.items()}
        pred["dM/dt"].discard("C*M")          # drop a true term
        r = term_level(pred, self.ref, {})
        self.assertEqual(r["fn"], 1)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["tp"], 8)

    def test_spurious_term(self):
        pred = {k: set(v) for k, v in self.pred.items()}
        pred["dM/dt"].add("M^2")              # add an inadmissible term
        r = term_level(pred, self.ref, {})
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["fn"], 0)

    def test_wrong_equation_counts_as_miss_and_add(self):
        # Move M*T from dT/dt into dC/dt — correct term, wrong equation.
        pred = {k: set(v) for k, v in self.pred.items()}
        pred["dT/dt"].discard("M*T")
        pred["dC/dt"].add("M*T")
        r = term_level(pred, self.ref, {})
        self.assertEqual(r["fn"], 1)  # missing from dT/dt
        self.assertEqual(r["fp"], 1)  # spurious in dC/dt

    def test_accuracy_uses_admissible_true_negatives(self):
        pred = {k: set(v) for k, v in self.pred.items()}
        pred["dM/dt"].add("M^2")              # 1 inadmissible spurious term
        admissible = {"dM/dt": {"M^2", "T^2", "C^2"}}
        r = term_level(pred, self.ref, admissible)
        # TP=9, FP=1 (M^2 present but inadmissible spurious),
        # FN=0, TN = admissible not in pred/ref = {T^2, C^2} = 2
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["true_negatives"], 2)
        self.assertAlmostEqual(r["accuracy"], (9 + 2) / (9 + 2 + 1 + 0))

    def test_x_squared_distinct_from_xy(self):
        ref = {"dM/dt": {"M^2"}}
        pred = {"dM/dt": {"M*T"}}
        r = term_level(pred, ref, {})
        self.assertEqual(r["tp"], 0)
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["fn"], 1)


# ==========================================================================
# 3. Equation recovery
# ==========================================================================

class TestEquationRecovery(unittest.TestCase):
    def setUp(self):
        self.pred = predicted_terms_by_equation(PERFECT_RESULTS)
        self.ref = reference_terms_by_equation(base_eval_inputs())

    def test_perfect(self):
        r = equation_recovery(self.pred, self.ref)
        self.assertEqual(r["mean_normalized_ted"], 0.0)
        self.assertEqual(r["mean_inclusion"], 1.0)

    def test_missing_term_raises_distance(self):
        pred = {k: set(v) for k, v in self.pred.items()}
        pred["dM/dt"].discard("C*M")
        r = equation_recovery(pred, self.ref)
        self.assertGreater(r["mean_normalized_ted"], 0.0)
        self.assertLess(r["mean_inclusion"], 1.0)
        # dM/dt ref tree = EQ + M(2) + M*T(3) + C*M(3) = 9 nodes. Dropping
        # C*M leaves matched M(2) + M*T(3) = 5, plus the shared root -> L = 6,
        # so inclusion = 6/9.
        self.assertAlmostEqual(r["per_equation"]["dM/dt"]["inclusion"], 6 / 9)

    def test_completely_wrong_equation(self):
        pred = {"dM/dt": {"X"}, "dT/dt": set(), "dC/dt": set()}
        r = equation_recovery(pred, self.ref)
        self.assertEqual(r["per_equation"]["dT/dt"]["inclusion"], 0.0)
        self.assertEqual(r["per_equation"]["dM/dt"]["inclusion"], 0.0)

    def test_missing_equation_falls_back_to_empty_tree(self):
        pred = {"dM/dt": self.pred["dM/dt"]}  # dT/dt, dC/dt absent entirely
        r = equation_recovery(pred, self.ref)
        # Reference equations still scored; the absent ones score 0 inclusion.
        self.assertEqual(r["per_equation"]["dT/dt"]["inclusion"], 0.0)
        self.assertEqual(r["per_equation"]["dM/dt"]["inclusion"], 1.0)


# ==========================================================================
# 4. Constraint performance
# ==========================================================================

class TestConstraintPerformance(unittest.TestCase):
    def test_counts_and_accuracy(self):
        ei = base_eval_inputs()
        ei["constraint_eval"] = {
            "labels": [
                {"constraint_id": "C1", "label": "TP"},
                {"constraint_id": "C2", "label": "TP"},
                {"constraint_id": "C3", "label": "TP"},
                {"constraint_id": "C4", "label": "FP"},
            ],
            "false_negatives": [{"reference": "non-negativity of C"}],
        }
        r = constraint_performance(ei)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (3, 1, 1))
        self.assertEqual(r["generated"], 4)
        self.assertAlmostEqual(r["precision"], 0.75)
        self.assertAlmostEqual(r["recall"], 0.75)
        self.assertAlmostEqual(r["accuracy"], 0.75)

    def test_invalid_label_rejected(self):
        ei = base_eval_inputs()
        ei["constraint_eval"] = {"labels": [{"constraint_id": "C1", "label": "maybe"}],
                                 "false_negatives": []}
        with self.assertRaises(ValueError):
            constraint_performance(ei)


# ==========================================================================
# 5. Biological plausibility
# ==========================================================================

class TestPlausibility(unittest.TestCase):
    def test_average(self):
        ei = base_eval_inputs()
        ei["plausibility"] = {
            "sign": {"score": 1.0},
            "constraint": {"score": 0.5},
            "mechanism": {"score": 1.0},
            "interpretability": {"score": 0.5},
            "behavior": {"score": 0.0},
        }
        r = biological_plausibility(ei)
        self.assertAlmostEqual(r["score"], (1.0 + 0.5 + 1.0 + 0.5 + 0.0) / 5)

    def test_out_of_range_rejected(self):
        ei = base_eval_inputs()
        ei["plausibility"]["sign"]["score"] = 1.5
        with self.assertRaises(ValueError):
            biological_plausibility(ei)

    def test_missing_component_rejected(self):
        ei = base_eval_inputs()
        del ei["plausibility"]["behavior"]
        with self.assertRaises(ValueError):
            biological_plausibility(ei)


# ==========================================================================
# End-to-end
# ==========================================================================

class TestComputeMetrics(unittest.TestCase):
    def test_perfect_run(self):
        m = compute_metrics(PERFECT_RESULTS, base_eval_inputs())
        self.assertEqual(m["variable_recovery"]["f1"], 1.0)
        self.assertEqual(m["term_level"]["f1"], 1.0)
        self.assertEqual(m["equation_recovery"]["mean_normalized_ted"], 0.0)
        self.assertEqual(m["equation_recovery"]["mean_inclusion"], 1.0)
        self.assertEqual(m["biological_plausibility"]["score"], 1.0)
        self.assertEqual(m["setting"], "information_retrieval")


if __name__ == "__main__":
    unittest.main()
