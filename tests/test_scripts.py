"""
Unit tests for the meda skill.

Covers: term_parser, equations, data_fit, regularization, ga, main
Run with:  python -m pytest tests/test_scripts.py -v
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Path setup — scripts live in the skill directory, not installed as a package
# ---------------------------------------------------------------------------
SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..", "skills", "meda", "scripts",
)
sys.path.insert(0, os.path.abspath(SCRIPTS_DIR))

from term_parser import (
    parse_term,
    canonicalize_term_string,
    generate_terms,
    eval_term_at_state,
    term_factor_for_scaling,
    term_variables,
    denormalize_coefficient,
)
from equations import (
    Variable,
    Constraint,
    GaConfig,
    ModelFamily,
    TIER_WEIGHTS,
    resolve_weight,
    compile_system,
    eval_compiled,
    eval_term,
    eval_eq,
    eval_system,
    _apply_when,
    _build_test_states,
    _sensitivity,
    evaluate_all_constraints,
    score_from_breakdown,
    generate_terms as eq_generate_terms,
)
from data_fit import integrate_system, compute_data_fit, simulate_system
from regularization import (
    RegularizationConfig,
    compute_penalty,
    compute_reward,
    _flatten_coefficients,
)
from ga import (
    empty_system,
    random_system,
    from_seed,
    initial_population,
    mutate,
    crossover,
    tournament,
    build_next_generation,
    score_one,
    save_checkpoint,
    load_checkpoint,
    adapt_constraint_weights,
    ScoreDetails,
    _core_drop_penalty,
)
from main import (
    normalize_data,
    denormalize_system,
    _numerical_derivatives,
    fit_seed_coefficients,
    load_problem_spec,
    load_setup,
    prepare_data,
    save_results,
)
from validation import validate_session, ValidationError
import yaml as _yaml


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _lv_variables():
    return ["H", "P"]


def _lv_system():
    """Lotka-Volterra: dH/dt = H - 0.5*H*P, dP/dt = -0.8*P + 0.3*H*P"""
    return {
        "dH/dt": {"H": 1.0, "H*P": -0.5},
        "dP/dt": {"P": -0.8, "H*P": 0.3},
    }


def _lv_trajectory(t_end=20.0, n_pts=200):
    """Integrate LV and return (t, y) with y.shape == (2, n_pts)."""
    variables = _lv_variables()
    system = _lv_system()
    y0 = np.array([1.0, 0.5])
    t_eval = np.linspace(0, t_end, n_pts)
    t, y, status = integrate_system(system, variables, y0, (0, t_end), t_eval)
    assert y is not None and status == "ok", \
        f"LV trajectory integration failed (status={status}) — fixture broken"
    return t, y


def _default_reg():
    return RegularizationConfig(kind="l0", couple_to_data=False)


# ===========================================================================
# 1. term_parser
# ===========================================================================

class TestParseTerm(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(parse_term("1"), [])

    def test_single_var(self):
        self.assertEqual(parse_term("x"), [("x", 1.0)])

    def test_two_vars(self):
        pairs = dict(parse_term("x*y"))
        self.assertAlmostEqual(pairs["x"], 1.0)
        self.assertAlmostEqual(pairs["y"], 1.0)

    def test_power(self):
        self.assertEqual(parse_term("x^2"), [("x", 2.0)])

    def test_mixed_power(self):
        pairs = dict(parse_term("x*y^3"))
        self.assertAlmostEqual(pairs["x"], 1.0)
        self.assertAlmostEqual(pairs["y"], 3.0)

    def test_fractional_power(self):
        pairs = dict(parse_term("x^0.5"))
        self.assertAlmostEqual(pairs["x"], 0.5)


class TestCanonicalizeTerm(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(canonicalize_term_string("1"), "1")

    def test_single(self):
        self.assertEqual(canonicalize_term_string("x"), "x")

    def test_sort_order(self):
        self.assertEqual(canonicalize_term_string("y*x"), "x*y")

    def test_repeated_to_power(self):
        self.assertEqual(canonicalize_term_string("x*x"), "x^2")

    def test_already_canonical(self):
        self.assertEqual(canonicalize_term_string("x*y"), "x*y")

    def test_power_int(self):
        self.assertEqual(canonicalize_term_string("x^2"), "x^2")


class TestGenerateTerms(unittest.TestCase):
    def test_degree1(self):
        terms = generate_terms(["x", "y"], max_degree=1)
        self.assertIn("1", terms)
        self.assertIn("x", terms)
        self.assertIn("y", terms)
        self.assertNotIn("x^2", terms)

    def test_degree2(self):
        terms = generate_terms(["x", "y"], max_degree=2)
        self.assertIn("x^2", terms)
        self.assertIn("x*y", terms)
        self.assertIn("y^2", terms)

    def test_no_duplicates(self):
        terms = generate_terms(["x", "y"], max_degree=2)
        self.assertEqual(len(terms), len(set(terms)))

    def test_single_var_degree3(self):
        terms = generate_terms(["x"], max_degree=3)
        self.assertIn("x^3", terms)

    def test_reexported_from_equations(self):
        self.assertEqual(
            generate_terms(["H", "P"], 2),
            eq_generate_terms(["H", "P"], 2),
        )


class TestEvalTermAtState(unittest.TestCase):
    def test_constant(self):
        self.assertAlmostEqual(eval_term_at_state("1", {"x": 5.0}), 1.0)

    def test_linear(self):
        self.assertAlmostEqual(eval_term_at_state("x", {"x": 3.0}), 3.0)

    def test_product(self):
        self.assertAlmostEqual(eval_term_at_state("x*y", {"x": 2.0, "y": 3.0}), 6.0)

    def test_power(self):
        self.assertAlmostEqual(eval_term_at_state("x^2", {"x": 4.0}), 16.0)


class TestTermVariables(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(term_variables("1"), set())

    def test_single(self):
        self.assertEqual(term_variables("x"), {"x"})

    def test_product(self):
        self.assertEqual(term_variables("x*y"), {"x", "y"})


class TestTermFactorForScaling(unittest.TestCase):
    def test_constant_term(self):
        # factor for "1" in dH/dt = 1/s_H = 0.5
        factor = term_factor_for_scaling("1", "H", {"H": 2.0, "P": 3.0})
        self.assertAlmostEqual(factor, 0.5)

    def test_linear_self(self):
        # "H" in dH/dt: factor = s_H / s_H = 1.0
        factor = term_factor_for_scaling("H", "H", {"H": 2.0, "P": 3.0})
        self.assertAlmostEqual(factor, 1.0)

    def test_interaction(self):
        # "H*P" in dH/dt: factor = s_H * s_P / s_H = s_P = 3.0
        factor = term_factor_for_scaling("H*P", "H", {"H": 2.0, "P": 3.0})
        self.assertAlmostEqual(factor, 3.0)

    def test_missing_eq_var_raises(self):
        with self.assertRaises(KeyError):
            term_factor_for_scaling("1", "Z", {"H": 2.0})

    def test_missing_term_var_raises(self):
        with self.assertRaises(KeyError):
            term_factor_for_scaling("Z*H", "H", {"H": 2.0})


class TestDenormalizeCoefficient(unittest.TestCase):
    def test_inverts_factor(self):
        # factor for "H*P" in dH/dt is s_P = 3.0, so c_orig = c_norm / 3.0
        c = denormalize_coefficient(6.0, "H*P", "H", {"H": 2.0, "P": 3.0})
        self.assertAlmostEqual(c, 2.0)

    def test_underflowing_factor_returns_zero(self):
        # A vanishing factor must not blow the coefficient up to inf.
        c = denormalize_coefficient(1.0, "1", "H", {"H": 1e40, "P": 1.0})
        self.assertEqual(c, 0.0)


# ===========================================================================
# 2. equations — compiled evaluation
# ===========================================================================

class TestCompileAndEval(unittest.TestCase):
    def setUp(self):
        self.variables = ["H", "P"]
        self.system = _lv_system()

    def test_compile_system_structure(self):
        compiled = compile_system(self.system, self.variables)
        self.assertEqual(len(compiled), 2)

    def test_eval_compiled_rates(self):
        compiled = compile_system(self.system, self.variables)
        state = np.array([1.0, 1.0])
        rates = eval_compiled(compiled, state)
        # dH/dt at (1,1) = 1 - 0.5 = 0.5
        self.assertAlmostEqual(rates[0], 0.5, places=6)
        # dP/dt at (1,1) = -0.8 + 0.3 = -0.5
        self.assertAlmostEqual(rates[1], -0.5, places=6)

    def test_eval_compiled_matches_string_eval(self):
        compiled = compile_system(self.system, self.variables)
        state_arr = np.array([2.0, 3.0])
        fast = eval_compiled(compiled, state_arr)
        slow = eval_system(self.system, self.variables, state_arr)
        np.testing.assert_allclose(fast, slow, rtol=1e-10)

    def test_empty_system_gives_zeros(self):
        sys_empty = {"dH/dt": {}, "dP/dt": {}}
        compiled = compile_system(sys_empty, self.variables)
        rates = eval_compiled(compiled, np.array([5.0, 5.0]))
        np.testing.assert_array_equal(rates, [0.0, 0.0])


class TestStringEval(unittest.TestCase):
    def test_eval_term_constant(self):
        self.assertAlmostEqual(eval_term("1", {"H": 2.0}), 1.0)

    def test_eval_term_linear(self):
        self.assertAlmostEqual(eval_term("H", {"H": 3.0}), 3.0)

    def test_eval_eq(self):
        eq = {"H": 1.0, "H*P": -0.5}
        val = eval_eq(eq, {"H": 2.0, "P": 1.0})
        # 1.0*2 + -0.5*2*1 = 2 - 1 = 1.0
        self.assertAlmostEqual(val, 1.0)

    def test_eval_system(self):
        rates = eval_system(_lv_system(), ["H", "P"], np.array([1.0, 1.0]))
        self.assertAlmostEqual(rates[0], 0.5)
        self.assertAlmostEqual(rates[1], -0.5)


# ===========================================================================
# 3. equations — constraint helpers
# ===========================================================================

class TestApplyWhen(unittest.TestCase):
    def test_positive_condition(self):
        state = {"x": -2.0}
        _apply_when(state, {"x": "positive"})
        self.assertGreater(state["x"], 0)

    def test_negative_condition(self):
        state = {"x": 3.0}
        _apply_when(state, {"x": "negative"})
        self.assertLess(state["x"], 0)

    def test_gt_condition(self):
        state = {"x": 0.0}
        _apply_when(state, {"x": "gt:5"})
        self.assertGreater(state["x"], 5.0)

    def test_lt_condition(self):
        state = {"x": 10.0}
        _apply_when(state, {"x": "lt:2"})
        self.assertLess(state["x"], 2.0)

    def test_eq_condition(self):
        state = {"x": 99.0}
        _apply_when(state, {"x": "eq:3.14"})
        self.assertAlmostEqual(state["x"], 3.14)

    def test_numeric_condition(self):
        state = {"x": 0.0}
        _apply_when(state, {"x": 7.5})
        self.assertAlmostEqual(state["x"], 7.5)

    def test_unknown_condition_raises(self):
        with self.assertRaises(ValueError):
            _apply_when({"x": 1.0}, {"x": "bananas"})


class TestBuildTestStates(unittest.TestCase):
    def test_trajectory_based(self):
        y = np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.5]])
        states = _build_test_states(["H", "P"], y, {})
        self.assertEqual(len(states), 3)
        self.assertAlmostEqual(states[0]["H"], 1.0)

    def test_when_applied(self):
        y = np.array([[1.0, 2.0], [3.0, 4.0]])
        states = _build_test_states(["H", "P"], y, {"P": "positive"})
        for s in states:
            self.assertGreater(s["P"], 0)


# ===========================================================================
# 4. equations — value constraints
# ===========================================================================

class TestValueConstraints(unittest.TestCase):
    def setUp(self):
        self.t, self.y = _lv_trajectory()
        self.vars = _lv_variables()
        self.sys = _lv_system()

    def test_value_gt_passes_when_always_positive(self):
        c = Constraint(subject="value", relation="gt", variable="H", target=0.0)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreater(score, 0.9)

    def test_value_gt_fails_when_impossible(self):
        c = Constraint(subject="value", relation="gt", variable="H", target=1e6)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertLess(score, 0.1)

    def test_value_lt_passes(self):
        c = Constraint(subject="value", relation="lt", variable="H", target=1e6)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreater(score, 0.9)

    def test_value_converges_to_returns_bounded_score(self):
        c = Constraint(subject="value", relation="converges_to",
                       variable="H", target=1.0)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


# ===========================================================================
# 5. equations — rate constraints
# ===========================================================================

class TestRateConstraints(unittest.TestCase):
    def setUp(self):
        self.t, self.y = _lv_trajectory()
        self.vars = _lv_variables()
        self.sys = _lv_system()

    def test_rate_increases_with_self(self):
        # dH/dt has +H term — rate should increase with H
        c = Constraint(subject="rate", relation="increases_with",
                       variable="H", target="H")
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreater(score, 0.5)

    def test_rate_decreases_with_predator(self):
        # dH/dt = H - 0.5*H*P — more P lowers dH/dt when H>0
        c = Constraint(subject="rate", relation="decreases_with",
                       variable="H", target="P",
                       when={"H": "positive"})
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreater(score, 0.5)

    def test_rate_gt_returns_bounded(self):
        c = Constraint(subject="rate", relation="gt", variable="P", target=0.0,
                       when={"H": "gt:2"})
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_rate_eq_returns_bounded(self):
        c = Constraint(subject="rate", relation="eq", variable="H", target=0.0)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestRateChangesSign(unittest.TestCase):
    """changes_sign is the threshold-crossing discriminator: it must reject
    monotone (pure-decay / pure-growth) rates and accept Allee-shaped rates."""

    def setUp(self):
        # A 2-var trajectory with N, C both observed up to ~1.0, so the sweep
        # upper bound (1.2 * max|N|) reaches past the Allee threshold.
        self.t = np.linspace(0, 10, 50)
        self.y = np.vstack([np.linspace(0.05, 1.0, 50),
                            np.linspace(0.1, 1.0, 50)])
        self.vars = ["N", "C"]

    def test_pure_decay_fails(self):
        # dN/dt = -0.98 N^2 — the degenerate session-9 solution. Negative for all
        # N>0, so no sign change: the loophole that one-sided constraints missed.
        sys = {"dN/dt": {"N^2": -0.98}, "dC/dt": {"N": 1.2, "C": -1.5}}
        c = Constraint(subject="rate", relation="changes_sign",
                       variable="N", target="N")
        score = evaluate_all_constraints(sys, self.vars, [c], self.t, self.y)
        self.assertEqual(score, 0.0,
            msg="pure-decay dN/dt must fail changes_sign")

    def test_allee_cubic_passes(self):
        # dN/dt = -0.5 N (N-1)(N-2) = -N + 1.5 N^2 - 0.5 N^3: negative on (0,1),
        # positive on (1,2). The sweep reaches 1.2, into the growth regime.
        sys = {"dN/dt": {"N": -1.0, "N^2": 1.5, "N^3": -0.5},
               "dC/dt": {"N": 1.2, "C": -1.5}}
        c = Constraint(subject="rate", relation="changes_sign",
                       variable="N", target="N")
        score = evaluate_all_constraints(sys, self.vars, [c], self.t, self.y)
        self.assertEqual(score, 1.0,
            msg="Allee-shaped dN/dt must pass changes_sign")

    def test_pure_growth_fails(self):
        # dN/dt = +N — positive for all N>0, no negative regime: also rejected.
        sys = {"dN/dt": {"N": 1.0}, "dC/dt": {"N": 1.2, "C": -1.5}}
        c = Constraint(subject="rate", relation="changes_sign",
                       variable="N", target="N")
        score = evaluate_all_constraints(sys, self.vars, [c], self.t, self.y)
        self.assertEqual(score, 0.0,
            msg="pure-growth dN/dt must fail changes_sign")

    def test_missing_target_raises_in_validation(self):
        # A changes_sign constraint with no 'target' would silently sweep a
        # variable named "0"; the validator must reject it.
        import validation
        with self.assertRaises(ValidationError):
            validation._check_field_names(
                {"id": "C1", "subject": "rate", "relation": "changes_sign",
                 "variable": "N"}, "problem.json")


# ===========================================================================
# 6. equations — special constraints
# ===========================================================================

class TestSpecialConstraints(unittest.TestCase):
    def test_sum_rate_conserved_on_sir(self):
        """SIR: dS/dt + dI/dt + dR/dt = 0 (total population conserved)."""
        vars_ = ["S", "I", "R"]
        beta, gamma = 0.3, 0.1
        sir_sys = {
            "dS/dt": {"S*I": -beta},
            "dI/dt": {"S*I": beta, "I": -gamma},
            "dR/dt": {"I": gamma},
        }
        y0 = np.array([990.0, 10.0, 0.0])
        t_eval = np.linspace(0, 50, 200)
        _, y, _ = integrate_system(sir_sys, vars_, y0, (0, 50), t_eval)
        assert y is not None

        c = Constraint(subject="special", relation="sum_rate_conserved",
                       variables=["S", "I", "R"], target=0.0, tolerance=0.05)
        score = evaluate_all_constraints(sir_sys, vars_, [c], t_eval, y)
        self.assertGreater(score, 0.8)

    def test_sum_conserved_detects_non_conservation(self):
        """LV is not sum-conserved — score should be low."""
        t, y = _lv_trajectory()
        c = Constraint(subject="special", relation="sum_conserved",
                       variables=["H", "P"], target=float(y[:, 0].sum()),
                       tolerance=0.01)
        score = evaluate_all_constraints(_lv_system(), _lv_variables(), [c], t, y)
        self.assertLess(score, 0.5)


# ===========================================================================
# 7. equations — evaluate_all_constraints and score_from_breakdown
# ===========================================================================

class TestEvaluateAllConstraints(unittest.TestCase):
    def setUp(self):
        self.t, self.y = _lv_trajectory()
        self.vars = _lv_variables()
        self.sys = _lv_system()

    def test_no_constraints_returns_one(self):
        score = evaluate_all_constraints(self.sys, self.vars, [], self.t, self.y)
        self.assertAlmostEqual(score, 1.0)

    def test_returns_breakdown(self):
        c1 = Constraint(subject="value", relation="gt", variable="H", target=0.0)
        c2 = Constraint(subject="value", relation="lt", variable="P", target=1e6)
        score, breakdown = evaluate_all_constraints(
            self.sys, self.vars, [c1, c2], self.t, self.y, return_breakdown=True
        )
        self.assertEqual(len(breakdown), 2)
        expected = (breakdown[0] + breakdown[1]) / 2.0
        self.assertAlmostEqual(score, expected)

    def test_heavy_failing_constraint_drags_score_down(self):
        c_easy = Constraint(subject="value", relation="gt", variable="H",
                            target=0.0, weight=1.0)
        c_hard = Constraint(subject="value", relation="gt", variable="H",
                            target=1e9, weight=10.0)
        score = evaluate_all_constraints(
            self.sys, self.vars, [c_easy, c_hard], self.t, self.y
        )
        self.assertLess(score, 0.5)

    def test_unknown_relation_scores_zero(self):
        c = Constraint(subject="value", relation="nonexistent",
                       variable="H", target=0.0)
        score = evaluate_all_constraints(self.sys, self.vars, [c], self.t, self.y)
        self.assertAlmostEqual(score, 0.0)


class TestScoreFromBreakdown(unittest.TestCase):
    def test_equal_weights(self):
        constraints = [
            Constraint(subject="value", relation="gt", variable="H",
                       target=0.0, weight=1.0),
            Constraint(subject="value", relation="gt", variable="H",
                       target=0.0, weight=1.0),
        ]
        score = score_from_breakdown([0.8, 0.4], constraints)
        self.assertAlmostEqual(score, 0.6)

    def test_empty_returns_one(self):
        self.assertAlmostEqual(score_from_breakdown([], []), 1.0)


# ===========================================================================
# 8. equations — resolve_weight
# ===========================================================================

class TestResolveWeight(unittest.TestCase):
    def test_tier_hard(self):
        self.assertAlmostEqual(resolve_weight("hard", 1.0), TIER_WEIGHTS["hard"])

    def test_tier_soft(self):
        self.assertAlmostEqual(resolve_weight("soft", 99.0), TIER_WEIGHTS["soft"])

    def test_no_tier_uses_weight(self):
        self.assertAlmostEqual(resolve_weight("", 2.5), 2.5)

    def test_unknown_tier_raises(self):
        with self.assertRaises(ValueError):
            resolve_weight("critical", 1.0)


# ===========================================================================
# 9. data_fit
# ===========================================================================

class TestIntegrateSystem(unittest.TestCase):
    def test_lv_integrates_successfully(self):
        t, y = _lv_trajectory()
        self.assertIsNotNone(y)
        self.assertEqual(y.shape[0], 2)

    def test_diverging_system_returns_none(self):
        explosion = {"dH/dt": {"H": 100.0}, "dP/dt": {"P": 100.0}}
        t_eval = np.linspace(0, 100, 200)
        _, y, status = integrate_system(explosion, ["H", "P"],
                                        np.array([1.0, 1.0]), (0, 100), t_eval)
        self.assertIsNone(y)
        self.assertIn(status, ("diverged", "step_limit", "unsuccessful"))

    def test_correct_shape(self):
        t, y = _lv_trajectory(n_pts=50)
        self.assertEqual(y.shape, (2, 50))


class TestComputeDataFit(unittest.TestCase):
    def test_perfect_system_scores_high(self):
        t, obs_y = _lv_trajectory()
        score, rmse, predicted, status = compute_data_fit(
            _lv_system(), _lv_variables(), t, obs_y)
        self.assertGreater(score, 0.9)
        self.assertLess(rmse, 1.0)
        self.assertEqual(status, "ok")

    def test_zero_system_scores_low(self):
        t, obs_y = _lv_trajectory()
        score, rmse, predicted, status = compute_data_fit(
            {"dH/dt": {}, "dP/dt": {}}, _lv_variables(), t, obs_y
        )
        self.assertLess(score, 0.5)

    def test_returns_predicted_array_with_correct_shape(self):
        t, obs_y = _lv_trajectory()
        _, _, predicted, _ = compute_data_fit(_lv_system(), _lv_variables(), t, obs_y)
        self.assertIsNotNone(predicted)
        self.assertEqual(predicted.shape, obs_y.shape)

    def test_y0_none_with_obs_indices_raises(self):
        # observed_y doesn't cover all variables → y0 can't be inferred.
        t, obs_y = _lv_trajectory()
        with self.assertRaises(ValueError):
            compute_data_fit(_lv_system(), _lv_variables(), t, obs_y,
                             y0=None, obs_indices=[0])

    def test_y0_none_with_row_mismatch_raises(self):
        # More variables than observed_y rows and no explicit y0 → error, not
        # a silently wrong-shaped initial state.
        t, obs_y = _lv_trajectory()
        with self.assertRaises(ValueError):
            compute_data_fit(_lv_system(), ["H", "P", "Q"], t, obs_y, y0=None)


class TestSimulateSystem(unittest.TestCase):
    def test_stable_system_returns_trajectory(self):
        decay = {"dH/dt": {"H": -0.5}, "dP/dt": {"P": -0.3}}
        t_eval = np.linspace(0, 10, 50)
        y, status = simulate_system(decay, ["H", "P"], [1.0, 1.0], t_eval)
        self.assertIsNotNone(y)
        self.assertEqual(y.shape, (2, 50))
        self.assertEqual(status, "ok")

    def test_explosive_system_returns_none(self):
        explosion = {"dH/dt": {"H": 100.0}, "dP/dt": {"P": 100.0}}
        t_eval = np.linspace(0, 100, 100)
        y, status = simulate_system(explosion, ["H", "P"], [1.0, 1.0], t_eval)
        self.assertIsNone(y)
        self.assertNotEqual(status, "ok")


# ===========================================================================
# 10. regularization
# ===========================================================================

class TestFlattenCoefficients(unittest.TestCase):
    def test_nonempty_system(self):
        sys = {"dH/dt": {"H": 1.0, "P": -0.5}, "dP/dt": {"H*P": 0.3}}
        c = _flatten_coefficients(sys, ["H", "P"])
        self.assertEqual(len(c), 3)

    def test_empty_system(self):
        c = _flatten_coefficients({"dH/dt": {}, "dP/dt": {}}, ["H", "P"])
        self.assertEqual(c.size, 0)


class TestComputePenalty(unittest.TestCase):
    def setUp(self):
        self.sys = _lv_system()
        self.vars = _lv_variables()

    def test_l0_counts_nonzero_terms(self):
        cfg = RegularizationConfig(kind="l0")
        # LV has 2 + 2 = 4 nonzero terms
        p = compute_penalty(self.sys, self.vars, cfg)
        self.assertAlmostEqual(p, 4.0)

    def test_l1_sums_magnitudes(self):
        cfg = RegularizationConfig(kind="l1")
        # |1.0| + |-0.5| + |-0.8| + |0.3| = 2.6
        p = compute_penalty(self.sys, self.vars, cfg)
        self.assertAlmostEqual(p, 2.6, places=5)

    def test_l2_sums_squares(self):
        cfg = RegularizationConfig(kind="l2")
        p = compute_penalty(self.sys, self.vars, cfg)
        expected = 1.0**2 + 0.5**2 + 0.8**2 + 0.3**2
        self.assertAlmostEqual(p, expected, places=5)

    def test_elastic_is_blend_of_l1_and_l2(self):
        cfg_l1 = RegularizationConfig(kind="l1")
        cfg_l2 = RegularizationConfig(kind="l2")
        cfg_el = RegularizationConfig(kind="elastic", alpha=0.5)
        p_l1 = compute_penalty(self.sys, self.vars, cfg_l1)
        p_l2 = compute_penalty(self.sys, self.vars, cfg_l2)
        p_el = compute_penalty(self.sys, self.vars, cfg_el)
        self.assertAlmostEqual(p_el, 0.5 * p_l1 + 0.5 * p_l2, places=5)

    def test_smoothed_l0_near_zero_coeff_contributes_near_zero(self):
        near_zero_sys = {"dH/dt": {"H": 1e-9}, "dP/dt": {}}
        cfg = RegularizationConfig(kind="smoothed_l0", eps=0.05)
        p = compute_penalty(near_zero_sys, ["H", "P"], cfg)
        self.assertLess(p, 0.01)

    def test_empty_system_penalty_zero(self):
        cfg = RegularizationConfig(kind="l0")
        p = compute_penalty({"dH/dt": {}, "dP/dt": {}}, ["H", "P"], cfg)
        self.assertAlmostEqual(p, 0.0)


class TestComputeReward(unittest.TestCase):
    def test_reward_in_zero_one(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r = compute_reward(_lv_system(), _lv_variables(), cfg)
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_empty_system_gets_zero(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r = compute_reward({"dH/dt": {}, "dP/dt": {}}, ["H", "P"], cfg)
        self.assertAlmostEqual(r, 0.0)

    def test_high_data_score_gives_more_reward_than_low(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=True, data_floor=0.5)
        r_low = compute_reward(_lv_system(), _lv_variables(), cfg, data_score=0.1)
        r_high = compute_reward(_lv_system(), _lv_variables(), cfg, data_score=1.0)
        self.assertGreater(r_high, r_low)

    def test_data_score_zero_gives_zero_reward_when_coupled(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=True, data_floor=0.5)
        r = compute_reward(_lv_system(), _lv_variables(), cfg, data_score=0.0)
        self.assertAlmostEqual(r, 0.0)

    def test_constraint_only_gating(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=True, data_floor=0.5)
        r = compute_reward(_lv_system(), _lv_variables(), cfg,
                           data_score=None, constraint_score=0.8)
        self.assertGreater(r, 0.0)


class TestRegularizationConfigValidate(unittest.TestCase):
    def test_valid_config(self):
        RegularizationConfig(kind="l1").validate()

    def test_invalid_kind_raises(self):
        with self.assertRaises(ValueError):
            RegularizationConfig(kind="l99").validate()

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            RegularizationConfig(kind="elastic", alpha=1.5).validate()

    def test_invalid_eps_raises(self):
        with self.assertRaises(ValueError):
            RegularizationConfig(kind="smoothed_l0", eps=-0.1).validate()


# ===========================================================================
# 11. ga — individual creation
# ===========================================================================

class TestIndividualCreation(unittest.TestCase):
    def setUp(self):
        self.vars = _lv_variables()
        self.terms = generate_terms(self.vars, 2)

    def test_empty_system_structure(self):
        sys = empty_system(self.vars)
        self.assertIn("dH/dt", sys)
        self.assertIn("dP/dt", sys)
        self.assertEqual(sys["dH/dt"], {})

    def test_random_system_has_correct_keys(self):
        sys = random_system(self.vars, self.terms)
        for v in self.vars:
            self.assertIn(f"d{v}/dt", sys)

    def test_random_system_terms_are_valid(self):
        sys = random_system(self.vars, self.terms, density=1.0)
        term_set = set(self.terms)
        for v in self.vars:
            for term in sys[f"d{v}/dt"]:
                self.assertIn(term, term_set)

    def test_from_seed_preserves_term_structure(self):
        seed = _lv_system()
        child = from_seed(seed, self.vars, noise=0.5)
        for v in self.vars:
            key = f"d{v}/dt"
            self.assertEqual(set(child[key].keys()), set(seed[key].keys()))

    def test_initial_population_correct_size(self):
        pop = initial_population(self.vars, self.terms, [_lv_system()], pop_size=20)
        self.assertEqual(len(pop), 20)

    def test_initial_population_includes_seed(self):
        seed = _lv_system()
        pop = initial_population(self.vars, self.terms, [seed], pop_size=10)
        self.assertTrue(any(ind == seed for ind in pop))


# ===========================================================================
# 12. ga — genetic operators
# ===========================================================================

class TestGeneticOperators(unittest.TestCase):
    def setUp(self):
        self.vars = _lv_variables()
        self.terms = generate_terms(self.vars, 2)
        self.sys = _lv_system()

    def test_mutate_returns_valid_system_structure(self):
        child = mutate(self.sys, self.vars, self.terms, rate=1.0)
        for v in self.vars:
            self.assertIn(f"d{v}/dt", child)

    def test_crossover_equations_come_from_parents(self):
        parent_b = random_system(self.vars, self.terms)
        child = crossover(self.sys, parent_b, self.vars)
        for v in self.vars:
            key = f"d{v}/dt"
            self.assertIn(key, child)
            self.assertTrue(
                child[key] == self.sys.get(key, {}) or
                child[key] == parent_b.get(key, {})
            )

    def test_tournament_selects_from_population(self):
        pop = [random_system(self.vars, self.terms) for _ in range(10)]
        scores = np.random.rand(10)
        winner = tournament(pop, scores, k=3)
        self.assertIn(winner, pop)

    def test_tournament_tends_to_select_high_scorers(self):
        # Seed so this stays deterministic regardless of how much global RNG
        # state earlier tests consumed (the win threshold is marginal).
        np.random.seed(0)
        pop = [random_system(self.vars, self.terms) for _ in range(20)]
        scores = np.zeros(20)
        scores[0] = 1.0  # clear winner
        wins = sum(tournament(pop, scores, k=10) is pop[0] for _ in range(50))
        self.assertGreater(wins, 20)

    def test_zero_elite_does_not_copy_whole_population(self):
        # np.argsort(scores)[-0:] is [0:] (the whole array); with n_elite == 0
        # the elite step must add nobody, not clone the entire population.
        pop = [random_system(self.vars, self.terms) for _ in range(10)]
        scores = np.random.rand(10)
        nxt = build_next_generation(
            pop, scores, seeds=[], hall_of_fame=[], variables=self.vars,
            all_terms=self.terms, pop_size=10, n_elite=0, cross_rate=0.5,
            mut_rate=0.5, include_seeds=False,
        )
        self.assertEqual(len(nxt), 10)


# ===========================================================================
# 13. ga — scoring
# ===========================================================================

class TestScoreOne(unittest.TestCase):
    def setUp(self):
        self.t, self.obs_y = _lv_trajectory()
        self.vars = _lv_variables()
        self.terms = generate_terms(self.vars, 2)
        self.reg = _default_reg()

    def test_returns_float_and_details(self):
        fit, details = score_one(
            _lv_system(), self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
        )
        self.assertIsInstance(fit, float)
        self.assertIsInstance(details, ScoreDetails)

    def test_fitness_is_non_negative(self):
        fit, _ = score_one(
            _lv_system(), self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
        )
        self.assertGreaterEqual(fit, 0.0)

    def test_true_system_beats_zero_system(self):
        fit_lv, _ = score_one(
            _lv_system(), self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.0, w_data=1.0, w_reg=0.0,
            reg_cfg=self.reg,
        )
        fit_zero, _ = score_one(
            empty_system(self.vars), self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.0, w_data=1.0, w_reg=0.0,
            reg_cfg=self.reg,
        )
        self.assertGreater(fit_lv, fit_zero)

    def test_constraint_only_mode(self):
        y0 = np.array([1.0, 1.0])
        t_eval = np.linspace(0, 10, 50)
        decay = {"dH/dt": {"H": -0.5}, "dP/dt": {"P": -0.3}}
        fit, details = score_one(
            decay, self.vars, self.terms, [],
            t_eval, None,
            w_constr=1.0, w_data=0.0, w_reg=0.0,
            reg_cfg=self.reg,
            mode="constraint_only",
            y0=y0,
        )
        self.assertIsInstance(fit, float)
        self.assertAlmostEqual(details.data_score, 0.0)

    def test_details_as_dict_has_all_keys(self):
        _, details = score_one(
            _lv_system(), self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
        )
        d = details.as_dict()
        for key in ("fitness", "data_score", "rmse", "constraint_score",
                    "regularization_reward", "constraint_breakdown"):
            self.assertIn(key, d)


# ===========================================================================
# 14. ga — checkpoint
# ===========================================================================

class TestCheckpoint(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        vars_ = _lv_variables()
        terms = generate_terms(vars_, 2)
        pop = [_lv_system(), random_system(vars_, terms)]
        scores = np.array([0.8, 0.3])
        details = ScoreDetails(
            fitness=0.8, data_score=0.75, rmse=0.05,
            constraint_score=0.9, regularization_reward=0.6,
            constraint_breakdown=[0.9],
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_checkpoint(path, gen=3, pop=pop, scores=scores,
                            best_sys=_lv_system(), best_det=details)
            cp = load_checkpoint(path)
            self.assertEqual(cp["generation"], 3)
            self.assertAlmostEqual(cp["best_fitness"], 0.8)
            self.assertEqual(len(cp["population"]), 2)
        finally:
            os.unlink(path)

    def test_checkpoint_is_valid_json(self):
        details = ScoreDetails(
            fitness=0.5, data_score=0.4, rmse=0.1,
            constraint_score=0.6, regularization_reward=0.3,
            constraint_breakdown=[],
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_checkpoint(path, gen=0, pop=[_lv_system()],
                            scores=np.array([0.5]),
                            best_sys=_lv_system(), best_det=details)
            with open(path) as f:
                data = json.load(f)
            self.assertIn("population", data)
        finally:
            os.unlink(path)


# ===========================================================================
# 15. ga — adaptive constraint weights
# ===========================================================================

class TestAdaptConstraintWeights(unittest.TestCase):
    def _make_details(self, breakdown):
        return ScoreDetails(
            fitness=0.5, data_score=0.5, rmse=0.1,
            constraint_score=0.5, regularization_reward=0.3,
            constraint_breakdown=breakdown,
        )

    def test_no_change_on_off_generation(self):
        c = Constraint(subject="value", relation="gt", variable="H",
                       target=0.0, weight=1.0)
        details = [self._make_details([0.1]) for _ in range(5)]
        changed = adapt_constraint_weights([c], details, generation=1, adapt_every=10)
        self.assertFalse(changed)

    def test_weight_decreases_when_easily_satisfied(self):
        c = Constraint(subject="value", relation="gt", variable="H",
                       target=0.0, weight=1.0)
        details = [self._make_details([1.0]) for _ in range(10)]
        adapt_constraint_weights([c], details, generation=10, adapt_every=10)
        self.assertLess(c.weight, 1.0)

    def test_weight_increases_when_hard_to_satisfy(self):
        c = Constraint(subject="value", relation="gt", variable="H",
                       target=0.0, weight=1.0)
        details = [self._make_details([0.1]) for _ in range(10)]
        adapt_constraint_weights([c], details, generation=10, adapt_every=10)
        self.assertGreater(c.weight, 1.0)

    def test_weight_stays_within_bounds(self):
        c_max = Constraint(subject="value", relation="gt", variable="H",
                           target=0.0, weight=5.0)
        details = [self._make_details([0.0]) for _ in range(10)]
        adapt_constraint_weights([c_max], details, generation=10, adapt_every=10)
        self.assertLessEqual(c_max.weight, 5.0)

        c_min = Constraint(subject="value", relation="gt", variable="H",
                           target=0.0, weight=0.1)
        details2 = [self._make_details([1.0]) for _ in range(10)]
        adapt_constraint_weights([c_min], details2, generation=10, adapt_every=10)
        self.assertGreaterEqual(c_min.weight, 0.1)


class TestAdaptWeightsDisabledByDefault(unittest.TestCase):
    """Adaptive re-weighting must be opt-in.

    A declared weighting_strategy is a deliberate weight assignment; leaving
    adaptation on by default silently decayed easily-satisfied constraints
    (e.g. equi_weighted weights drifting from 1.0 to 0.9**k). The GA gate keys
    solely off GaConfig.adapt_weights_enabled, so that flag must default False
    in both the dataclass and load_setup, and still honor an explicit opt-in.
    """

    def test_dataclass_default_is_false(self):
        self.assertFalse(GaConfig().adapt_weights_enabled)

    def _write_setup(self, extra):
        body = {
            "mode": "constraint_only",
            "variables": [{"name": "N", "description": "population"}],
        }
        body.update(extra)
        fd, path = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        with open(path, "w") as f:
            _yaml.safe_dump(body, f)
        return path

    def test_load_setup_defaults_to_false(self):
        path = self._write_setup({})
        try:
            ga_cfg = load_setup(path)[4]
            self.assertFalse(ga_cfg.adapt_weights_enabled)
        finally:
            os.remove(path)

    def test_load_setup_honors_explicit_opt_in(self):
        path = self._write_setup({"adapt_weights_enabled": True})
        try:
            ga_cfg = load_setup(path)[4]
            self.assertTrue(ga_cfg.adapt_weights_enabled)
        finally:
            os.remove(path)


# ===========================================================================
# 16. main — normalization and denormalization
# ===========================================================================

class TestNormalization(unittest.TestCase):
    def test_normalize_scales_to_unit_max(self):
        obs_y = np.array([[0.0, 2.0, 4.0], [0.0, 1.0, 3.0]])
        normed, scales = normalize_data(obs_y, ["H", "P"])
        self.assertAlmostEqual(scales[0], 4.0)
        self.assertAlmostEqual(scales[1], 3.0)
        self.assertAlmostEqual(normed[0].max(), 1.0)
        self.assertAlmostEqual(normed[1].max(), 1.0)

    def test_degenerate_variable_raises(self):
        # Variable with no signal (max|y|=0) must raise rather than be
        # silently rescaled to 1.0 — a degenerate input is a real error.
        obs_y = np.array([[0.0, 0.0], [1.0, 2.0]])
        with self.assertRaises(ValueError) as cm:
            normalize_data(obs_y, ["H", "P"])
        self.assertIn("H", str(cm.exception))

    def test_signed_data_normalizes_to_abs_max(self):
        # Oscillating data in [-1, 1] used to be impossible to normalize
        # (max-based scheme set scale=1.0 silently). abs-max handles it.
        obs_y = np.array([[1.0, 0.0, -1.0, 0.0], [0.0, 0.5, 0.0, -0.5]])
        normed, scales = normalize_data(obs_y, ["x", "v"])
        self.assertAlmostEqual(scales[0], 1.0)
        self.assertAlmostEqual(scales[1], 0.5)
        self.assertLessEqual(float(np.max(np.abs(normed))), 1.0 + 1e-12)

    def test_none_mode_passes_through(self):
        obs_y = np.array([[1.0, 2.0], [3.0, 4.0]])
        normed, scales = normalize_data(obs_y, ["x", "y"], mode="none")
        np.testing.assert_array_equal(normed, obs_y)
        np.testing.assert_array_equal(scales, np.ones(2))

    def test_denormalize_recovers_coefficients(self):
        scales = np.array([2.0, 3.0])
        normed_sys = {"dH/dt": {"H": 1.0}, "dP/dt": {"P": -0.5}}
        denom = denormalize_system(normed_sys, ["H", "P"], scales)
        # "H" in dH/dt: factor = s_H/s_H = 1 → coeff / 1 = 1.0
        self.assertAlmostEqual(denom["dH/dt"]["H"], 1.0)
        # "P" in dP/dt: factor = s_P/s_P = 1 → -0.5
        self.assertAlmostEqual(denom["dP/dt"]["P"], -0.5)

    def test_normalize_denormalize_roundtrip(self):
        obs_y = np.array([[1.0, 2.0, 4.0], [0.5, 1.0, 3.0]])
        normed, scales = normalize_data(obs_y, ["H", "P"])
        # Re-scale manually
        recovered = normed * scales[:, np.newaxis]
        np.testing.assert_allclose(recovered, obs_y, rtol=1e-10)


# ===========================================================================
# 17. main — seed coefficient fitting
# ===========================================================================

class TestFitSeedCoefficients(unittest.TestCase):
    def test_signs_match_true_lv(self):
        t, obs_y = _lv_trajectory(t_end=30.0, n_pts=500)
        seed_terms = {
            "dH/dt": ["H", "H*P"],
            "dP/dt": ["P", "H*P"],
        }
        fitted = fit_seed_coefficients(seed_terms, ["H", "P"], t, obs_y)
        # True signs: dH/dt: +H, -H*P; dP/dt: -P, +H*P
        self.assertGreater(fitted["dH/dt"]["H"], 0)
        self.assertLess(fitted["dH/dt"]["H*P"], 0)
        self.assertLess(fitted["dP/dt"]["P"], 0)
        self.assertGreater(fitted["dP/dt"]["H*P"], 0)

    def test_empty_seed_returns_empty(self):
        t, obs_y = _lv_trajectory()
        fitted = fit_seed_coefficients({"dH/dt": [], "dP/dt": []}, ["H", "P"], t, obs_y)
        self.assertEqual(fitted["dH/dt"], {})
        self.assertEqual(fitted["dP/dt"], {})

    def test_numerical_derivatives_correct_shape(self):
        t, obs_y = _lv_trajectory(n_pts=100)
        dy = _numerical_derivatives(t, obs_y)
        self.assertEqual(dy.shape, obs_y.shape)


# ===========================================================================
# 18. equations — ratio constraints
# ===========================================================================

class TestRatioConstraints(unittest.TestCase):
    def test_ratio_increases_with_bounded(self):
        t, y = _lv_trajectory()
        c = Constraint(
            subject="ratio", relation="increases_with",
            numerator="rate:H", denominator="H",
            target="H",
        )
        score = evaluate_all_constraints(_lv_system(), _lv_variables(), [c], t, y)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_ratio_decreases_with_bounded(self):
        t, y = _lv_trajectory()
        c = Constraint(
            subject="ratio", relation="decreases_with",
            numerator="rate:P", denominator="P",
            target="H",
        )
        score = evaluate_all_constraints(_lv_system(), _lv_variables(), [c], t, y)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


# ===========================================================================
# 19. equations — sensitivity helper
# ===========================================================================

class TestSensitivity(unittest.TestCase):
    def test_sensitivity_up_for_positive_coupling(self):
        # dH/dt = H*P — rate increases with P
        sys = {"dH/dt": {"H*P": 1.0}, "dP/dt": {}}
        compiled = compile_system(sys, ["H", "P"])
        y = np.array([[1.0, 1.0, 1.0], [0.5, 1.0, 2.0]])
        states = _build_test_states(["H", "P"], y, {})
        score = _sensitivity(compiled, ["H", "P"], states, "H", "P", "up")
        self.assertGreater(score, 0.5)

    def test_sensitivity_down_for_negative_coupling(self):
        # dH/dt = -H*P — rate decreases with P
        sys = {"dH/dt": {"H*P": -1.0}, "dP/dt": {}}
        compiled = compile_system(sys, ["H", "P"])
        y = np.array([[1.0, 1.0, 1.0], [0.5, 1.0, 2.0]])
        states = _build_test_states(["H", "P"], y, {})
        score = _sensitivity(compiled, ["H", "P"], states, "H", "P", "down")
        self.assertGreater(score, 0.5)


# ===========================================================================
# 20. Fix 1 — strict-inequality evaluators
# ===========================================================================

class TestStrictInequalityEvaluators(unittest.TestCase):
    """Strict `lt`/`gt` must fail when value == target; `_or_eq` must pass."""

    def setUp(self):
        self.vars = ["H", "L"]
        # System with dL/dt = 0 (degenerate predator equation)
        self.degenerate = {"dH/dt": {"H*L": -1.0}, "dL/dt": {}}
        # System with genuinely negative dL/dt at H=0
        self.negative_rate = {"dH/dt": {"H": 1.0, "H*L": -0.5},
                               "dL/dt": {"L": -0.5, "H*L": 0.3}}

    def _make_rate_constraint(self, relation, variable, target, when=None):
        return Constraint(subject="rate", relation=relation,
                          variable=variable, target=target,
                          when=when or {})

    def _make_value_constraint(self, relation, variable, target):
        return Constraint(subject="value", relation=relation,
                          variable=variable, target=target)

    def test_rate_lt_zero_fails_for_zero_rate(self):
        # dL/dt = 0 at H=0 must NOT satisfy strict `< 0`
        t = np.linspace(0, 1, 50)
        y = np.ones((2, 50))  # H=1, L=1 throughout (trajectory doesn't matter for when-constrained)
        c = self._make_rate_constraint("lt", "L", 0, when={"H": 0})
        score = evaluate_all_constraints(self.degenerate, self.vars, [c], t, y)
        self.assertAlmostEqual(score, 0.0, places=5,
            msg="dL/dt=0 must score 0 for rate lt 0")

    def test_rate_lt_zero_passes_for_negative_rate(self):
        # A genuinely negative rate at H=0 must pass
        t = np.linspace(0, 1, 50)
        y = np.ones((2, 50))
        c = self._make_rate_constraint("lt", "L", 0, when={"H": 0})
        score = evaluate_all_constraints(self.negative_rate, self.vars, [c], t, y)
        self.assertGreater(score, 0.0,
            msg="Genuinely negative dL/dt must score > 0 for rate lt 0")

    def test_rate_gt_zero_fails_for_zero_rate(self):
        t = np.linspace(0, 1, 50)
        y = np.ones((2, 50))
        c = self._make_rate_constraint("gt", "L", 0)
        score = evaluate_all_constraints(self.degenerate, self.vars, [c], t, y)
        self.assertAlmostEqual(score, 0.0, places=5,
            msg="dL/dt=0 must score 0 for rate gt 0")

    def test_rate_lt_or_eq_passes_for_zero_rate(self):
        # Non-strict: exactly 0 must pass `lt_or_eq 0`
        t = np.linspace(0, 1, 50)
        y = np.ones((2, 50))
        c = self._make_rate_constraint("lt_or_eq", "L", 0)
        score = evaluate_all_constraints(self.degenerate, self.vars, [c], t, y)
        self.assertAlmostEqual(score, 1.0, places=5,
            msg="dL/dt=0 must score 1 for rate lt_or_eq 0")

    def test_value_gt_zero_fails_for_zero_value(self):
        t = np.linspace(0, 1, 5)
        y = np.zeros((2, 5))  # both variables at 0
        c = self._make_value_constraint("gt", "H", 0)
        score = evaluate_all_constraints(self.degenerate, self.vars, [c], t, y)
        self.assertAlmostEqual(score, 0.0, places=5,
            msg="H=0 must score 0 for value gt 0")

    def test_value_lt_zero_fails_for_zero_value(self):
        t = np.linspace(0, 1, 5)
        y = np.zeros((2, 5))
        c = self._make_value_constraint("lt", "H", 0)
        score = evaluate_all_constraints(self.degenerate, self.vars, [c], t, y)
        self.assertAlmostEqual(score, 0.0, places=5,
            msg="H=0 must score 0 for value lt 0")


# ===========================================================================
# 21. Fix 2 — zero-equation structural guard
# ===========================================================================

class TestZeroEquationGuard(unittest.TestCase):
    """Any system with an identically-zero equation gets reg_reward = 0."""

    def test_zero_predator_equation_gets_zero_reward(self):
        # dL/dt = 0 (no active terms) — the session_13 degenerate case
        degenerate = {"dH/dt": {"H*L": -1.4383}, "dL/dt": {}}
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r = compute_reward(degenerate, ["H", "L"], cfg)
        self.assertAlmostEqual(r, 0.0, places=5,
            msg="Zero predator equation must yield reward 0")

    def test_zero_prey_equation_gets_zero_reward(self):
        degenerate = {"dH/dt": {}, "dL/dt": {"H*L": 0.5, "L": -0.3}}
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r = compute_reward(degenerate, ["H", "L"], cfg)
        self.assertAlmostEqual(r, 0.0, places=5,
            msg="Zero prey equation must yield reward 0")

    def test_nonzero_both_equations_gets_positive_reward(self):
        # Classical LV — both equations have active terms
        lv = {"dH/dt": {"H": 1.0, "H*L": -0.5},
              "dL/dt": {"H*L": 0.3, "L": -0.8}}
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r = compute_reward(lv, ["H", "L"], cfg)
        self.assertGreater(r, 0.0,
            msg="Full LV system must get positive reward")

    def test_degenerate_loses_to_full_lv_in_fitness(self):
        # Verify the fix actually inverts the fitness ordering from session_13
        degenerate = {"dH/dt": {"H*L": -1.4383}, "dL/dt": {}}
        lv = {"dH/dt": {"H": 1.0, "H*L": -0.5},
              "dL/dt": {"H*L": 0.3, "L": -0.8}}
        cfg = RegularizationConfig(kind="l0", couple_to_data=False)
        r_deg = compute_reward(degenerate, ["H", "L"], cfg)
        r_lv = compute_reward(lv, ["H", "L"], cfg)
        self.assertGreater(r_lv, r_deg,
            msg="Full LV system must beat degenerate dL/dt=0 on reward")


# ===========================================================================
# 22. Fix 3 — constraint_only linear sparsity gate
# ===========================================================================

class TestConstraintOnlyLinearGate(unittest.TestCase):
    """In constraint_only mode, reward scales linearly with constraint_score."""

    def _lv(self):
        return {"dH/dt": {"H": 1.0, "H*L": -0.5},
                "dL/dt": {"H*L": 0.3, "L": -0.8}}

    def test_zero_constraint_score_gives_zero_reward(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=True)
        r = compute_reward(self._lv(), ["H", "L"], cfg,
                           data_score=None, constraint_score=0.0)
        self.assertAlmostEqual(r, 0.0, places=5)

    def test_full_constraint_score_gives_base_reward(self):
        cfg_coupled = RegularizationConfig(kind="l0", couple_to_data=True)
        cfg_free = RegularizationConfig(kind="l0", couple_to_data=False)
        r_full = compute_reward(self._lv(), ["H", "L"], cfg_coupled,
                                data_score=None, constraint_score=1.0)
        r_uncoupled = compute_reward(self._lv(), ["H", "L"], cfg_free)
        # With constr=1.0, gate=1.0 → same as uncoupled base reward
        self.assertAlmostEqual(r_full, r_uncoupled, places=5)

    def test_half_constraint_score_halves_reward(self):
        cfg = RegularizationConfig(kind="l0", couple_to_data=True)
        r_half = compute_reward(self._lv(), ["H", "L"], cfg,
                                data_score=None, constraint_score=0.5)
        r_full = compute_reward(self._lv(), ["H", "L"], cfg,
                                data_score=None, constraint_score=1.0)
        self.assertAlmostEqual(r_half, r_full * 0.5, places=5)

    def test_data_anchored_mode_unchanged(self):
        # data_anchored gating must be unaffected by the constraint_only change
        cfg = RegularizationConfig(kind="l0", couple_to_data=True, data_floor=0.5)
        r_low = compute_reward(self._lv(), ["H", "L"], cfg, data_score=0.1)
        r_high = compute_reward(self._lv(), ["H", "L"], cfg, data_score=1.0)
        self.assertGreater(r_high, r_low)
        r_zero = compute_reward(self._lv(), ["H", "L"], cfg, data_score=0.0)
        self.assertAlmostEqual(r_zero, 0.0, places=5)

    def test_min_constraint_score_does_not_double_gate(self):
        # Regression: in constraint_only mode the min_constraint_score ramp must
        # not compound with the final constraint_score multiply. Below the
        # threshold the old code gave reward ∝ constraint_score²; reward must
        # stay linear in constraint_score regardless of min_constraint_score.
        cfg = RegularizationConfig(kind="l0", couple_to_data=True)
        cs = 0.4  # below the threshold, where the old ramp would double-count
        r_ramp = compute_reward(self._lv(), ["H", "L"], cfg,
                                data_score=None, constraint_score=cs,
                                min_constraint_score=0.8)
        r_no_ramp = compute_reward(self._lv(), ["H", "L"], cfg,
                                   data_score=None, constraint_score=cs,
                                   min_constraint_score=0.0)
        self.assertAlmostEqual(r_ramp, r_no_ramp, places=6)

    def test_data_anchored_constraint_ramp_still_applies(self):
        # In data_anchored mode the constraint ramp is the ONLY constraint gate
        # (the final multiply is by data_score), so it must still fire: a
        # below-threshold constraint_score reduces the reward.
        cfg = RegularizationConfig(kind="l0", couple_to_data=True, data_floor=0.5)
        r_low_cs = compute_reward(self._lv(), ["H", "L"], cfg, data_score=1.0,
                                  constraint_score=0.4, min_constraint_score=0.8)
        r_high_cs = compute_reward(self._lv(), ["H", "L"], cfg, data_score=1.0,
                                   constraint_score=1.0, min_constraint_score=0.8)
        self.assertLess(r_low_cs, r_high_cs)


# ===========================================================================
# 23. Fix 4 — initial_constraint_weights in results.json
# ===========================================================================

class TestInitialConstraintWeightsInResults(unittest.TestCase):
    """save_results must write both initial and post-adaptation effective weights."""

    def _make_constraint(self, cid):
        return Constraint(subject="value", relation="gt",
                          variable="H", target=0, id=cid, weight=1.0)

    def test_initial_weights_written_when_provided(self):
        constraints = [self._make_constraint("C1"), self._make_constraint("C2")]
        initial = {"C1": 1.0, "C2": 1.0}
        # Simulate adaptation mutating weights
        constraints[0].weight = 2.5
        constraints[1].weight = 0.4

        sys = {"dH/dt": {"H": 1.0}, "dL/dt": {"L": -0.5}}
        det = {
            "fitness": 0.8, "data_score": 0.0, "rmse": float("inf"),
            "constraint_score": 0.9, "regularization_reward": 0.3,
            "constraint_breakdown": [1.0, 0.8],
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_results(sys, det, ["H", "L"], path,
                         constraints=constraints, mode="constraint_only",
                         initial_constraint_weights=initial)
            with open(path) as f:
                out = json.load(f)
            self.assertIn("initial_constraint_weights", out)
            self.assertAlmostEqual(out["initial_constraint_weights"]["C1"], 1.0)
            self.assertAlmostEqual(out["initial_constraint_weights"]["C2"], 1.0)
            # Effective (post-adaptation) weights should differ
            self.assertAlmostEqual(out["constraint_weights"]["C1"]["weight"], 2.5)
        finally:
            os.unlink(path)

    def test_initial_weights_absent_when_not_provided(self):
        constraints = [self._make_constraint("C1")]
        sys = {"dH/dt": {"H": 1.0}, "dL/dt": {}}
        det = {
            "fitness": 0.5, "data_score": 0.0, "rmse": float("inf"),
            "constraint_score": 0.5, "regularization_reward": 0.2,
            "constraint_breakdown": [0.5],
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_results(sys, det, ["H", "L"], path,
                         constraints=constraints, mode="constraint_only")
            with open(path) as f:
                out = json.load(f)
            self.assertNotIn("initial_constraint_weights", out)
        finally:
            os.unlink(path)


# ===========================================================================
# 24. Family-aware problem metadata and seed-aware scoring
# ===========================================================================

class TestProblemFamilyParsing(unittest.TestCase):
    def _write_problem(self, data):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            return f.name

    def test_old_problem_loads_implicit_default_family(self):
        path = self._write_problem({
            "ode_variables": ["H", "P"],
            "constraints": [],
            "seeds": [{"dH/dt": ["H"], "dP/dt": ["P"]}],
        })
        try:
            spec = load_problem_spec(path)
            self.assertEqual(len(spec.model_families), 1)
            self.assertEqual(spec.model_families[0].id, "default")
            self.assertEqual(spec.model_families[0].seed_indices, [0])
            self.assertEqual(spec.seed_metadata, [])
        finally:
            os.unlink(path)

    def test_poly_max_degree_absent_defaults_to_none(self):
        path = self._write_problem({
            "ode_variables": ["N"],
            "constraints": [],
            "seeds": [{"dN/dt": ["N"]}],
        })
        try:
            spec = load_problem_spec(path)
            self.assertIsNone(spec.poly_max_degree)
        finally:
            os.unlink(path)

    def test_poly_max_degree_parsed_when_present(self):
        path = self._write_problem({
            "ode_variables": ["N"],
            "poly_max_degree": 3,
            "constraints": [],
            "seeds": [{"dN/dt": ["N", "N^2", "N^3"]}],
        })
        try:
            spec = load_problem_spec(path)
            self.assertEqual(spec.poly_max_degree, 3)
        finally:
            os.unlink(path)

    def test_poly_max_degree_invalid_raises(self):
        for bad in (0, -1, 2.5, "3", True):
            path = self._write_problem({
                "ode_variables": ["N"],
                "poly_max_degree": bad,
                "constraints": [],
                "seeds": [{"dN/dt": ["N"]}],
            })
            try:
                with self.assertRaises(ValueError):
                    load_problem_spec(path)
            finally:
                os.unlink(path)

    def test_new_family_constraint_and_seed_metadata_parse(self):
        path = self._write_problem({
            "ode_variables": ["H", "P"],
            "constraints": [
                {
                    "id": "C1",
                    "subject": "value",
                    "relation": "gt",
                    "variable": "H",
                    "target": 0,
                    "hardness": "hard",
                },
                {
                    "id": "C2",
                    "subject": "rate",
                    "relation": "decreases_with",
                    "variable": "H",
                    "target": "P",
                },
            ],
            "seeds": [
                {"dH/dt": ["H", "P*H"], "dP/dt": ["P", "P*H"]},
                {"dH/dt": ["H"], "dP/dt": ["P"]},
            ],
            "model_families": [
                {
                    "id": "lv",
                    "description": "classical interaction",
                    "seed_indices": [0],
                }
            ],
            "seed_metadata": [
                {
                    "family_id": "lv",
                    "core_terms": {
                        "dH/dt": ["P*H"],
                        "dP/dt": ["P*H"],
                    },
                }
            ],
        })
        try:
            spec = load_problem_spec(path)
            self.assertEqual(spec.constraints[0].hardness, "hard")
            self.assertEqual(spec.constraints[1].hardness, "soft")
            self.assertEqual(spec.model_families[0].seed_indices, [0])
            self.assertEqual(spec.seed_metadata[0].core_terms["dH/dt"], ["H*P"])
        finally:
            os.unlink(path)


class TestFamilyAwareScoring(unittest.TestCase):
    def setUp(self):
        self.t, self.obs_y = _lv_trajectory()
        self.vars = _lv_variables()
        self.terms = generate_terms(self.vars, 2)
        self.reg = RegularizationConfig(kind="l0", couple_to_data=False)

    def test_hard_constraint_failure_caps_fitness(self):
        impossible = Constraint(
            subject="value",
            relation="gt",
            variable="H",
            target=1e9,
            hardness="hard",
        )
        fit, details = score_one(
            _lv_system(), self.vars, self.terms, [impossible],
            self.t, self.obs_y,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
        )
        self.assertAlmostEqual(fit, 0.0)
        self.assertFalse(details.hard_pass)
        self.assertLess(details.hard_constraint_score, 0.8)

    def test_regularization_reward_smooth_below_threshold(self):
        """Default gate: reward ramps from 0 at constraint_score=0 to full
        at the threshold, then constraint_score multiplies further. So just
        below the threshold the reward is small but nonzero — the GA has a
        gradient to climb. Zero only at constraint_score=0."""
        cfg = RegularizationConfig(kind="l0", couple_to_data=True)
        zero = compute_reward(
            _lv_system(), _lv_variables(), cfg,
            data_score=None, constraint_score=0.0,
            min_constraint_score=0.8,
        )
        below = compute_reward(
            _lv_system(), _lv_variables(), cfg,
            data_score=None, constraint_score=0.79,
            min_constraint_score=0.8,
        )
        above = compute_reward(
            _lv_system(), _lv_variables(), cfg,
            data_score=None, constraint_score=0.9,
            min_constraint_score=0.8,
        )
        self.assertAlmostEqual(zero, 0.0)
        self.assertGreater(below, 0.0)
        self.assertGreater(above, below)

    def test_regularization_reward_hard_gate_legacy(self):
        """Setting gate_shape='hard' restores the prior cliff behavior."""
        cfg = RegularizationConfig(kind="l0", couple_to_data=True,
                                   gate_shape="hard")
        below = compute_reward(
            _lv_system(), _lv_variables(), cfg,
            data_score=None, constraint_score=0.79,
            min_constraint_score=0.8,
        )
        above = compute_reward(
            _lv_system(), _lv_variables(), cfg,
            data_score=None, constraint_score=0.9,
            min_constraint_score=0.8,
        )
        self.assertAlmostEqual(below, 0.0)
        self.assertGreater(above, 0.0)

    def test_dropping_core_terms_applies_penalty_without_constraint_gain(self):
        candidate = {"dH/dt": {"H": 1.0}, "dP/dt": {"P": -0.8}}
        fit, details = score_one(
            candidate, self.vars, self.terms, [],
            self.t, self.obs_y,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
            seed_core_terms={"dH/dt": ["H*P"]},
            seed_constraint_score=1.0,
            constraint_improvement_to_drop_core=0.05,
        )
        self.assertGreater(details.core_penalty, 0.0)
        self.assertIn("dH/dt:H*P", details.dropped_core_terms)
        self.assertAlmostEqual(fit, details.fitness)

    def test_core_drop_penalty_waived_with_constraint_gain(self):
        """When constraint_score clears the improvement threshold, the
        penalty drops to the small residual (0.01/term capped at 0.05) —
        a soft signal that keeps gentle pressure on protected terms even
        when the candidate has otherwise improved."""
        candidate = {"dH/dt": {"H": 1.0}, "dP/dt": {"P": -0.8}}
        _, details = score_one(
            candidate, self.vars, self.terms, [],
            np.linspace(0, 1, 20), None,
            w_constr=0.4, w_data=0.5, w_reg=0.1,
            reg_cfg=self.reg,
            mode="constraint_only",
            y0=np.array([1.0, 1.0]),
            seed_core_terms={"dH/dt": ["H*P"]},
            seed_constraint_score=0.0,
            constraint_improvement_to_drop_core=0.05,
        )
        self.assertLessEqual(details.core_penalty, 0.05)


# ---------------------------------------------------------------------------
# Fix 2 — Core penalty floor at 0.5
# ---------------------------------------------------------------------------

class TestFix2CorePenaltyFloor(unittest.TestCase):
    """_core_drop_penalty: floor reference at 0.5, raised cap/rate."""

    def test_floor_prevents_trivial_waiver_near_zero_seed(self):
        # seed=0.0, evolved=0.49: without floor, 0.49 >= 0.05 → waived
        # with floor (reference=0.5), 0.49 < 0.55 → penalty applied
        p = _core_drop_penalty(["a"], 0.49, 0.0, 0.05)
        self.assertGreater(p, 0.0)

    def test_floor_still_waives_when_genuinely_improved(self):
        # seed=0.0, evolved=0.99: 0.99 >= 0.55 → residual soft signal only
        # (0.01 per term, capped at 0.05).
        p = _core_drop_penalty(["a"], 0.99, 0.0, 0.05)
        self.assertLessEqual(p, 0.05)
        self.assertLess(p, _core_drop_penalty(["a"], 0.4, 0.0, 0.05))

    def test_floor_boundary_not_waived(self):
        # evolved=0.54 < floor+threshold=0.55 → penalty
        p = _core_drop_penalty(["a", "b"], 0.54, 0.0, 0.05)
        self.assertGreater(p, 0.0)

    def test_cap_at_020(self):
        # 6 terms × 0.04 = 0.24, capped at 0.20
        p = _core_drop_penalty(["a"] * 6, 0.49, 0.0, 0.05)
        self.assertAlmostEqual(p, 0.20)

    def test_rate_four_percent_per_term(self):
        # 3 terms × 0.04 = 0.12 < 0.20 cap
        p = _core_drop_penalty(["a", "b", "c"], 0.49, 0.0, 0.05)
        self.assertAlmostEqual(p, 0.12)

    def test_no_penalty_for_empty_terms(self):
        p = _core_drop_penalty([], 0.0, 0.0, 0.05)
        self.assertAlmostEqual(p, 0.0)

    def test_high_seed_score_respected_when_above_floor(self):
        # seed=0.7, evolved=0.74: 0.74 < 0.7+0.05=0.75 → penalty
        p = _core_drop_penalty(["a"], 0.74, 0.7, 0.05)
        self.assertGreater(p, 0.0)

    def test_high_seed_score_waived_when_improved(self):
        # seed=0.7, evolved=0.76: 0.76 >= 0.75 → residual soft penalty only.
        p = _core_drop_penalty(["a"], 0.76, 0.7, 0.05)
        self.assertLessEqual(p, 0.05)
        self.assertLess(p, _core_drop_penalty(["a"], 0.6, 0.7, 0.05))


# ---------------------------------------------------------------------------
# Fix 3 — generate_terms exclude parameter
# ---------------------------------------------------------------------------

class TestFix3GenerateTermsExclude(unittest.TestCase):
    """generate_terms: exclude drops named terms from output."""

    def test_exclude_constant_term(self):
        terms = generate_terms(["x"], 1, exclude=["1"])
        self.assertNotIn("1", terms)
        self.assertIn("x", terms)

    def test_exclude_multiple_terms(self):
        terms = generate_terms(["x", "y"], 2, exclude=["1", "x^2"])
        self.assertNotIn("1", terms)
        self.assertNotIn("x^2", terms)
        self.assertIn("x*y", terms)
        self.assertIn("y^2", terms)

    def test_exclude_empty_is_identity(self):
        self.assertEqual(
            generate_terms(["x", "y"], 2, exclude=[]),
            generate_terms(["x", "y"], 2),
        )

    def test_exclude_nonexistent_term_is_harmless(self):
        # Excluding a term that wouldn't be generated anyway should be a no-op
        self.assertEqual(
            generate_terms(["x"], 1, exclude=["z^3"]),
            generate_terms(["x"], 1),
        )

    def test_exclude_all_terms_gives_empty(self):
        terms = generate_terms(["x"], 1, exclude=["1", "x"])
        self.assertEqual(terms, [])


# ---------------------------------------------------------------------------
# Fix 4 — Per-equation term filtering in the GA
# ---------------------------------------------------------------------------

class TestFix4PerEqTerms(unittest.TestCase):
    """random_system and mutate respect per_eq_terms; equation_term_exclude round-trips."""

    def test_random_system_respects_per_eq_terms(self):
        per_eq_terms = {"dX/dt": ["X", "Y"], "dY/dt": ["Y"]}
        all_terms = ["X", "Y"]
        for _ in range(50):
            sys = random_system(["X", "Y"], all_terms,
                                density=1.0, per_eq_terms=per_eq_terms)
            for term in sys.get("dY/dt", {}):
                self.assertNotIn("X", term,
                    f"forbidden term '{term}' appeared in dY/dt")

    def test_mutate_respects_per_eq_terms(self):
        per_eq_terms = {"dX/dt": ["X", "Y"], "dY/dt": ["Y"]}
        all_terms = ["X", "Y"]
        base_sys = {"dX/dt": {"X": 1.0}, "dY/dt": {"Y": 1.0}}
        np.random.seed(42)
        for _ in range(200):
            mutated = mutate(base_sys, ["X", "Y"], all_terms,
                             rate=1.0, per_eq_terms=per_eq_terms)
            for term in mutated.get("dY/dt", {}):
                self.assertNotIn("X", term,
                    f"forbidden term '{term}' appeared in dY/dt after mutate")

    def test_per_eq_terms_none_does_not_crash(self):
        all_terms = ["X", "Y", "X*Y"]
        sys = random_system(["X", "Y"], all_terms, per_eq_terms=None)
        self.assertIn("dX/dt", sys)
        self.assertIn("dY/dt", sys)

    def test_equation_term_exclude_round_trip(self):
        spec_dict = {
            "ode_variables": ["R", "P"],
            "weighting_strategy": "equi_weighted",
            "constraints": [],
            "seeds": [{"dR/dt": ["R"], "dP/dt": ["P"]}],
            "equation_term_exclude": {"dP/dt": ["R", "R^2"]},
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(spec_dict, f)
            path = f.name
        try:
            spec = load_problem_spec(path)
            self.assertEqual(spec.equation_term_exclude, {"dP/dt": ["R", "R^2"]})
        finally:
            os.unlink(path)

    def test_equation_term_exclude_absent_defaults_to_empty(self):
        spec_dict = {
            "ode_variables": ["R", "P"],
            "weighting_strategy": "equi_weighted",
            "constraints": [],
            "seeds": [{"dR/dt": ["R"], "dP/dt": ["P"]}],
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(spec_dict, f)
            path = f.name
        try:
            spec = load_problem_spec(path)
            self.assertEqual(spec.equation_term_exclude, {})
        finally:
            os.unlink(path)


# ===========================================================================
# Robustness fixes — added in the David/Aradz review pass
# ===========================================================================


def _write_yaml(path, obj):
    with open(path, "w") as f:
        _yaml.safe_dump(obj, f)


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def _make_valid_session(d):
    """Build a minimal but consistent (setup, problem) pair for validation tests."""
    setup = {
        "mode": "constraint_only",
        "weighting_strategy": "equi_weighted",
        "variables": [{"name": "X"}, {"name": "Y"}],
        "poly_max_degree": 2,
        "simulation": {"t_start": 0.0, "t_end": 5.0, "n_points": 50,
                       "y0": [1.0, 1.0]},
    }
    problem = {
        "weighting_strategy": "equi_weighted",
        "ode_variables": ["X", "Y"],
        "constraints": [
            {"id": "C1", "subject": "value", "relation": "gt",
             "variable": "X", "target": 0},
        ],
        "seeds": [{"dX/dt": ["X", "X*Y"], "dY/dt": ["Y", "X*Y"]}],
    }
    sp = os.path.join(d, "setup.yaml")
    pp = os.path.join(d, "problem.json")
    _write_yaml(sp, setup)
    _write_json(pp, problem)
    return sp, pp, setup, problem


class TestPrepareDataY0Mapping(unittest.TestCase):
    """simulation.y0 must map to ode_variables by name, not by position."""

    def _build(self, d, ode_variables):
        setup = {
            "mode": "constraint_only",
            "variables": [{"name": "X"}, {"name": "Y"}, {"name": "Z"}],
            "poly_max_degree": 2,
            "simulation": {"t_start": 0.0, "t_end": 5.0, "n_points": 20,
                           "y0": [10.0, 20.0, 30.0]},
        }
        problem = {
            "weighting_strategy": "equi_weighted",
            "ode_variables": ode_variables,
            "constraints": [
                {"id": "C1", "subject": "value", "relation": "gt",
                 "variable": ode_variables[0], "target": 0},
            ],
            "seeds": [{f"d{v}/dt": [v] for v in ode_variables}],
        }
        sp = os.path.join(d, "setup.yaml")
        pp = os.path.join(d, "problem.json")
        _write_yaml(sp, setup)
        _write_json(pp, problem)
        return sp, pp

    def test_reordered_subset_maps_y0_by_name(self):
        # ode_variables reorders/subsets the setup variables; each modeled
        # variable's y0 must be looked up by name (X→10, Z→30), not by a
        # positional index into the setup-order y0 list.
        with tempfile.TemporaryDirectory() as d:
            sp, pp = self._build(d, ["Z", "X"])
            ctx = prepare_data(sp, pp, mode="constraint_only")
            y0_by_name = dict(zip(ctx["var_names"], list(ctx["y0"])))
            self.assertAlmostEqual(y0_by_name["X"], 10.0)
            self.assertAlmostEqual(y0_by_name["Z"], 30.0)
            self.assertNotIn("Y", y0_by_name)


class TestValidation(unittest.TestCase):
    """validate_session: boundary checks that previously failed deep in the GA."""

    def test_clean_session_validates(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, _, _ = _make_valid_session(d)
            validate_session(sp, pp)  # must not raise

    def test_csv_missing_variable_column_warns_and_proceeds(self):
        # A CSV that has some but not all variable columns is now valid: the
        # missing variables are treated as latent hidden states. Validation
        # should succeed (no raise) and emit a UserWarning naming the latent var.
        with tempfile.TemporaryDirectory() as d:
            sp, pp, setup, _ = _make_valid_session(d)
            setup["mode"] = "data_anchored"
            setup["data_file"] = os.path.join(d, "data.csv")
            setup["time_column"] = "t"
            _write_yaml(sp, setup)
            import pandas as pd
            pd.DataFrame({"t": np.linspace(0, 1, 30),
                          "X": np.linspace(1, 2, 30)}).to_csv(setup["data_file"],
                                                              index=False)
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                validate_session(sp, pp, setup["data_file"])
            messages = [str(w.message) for w in caught]
            self.assertTrue(any("Y" in m for m in messages),
                            f"Expected latent-variable warning mentioning 'Y'; got: {messages}")

    def test_csv_all_variable_columns_missing_raises(self):
        # If *none* of the declared variables appear in the CSV, that is still
        # an error — there are zero observed columns to score against.
        with tempfile.TemporaryDirectory() as d:
            sp, pp, setup, _ = _make_valid_session(d)
            setup["mode"] = "data_anchored"
            setup["data_file"] = os.path.join(d, "data.csv")
            setup["time_column"] = "t"
            _write_yaml(sp, setup)
            import pandas as pd
            pd.DataFrame({"t": np.linspace(0, 1, 30),
                          "Z": np.linspace(1, 2, 30)}).to_csv(setup["data_file"],
                                                              index=False)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp, setup["data_file"])
            self.assertIn("none", str(cm.exception).lower())

    def test_y0_length_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, setup, _ = _make_valid_session(d)
            setup["simulation"]["y0"] = [1.0]  # one element, two variables
            _write_yaml(sp, setup)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("y0", str(cm.exception))

    def test_bad_seed_term_raises(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, _, problem = _make_valid_session(d)
            problem["seeds"][0]["dX/dt"] = ["X", "Z"]  # Z is not declared
            _write_json(pp, problem)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("Z", str(cm.exception))

    def test_setup_poly_max_degree_bool_rejected(self):
        # isinstance(True, int) is True, so a boolean must be explicitly
        # rejected rather than silently treated as degree 1.
        with tempfile.TemporaryDirectory() as d:
            sp, pp, setup, _ = _make_valid_session(d)
            setup["poly_max_degree"] = True
            _write_yaml(sp, setup)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("poly_max_degree", str(cm.exception))

    def test_deprecated_constraint_families_raises(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, _, problem = _make_valid_session(d)
            problem["constraints"][0]["families"] = ["F1"]
            _write_json(pp, problem)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("families", str(cm.exception))
            self.assertIn("C1", str(cm.exception))

    def test_deprecated_family_constraint_ids_raises(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, _, problem = _make_valid_session(d)
            problem["model_families"] = [
                {"id": "F1", "seed_indices": [0], "constraint_ids": ["C1"]}
            ]
            _write_json(pp, problem)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("constraint_ids", str(cm.exception))

    def test_unknown_constraint_relation_raises(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, _, problem = _make_valid_session(d)
            problem["constraints"][0]["relation"] = "approaches_softly"
            _write_json(pp, problem)
            with self.assertRaises(ValidationError) as cm:
                validate_session(sp, pp)
            self.assertIn("approaches_softly", str(cm.exception))


class TestCheckpointLegacyKey(unittest.TestCase):
    """ga._restore_from_checkpoint must hard-fail on the legacy
    'best_sparsity_score' key rather than silently coerce it."""

    def test_legacy_sparsity_key_rejected(self):
        from ga import _restore_from_checkpoint
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "checkpoint.json")
            _write_json(path, {
                "population": [{"dx/dt": {"x": 1.0}}],
                "generation": 0,
                "best_system": {"dx/dt": {"x": 1.0}},
                "best_sparsity_score": 0.5,   # legacy
                "best_fitness": 0.0,
                "best_rmse": 0.0,
                "best_constraint_score": 0.0,
            })
            with self.assertRaises(ValueError) as cm:
                _restore_from_checkpoint(path)
            self.assertIn("best_sparsity_score", str(cm.exception))


class TestRobustPeakDetection(unittest.TestCase):
    """_count_local_maxima must ignore tiny noise spikes."""

    def test_clean_sine_counts_peaks(self):
        from equations import _count_local_maxima
        t = np.linspace(0, 10 * np.pi, 1000)
        self.assertEqual(_count_local_maxima(np.sin(t)), 5)

    def test_constant_has_zero_peaks(self):
        from equations import _count_local_maxima
        self.assertEqual(_count_local_maxima(np.ones(100)), 0)

    def test_noise_spikes_not_counted_as_peaks(self):
        from equations import _count_local_maxima
        # 2-cycle sine, range ≈ 2. Add 0.001-amplitude noise (well below
        # the 5% prominence threshold of the range).
        rng = np.random.default_rng(0)
        base = np.sin(np.linspace(0, 4 * np.pi, 400))
        noisy = base + 0.001 * rng.standard_normal(400)
        self.assertEqual(_count_local_maxima(noisy), 2)


class TestScaleAwareRegistry(unittest.TestCase):
    """_SCALE_AWARE is a mutable set; new evaluators can opt in."""

    def test_default_pairs_present(self):
        from equations import _SCALE_AWARE
        self.assertIn(("special", "sum_conserved"), _SCALE_AWARE)
        self.assertIn(("special", "sum_rate_conserved"), _SCALE_AWARE)

    def test_register_adds_to_set(self):
        from equations import _SCALE_AWARE, register_scale_aware
        try:
            register_scale_aware("rate", "_test_scale_aware")
            self.assertIn(("rate", "_test_scale_aware"), _SCALE_AWARE)
        finally:
            _SCALE_AWARE.discard(("rate", "_test_scale_aware"))


class TestTuningModule(unittest.TestCase):
    """tuning.from_setup: round-trip and reject unknown keys."""

    def test_defaults(self):
        import tuning
        t = tuning.Tuning()
        self.assertAlmostEqual(t.convergence_tail_fraction, 0.2)
        self.assertAlmostEqual(t.sensitivity_min_relative, 1e-3)

    def test_override_from_setup(self):
        import tuning
        cfg = {"tuning": {
            "convergence_tail_fraction": 0.1,
            "adaptive_weight_bounds": [0.05, 8.0],
        }}
        t = tuning.from_setup(cfg)
        self.assertAlmostEqual(t.convergence_tail_fraction, 0.1)
        self.assertAlmostEqual(t.adaptive_weight_min, 0.05)
        self.assertAlmostEqual(t.adaptive_weight_max, 8.0)

    def test_unknown_key_raises(self):
        import tuning
        with self.assertRaises(ValueError):
            tuning.from_setup({"tuning": {"nonsense_field": 1}})


class TestIntegrationStatus(unittest.TestCase):
    """integrate_system / compute_data_fit / simulate_system surface a
    machine-readable status instead of silently returning None."""

    def test_ok_status_for_stable_system(self):
        decay = {"dx/dt": {"x": -1.0}}
        t_eval = np.linspace(0, 5, 50)
        _, y, status = integrate_system(decay, ["x"], np.array([1.0]),
                                        (0, 5), t_eval)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(y)

    def test_diverged_status_for_explosive_system(self):
        boom = {"dx/dt": {"x^2": 1.0}}
        t_eval = np.linspace(0, 5, 50)
        _, y, status = integrate_system(boom, ["x"], np.array([1.0]),
                                        (0, 5), t_eval)
        self.assertIsNone(y)
        self.assertIn(status, ("diverged", "step_limit", "unsuccessful"))


class TestAdaptConstraintWeightsTermExemption(unittest.TestCase):
    """adapt_constraint_weights must not modify weights on subject='term' constraints."""

    def _make_constraints(self):
        from equations import Constraint
        term_c = Constraint(subject="term", relation="present",
                            variable="N", term="N^2", sign="positive",
                            weight=1.0, id="CT")
        rate_c = Constraint(subject="rate", relation="lt",
                            variable="N", target=0.0,
                            weight=1.0, id="CR")
        return [term_c, rate_c]

    def test_term_constraint_weight_unchanged_when_failing(self):
        constraints = self._make_constraints()
        # Simulate breakdowns where both constraints score 0 (always failing).
        breakdowns = [[0.0, 0.0]] * 20
        # Trigger adaptation on generation 10.
        adapt_constraint_weights(constraints, [None] * 20, generation=10)
        # Inject breakdowns manually since adapt reads from ScoreDetails.
        # Use the internal loop directly: call with generation divisible by adapt_every.
        from ga import adapt_constraint_weights as acw
        import types

        class FakeDetail:
            def __init__(self, bd):
                self.constraint_breakdown = bd

        details = [FakeDetail([0.0, 0.0]) for _ in range(20)]
        acw(constraints, details, generation=10, adapt_every=10)

        term_weight_after = constraints[0].weight
        rate_weight_after = constraints[1].weight
        self.assertEqual(term_weight_after, 1.0,
                         "term constraint weight must not be modified by adaptive weighting")
        self.assertGreater(rate_weight_after, 1.0,
                           "rate constraint weight should increase when failing")

    def test_term_constraint_weight_unchanged_when_passing(self):
        constraints = self._make_constraints()
        from ga import adapt_constraint_weights as acw
        import types

        class FakeDetail:
            def __init__(self, bd):
                self.constraint_breakdown = bd

        # Both constraints always passing (score 1.0).
        details = [FakeDetail([1.0, 1.0]) for _ in range(20)]
        acw(constraints, details, generation=10, adapt_every=10)

        self.assertEqual(constraints[0].weight, 1.0,
                         "term constraint weight must not decrease when passing")


class TestTermPresentRequiresPresence(unittest.TestCase):
    """c_term_present must score 0.0 on an absent term for every hardness.

    Regression for the exploit where a hard term-presence constraint scored
    1.0 with the term absent, letting sparsity drop a mandatory mechanism
    while the constraint reported satisfied.
    """

    def _score(self, system, hardness, term="1", variable="T", sign="positive"):
        from equations import c_term_present, Constraint
        c = Constraint(subject="term", relation="present", variable=variable,
                       term=term, sign=sign, hardness=hardness, id="CT")
        return c_term_present(None, system, ["M", "T", "R"], c, None, None)

    def test_hard_absent_term_is_a_miss(self):
        # dT/dt has no constant term; hard "1 positive" must score 0.0.
        system = {"dT/dt": {"T": -1.0, "R^2": 1.0}}
        self.assertEqual(self._score(system, "hard"), 0.0)

    def test_soft_absent_term_is_a_miss(self):
        system = {"dT/dt": {"T": -1.0}}
        self.assertEqual(self._score(system, "soft"), 0.0)

    def test_present_correct_sign_passes_for_both_hardness(self):
        system = {"dT/dt": {"1": 0.9, "T": -1.0}}
        self.assertEqual(self._score(system, "hard"), 1.0)
        self.assertEqual(self._score(system, "soft"), 1.0)

    def test_present_wrong_sign_is_a_miss(self):
        system = {"dT/dt": {"1": -0.9, "T": -1.0}}
        self.assertEqual(self._score(system, "hard"), 0.0)
        self.assertEqual(self._score(system, "soft"), 0.0)

    def test_nonzero_requires_presence(self):
        absent = {"dT/dt": {"T": -1.0}}
        present = {"dT/dt": {"1": -0.5}}
        self.assertEqual(self._score(absent, "hard", sign="nonzero"), 0.0)
        self.assertEqual(self._score(present, "hard", sign="nonzero"), 1.0)


class TestSafeIntegrateUsesLsoda(unittest.TestCase):
    """safe_integrate must use LSODA, not RK45.

    Root cause of a real multi-hour hang: fig_sensitivity perturbs each
    discovered coefficient by up to +-50% and integrates each variant: for
    an age-structured SIR system, several perturbations pushed the system
    into a regime RK45 (explicit, non-stiff) handles by shrinking its step
    size toward zero rather than erroring out — not a bug in that one
    problem's equations, but in using a non-stiff-aware method for
    arbitrary GA-discovered systems. LSODA auto-switches to an implicit
    stiff method when needed and resolved the same real cases in well
    under a second (confirmed live), with matching results on the
    non-stiff cases — this test guards the method choice from regressing,
    since the hang itself isn't practical to reproduce in a fast unit test.
    """

    def test_solve_ivp_is_called_with_lsoda(self):
        from unittest.mock import patch
        import report_baseline

        def fake_rhs(_t, _y):
            return [0.0]

        with patch("report_baseline.solve_ivp") as mock_solve_ivp:
            mock_solve_ivp.return_value.success = True
            mock_solve_ivp.return_value.y = np.zeros((1, 3))
            report_baseline.safe_integrate(fake_rhs, (0.0, 1.0), [0.0], np.linspace(0, 1, 3))

        self.assertEqual(mock_solve_ivp.call_args.kwargs["method"], "LSODA")


class TestSignatureExtendedIntegration(unittest.TestCase):
    """check_signature convergence-to-zero with slow-decaying system.

    A system that doesn't reach zero by t=50 but does by t=500 should
    pass the → 0 signature when an extended trajectory is used.
    """

    def test_slow_decay_passes_with_extended_t(self):
        sys.path.insert(0, os.path.abspath(
            os.path.join(os.path.dirname(__file__),
                         "..", "skills", "meda", "scripts")))
        from report_baseline import check_signature
        # x decays with rate 0.05 — at t=50 it's at exp(-2.5) ≈ 0.082 (> 1% threshold)
        # but at t=500 it's at exp(-25) ≈ 1.4e-11 (passes).
        t_short = np.linspace(0, 50, 200)
        x_short = np.exp(-0.05 * t_short)
        traj_short = x_short.reshape(1, -1)

        t_long = np.linspace(0, 500, 500)
        x_long = np.exp(-0.05 * t_long)
        traj_long = x_long.reshape(1, -1)

        result_short = check_signature("lim_{t→∞} x(t) → 0",
                                       t_short, traj_short, ["x"])
        result_long  = check_signature("lim_{t→∞} x(t) → 0",
                                       t_long,  traj_long,  ["x"])

        self.assertFalse(result_short["passed"],
                         "Short trajectory should not pass the → 0 check")
        self.assertTrue(result_long["passed"],
                        "Extended trajectory should pass the → 0 check")


class TestFormatEquationSystem(unittest.TestCase):
    """format_equation_system renders best_equations as readable math, not raw JSON."""

    def test_signed_terms_and_powers(self):
        from report_baseline import format_equation_system
        equations = {
            "dS/dt": {"I*S": -1.299556},
            "dI/dt": {"I*S": 1.403214, "I": -0.816322},
            "dM/dt": {"M^2": -1.0, "1": 2.5, "C*M": 0.333333},
        }
        rendered = format_equation_system(equations)
        self.assertEqual(
            rendered,
            "dS/dt = -1.3·I·S\n"
            "dI/dt = 1.403·I·S - 0.8163·I\n"
            "dM/dt = -1·M^2 + 2.5 + 0.3333·C·M",
        )

    def test_empty_equation_renders_zero(self):
        from report_baseline import format_equation_system
        self.assertEqual(format_equation_system({"dX/dt": {}}), "dX/dt = 0")

    def test_near_zero_terms_are_dropped(self):
        from report_baseline import format_equation_system
        result = format_equation_system({"dX/dt": {"X": 1e-13, "Y": 2.0}})
        self.assertEqual(result, "dX/dt = 2·Y")


class TestWriteSummaryMd(unittest.TestCase):
    """write_summary_md is the GUI pipeline's only source of report/summary.md
    (unlike the skill's agent-driven report.md workflow, no LLM writes this)."""

    def test_writes_expected_sections(self):
        from report_baseline import write_summary_md
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = os.path.join(tmp, "summary.md")
            write_summary_md(
                summary_path,
                session_name="session_7",
                mode="constraint_only",
                ctx={"problem": {"prompt": "Model exponential decay of X."}},
                setup={"variables": [{"name": "X", "description": "population"}]},
                results={
                    "best_fitness": 0.9,
                    "constraint_score": 0.95,
                    "hard_pass": True,
                    "best_equations": {"dX/dt": {"X": -1.0}},
                },
                diagnostics={"signature_checks": {"Decay": {"passed": True, "value": 0.0}}},
                var_names=["X"],
                figures_written=[("time_series", "Simulated trajectory")],
            )
            with open(summary_path) as f:
                text = f.read()
        self.assertIn("# Report summary — session_7", text)
        self.assertIn("dX/dt = -1·X", text)
        self.assertIn("Model exponential decay of X.", text)
        self.assertIn("| best_fitness | 0.9 |", text)
        self.assertIn("Decay", text)
        self.assertIn("time_series.png", text)

    def test_no_equations_recovered_is_explicit_not_blank(self):
        from report_baseline import write_summary_md
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = os.path.join(tmp, "summary.md")
            write_summary_md(
                summary_path, session_name="session_8", mode="constraint_only",
                ctx={}, setup={"variables": []}, results={}, diagnostics={},
                var_names=[], figures_written=[],
            )
            with open(summary_path) as f:
                text = f.read()
        self.assertIn("No equations recovered", text)


class TestDefaultsMatchSetupYaml(unittest.TestCase):
    """Guard against the three default layers drifting apart.

    `setup.default.yaml` is the canonical source of truth and is copied into
    every session. The GaConfig dataclass defaults (and main.load_setup's
    cfg.get fallbacks, which mirror them) only fire when a key is absent from a
    hand-written setup.yaml. If they disagree, a minimal setup silently runs a
    differently-tuned GA than documented. This pins them together.
    """

    SHARED_KEYS = [
        "population_size",
        "generations",
        "mutation_rate",
        "crossover_rate",
        "weight_constraints",
        "weight_data",
        "weight_regularization",
    ]

    def _load_default_yaml(self):
        path = os.path.join(
            os.path.dirname(__file__),
            "..", "skills", "meda", "setup.default.yaml",
        )
        with open(path) as f:
            return _yaml.safe_load(f)

    def test_gaconfig_defaults_match_documented_yaml(self):
        documented = self._load_default_yaml()
        defaults = GaConfig()
        for key in self.SHARED_KEYS:
            self.assertIn(key, documented,
                          f"{key} missing from setup.default.yaml")
            self.assertEqual(
                getattr(defaults, key), documented[key],
                f"GaConfig default for {key} ({getattr(defaults, key)}) "
                f"diverges from setup.default.yaml ({documented[key]})",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
