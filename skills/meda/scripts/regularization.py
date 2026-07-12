"""
regularization.py — Pluggable coefficient regularization for the GA fitness.

The GA's sparse-fitting pressure lives here. Every individual gets a
penalty from its coefficient vector, mapped to a [0, 1] reward (higher =
better) and combined into fitness via the weighted-sum in ga.py.

**Default: `l0` — count of nonzero terms.** This is the recommended
choice for MEDA: it directly minimizes equation length, which is
the form of sparsity most useful for downstream biological
interpretation. The other kinds are available for cases where smooth
gradients matter more than literal term-counting.

Supported schemes (set via `regularization.kind` in setup.yaml):

    "l0"        — count of nonzero terms. RECOMMENDED for constraint-only
                  sparse symbolic regression. Cheap, directly aligned with
                  "use as few terms as possible". Flat once all noise
                  terms are pruned — that flatness is a feature, not a
                  bug: the GA stops trading parsimony for noise.

    "l1"        — sum of |coefficient|. Lasso-style. Rewards both pruning
                  AND shrinking large-but-unnecessary coefficients.

    "l2"        — sum of coefficient^2. Ridge-style. Smooth, strongly
                  discourages large coefficients. Does NOT drive to zero.

    "elastic"   — alpha * L1 + (1 - alpha) * L2. Default alpha=0.5.
                  Use when you want both pruning and shrinkage.

    "smoothed_l0" — sum_i |c_i|^2 / (|c_i|^2 + eps^2). Continuous
                  approximation of L0 (0 for c≈0, ~1 for |c|>>eps).
                  Use when the GA needs a smooth gradient to find sparse
                  optima.

The raw penalty P is mapped to reward via:
    reward = 1 / (1 + P / P_ref)
where P_ref is the `scale` parameter — a system with penalty equal to
`scale` scores reward = 0.5. Lower `scale` ⇒ stronger sparsity pressure.

In constraint-only mode the reward is gated by the constraint score
(not data fit, which doesn't exist): a candidate cannot accumulate
sparsity reward unless it also satisfies the constraints reasonably
well. This prevents the degenerate all-zeros system from winning on
parsimony alone.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np

from constants import ACTIVE_COEFF_THRESHOLD


REG_KINDS = ("l0", "l1", "l2", "elastic", "smoothed_l0")
RegKind = Literal["l0", "l1", "l2", "elastic", "smoothed_l0"]
GATE_SHAPES = ("linear", "hard")


@dataclass
class RegularizationConfig:
    """Configuration for coefficient regularization.

    kind: which penalty function to use. See module docstring.

    scale: reference magnitude for the penalty. A system with total penalty
        equal to `scale` gets reward = 0.5. Lower values => stronger pressure.
        Defaults: l0=3.0 (three nonzero terms per equation), l1=5.0,
        l2=5.0, elastic=5.0, smoothed_l0=3.0. Override per-run in config.

    alpha: mixing weight for elastic net. 0 = pure L2, 1 = pure L1. Default 0.5.

    eps: smoothing parameter for smoothed_l0. Coefficients |c| >> eps count
        as "active" (contribute ~1), |c| << eps count as inactive (~0).
        Default 0.05.

    couple_to_data: if True, reward = base_reward * min(1, data_score / data_floor).
        Prevents the degenerate "all zeros" system (which has perfect
        regularization score but zero data fit) from winning the weighted
        sum. Default True.

    data_floor: threshold for coupling. Reward is multiplied by data_score /
        data_floor, capped at 1. Default 0.3 — below that, the regularization
        reward is zero regardless of penalty.
    """
    kind: RegKind = "l0"
    scale: float | None = None
    alpha: float = 0.5
    eps: float = 0.05
    couple_to_data: bool = True
    data_floor: float = 0.3
    # gate_shape: how the regularization reward responds when constraint_score
    # is below regularization_min_constraint_score.
    #   "linear" (default) — reward ramps from 0 at the threshold up to full
    #                        at constraint_score=1. Gives the GA gradient in
    #                        the almost-passing region.
    #   "hard"             — reward is exactly 0 below the threshold. Legacy
    #                        behavior; kept for reproducibility of prior runs.
    gate_shape: Literal["linear", "hard"] = "linear"

    def resolved_scale(self) -> float:
        if self.scale is not None:
            return self.scale
        defaults = {"l0": 3.0, "l1": 5.0, "l2": 5.0,
                    "elastic": 5.0, "smoothed_l0": 3.0}
        return defaults[self.kind]

    def validate(self) -> None:
        if self.kind not in REG_KINDS:
            raise ValueError(f"regularization.kind must be one of {REG_KINDS}, got {self.kind!r}")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"regularization.alpha must be in [0, 1], got {self.alpha}")
        if self.eps <= 0:
            raise ValueError(f"regularization.eps must be > 0, got {self.eps}")
        if self.gate_shape not in GATE_SHAPES:
            raise ValueError(
                f"regularization.gate_shape must be one of {GATE_SHAPES}, "
                f"got {self.gate_shape!r}"
            )


# ==========================================================================
# PENALTY
# ==========================================================================

def _flatten_coefficients(system: dict, variables: list[str]) -> np.ndarray:
    """Pull all coefficients from the system into a flat array.

    Returns an empty array for a fully-empty system so callers can detect it
    and refuse to reward it. (A previous version returned [0.0], which made
    the empty system look like a single-zero-coefficient system — reward 1.0,
    which is the degenerate winner the gate is meant to prevent.)
    """
    coeffs = []
    for v in variables:
        eq = system.get(f"d{v}/dt", {})
        coeffs.extend(eq.values())
    return np.array(coeffs, dtype=float) if coeffs else np.array([], dtype=float)


def _penalty_l0(c: np.ndarray) -> float:
    return float(np.sum(np.abs(c) > ACTIVE_COEFF_THRESHOLD))


def _penalty_l1(c: np.ndarray) -> float:
    return float(np.sum(np.abs(c)))


def _penalty_l2(c: np.ndarray) -> float:
    return float(np.sum(c ** 2))


def _penalty_elastic(c: np.ndarray, alpha: float) -> float:
    return alpha * _penalty_l1(c) + (1.0 - alpha) * _penalty_l2(c)


def _penalty_smoothed_l0(c: np.ndarray, eps: float) -> float:
    c2 = c ** 2
    return float(np.sum(c2 / (c2 + eps ** 2)))


def _raw_penalty(c: np.ndarray, cfg: RegularizationConfig) -> float:
    """Dispatch to the configured penalty function. Single source of truth
    shared by compute_penalty and compute_reward so the two cannot drift."""
    if cfg.kind == "l0":
        return _penalty_l0(c)
    if cfg.kind == "l1":
        return _penalty_l1(c)
    if cfg.kind == "l2":
        return _penalty_l2(c)
    if cfg.kind == "elastic":
        return _penalty_elastic(c, cfg.alpha)
    if cfg.kind == "smoothed_l0":
        return _penalty_smoothed_l0(c, cfg.eps)
    raise ValueError(f"unknown regularization kind: {cfg.kind!r}")


def compute_penalty(system: dict, variables: list[str],
                    cfg: RegularizationConfig) -> float:
    """Raw (non-normalized) penalty for the system.

    Returns 0.0 for an empty system. (Callers concerned with the empty-system
    case should use compute_reward, which is the gated, mode-aware form.)
    """
    c = _flatten_coefficients(system, variables)
    if c.size == 0:
        return 0.0
    return _raw_penalty(c, cfg)


def compute_reward(system: dict, variables: list[str],
                   cfg: RegularizationConfig,
                   data_score: float | None = None,
                   constraint_score: float | None = None,
                   min_constraint_score: float = 0.0) -> float:
    """Map penalty to a [0, 1] reward, gated by a fit signal.

    The gating is important: without it, a system with ALL coefficients zero
    has penalty 0, reward 1.0 — and with even a small weight_regularization,
    that degenerate system can out-score a partially correct one.

    Modes:
      - data_anchored (data_score given, constraint_score is None or also given):
        gate by data_score / data_floor. This is the original behavior.
      - constraint_only (data_score is None, constraint_score given):
        gate by constraint_score / data_floor. Reuses the same threshold so
        a system can't accumulate regularization reward unless it has
        meaningful structure satisfying constraints.

    An entirely-empty system (all equations empty) gets reward 0 regardless
    of mode — there is no model to regularize.
    """
    # Refuse to reward structural collapse: any equation with all-zero (or no)
    # active coefficients gets zero reward regardless of sparsity.
    # This prevents dV/dt=0 from winning by eliminating an entire state variable.
    for v in variables:
        eq = system.get(f"d{v}/dt", {})
        if not any(abs(c) > ACTIVE_COEFF_THRESHOLD for c in eq.values()):
            return 0.0

    # Refuse to reward the trivially-empty system.
    coeffs = _flatten_coefficients(system, variables)
    if coeffs.size == 0:
        return 0.0

    penalty = _raw_penalty(coeffs, cfg)

    base_reward = 1.0 / (1.0 + penalty / cfg.resolved_scale())

    # Gate the reward by how close the candidate is to satisfying the
    # constraints. The "hard" shape is the legacy cliff: zero below the
    # threshold, full above it (kept for reproducibility). The "linear" shape
    # ramps from 0 at constraint_score=0 up to full at min_constraint_score.
    #
    # The linear ramp applies only in data_anchored mode: there the final
    # reward is gated by data_score (below), so the constraint ramp is the
    # ONLY place constraint satisfaction shapes the sparsity reward. In
    # constraint_only mode the final branch already multiplies by
    # constraint_score, so applying the ramp too would gate on it twice
    # (reward ∝ constraint_score² below the threshold) — the ramp is skipped
    # there and the single constraint_score multiply below is authoritative.
    if min_constraint_score > 0.0 and constraint_score is not None:
        if cfg.gate_shape == "hard":
            if constraint_score < min_constraint_score:
                return 0.0
        elif data_score is not None:
            ramp = min(1.0, max(0.0, constraint_score / min_constraint_score))
            base_reward *= ramp

    if not cfg.couple_to_data or cfg.data_floor <= 0:
        return base_reward

    if data_score is not None:
        # data_anchored: floor-gated by data fit. Below the floor, sparsity
        # should not compensate for poor fit.
        if data_score < cfg.data_floor:
            return 0.0
        gate = min(1.0, data_score / cfg.data_floor)
        return base_reward * gate

    if constraint_score is None:
        return base_reward

    # constraint_only: linear gate by constraint satisfaction, no floor escape.
    # Sparsity reward is proportional to how many constraints are satisfied —
    # a system cannot accumulate sparsity credit it hasn't earned biologically.
    return base_reward * constraint_score
