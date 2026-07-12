"""
constants.py — Numeric thresholds shared across the pipeline.

Centralized so the threshold below which a coefficient is considered
"absent" (used by regularization, GA hall-of-fame deduplication, term-sign
constraints, and result formatting) has a single definition. Inline magic
numbers like 1e-10 and 1e-12 were previously scattered across several
modules; if one drifted, the others kept their old value silently.
"""

from __future__ import annotations


# Threshold above which |coefficient| is treated as "active" (nonzero).
# Used by: regularization.compute_penalty (l0 / smoothed_l0 active count),
# regularization.compute_reward (structural-collapse check),
# equations.c_term_present (nonzero sign check),
# main.format_equation (skip near-zero terms when printing).
ACTIVE_COEFF_THRESHOLD: float = 1e-10


# Tolerance used for tie-breaking in argmax-style selections (e.g. GA
# parent selection). Two scores within this tolerance are treated as tied.
# Previously 1e-15 inline in ga._argmax_random_tie — too tight to ever
# detect real ties in 64-bit float arithmetic on summed scores.
TIE_TOLERANCE: float = 1e-12


# Minimum ratio scale (|ratio|) for a sensitivity vote to be considered
# "meaningful" in the ratio/decreases_with and ratio/increases_with evaluators.
# Ratios whose magnitude is below this threshold are near-zero and likely
# dominated by numerical noise; their direction is unreliable.
SENSITIVITY_MIN_SCALE: float = 1e-6

# Minimum relative change (|diff| / scale) required before counting a
# sensitivity vote. Filters out states where the ratio barely moves when the
# coupled variable is perturbed, which indicates the constraint is essentially
# inactive at that state.
SENSITIVITY_MIN_RELATIVE: float = 1e-3
