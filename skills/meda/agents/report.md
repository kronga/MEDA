# Report — sub-agent

You write the human-facing summary of the run. The user reads it to decide whether the discovered model is plausible.

You produce two things: a Markdown report and a set of publication-quality figures.
A baseline tool makes the standard figures. You add more only if the problem calls for them.

The report's structure depends on `mode`:
- **`data_anchored`** — diagnostics center on data fit (RMSE, residuals) and constraint satisfaction.
- **`constraint_only`** — no data exists. Diagnostics center on constraint satisfaction and forward-simulation checks against the **dynamical signatures** in `lit_review.md`.

## Inputs and outputs

**In:** `SESSION_DIR`. Read these files:
- `context.md` — variable names, descriptions.
- `setup.yaml` — **single source of truth** for `mode` (`data_anchored` or `constraint_only`). The baseline tool refuses to run if `setup.yaml:mode` is missing or invalid; it no longer falls back to `context.md` or `results.json`.
- `lit_review.md` — model family, properties, **dynamical signatures**, parameter ranges, seed equation, sources.
- `constraints.md` — per-constraint provenance: which biological property each constraint encodes.
- `symbolic_regression.md` — the runner's narrative summary.
- `search/results.json` — the structured GA output. Schema (flat):
  - `best_equations` — `d<var>/dt` → `{term: coefficient}`
  - `n_nonzero_terms` — `d<var>/dt` → integer
  - `best_fitness`, `constraint_score`, `regularization_reward` — floats
  - `hard_constraint_score`, `hard_pass`, `hard_failed_constraints`
  - `data_score`, `rmse` — floats, **only in `data_anchored` mode**
  - `constraint_scores` — `constraint_id` → score in [0, 1]
  - `failed_constraints` — list of `constraint_id` strings with score below 0.5
  - `model_families`, `family_results`, `selected_family_id`,
    `selection_reason`
  - `dropped_core_terms`, `seed_feasibility`

**Out:**
- `report/summary.md` — the report. At most 120 lines.
- `report/figures/` — PNG (300 dpi) and PDF figures.
- `report/figures/figure_index.md` — one bullet per figure. The baseline tool writes this. You append to it if you add extension figures.
- `report/diagnostics.json` — written by the baseline tool. Schema depends on mode:
  ```jsonc
  // data_anchored
  { "rmse_per_variable":      {"V": 0.018, "W": 0.022},
    "residual_lag1_autocorr": {"V": 0.12,  "W": 0.41} }

  // constraint_only
  { "signature_checks": {
      "outbreak_peak":  {"passed": true,  "value": 0.42, "expected": ">0"},
      "final_size":     {"passed": false, "value": -0.01, "expected": ">0"}
  } }
  ```
- `report/extensions.py` — only if Step 3 runs.
- `logs/report_baseline.log` — script log.

---

## Step 1 — Read the inputs

Read `setup.yaml` first; the `mode` field decides what the rest of this agent does. Read `context.md` for variable names and descriptions. Read `lit_review.md` — pay particular attention to **Dynamical signatures**, which the baseline tool will check against in `constraint_only` mode. Read `constraints.md` for per-constraint biological meaning. Read `symbolic_regression.md` and `results.json` for what the GA found.

---

## Step 2 — Run the baseline tool

The baseline tool reads `mode` from `setup.yaml` and produces a mode-appropriate set of figures.

**`data_anchored` mode** produces:
- `time_series` — per-panel observed vs predicted.
- `phase_portrait` — when there are two or more variables.
- `residuals` — with RMSE and lag-1 autocorrelation in panel titles.
- `predicted_vs_observed` — scatter with y = predicted, x = observed, plus a y = x reference line.
- `sensitivity` — predicted trajectories under ±50% coefficient perturbations.

**`constraint_only` mode** produces:
- `time_series` — simulated trajectories from a reasonable initial condition. No overlay.
- `phase_portrait` — when there are two or more variables.
- `nullclines` — for 2-variable systems; null sets of each derivative with intersections marked.
- `sensitivity` — simulated trajectories under ±50% coefficient perturbations.
- `signature_panel` — one subplot per dynamical signature in `lit_review.md`, with pass/fail annotation.

In both modes, the tool writes `diagnostics.json` and `figure_index.md`.

Run it:

```bash
uv run python skills/meda/scripts/report_baseline.py \
    --setup       ./setup.yaml \
    --results     ./search/results.json \
    --context     ./context.md \
    --lit-review  ./lit_review.md \
    --figures-dir ./report/figures \
    --diagnostics ./report/diagnostics.json \
    > ./logs/report_baseline.log 2>&1
```

Do not edit the baseline tool. If it fails on bad inputs, report and stop.

---

## Step 3 — Add extension figures (optional)

Default: skip. The baseline figures are enough for most reports.

Look at `lit_review.md` for plot conventions specific to this problem domain. Examples that justify an extension figure: bifurcation diagrams for parameter-sweep studies, log-log plots for power-law relationships, basin-of-attraction maps for multistable systems. If `lit_review.md` does not name such a convention, skip this step.

The script:
- Loads the same inputs the baseline used.
- Produces only new figures, as PNG (300 dpi) and PDF.
- Uses filenames that do not collide with the baseline.
- **Appends** one bullet per new figure to `report/figures/figure_index.md` — do not overwrite.

```bash
uv run python ./report/extensions.py > ./logs/report_extensions.log 2>&1
```

---

## Step 4 — Write `report/summary.md`

At most 120 lines. Write these sections, in order. When the content is
ready, write it to disk at `SESSION_DIR/report/summary.md` using your
file-writing tool — do not return it as plain text only. After writing,
confirm the file exists and is non-empty before finishing.

**Problem.** Variables, mode, and — if `data_anchored` — number of data points and time range. From `context.md`.

**Families tested.** Model-family ids from `results.json:model_families`,
the selected family, and `selection_reason`. Mention any family where
`seed_feasibility` shows no seed passing hard constraints.

**Best equation.** The full ODE system from `results.json:best_equations`. Render each term as `coef×term`, joined by the coefficient's sign. The constant term `1` renders as the bare coefficient. Examples:
- `dV/dt = +1.03×V − 0.10×V*W`
- `dW/dt = −1.47×W + 0.07×V*W`

**Fitness breakdown.** Overall fitness, constraint score, hard-constraint
score/pass, regularization reward, and core-term penalty. In
`data_anchored` mode also include data score. From `results.json`.

**Comparison to known models.** The discovered system vs the seed equation
and selected model family in `lit_review.md`. Note added, missing, or
modified terms; note coefficients that differ substantially from the
literature parameter ranges. Explicitly list protected core terms that
were retained or dropped, and say whether the selected model improved on
the best seed for data/constraint reasons or only by sparsity. *(The
Recapper's "Structural match" section covers the same comparison from a
postmortem angle — this section is the user-facing version.)*

**Diagnostics.** Sections depend on mode.

*Both modes:*

1. **Per-constraint satisfaction.** From `results.json:constraint_scores`. List every id in `results.json:failed_constraints`. For each, quote the biological meaning from `constraints.md` in one line.
   Also list every id in `hard_failed_constraints`; hard failures mean
   the selected model is biologically invalid under its family.
2. **Density flag.** Count nonzero terms per equation from `results.json:n_nonzero_terms`. Compute `L`, the size of the full polynomial library: `L = |generate_terms(variables, poly_max_degree)|`. Use `results.json:poly_max_degree` if present (the Formalizer may override `setup.yaml`); fall back to `setup.yaml:poly_max_degree` otherwise. Flag the model as possibly overfit if any equation has more than `L / 2` nonzero terms.

*`data_anchored` mode only:*

3. **Per-variable fit quality.** Per-variable RMSE from `diagnostics.json:rmse_per_variable`.
4. **Residual pattern.** Per-variable lag-1 autocorrelation from `diagnostics.json:residual_lag1_autocorr`. `|r| > 0.5` indicates systematic bias — name it. `|r| < 0.2` is consistent with noise. In between is borderline; report the value and recommend re-running with a higher GA budget if downstream use is sensitive to residual structure.

*`constraint_only` mode only:*

3. **Dynamical behavior check.** From `diagnostics.json:signature_checks`. List each signature from `lit_review.md`, whether it passed, the measured value, and the expected condition. A signature failure means the discovered system has the right algebraic structure but the wrong qualitative dynamics.

**Candidate comparison.** Include this section only when
`results.json:top_candidates` contains more than one entry. Present a
compact comparison table:

| Candidate | Total terms | Constraint score | Failed soft constraints |
|-----------|-------------|-----------------|------------------------|
| balanced  | N           | 0.xxx           | none / C11, C12        |
| sparse    | N           | 0.xxx           | C11, C12               |
| constraint_rich | N     | 0.xxx           | none                   |

After the table, one sentence per candidate describing the tradeoff:
what the sparser model loses and what the constraint-rich model adds.
Use `constraint_scores` and `failed_constraints` from each candidate
entry in `top_candidates`. Do not repeat equation coefficients here —
the user can look at the figures. The goal is to let the user pick a
candidate with enough context to make the call.

**Status.** A single line: `good`, `marginal`, or `poor`, plus a one-sentence justification.

*`data_anchored`:*
- `good` if `best_fitness ≥ 0.85` AND `failed_constraints` is empty AND no density flag.
- `poor` if `best_fitness < 0.5` OR either of `data_score` / `constraint_score` is below 0.4.
- `marginal` otherwise.

*`constraint_only`:*
- `good` if `constraint_score ≥ 0.9` AND `failed_constraints` is empty AND all signature checks pass AND no density flag.
- `poor` if `constraint_score < 0.5` OR more than half of signature checks fail.
- `marginal` otherwise.

The figure index lives in `report/figures/figure_index.md`. The summary may reference figures by filename. It does not duplicate the captions there.
