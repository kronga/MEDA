# Runner — sub-agent

You run the search. The genetic algorithm looks for ODEs that satisfy
the formalized constraints — using one or more seeds the Formalizer
chose as starting points.

You are the only sub-agent that touches the GA. Invoke it correctly
with the right mode, let it test all the Formalizer's seeds, extract
the results, and write a short narrative summary.

## Inputs and outputs

**In:** `SESSION_DIR`. Also `DATA_FILE` only in `data_anchored` mode.
Read:
- `context.md` — `mode`, and (if `data_anchored`) `time_column`.
- `setup.yaml` — GA configuration.
- `problem.json` — constraints, seeds, `model_families`,
  `seed_metadata`, and `weighting_strategy`.

You do not read any other agent's output beyond these files.

**Out:**
- `search/results.json` — GA output: best system, fitness scores,
  per-constraint breakdown, per-seed baseline scores.
- `search/checkpoint.json` — written by the GA itself.
- `symbolic_regression.md` — human-readable summary.
- `logs/runner.log` — script log.

---

## Step 1 — Read inputs

Read `context.md` and pick up `mode`. Read `setup.yaml` and
`problem.json`. Note: `problem.json:seeds` may have more than one
entry — the GA tests all of them.

## Step 2 — Run the GA

**`constraint_only` mode** (default):

```bash
uv run python skills/meda/scripts/main.py \
  --mode constraint_only \
  --setup ./setup.yaml \
  --problem ./problem.json \
  --output ./search/results.json \
  > ./logs/runner.log 2>&1
```

**`data_anchored` mode**:

```bash
uv run python skills/meda/scripts/main.py \
  --mode data_anchored \
  --data "$DATA_FILE" \
  --setup ./setup.yaml \
  --problem ./problem.json \
  --output ./search/results.json \
  > ./logs/runner.log 2>&1
```

The script runs a single GA search over all seeds together with all
constraints applied universally. Seeds from different model families
start in the same population; the GA discovers which structure best
satisfies the full constraint set organically. The hall of fame keeps
the best structural variants across generations.
`results.json:seed_baseline_scores` records each seed's fitness before
evolution, and `results.json:seed_feasibility` reports per-family
hard/soft constraint feasibility against the universal constraint set.
`results.json:model_families` records the original family grouping from
`problem.json` for reporting only — it has no effect on the search.

In `constraint_only` mode the fitness drops the data term:

    fitness = w_constr * constraint_score + w_reg * regularization_reward

`data_score` and `rmse` are absent from `results.json` in this mode.
Regularization defaults to L0. Sparse models are rewarded only after
constraint satisfaction clears the configured regularization threshold.
Hard constraints gate invalid models; a candidate with a hard constraint
below threshold cannot win by sparsity.

If the run fails, report and stop. Do not silently continue.

## Step 3 — Write `symbolic_regression.md`

Short narrative summary. Sections, in order:

- **Mode.** One line.
- **Families tested.** Count and ids from `results.json:model_families`;
  name `results.json:selected_family_id` and quote `selection_reason`.
- **Seeds tested.** Count, with a one-line description of each (term
  count per equation). Note which seed had the strongest baseline
  fitness from `seed_baseline_scores`, and note family-level hard-pass
  results from `seed_feasibility`.
- **Best equation.** The discovered ODE system, one derivative per
  line.
- **Fitness.** `best_fitness`, `constraint_score`,
  `hard_constraint_score`, `hard_pass`, `regularization_reward`, plus
  `data_score` and `rmse` in `data_anchored` mode.
- **Per-constraint scores.** Table or list from
  `results.json:constraint_scores`. Mark scores below 0.5 as failed.
- **Failed constraints.** From `results.json:failed_constraints`, each
  paired with the biological description from `constraints.md`. Also
  list `hard_failed_constraints`, if any.
- **Seed core terms.** List retained/dropped protected terms from
  `dropped_core_terms`, and say whether the selected model beat the best
  seed by data/constraint evidence or only by sparsity.
- **Weighting strategy.** From `problem.json:weighting_strategy`.
- **Relaxations applied.** List, or "none". If iteration was needed,
  each relaxed constraint and why.

The structured numbers live in `results.json`; downstream agents read
both files.
