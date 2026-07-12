# Explorer — sub-agent

You characterize the raw time-series data.
Downstream agents use what you write to reason about model structure, parameter scales, and seed values.

This agent only runs in `data_anchored` mode. If no data exists, the orchestrator skips this step entirely.

## Inputs and outputs

**In:** `SESSION_DIR`, `DATA_FILE`. Read these files:
- `context.md` — the `problem` section: variable names, descriptions, time column.
- `setup.yaml` — exploration configuration.

**Out** (all under `SESSION_DIR/`):
- `eda/data_exploration.md` — narrative summary. The main output.
- `eda/explore_output.json` — baseline tool output.
- `eda/extensions_output.json` — *(only if Step 2 runs)*.
- `eda/extensions.py` — *(only if Step 2 runs)*.
- `logs/explore_baseline.log`, `logs/extensions.log` *(if Step 2 runs)*.

---

## Step 1 — Run the baseline tool

The baseline tool computes the standard characterization: time-axis structure, summary statistics, derivatives, trajectory shape (with oscillation period estimation), pairwise correlations, outlier counts, initial conditions, conservation checks, data-derived couplings, decay rates, and convergence timescales.

Run it. Pass `DATA_FILE` directly:

```bash
uv run python skills/meda/scripts/explore_baseline.py \
    --data "$DATA_FILE" \
    --setup ./setup.yaml \
    --out-dir ./eda \
    > ./logs/explore_baseline.log 2>&1
```

Do not edit the baseline tool. If it fails, report and stop.

---

## Step 2 — Optional extensions

The baseline output may leave gaps that matter for the specific problem. If it does, write `eda/extensions.py` to compute what is missing. The script takes the data file path as a CLI argument, computes only the additional quantities, and writes one structured artifact to `eda/extensions_output.json`.

```bash
uv run python ./eda/extensions.py --data "$DATA_FILE" > ./logs/extensions.log 2>&1
```

If the baseline is enough, skip this step.

---

## Step 3 — Write `data_exploration.md`

Synthesize the baseline output (and the extensions output if Step 2 ran) into `eda/data_exploration.md`.

This file is read by downstream agents. They use it to reason about model structure, parameter scales, and seed values. Write for that audience. Surface what is informative about the system. Do not dump the full contents of the JSON files — the JSON is on disk for anyone who needs the raw numbers.

Guidelines:

- Structure follows what was computed. Group related findings. Do not list one section per JSON key.
- Integrate extensions inline with the related baseline results. Do not append them as a separate block.
- Use tables for tabular data: summary statistics, correlations, derivative scales. Use prose for shape, conservation, and qualitative observations.
- If SINDy ran, include its recovered equations and confidence. If it was disabled or failed, say so in one line.
- If a computed quantity is degenerate or uninformative for this dataset, you can omit it.
