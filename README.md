# MEDA

**MEDA — Mechanistic Equation Discovery Agentic system** — discovers compact
systems of ordinary differential equations (ODEs) for biological processes.
It combines literature-derived biological constraints, optional time-series
data, and a genetic symbolic-regression search. A Streamlit interface
configures runs, shows live progress, and collects every result in a
self-contained session directory.

[![MEDA pipeline schematic](docs/pipeline-schematic.png)](docs/Pipeline_Schematic.html)

## What MEDA does

MEDA runs a staged, auditable workflow:

1. **Explorer** (data-anchored mode only) profiles the time series and performs
   SINDy-style derivative screening.
2. **Literature Surveyor** gathers candidate models, biological constraints,
   and expected dynamical behavior.
3. **Formalizer** turns that evidence into a typed `problem.json` and seed ODE
   systems.
4. **Validator** rejects malformed or contradictory specifications before
   compute is spent.
5. **Runner** searches a polynomial term library for sparse ODE systems that
   satisfy the constraints and, when supplied, fit the observations.
6. **Reporter** forward-simulates the best system and creates diagnostics,
   figures, and a readable report.
7. **Recapper** summarizes the result and limitations. If ground truth is
   supplied, an **Evaluator** also computes recovery metrics after the blind
   search has finished.

Two modes are available:

| Mode | Input | Search objective |
|---|---|---|
| Constraint only | A natural-language problem | Constraint satisfaction and sparsity |
| Data anchored | Problem plus a CSV time series | Constraint satisfaction, data fit, and sparsity |

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management
- A supported non-interactive coding-agent CLI:
  - [Claude Code](https://docs.anthropic.com/en/docs/claude-code), authenticated;
    the built-in Claude profile requires Linux and `bwrap` (Bubblewrap)
  - [Codex CLI](https://developers.openai.com/codex/cli/), authenticated
  - or a custom command configured in `gui/agent_profiles.yaml`

The literature stage needs internet access. The genetic search can be
CPU-intensive; start with a small population and generation count while
testing a new installation.

## Install

```bash
git clone https://github.com/kronga/MEDA.git
cd MEDA
uv sync
```

Check that your selected agent is available:

```bash
claude --version   # for the Claude profile
codex --version    # for the Codex profile
```

For the Claude profile on Debian/Ubuntu Linux, install Bubblewrap if needed:

```bash
sudo apt-get install bubblewrap
```

## Run the GUI

```bash
uv run streamlit run gui/app.py
```

Open the local URL printed by Streamlit, normally
`http://localhost:8501`.

In the left settings panel:

1. Select **Constraint only** or **Data anchored**.
2. For data-anchored runs, upload a CSV or provide its path and select the
   time column.
3. Select the CLI agent. Claude is the default; Codex and custom commands are
   also supported.
4. Choose the weighting strategy and GA budget.
5. Optionally expand **Add ground truth** and enter known equations for a blind
   post-search evaluation.
6. Describe the biological system in the central prompt and select **Start**.

A simple constraint-only prompt is:

> Find a sparse ODE model for prey and predator populations. Prey grow in the
> absence of predators; encounters reduce prey and increase predators;
> predators decline without prey. Use variables prey and predator.

For a data-anchored first run, use
`examples/data/lotka_volterra.csv`. Its columns are `time`, `prey`, and
`predator`; select `time` as the time column and use the same prompt.

## Optional ground truth and evaluator

Ground truth is optional. It is intended for synthetic benchmarks, textbook
systems, or previously established equations where recovery quality can be
measured directly.

When supplied through the GUI, the equations are stored separately in
`ground_truth.md`. The Explorer, Literature Surveyor, Formalizer, Validator,
Runner, and Reporter do not receive this file, so the discovered model remains
blind to the answer during search. Ground truth does not contribute to fitness
and cannot steer candidate selection.

Only after the search finishes:

- the **Recapper** can compare the recovered and known equations while
  discussing limitations and next steps;
- the **Evaluator** measures recovery across variable, constraint, term,
  equation, and biological-plausibility metric families;
- deterministic evaluation scripts write `eval_inputs.json`, `metrics.json`,
  and the readable `metrics.md` report.

If no ground truth is supplied, the evaluator stage is skipped and MEDA still
produces the recovered equations, diagnostics, figures, and recap.

## Agent profiles

Profiles live in `gui/agent_profiles.yaml`:

- `claude` streams Claude Code events and runs each agent stage inside a
  Bubblewrap filesystem sandbox. Only the active session is writable; the
  literature stage receives web tools.
- `codex` uses `codex exec --sandbox workspace-write`.
- `custom` accepts a command template from the GUI.

You can edit the YAML file to change commands or timeouts. Commands must be
non-interactive and must accept the stage prompt through standard input unless
their profile declares another delivery mode.

## Run artifacts

Each run creates `sessions/session_N/`. These directories are intentionally
ignored by Git. A completed run can contain:

```text
sessions/session_N/
├── setup.yaml                 Run configuration
├── context.md                 Original problem statement
├── ground_truth.md            Optional; hidden during model discovery
├── lit_review.md              Literature evidence
├── constraints.md             Human-readable constraints
├── problem.json               Machine-readable search specification
├── search/results.json        Recovered equations and scores
├── report/summary.md          Readable result summary
├── report/figures/            Diagnostic plots
├── recap.md                   Limitations and next steps
├── eval_inputs.json           Optional normalized evaluation inputs
├── metrics.json               Optional ground-truth metrics
├── metrics.md                 Optional readable evaluation report
├── gui_manifest.json          Step status and artifact index
└── logs/                      Per-stage execution logs
```

The GUI can reopen earlier sessions, show live elapsed time, and retry a failed
or interrupted stage without discarding completed upstream work.

## Run the search scripts directly

The GUI is the recommended entry point because it creates and validates all
session files. For an already prepared `setup.yaml` and `problem.json`, run:

```bash
uv run python skills/meda/scripts/main.py \
  --setup path/to/setup.yaml \
  --problem path/to/problem.json \
  --output path/to/results.json
```

For data-anchored mode, also pass:

```bash
  --mode data_anchored --data path/to/data.csv
```

The complete configuration template is
`skills/meda/setup.default.yaml`. The formal problem grammar and
agent contracts are documented under `skills/meda/agents/`.

## Tests

```bash
uv run pytest -q
```

The suite covers the constraint and scoring logic, the end-to-end GA runner,
session manifests, retries, agent command construction, stream parsing, and
the Streamlit components.

## Repository layout

```text
gui/                         Streamlit application and orchestration layer
skills/meda/                 Agent instructions, configuration, and GA scripts
tests/                       Unit, integration, and GUI tests
examples/data/               Small example time series
docs/                        Architecture image
sessions/                    Local runtime output (ignored by Git)
```

## Privacy and safety

MEDA sends prompts—and potentially literature queries and data context—to the
selected external agent provider. Review your provider's data policy before
using confidential or patient-level data. Do not commit session directories:
they may contain input data, generated prompts, logs, citations, and model
outputs.

The built-in Claude profile limits filesystem writes with Bubblewrap, but it
does not isolate network access because the literature stage needs the web.
Treat custom agent profiles as trusted local commands.

## Scope

MEDA currently searches sparse polynomial ODEs. Systems that require rational,
delay, stochastic, or other non-polynomial terms may only be approximated or
may be outside the current grammar. Generated equations are research outputs,
not validated clinical or operational models.

## License

MEDA is released under the MIT License. See [LICENSE](LICENSE).
