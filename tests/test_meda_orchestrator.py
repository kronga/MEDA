from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.agent_profiles import load_profiles, wrap_in_sandbox
from gui.manifest import write_manifest
from gui.orchestrator import (
    DEFAULT_PROFILES_PATH,
    MedaOrchestrator,
    PipelineError,
    RunRequest,
    allowed_tools_for_stage,
    planned_steps,
    stream_subprocess,
)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    skill = repo / "skills" / "meda"
    scripts = skill / "scripts"
    agents = skill / "agents"
    scripts.mkdir(parents=True)
    agents.mkdir(parents=True)
    (repo / "sessions").mkdir()
    (skill / "setup.default.yaml").write_text(
        yaml.safe_dump(
            {
                "mode": "constraint_only",
                "weighting_strategy": "equi_weighted",
                "variables": [{"name": "X", "description": "state"}],
                "data_file": "",
                "time_column": "t",
                "population_size": 10,
                "generations": 2,
            }
        )
    )
    for name in ["explorer", "literature", "formalizer", "recapper", "evaluator"]:
        (agents / f"{name}.md").write_text(f"# {name}\n")
    for name in ["validation.py", "main.py", "report_baseline.py", "evaluation_metrics.py"]:
        (scripts / name).write_text("# placeholder\n")
    return repo


def _profiles_file(tmp_path: Path) -> Path:
    path = tmp_path / "profiles.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "profiles": {
                    "mock": {
                        "command_template": "agent {stage}",
                        "cwd": "{repo_dir}",
                        "prompt_delivery": "stdin",
                        "timeout_seconds": 10,
                    },
                    "custom": {
                        "command_template": "{custom_command}",
                        "cwd": "{repo_dir}",
                        "prompt_delivery": "file_argument",
                    },
                }
            }
        )
    )
    return path


def _stage_from_prompt(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith("Stage name:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError(f"stage missing from prompt:\n{prompt}")


class FakeRunner:
    def __init__(self, formalizer_ode_variables: list[str] | None = None) -> None:
        self.calls = []
        self.prompts = {}
        self.formalizer_ode_variables = formalizer_ode_variables
        # Test hook: any script filename substring in here makes that
        # command fail, so retry tests can force a specific step to fail.
        self.fail_scripts: set[str] = set()

    def __call__(
        self,
        command,
        cwd,
        input=None,
        capture_output=True,
        text=True,
        timeout=None,
        on_line=None,
        on_idle=None,
        log_path=None,
    ):
        self.calls.append(list(command))
        if command[0] == "agent":
            stage = command[1]
            self.prompts[stage] = input
            session_dir = _session_from_prompt(input)
            _write_agent_outputs(
                session_dir, stage, formalizer_ode_variables=self.formalizer_ode_variables
            )
            return subprocess.CompletedProcess(command, 0, f"{stage} ok", "")

        cmd = [str(part) for part in command]
        if any(marker in part for marker in self.fail_scripts for part in cmd):
            return subprocess.CompletedProcess(command, 1, "", "forced failure")
        if any(part.endswith("validation.py") for part in cmd):
            return subprocess.CompletedProcess(command, 0, "validation ok", "")
        if any(part.endswith("main.py") for part in cmd):
            out = Path(cmd[cmd.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "mode": "data_anchored" if "--data" in cmd else "constraint_only",
                        "best_fitness": 0.9,
                        "constraint_score": 0.8,
                        "n_nonzero_terms": 2,
                        "hard_pass": True,
                        "best_equations": {"dX/dt": {"X": 1.0}},
                    }
                )
            )
            return subprocess.CompletedProcess(command, 0, "ga ok", "")
        if any(part.endswith("report_baseline.py") for part in cmd):
            diagnostics = Path(cmd[cmd.index("--diagnostics") + 1])
            figures = Path(cmd[cmd.index("--figures-dir") + 1])
            summary = Path(cmd[cmd.index("--summary") + 1])
            diagnostics.parent.mkdir(parents=True, exist_ok=True)
            figures.mkdir(parents=True, exist_ok=True)
            diagnostics.write_text(json.dumps({"signature_checks": {}}))
            (figures / "figure_index.md").write_text("- none\n")
            summary.write_text("# Report summary\n")
            return subprocess.CompletedProcess(command, 0, "report ok", "")
        if any(part.endswith("evaluation_metrics.py") for part in cmd):
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text(json.dumps({"variable_recovery": {"score": 1.0}}))
            return subprocess.CompletedProcess(command, 0, "metrics ok", "")
        raise AssertionError(f"unexpected command: {command}")


def _session_from_prompt(prompt: str) -> Path:
    for line in prompt.splitlines():
        if line.startswith("Session directory:"):
            return Path(line.split(":", 1)[1].strip())
    raise AssertionError("session directory missing")


def _write_agent_outputs(
    session_dir: Path, stage: str, formalizer_ode_variables: list[str] | None = None
) -> None:
    if stage == "explorer":
        (session_dir / "eda").mkdir(exist_ok=True)
        (session_dir / "eda" / "data_exploration.md").write_text("eda\n")
        (session_dir / "eda" / "explore_output.json").write_text("{}\n")
    elif stage == "literature":
        (session_dir / "lit_review.md").write_text("## Constraints\n## Models\n## Other\n")
    elif stage == "formalizer":
        ode_variables = formalizer_ode_variables or ["X"]
        seed_var = ode_variables[0]
        (session_dir / "problem.json").write_text(
            json.dumps(
                {
                    "ode_variables": ode_variables,
                    "weighting_strategy": "equi_weighted",
                    "constraints": [],
                    "seeds": [{f"d{seed_var}/dt": [{"term": seed_var, "coef": 1.0}]}],
                }
            )
        )
        (session_dir / "constraints.md").write_text("constraints\n")
    elif stage == "recapper":
        (session_dir / "recap.md").write_text("recap\n")
    elif stage == "evaluator":
        (session_dir / "eval_inputs.json").write_text(
            json.dumps({"reference_equations": {"dX/dt": {"X": 1.0}}})
        )
        (session_dir / "metrics.md").write_text("metrics\n")


def test_load_and_render_profiles(tmp_path: Path) -> None:
    profiles = load_profiles(_profiles_file(tmp_path))

    cmd = profiles["mock"].render_command(
        {
            "repo_dir": "/repo",
            "session_dir": "/repo/sessions/session_1",
            "agent_file": "agent.md",
            "stage": "formalizer",
            "prompt_file": "prompt.md",
            "log_file": "formalizer.log",
            "data_file": "",
            "custom_command": "",
        }
    )

    assert cmd == ["agent", "formalizer"]


def test_builtin_claude_stream_json_profile_is_verbose() -> None:
    profiles = load_profiles(DEFAULT_PROFILES_PATH)

    cmd = profiles["claude"].render_command(
        {
            "repo_dir": "/repo",
            "session_dir": "/repo/sessions/session_1",
            "agent_file": "agent.md",
            "stage": "literature",
            "prompt_file": "prompt.md",
            "log_file": "literature.log",
            "data_file": "",
            "custom_command": "",
            "allowed_tools": allowed_tools_for_stage("literature"),
            "model": "sonnet",
        }
    )

    assert "--output-format" in cmd
    assert "stream-json" in cmd
    assert "--verbose" in cmd


def test_builtin_claude_profile_grants_web_tools_only_to_literature() -> None:
    profiles = load_profiles(DEFAULT_PROFILES_PATH)

    def render(stage: str) -> list[str]:
        return profiles["claude"].render_command(
            {
                "repo_dir": "/repo",
                "session_dir": "/repo/sessions/session_1",
                "agent_file": "agent.md",
                "stage": stage,
                "prompt_file": "prompt.md",
                "log_file": f"{stage}.log",
                "data_file": "",
                "custom_command": "",
                "allowed_tools": allowed_tools_for_stage(stage),
                "model": "sonnet",
            }
        )

    literature_cmd = " ".join(render("literature"))
    formalizer_cmd = " ".join(render("formalizer"))
    assert "WebFetch" in literature_cmd and "WebSearch" in literature_cmd
    assert "WebFetch" not in formalizer_cmd and "WebSearch" not in formalizer_cmd
    for cmd in (literature_cmd, formalizer_cmd):
        assert "Read" in cmd and "Write" in cmd and "Edit" in cmd and "Bash" in cmd


def test_wrap_in_sandbox_confines_writes_to_session_dir() -> None:
    session_dir = Path("/repo/sessions/session_1")
    wrapped = wrap_in_sandbox(["claude", "-p"], session_dir)

    assert wrapped[0] == "bwrap"
    assert wrapped[-2:] == ["claude", "-p"]
    assert wrapped[wrapped.index("--")] == "--"
    assert "--ro-bind" in wrapped
    bind_index = wrapped.index("--bind")
    assert wrapped[bind_index + 1] == wrapped[bind_index + 2] == str(session_dir)
    home = Path.home()
    tmpfs_indices = [i for i, arg in enumerate(wrapped) if arg == "--tmpfs"]
    tmpfs_targets = {wrapped[i + 1] for i in tmpfs_indices}
    assert {
        "/tmp",
        str(home / ".claude" / "session-env"),
        str(home / ".cache" / "uv"),
    } <= tmpfs_targets


def test_claude_agent_stage_command_is_sandboxed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    commands: list[list[str]] = []

    def capture_runner(command, cwd, **kwargs):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    request = RunRequest(name="demo", prompt="discover dX/dt", profile_name="claude")
    orchestrator = MedaOrchestrator(repo_dir=repo, runner=capture_runner)
    session_dir = orchestrator.create_session(request)
    (session_dir / "lit_review.md").write_text("## Constraints\n")

    orchestrator.run_agent_stage(session_dir, orchestrator.profiles["claude"], "literature", request)

    [command] = commands
    assert command[0] == "bwrap"
    assert "--allowedTools" in command
    assert command[command.index("--allowedTools") + 1] == allowed_tools_for_stage("literature")
    assert "claude" in command
    assert "--model" in command
    assert command[command.index("--model") + 1] == "sonnet"


def test_claude_agent_stage_honors_requested_model(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    commands: list[list[str]] = []

    def capture_runner(command, cwd, **kwargs):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    request = RunRequest(
        name="demo", prompt="discover dX/dt", profile_name="claude", model="opus"
    )
    orchestrator = MedaOrchestrator(repo_dir=repo, runner=capture_runner)
    session_dir = orchestrator.create_session(request)
    (session_dir / "lit_review.md").write_text("## Constraints\n")

    orchestrator.run_agent_stage(session_dir, orchestrator.profiles["claude"], "literature", request)

    [command] = commands
    assert command[command.index("--model") + 1] == "opus"


def test_pipeline_stage_order_and_ground_truth_visibility(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "data.csv").write_text("t,X\n0,1\n1,2\n")
    runner = FakeRunner()
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )

    session_dir = orchestrator.run_pipeline(
        RunRequest(
            name="demo",
            prompt="discover dX/dt",
            mode="data_anchored",
            data_file=str(repo / "data.csv"),
            profile_name="mock",
            ground_truth="dX/dt = X",
            setup_overrides={"population_size": 4, "generations": 1},
        )
    )

    stages = [call[1] for call in runner.calls if call[0] == "agent"]
    assert stages == ["explorer", "literature", "formalizer", "recapper", "evaluator"]
    assert (session_dir / "gui_manifest.json").exists()
    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    assert manifest["steps"]["ga"]["status"] == "completed"
    assert manifest["steps"]["report"]["status"] == "completed"
    assert manifest["steps"]["evaluation_metrics"]["status"] == "completed"

    assert "ground_truth.md" not in runner.prompts["explorer"]
    assert "ground_truth.md" not in runner.prompts["literature"]
    assert "ground_truth.md" not in runner.prompts["formalizer"]
    assert "ground_truth.md" in runner.prompts["recapper"]
    assert "ground_truth.md" in runner.prompts["evaluator"]


def test_variables_are_synced_from_formalizer_output_data_anchored(tmp_path: Path) -> None:
    # Mirrors the bug report: CSV only has t,S,I but the Formalizer derives a
    # richer, age-stratified variable set from the prompt. The GUI must not
    # reject this — setup.yaml's variables must end up matching the
    # Formalizer's real output, not the CSV-derived seed.
    repo = _make_repo(tmp_path)
    (repo / "data.csv").write_text("t,S,I\n0,1,0\n1,0.9,0.1\n")
    ode_variables = ["S_y", "I_y", "R_y", "S_o", "I_o", "R_o"]
    runner = FakeRunner(formalizer_ode_variables=ode_variables)
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )

    session_dir = orchestrator.run_pipeline(
        RunRequest(
            name="demo",
            prompt="discover an age-stratified SIR model",
            mode="data_anchored",
            data_file=str(repo / "data.csv"),
            profile_name="mock",
        )
    )

    setup = yaml.safe_load((session_dir / "setup.yaml").read_text())
    assert [v["name"] for v in setup["variables"]] == ode_variables


def test_variables_are_synced_from_formalizer_output_constraint_only(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    ode_variables = ["A", "B"]
    runner = FakeRunner(formalizer_ode_variables=ode_variables)
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )

    session_dir = orchestrator.run_pipeline(
        RunRequest(
            name="demo",
            prompt="discover a predator-prey model",
            mode="constraint_only",
            profile_name="mock",
        )
    )

    setup = yaml.safe_load((session_dir / "setup.yaml").read_text())
    assert [v["name"] for v in setup["variables"]] == ode_variables


def test_create_session_rejects_bad_input(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=FakeRunner(),
    )
    base = dict(name="demo", profile_name="mock")
    with pytest.raises(ValueError, match="prompt"):
        orchestrator.create_session(RunRequest(prompt="   ", **base))
    with pytest.raises(ValueError, match="data_file does not exist"):
        orchestrator.create_session(RunRequest(
            prompt="go", mode="data_anchored",
            data_file=str(repo / "missing.csv"), **base))


def test_create_session_rejects_time_column_absent_from_data_file(tmp_path: Path) -> None:
    # Regression: the default time_column ("t") silently mismatched any CSV
    # whose time axis had a different name (e.g. "time"), and the Explorer
    # stage only found out deep inside a subprocess with a raw KeyError.
    repo = _make_repo(tmp_path)
    (repo / "data.csv").write_text("time,X\n0,1\n1,2\n")
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=FakeRunner(),
    )
    with pytest.raises(ValueError, match="time_column 't' not found"):
        orchestrator.create_session(RunRequest(
            name="demo", prompt="go", profile_name="mock",
            mode="data_anchored", data_file=str(repo / "data.csv"),
        ))


def test_pipeline_progress_callback_reports_step_states(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo",
        prompt="discover dX/dt",
        mode="constraint_only",
        profile_name="mock",
    )
    events = []

    orchestrator.run_pipeline_with_progress(request, progress_callback=events.append)

    assert [event["step"] for event in events if event["status"] == "completed"] == planned_steps(request)
    running_steps = {event["step"] for event in events if event["status"] == "running"}
    assert {"literature", "formalizer", "validation", "ga", "report", "recapper"} <= running_steps
    assert all("label" in event for event in events)


def test_run_agent_stage_emits_tick_events_via_on_idle(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    events: list[dict] = []

    def slow_runner(command, cwd, on_idle=None, **kwargs):
        if on_idle:
            on_idle()
            on_idle()
        session_dir = _session_from_prompt(kwargs.get("input"))
        _write_agent_outputs(session_dir, "literature")
        return subprocess.CompletedProcess(command, 0, "ok", "")

    request = RunRequest(name="demo", prompt="discover dX/dt", profile_name="mock")
    orchestrator = MedaOrchestrator(
        repo_dir=repo, profiles_path=_profiles_file(tmp_path), runner=slow_runner
    )
    session_dir = orchestrator.create_session(request)

    orchestrator.run_agent_stage(
        session_dir, orchestrator.profiles["mock"], "literature", request,
        progress_callback=events.append,
    )

    ticks = [e for e in events if e.get("tick")]
    assert len(ticks) == 2
    assert all(e["step"] == "literature" and e["status"] == "running" for e in ticks)
    assert all(e.get("activity") is None for e in ticks)


def test_retry_from_step_only_reruns_ga_onward_and_deletes_stale_results(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    runner.fail_scripts.add("main.py")
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo", prompt="discover dX/dt", mode="constraint_only", profile_name="mock"
    )

    with pytest.raises(PipelineError, match="GA search failed"):
        orchestrator.run_pipeline(request)

    manifest = json.loads((Path(repo / "sessions" / "session_1") / "gui_manifest.json").read_text())
    session_dir = Path(manifest["session_dir"])
    assert manifest["steps"]["ga"]["status"] == "failed"
    literature_calls_before = sum(1 for c in runner.calls if c[:2] == ["agent", "literature"])
    formalizer_calls_before = sum(1 for c in runner.calls if c[:2] == ["agent", "formalizer"])

    runner.fail_scripts.discard("main.py")
    orchestrator.retry_from_step(session_dir, "ga", request)

    assert (session_dir / "search" / "results.json").exists()
    assert sum(1 for c in runner.calls if c[:2] == ["agent", "literature"]) == literature_calls_before
    assert sum(1 for c in runner.calls if c[:2] == ["agent", "formalizer"]) == formalizer_calls_before

    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    assert manifest["steps"]["ga"]["status"] == "completed"
    assert manifest["steps"]["ga"]["previous_attempts"][0]["status"] == "failed"
    assert manifest["steps"]["report"]["status"] == "completed"


def test_retry_from_step_applies_edited_setup_overrides_before_rerunning(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    runner.fail_scripts.add("main.py")
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo",
        prompt="discover dX/dt",
        mode="constraint_only",
        profile_name="mock",
        setup_overrides={"population_size": 10, "generations": 2},
    )
    with pytest.raises(PipelineError):
        orchestrator.run_pipeline(request)
    session_dir = Path(repo / "sessions" / "session_1")

    runner.fail_scripts.discard("main.py")
    edited_request = RunRequest(
        name="demo",
        prompt="discover dX/dt",
        mode="constraint_only",
        profile_name="mock",
        setup_overrides={"population_size": 999, "generations": 5},
    )
    orchestrator.retry_from_step(session_dir, "ga", edited_request)

    setup = yaml.safe_load((session_dir / "setup.yaml").read_text())
    assert setup["population_size"] == 999
    assert setup["generations"] == 5


def test_load_request_reconstructs_run_request_from_session_files(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "data.csv").write_text("t,X\n0,1\n1,2\n")
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=FakeRunner(),
    )
    original = RunRequest(
        name="demo",
        prompt="discover dX/dt from data",
        mode="data_anchored",
        data_file=str(repo / "data.csv"),
        weighting_strategy="tiered",
        setup_overrides={"population_size": 42, "generations": 7, "n_workers": 3},
        ground_truth="dX/dt = -X",
        profile_name="mock",
        model="opus",
    )
    session_dir = orchestrator.create_session(original)

    loaded = orchestrator.load_request(session_dir)

    assert loaded.prompt == original.prompt
    assert loaded.mode == "data_anchored"
    assert loaded.data_file == original.data_file
    assert loaded.weighting_strategy == "tiered"
    assert loaded.setup_overrides == {
        "population_size": 42, "generations": 7, "n_workers": 3, "poly_max_degree": 2,
    }
    assert loaded.ground_truth == "dX/dt = -X"
    assert loaded.profile_name == "mock"
    assert loaded.model == "opus"


def test_retry_from_step_rejects_completed_or_unplanned_step(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo", prompt="discover dX/dt", mode="constraint_only", profile_name="mock"
    )
    session_dir = orchestrator.run_pipeline(request)

    with pytest.raises(PipelineError, match="status is 'completed'"):
        orchestrator.retry_from_step(session_dir, "literature", request)
    with pytest.raises(PipelineError, match="not a planned step"):
        orchestrator.retry_from_step(session_dir, "evaluator", request)


def test_retry_from_step_second_failure_leaves_manifest_well_formed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    runner.fail_scripts.add("main.py")
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo", prompt="discover dX/dt", mode="constraint_only", profile_name="mock"
    )

    with pytest.raises(PipelineError):
        orchestrator.run_pipeline(request)
    session_dir = Path(repo / "sessions" / "session_1")

    with pytest.raises(PipelineError, match="GA search failed"):
        orchestrator.retry_from_step(session_dir, "ga", request)

    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    assert manifest["steps"]["ga"]["status"] == "failed"
    assert len(manifest["steps"]["ga"]["previous_attempts"]) == 1


def test_retry_from_step_allows_a_step_orphaned_past_its_own_timeout(tmp_path: Path) -> None:
    # Simulates a server restart mid-run: the manifest is stuck at "running"
    # forever because nothing ever recorded a final status for that step.
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo", prompt="discover dX/dt", mode="constraint_only", profile_name="mock"
    )
    session_dir = orchestrator.create_session(request)
    stale_start = (datetime.now(timezone.utc) - timedelta(seconds=1000)).isoformat()
    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    manifest["steps"]["formalizer"] = {"status": "running", "started_at": stale_start}
    write_manifest(session_dir, manifest)

    orchestrator.retry_from_step(session_dir, "formalizer", request)

    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    assert manifest["steps"]["formalizer"]["status"] == "completed"
    assert (session_dir / "problem.json").exists()


def test_retry_from_step_rejects_a_step_still_within_its_timeout(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = FakeRunner()
    orchestrator = MedaOrchestrator(
        repo_dir=repo,
        profiles_path=_profiles_file(tmp_path),
        runner=runner,
    )
    request = RunRequest(
        name="demo", prompt="discover dX/dt", mode="constraint_only", profile_name="mock"
    )
    session_dir = orchestrator.create_session(request)
    recent_start = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    manifest = json.loads((session_dir / "gui_manifest.json").read_text())
    manifest["steps"]["formalizer"] = {"status": "running", "started_at": recent_start}
    write_manifest(session_dir, manifest)

    with pytest.raises(PipelineError, match="status is 'running'"):
        orchestrator.retry_from_step(session_dir, "formalizer", request)


def test_stream_subprocess_streams_lines_and_writes_log(tmp_path: Path) -> None:
    log_path = tmp_path / "out.log"
    seen: list[str] = []
    cp = stream_subprocess(
        [sys.executable, "-c", "print('one'); print('two')"],
        cwd=str(tmp_path),
        on_line=seen.append,
        log_path=log_path,
    )

    assert cp.returncode == 0
    assert seen == ["one", "two"]
    assert log_path.read_text().splitlines() == ["one", "two"]


def test_stream_subprocess_calls_on_idle_during_silent_gaps(tmp_path: Path) -> None:
    log_path = tmp_path / "out.log"
    idle_ticks: list[None] = []
    program = "import time; print('started', flush=True); time.sleep(2.5); print('done', flush=True)"

    cp = stream_subprocess(
        [sys.executable, "-c", program],
        cwd=str(tmp_path),
        on_line=lambda _line: None,
        on_idle=lambda: idle_ticks.append(None),
        log_path=log_path,
    )

    assert cp.returncode == 0
    # ~1 idle tick per second of silence; a 2.5s gap should produce at least 2.
    assert len(idle_ticks) >= 2


def test_stream_subprocess_timeout_kills_and_preserves_partial_log(tmp_path: Path) -> None:
    import subprocess as _sub

    log_path = tmp_path / "out.log"
    program = "import time; print('started', flush=True); time.sleep(30)"
    try:
        stream_subprocess(
            [sys.executable, "-c", program],
            cwd=str(tmp_path),
            timeout=2,
            log_path=log_path,
        )
    except _sub.TimeoutExpired:
        pass
    else:
        raise AssertionError("expected TimeoutExpired")

    assert "started" in log_path.read_text()
