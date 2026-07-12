from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import select
import subprocess
import threading
import time
from typing import Any, Callable

import pandas as pd
import yaml

from .agent_profiles import AgentProfile, load_profiles, wrap_in_sandbox
from .manifest import is_orphaned_running, now, read_manifest, write_manifest
from .stream_summary import extract_error, summarize_stream_line


REPO_DIR = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_DIR / "skills" / "meda"
SCRIPTS_DIR = SKILL_DIR / "scripts"
DEFAULT_PROFILES_PATH = Path(__file__).with_name("agent_profiles.yaml")
ProgressCallback = Callable[[dict[str, Any]], None]


AGENT_STAGES = {
    "explorer": {
        "agent_file": SKILL_DIR / "agents" / "explorer.md",
        "required_outputs": ["eda/data_exploration.md", "eda/explore_output.json"],
        "inputs": ["context.md", "setup.yaml", "data_file"],
    },
    "literature": {
        "agent_file": SKILL_DIR / "agents" / "literature.md",
        "required_outputs": ["lit_review.md"],
        "inputs": ["context.md", "setup.yaml"],
    },
    "formalizer": {
        "agent_file": SKILL_DIR / "agents" / "formalizer.md",
        "required_outputs": ["problem.json", "constraints.md"],
        "inputs": ["context.md", "setup.yaml", "lit_review.md"],
    },
    "recapper": {
        "agent_file": SKILL_DIR / "agents" / "recapper.md",
        "required_outputs": ["recap.md"],
        "inputs": ["context.md", "setup.yaml", "search/results.json", "report/diagnostics.json"],
    },
    "evaluator": {
        "agent_file": SKILL_DIR / "agents" / "evaluator.md",
        "required_outputs": ["eval_inputs.json", "metrics.md"],
        "inputs": ["context.md", "setup.yaml", "search/results.json", "ground_truth.md"],
    },
}


STEP_LABELS = {
    "setup": "Create session files",
    "explorer": "Explore input data",
    "literature": "Run Literature agent",
    "formalizer": "Run Formalizer agent",
    "sync_variables": "Sync variables with formalizer output",
    "validation": "Validate problem specification",
    "validation_retry": "Re-validate formalizer fix",
    "ga": "Run genetic search",
    "report": "Generate report diagnostics",
    "recapper": "Run Recapper agent",
    "evaluator": "Run Evaluator agent",
    "evaluation_metrics": "Compute evaluation metrics",
}


# Every agent stage needs to read/write session files and invoke the
# pipeline's baseline scripts via Bash; only the literature stage additionally
# needs live web access, so it's the only one granted it (see literature.md).
_ALLOWED_TOOLS_BASE = ("Read", "Write", "Edit", "Bash")
_ALLOWED_TOOLS_EXTRA = {
    "literature": ("WebFetch", "WebSearch"),
}


def allowed_tools_for_stage(stage: str) -> str:
    tools = _ALLOWED_TOOLS_BASE + _ALLOWED_TOOLS_EXTRA.get(stage, ())
    return ",".join(tools)


def stream_subprocess(
    command: list[str],
    cwd: str,
    input: str | None = None,
    capture_output: bool = True,
    text: bool = True,
    timeout: int | None = None,
    on_line: Callable[[str], None] | None = None,
    on_idle: Callable[[], None] | None = None,
    log_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """subprocess.run-compatible runner that streams output line by line.

    Each stdout line (stderr is merged in) is appended to ``log_path`` immediately
    and passed to ``on_line`` as it arrives, so callers get live progress and the
    log file stays populated even if the process is killed. Honors ``timeout`` as a
    hard wall-clock limit even when the child is silent. ``on_idle`` fires roughly
    once per second whenever the child has produced no new output — driving a live
    elapsed-time display in the GUI even during long silent gaps (a web search, a
    long "thinking" pause) between activity lines.
    """
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    # Feed stdin from a background thread. Writing a large prompt inline before
    # draining stdout can deadlock: the child may fill the stdout pipe (blocking
    # its own write) while we block on stdin.write.
    stdin_thread: threading.Thread | None = None
    if input is not None and proc.stdin is not None:
        def _feed_stdin() -> None:
            try:
                proc.stdin.write(input)
                proc.stdin.close()
            except (BrokenPipeError, ValueError):
                pass  # child exited early / stream already closed
        stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
        stdin_thread.start()

    collected: list[str] = []
    deadline = time.monotonic() + timeout if timeout else None
    log_handle = log_path.open("w") if log_path else None
    try:
        while True:
            if deadline and time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(
                    command, timeout, output="".join(collected)
                )
            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if not ready:
                if on_idle:
                    on_idle()
                continue
            line = proc.stdout.readline()
            if line == "":
                break
            collected.append(line)
            if log_handle:
                log_handle.write(line)
                log_handle.flush()
            if on_line:
                on_line(line.rstrip("\n"))
        proc.wait()
    finally:
        # Reap the child and close its pipes on every exit path — timeout,
        # normal completion, or an on_line callback raising — so neither the
        # process nor its stdout fd leaks.
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if stdin_thread is not None:
            stdin_thread.join(timeout=1.0)
        if log_handle:
            log_handle.close()
    return subprocess.CompletedProcess(command, proc.returncode, "".join(collected), "")


def planned_steps(request: "RunRequest") -> list[str]:
    steps = ["setup"]
    if request.mode == "data_anchored":
        steps.append("explorer")
    steps.extend(
        ["literature", "formalizer", "sync_variables", "validation", "ga", "report", "recapper"]
    )
    if request.ground_truth:
        steps.extend(["evaluator", "evaluation_metrics"])
    return steps


@dataclass
class RunRequest:
    name: str
    prompt: str
    mode: str = "constraint_only"
    data_file: str | None = None
    time_column: str = "t"
    weighting_strategy: str = "equi_weighted"
    setup_overrides: dict[str, Any] = field(default_factory=dict)
    ground_truth: str | None = None
    profile_name: str = "claude"
    custom_command: str | None = None
    model: str = "sonnet"


class PipelineError(RuntimeError):
    pass


class MedaOrchestrator:
    def __init__(
        self,
        repo_dir: Path = REPO_DIR,
        profiles_path: Path = DEFAULT_PROFILES_PATH,
        runner: Callable[..., subprocess.CompletedProcess[str]] = stream_subprocess,
    ) -> None:
        self.repo_dir = repo_dir
        self.skill_dir = repo_dir / "skills" / "meda"
        self.scripts_dir = self.skill_dir / "scripts"
        self.profiles = load_profiles(profiles_path)
        self.runner = runner

    def create_session(self, request: RunRequest) -> Path:
        if request.mode not in {"constraint_only", "data_anchored"}:
            raise ValueError("mode must be constraint_only or data_anchored")
        if request.mode == "data_anchored" and not request.data_file:
            raise ValueError("data_anchored mode requires a data_file")
        if request.data_file and not Path(request.data_file).exists():
            raise ValueError(f"data_file does not exist: {request.data_file}")
        if not request.prompt.strip():
            raise ValueError("prompt must not be empty")
        self._validate_time_column(request)

        session_dir = self._next_session_dir()
        (session_dir / "logs").mkdir(parents=True, exist_ok=True)
        (session_dir / "agent_prompts").mkdir(exist_ok=True)
        (session_dir / "search").mkdir(exist_ok=True)
        (session_dir / "report" / "figures").mkdir(parents=True, exist_ok=True)

        setup = self._default_setup()
        setup.update(request.setup_overrides)
        setup["mode"] = request.mode
        setup["variables"] = self._seed_variables(request)
        setup["weighting_strategy"] = request.weighting_strategy
        setup["time_column"] = request.time_column
        setup["checkpoint_file"] = "search/checkpoint.json"
        if request.data_file:
            setup["data_file"] = request.data_file
        with (session_dir / "setup.yaml").open("w") as fh:
            yaml.safe_dump(setup, fh, sort_keys=False)

        context = {
            "problem": {
                "name": request.name,
                "prompt": request.prompt,
                "mode": request.mode,
                "data_file": request.data_file,
                "time_column": request.time_column if request.data_file else None,
            }
        }
        with (session_dir / "context.md").open("w") as fh:
            fh.write("# MEDA GUI Context\n\n")
            fh.write("```yaml\n")
            yaml.safe_dump(context, fh, sort_keys=False)
            fh.write("```\n")

        if request.ground_truth:
            (session_dir / "ground_truth.md").write_text(request.ground_truth)

        manifest = {
            "schema_version": 1,
            "session_dir": str(session_dir),
            "repo_dir": str(self.repo_dir),
            "created_at": now(),
            "request": {
                "name": request.name,
                "prompt": request.prompt,
                "mode": request.mode,
                "profile_name": request.profile_name,
                "custom_command": request.custom_command,
                "model": request.model,
                "data_file": request.data_file,
                "time_column": request.time_column,
                "weighting_strategy": request.weighting_strategy,
                "ground_truth_supplied": bool(request.ground_truth),
            },
            "steps": {},
        }
        write_manifest(session_dir, manifest)
        return session_dir

    def load_request(self, session_dir: Path) -> RunRequest:
        """Reconstruct the RunRequest that produced `session_dir`, from disk.

        Used by the GUI's "Edit settings" / retry flow to prefill the
        settings panel and to build the retry request — the manifest and
        setup.yaml are the durable record, not anything held in memory.
        """
        manifest = read_manifest(session_dir)
        req_info = manifest.get("request", {})
        setup = yaml.safe_load((session_dir / "setup.yaml").read_text())
        ground_truth_path = session_dir / "ground_truth.md"
        mode = setup.get("mode", "constraint_only")
        return RunRequest(
            name=req_info.get("name", session_dir.name),
            prompt=req_info.get("prompt", ""),
            mode=mode,
            data_file=setup.get("data_file") if mode == "data_anchored" else None,
            time_column=setup.get("time_column", "t"),
            weighting_strategy=setup.get("weighting_strategy", "equi_weighted"),
            setup_overrides={
                "population_size": setup.get("population_size", 200),
                "generations": setup.get("generations", 100),
                "n_workers": setup.get("n_workers", 10),
                "poly_max_degree": setup.get("poly_max_degree", 2),
            },
            ground_truth=ground_truth_path.read_text() if ground_truth_path.exists() else None,
            profile_name=req_info.get("profile_name", "claude"),
            custom_command=req_info.get("custom_command"),
            model=req_info.get("model", "sonnet"),
        )

    def run_pipeline(self, request: RunRequest) -> Path:
        return self.run_pipeline_with_progress(request)

    def run_pipeline_with_progress(
        self,
        request: RunRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        session_dir = self.create_session(request)
        self._record_step(
            session_dir,
            "setup",
            {"status": "completed", "finished_at": now()},
            progress_callback=progress_callback,
        )
        profile = self._profile(request)
        for step in planned_steps(request)[1:]:
            self._run_planned_step(session_dir, step, profile, request, progress_callback)
        return session_dir

    def retry_from_step(
        self,
        session_dir: Path,
        step: str,
        request: RunRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        """Re-run `step` and everything after it, reusing earlier steps' artifacts.

        Deletes the stale output of every step being retried, archives each
        one's manifest entry under `previous_attempts` (keeping failure
        history without pretending the current status still reflects it), and
        re-runs from `step` onward through the same stage runners a fresh
        pipeline uses.
        """
        steps = planned_steps(request)
        if step not in steps:
            raise PipelineError(f"{step!r} is not a planned step for this request")

        manifest = read_manifest(session_dir)
        step_record = manifest.get("steps", {}).get(step, {})
        current_status = step_record.get("status")
        profile = self._profile(request)
        orphaned = is_orphaned_running(step_record, self.step_timeout_seconds(step, profile))
        if current_status not in {"failed", "timeout"} and not orphaned:
            raise PipelineError(
                f"cannot retry step {step!r}: status is {current_status!r}, "
                "expected 'failed' or 'timeout' (or a 'running' step stuck past "
                "its own timeout, e.g. from a server restart mid-run)"
            )

        retry_steps = steps[steps.index(step):]
        for retry_step in retry_steps:
            self._delete_step_outputs(session_dir, retry_step)
            self._archive_step_attempt(manifest, retry_step)
        write_manifest(session_dir, manifest)
        self._apply_request_to_setup(session_dir, request)

        for retry_step in retry_steps:
            self._run_planned_step(session_dir, retry_step, profile, request, progress_callback)
        return session_dir

    _SCRIPT_STEP_TIMEOUTS = {
        "sync_variables": 60,
        "validation": 300,
        "validation_retry": 300,
        "ga": 7200,
        "report": 1800,
        "evaluation_metrics": 600,
    }

    def step_timeout_seconds(self, step: str, profile: AgentProfile) -> float:
        if step in AGENT_STAGES:
            return profile.timeout_seconds
        return self._SCRIPT_STEP_TIMEOUTS.get(step, 1800)

    def _apply_request_to_setup(self, session_dir: Path, request: RunRequest) -> None:
        """Sync setup.yaml's overridable fields from `request` before a retry.

        run_ga/run_validation/run_report read population_size, generations,
        n_workers, mode, weighting_strategy, and data_file from setup.yaml on
        disk, not from `request` directly — an edited-settings retry
        would silently have no effect on those scripts without this.
        """
        self._validate_time_column(request)
        setup_path = session_dir / "setup.yaml"
        setup = yaml.safe_load(setup_path.read_text())
        setup["mode"] = request.mode
        setup["weighting_strategy"] = request.weighting_strategy
        setup["time_column"] = request.time_column
        if request.data_file:
            setup["data_file"] = request.data_file
        setup.update(request.setup_overrides)
        with setup_path.open("w") as fh:
            yaml.safe_dump(setup, fh, sort_keys=False)
        if request.ground_truth:
            (session_dir / "ground_truth.md").write_text(request.ground_truth)

    def _run_planned_step(
        self,
        session_dir: Path,
        step: str,
        profile: AgentProfile,
        request: RunRequest,
        progress_callback: ProgressCallback | None,
    ) -> None:
        if step in AGENT_STAGES:
            self.run_agent_stage(session_dir, profile, step, request, progress_callback=progress_callback)
        elif step == "sync_variables":
            self._sync_setup_variables(session_dir, progress_callback=progress_callback)
        elif step == "validation":
            self.run_validation(session_dir, request, progress_callback=progress_callback)
        elif step == "ga":
            self.run_ga(session_dir, request, progress_callback=progress_callback)
        elif step == "report":
            self.run_report(session_dir, progress_callback=progress_callback)
        elif step == "evaluation_metrics":
            self.run_evaluation_metrics(session_dir, progress_callback=progress_callback)
        else:
            raise PipelineError(f"unknown pipeline step: {step!r}")

    def _delete_step_outputs(self, session_dir: Path, step: str) -> None:
        outputs = {
            "ga": ["search/results.json", "search/checkpoint.json"],
            "report": ["report/diagnostics.json", "report/summary.md"],
            "evaluation_metrics": ["metrics.json"],
        }.get(step, AGENT_STAGES.get(step, {}).get("required_outputs", []))
        for rel in outputs:
            path = session_dir / rel
            if path.exists():
                path.unlink()
        if step == "report":
            for figure in (session_dir / "report" / "figures").glob("*"):
                if figure.is_file():
                    figure.unlink()

    def _archive_step_attempt(self, manifest: dict[str, Any], step: str) -> None:
        steps = manifest.setdefault("steps", {})
        current = steps.get(step)
        if current is None:
            return
        attempts = current.pop("previous_attempts", [])
        attempts.append(dict(current))
        steps[step] = {"previous_attempts": attempts}

    def run_agent_stage(
        self,
        session_dir: Path,
        profile: AgentProfile,
        stage: str,
        request: RunRequest,
        extra_message: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        spec = AGENT_STAGES[stage]
        missing_env = profile.missing_env()
        if missing_env:
            raise PipelineError(
                f"profile {profile.name!r} is missing environment variables: "
                + ", ".join(missing_env)
            )

        prompt_path = session_dir / "agent_prompts" / f"{stage}.md"
        prompt_text = self._stage_prompt(session_dir, stage, request, extra_message)
        prompt_path.write_text(prompt_text)
        log_path = session_dir / "logs" / f"{stage}.log"
        placeholders = self._placeholders(session_dir, stage, prompt_path, log_path, request)
        command = profile.render_command(placeholders)
        cwd = profile.render_cwd(placeholders)
        if profile.name == "claude":
            command = wrap_in_sandbox(command, session_dir)

        cp = self._run_step(
            session_dir=session_dir,
            step=stage,
            command=command,
            cwd=cwd,
            log_path=log_path,
            timeout=profile.timeout_seconds,
            input_text=prompt_text if profile.prompt_delivery == "stdin" else None,
            kind="agent",
            profile=profile.name,
            output_mode=profile.output_mode,
            progress_callback=progress_callback,
        )
        if cp.returncode != 0:
            detail = extract_error(cp.stdout or "", profile.output_mode)
            raise PipelineError(f"{stage} agent failed: {detail}\nLog: {log_path}")
        missing = self._missing_outputs(session_dir, spec["required_outputs"])
        if missing:
            raise PipelineError(f"{stage} did not produce required artifacts: {missing}")

    def run_validation(
        self,
        session_dir: Path,
        request: RunRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        command = [
            "uv",
            "run",
            "python",
            str(self.scripts_dir / "validation.py"),
            "--setup",
            str(session_dir / "setup.yaml"),
            "--problem",
            str(session_dir / "problem.json"),
        ]
        if request.mode == "data_anchored" and request.data_file:
            command += ["--data", request.data_file]
        cp = self._run_step(
            session_dir,
            "validation",
            command,
            self.repo_dir,
            session_dir / "logs" / "validation.log",
            300,
            kind="script",
            progress_callback=progress_callback,
        )
        if cp.returncode != 0:
            profile = self._profile(request)
            err = (cp.stderr or cp.stdout or "").strip()
            self.run_agent_stage(
                session_dir,
                profile,
                "formalizer",
                request,
                extra_message=(
                    "The validator failed. Fix only problem.json and constraints.md, "
                    "then stop.\n\nValidator output:\n"
                    + err
                ),
                progress_callback=progress_callback,
            )
            cp = self._run_step(
                session_dir,
                "validation_retry",
                command,
                self.repo_dir,
                session_dir / "logs" / "validation_retry.log",
                300,
                kind="script",
                progress_callback=progress_callback,
            )
            if cp.returncode != 0:
                detail = extract_error(cp.stdout or "", "text")
                raise PipelineError(
                    f"validation failed after one formalizer retry: {detail}"
                )

    def run_ga(
        self,
        session_dir: Path,
        request: RunRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        command = [
            "uv",
            "run",
            "python",
            str(self.scripts_dir / "main.py"),
            "--setup",
            str(session_dir / "setup.yaml"),
            "--problem",
            str(session_dir / "problem.json"),
            "--mode",
            request.mode,
            "--output",
            str(session_dir / "search" / "results.json"),
        ]
        if request.mode == "data_anchored" and request.data_file:
            command += ["--data", request.data_file]
        cp = self._run_step(
            session_dir,
            "ga",
            command,
            self.repo_dir,
            session_dir / "logs" / "runner.log",
            7200,
            kind="script",
            progress_callback=progress_callback,
        )
        if cp.returncode != 0:
            raise PipelineError(f"GA search failed: {extract_error(cp.stdout or '', 'text')}")
        if self._missing_outputs(session_dir, ["search/results.json"]):
            raise PipelineError("GA did not produce search/results.json")

    def run_report(
        self,
        session_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        command = [
            "uv",
            "run",
            "python",
            str(self.scripts_dir / "report_baseline.py"),
            "--setup",
            str(session_dir / "setup.yaml"),
            "--results",
            str(session_dir / "search" / "results.json"),
            "--context",
            str(session_dir / "context.md"),
            "--lit-review",
            str(session_dir / "lit_review.md"),
            "--figures-dir",
            str(session_dir / "report" / "figures"),
            "--diagnostics",
            str(session_dir / "report" / "diagnostics.json"),
            "--summary",
            str(session_dir / "report" / "summary.md"),
        ]
        cp = self._run_step(
            session_dir,
            "report",
            command,
            self.repo_dir,
            session_dir / "logs" / "report_baseline.log",
            1800,
            kind="script",
            progress_callback=progress_callback,
        )
        if cp.returncode != 0:
            raise PipelineError(
                f"report generation failed: {extract_error(cp.stdout or '', 'text')}"
            )
        missing = self._missing_outputs(
            session_dir, ["report/diagnostics.json", "report/summary.md"]
        )
        if missing:
            raise PipelineError(f"report did not produce required artifacts: {missing}")

    def run_evaluation_metrics(
        self,
        session_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        if not (session_dir / "eval_inputs.json").exists():
            return
        command = [
            "uv",
            "run",
            "python",
            str(self.scripts_dir / "evaluation_metrics.py"),
            "--results",
            str(session_dir / "search" / "results.json"),
            "--eval-inputs",
            str(session_dir / "eval_inputs.json"),
            "--out",
            str(session_dir / "metrics.json"),
        ]
        cp = self._run_step(
            session_dir,
            "evaluation_metrics",
            command,
            self.repo_dir,
            session_dir / "logs" / "evaluation.log",
            600,
            kind="script",
            progress_callback=progress_callback,
        )
        if cp.returncode != 0:
            raise PipelineError(
                f"evaluation metric computation failed: {extract_error(cp.stdout or '', 'text')}"
            )

    def _run_step(
        self,
        session_dir: Path,
        step: str,
        command: list[str],
        cwd: Path,
        log_path: Path,
        timeout: int,
        input_text: str | None = None,
        kind: str = "script",
        profile: str | None = None,
        output_mode: str = "text",
        progress_callback: ProgressCallback | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self._record_step(
            session_dir,
            step,
            {"status": "running", "started_at": now()},
            progress_callback=progress_callback,
        )
        on_line = self._make_line_handler(
            session_dir, step, output_mode, progress_callback
        )
        on_idle = self._make_idle_handler(session_dir, step, progress_callback)
        try:
            cp = self.runner(
                command,
                cwd=str(cwd),
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                on_line=on_line,
                on_idle=on_idle,
                log_path=log_path,
            )
        except subprocess.TimeoutExpired as exc:
            log_path.write_text((exc.stdout or "") + "\n" + (exc.stderr or ""))
            self._record_step(
                session_dir,
                step,
                {
                    "status": "timeout",
                    "finished_at": now(),
                    "command": command,
                    "cwd": str(cwd),
                    "log": str(log_path),
                    "kind": kind,
                    "profile": profile,
                    "exit_code": None,
                },
                progress_callback=progress_callback,
            )
            raise

        log_path.write_text((cp.stdout or "") + ("\n" if cp.stdout and cp.stderr else "") + (cp.stderr or ""))
        self._record_step(
            session_dir,
            step,
            {
                "status": "completed" if cp.returncode == 0 else "failed",
                "finished_at": now(),
                "command": command,
                "cwd": str(cwd),
                "log": str(log_path),
                "kind": kind,
                "profile": profile,
                "exit_code": cp.returncode,
            },
            progress_callback=progress_callback,
        )
        return cp

    def _validate_time_column(self, request: RunRequest) -> None:
        """Fail fast if time_column isn't an actual column of data_file.

        Without this, a mismatched time_column (e.g. the "t" default against a
        CSV whose time column is named "time") only surfaces deep inside the
        Explorer stage's subprocess as a raw pandas KeyError, after an agent
        has already been spent on it.
        """
        if request.mode != "data_anchored" or not request.data_file:
            return
        columns = pd.read_csv(request.data_file, nrows=0).columns
        if request.time_column not in columns:
            raise ValueError(
                f"time_column {request.time_column!r} not found in data_file "
                f"columns: {list(columns)}"
            )

    def _seed_variables(self, request: RunRequest) -> list[dict[str, str]]:
        """Seed setup.yaml's variables before any agent has run.

        This is only a placeholder: the Formalizer is the real authority on
        what variables the system needs, and `_sync_setup_variables` rewrites
        this list from its actual output once it runs. In data_anchored mode
        the CSV header is a real, verifiable seed the Explorer stage can use
        immediately; in constraint_only mode nothing reads this before the
        sync, so a single inert placeholder is enough.
        """
        if request.mode == "data_anchored" and request.data_file:
            columns = pd.read_csv(request.data_file, nrows=0).columns
            return [
                {"name": str(col), "description": ""}
                for col in columns
                if col != request.time_column
            ]
        return [
            {
                "name": "X",
                "description": "placeholder — replaced after the formalizer stage",
            }
        ]

    def _sync_setup_variables(
        self,
        session_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        """Rewrite setup.yaml's variables to match the Formalizer's ode_variables.

        Runs after the formalizer stage and before validation so the two files
        agree by construction, instead of the GUI's early, user-unconfirmed
        guess being treated as a contract the Formalizer's real output must
        match.
        """
        self._record_step(
            session_dir,
            "sync_variables",
            {"status": "running", "started_at": now()},
            progress_callback=progress_callback,
        )
        with (session_dir / "problem.json").open() as fh:
            problem = json.load(fh)
        ode_variables = problem.get("ode_variables") or []

        setup_path = session_dir / "setup.yaml"
        with setup_path.open() as fh:
            setup = yaml.safe_load(fh)
        setup["variables"] = [{"name": v, "description": ""} for v in ode_variables]
        with setup_path.open("w") as fh:
            yaml.safe_dump(setup, fh, sort_keys=False)

        self._record_step(
            session_dir,
            "sync_variables",
            {"status": "completed", "finished_at": now()},
            progress_callback=progress_callback,
        )

    def _default_setup(self) -> dict[str, Any]:
        with (self.skill_dir / "setup.default.yaml").open() as fh:
            return yaml.safe_load(fh)

    def _next_session_dir(self) -> Path:
        sessions = self.repo_dir / "sessions"
        sessions.mkdir(exist_ok=True)
        max_n = 0
        for path in sessions.glob("session_*"):
            if path.is_dir():
                suffix = path.name.removeprefix("session_")
                if suffix.isdigit():
                    max_n = max(max_n, int(suffix))
        # Claim the directory atomically. mkdir(exist_ok=False) raises if a
        # concurrent run already took this N, so we bump and retry instead of
        # silently sharing — and clobbering — one session directory.
        n = max_n + 1
        while True:
            candidate = sessions / f"session_{n}"
            try:
                candidate.mkdir(exist_ok=False)
                return candidate
            except FileExistsError:
                n += 1

    def _profile(self, request: RunRequest) -> AgentProfile:
        profile = self.profiles[request.profile_name]
        if request.profile_name == "custom" and request.custom_command:
            placeholders = {"custom_command": request.custom_command}
            return AgentProfile(
                name=profile.name,
                description=profile.description,
                command_template=profile.command_template.format(**placeholders),
                cwd=profile.cwd,
                prompt_delivery=profile.prompt_delivery,
                timeout_seconds=profile.timeout_seconds,
                required_env=profile.required_env,
                output_mode=profile.output_mode,
            )
        return profile

    def _stage_prompt(
        self,
        session_dir: Path,
        stage: str,
        request: RunRequest,
        extra_message: str | None,
    ) -> str:
        spec = AGENT_STAGES[stage]
        lines = [
            f"# MEDA Stage: {stage}",
            "",
            f"Stage name: {stage}",
            f"Agent instruction file: {spec['agent_file']}",
            f"Session directory: {session_dir}",
            "",
            "Read the agent instruction file yourself before acting.",
            "Write only the expected artifacts for this stage inside the session directory.",
            "Do not treat final chat text as an output artifact.",
            "",
            "Required inputs:",
            *[f"- {item}" for item in spec["inputs"]],
            "",
            "Required output artifacts:",
            *[f"- {item}" for item in spec["required_outputs"]],
            "",
            f"Original user prompt: {request.prompt}",
        ]
        if stage in {"recapper", "evaluator"} and (session_dir / "ground_truth.md").exists():
            lines += ["", "Ground truth is available only for this post-search stage: ground_truth.md"]
        if extra_message:
            lines += ["", "Additional instruction:", extra_message]
        return "\n".join(lines) + "\n"

    def _placeholders(
        self,
        session_dir: Path,
        stage: str,
        prompt_path: Path,
        log_path: Path,
        request: RunRequest,
    ) -> dict[str, str]:
        return {
            "repo_dir": str(self.repo_dir),
            "session_dir": str(session_dir),
            "agent_file": str(AGENT_STAGES[stage]["agent_file"]),
            "stage": stage,
            "prompt_file": str(prompt_path),
            "log_file": str(log_path),
            "data_file": request.data_file or "",
            "custom_command": request.custom_command or "",
            "allowed_tools": allowed_tools_for_stage(stage),
            "model": request.model,
        }

    def _missing_outputs(self, session_dir: Path, outputs: list[str]) -> list[str]:
        missing = []
        for item in outputs:
            path = session_dir / item
            if not path.exists() or (path.is_file() and path.stat().st_size == 0):
                missing.append(item)
        return missing

    def _record_step(
        self,
        session_dir: Path,
        step: str,
        update: dict[str, Any],
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        manifest = read_manifest(session_dir)
        current = manifest.setdefault("steps", {}).get(step, {})
        current.update(update)
        manifest["steps"][step] = current
        write_manifest(session_dir, manifest)
        self._emit_progress(session_dir, step, current, progress_callback)

    def _make_line_handler(
        self,
        session_dir: Path,
        step: str,
        output_mode: str,
        progress_callback: ProgressCallback | None,
    ) -> Callable[[str], None] | None:
        if progress_callback is None:
            return None

        def handle(line: str) -> None:
            summary = summarize_stream_line(line, output_mode)
            if not summary:
                return
            self._emit_progress(
                session_dir,
                step,
                {"status": "running", "activity": summary},
                progress_callback,
            )

        return handle

    def _make_idle_handler(
        self,
        session_dir: Path,
        step: str,
        progress_callback: ProgressCallback | None,
    ) -> Callable[[], None] | None:
        if progress_callback is None:
            return None

        def handle() -> None:
            self._emit_progress(
                session_dir,
                step,
                {"status": "running", "tick": True},
                progress_callback,
            )

        return handle

    def _emit_progress(
        self,
        session_dir: Path,
        step: str,
        state: dict[str, Any],
        progress_callback: ProgressCallback | None,
    ) -> None:
        if progress_callback is None:
            return
        progress_callback(
            {
                "session_dir": str(session_dir),
                "step": step,
                "label": STEP_LABELS.get(step, step.replace("_", " ").title()),
                "status": state.get("status"),
                "timestamp": state.get("finished_at") or state.get("started_at") or now(),
                "log": state.get("log"),
                "tick": state.get("tick", False),
                "exit_code": state.get("exit_code"),
                "activity": state.get("activity"),
            }
        )
