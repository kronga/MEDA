from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
from string import Formatter
from typing import Any

import yaml


SUPPORTED_PROMPT_DELIVERY = {"stdin", "file_argument", "none"}


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    command_template: str
    cwd: str
    prompt_delivery: str
    timeout_seconds: int
    required_env: tuple[str, ...]
    output_mode: str

    @classmethod
    def from_mapping(cls, name: str, raw: dict[str, Any]) -> "AgentProfile":
        delivery = str(raw.get("prompt_delivery", "stdin"))
        if delivery not in SUPPORTED_PROMPT_DELIVERY:
            raise ValueError(
                f"profile {name!r} has unsupported prompt_delivery {delivery!r}"
            )
        return cls(
            name=name,
            description=str(raw.get("description", "")),
            command_template=str(raw["command_template"]),
            cwd=str(raw.get("cwd", "{repo_dir}")),
            prompt_delivery=delivery,
            timeout_seconds=int(raw.get("timeout_seconds", 1800)),
            required_env=tuple(str(v) for v in raw.get("required_env", []) or []),
            output_mode=str(raw.get("output_mode", "text")),
        )

    def missing_env(self) -> list[str]:
        return [key for key in self.required_env if not os.environ.get(key)]

    def render_command(self, placeholders: dict[str, str]) -> list[str]:
        rendered = _render_template(self.command_template, placeholders)
        return shlex.split(rendered)

    def render_cwd(self, placeholders: dict[str, str]) -> Path:
        return Path(_render_template(self.cwd, placeholders))


def wrap_in_sandbox(command: list[str], session_dir: Path) -> list[str]:
    """Confine `command` to read-only filesystem access, read-write under `session_dir`.

    Uses bwrap (bubblewrap): the whole filesystem is bind-mounted read-only
    (a narrower ro-bind of just the repo would also block the CLI's own
    binaries, DNS resolution, and TLS certs, which live outside it), then
    `session_dir` gets a later, overriding read-write bind — bwrap applies
    binds in order, so the more specific rw bind wins for paths under it.
    `/tmp` is a fresh, empty tmpfs (isolated from the host's real /tmp, not a
    passthrough) so agents have scratch space without touching the host.
    `~/.claude/session-env` and `~/.cache/uv` also get fresh tmpfs mounts:
    the Bash tool `mkdir`s a per-session directory under the former on first
    use, and `uv run` unconditionally touches the latter (`CACHEDIR.TAG`)
    even when nothing needs installing — both fail with EROFS otherwise
    (confirmed by live sandboxed runs, including one where the Explorer
    stage's `uv run python explore_baseline.py` call failed this way). Both
    binds are scoped to exactly those subdirectories so the rest of
    `~/.claude` (skills, config, credentials) and `~/.cache` stays read-only.
    Network is left unshared since the literature stage needs
    WebFetch/WebSearch.
    """
    home = Path.home()
    return [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--tmpfs", str(home / ".claude" / "session-env"),
        "--tmpfs", str(home / ".cache" / "uv"),
        "--bind", str(session_dir), str(session_dir),
        "--",
        *command,
    ]


def load_profiles(path: Path) -> dict[str, AgentProfile]:
    with path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    profiles = raw.get("profiles", raw)
    if not isinstance(profiles, dict):
        raise ValueError(f"profile file {path} must contain a mapping")
    return {
        name: AgentProfile.from_mapping(name, body)
        for name, body in profiles.items()
    }


def _render_template(template: str, placeholders: dict[str, str]) -> str:
    names = {
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name
    }
    missing = sorted(name for name in names if name not in placeholders)
    if missing:
        raise KeyError(f"missing placeholder(s): {', '.join(missing)}")
    return template.format(**placeholders)
