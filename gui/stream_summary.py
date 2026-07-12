from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_FILE_TOOL_VERBS = {
    "Read": "Reading",
    "Write": "Writing",
    "Edit": "Editing",
    "NotebookEdit": "Editing",
}

# Non-file tools worth showing a key argument for, so the activity log reads
# as "→ WebFetch url=..." instead of a bare tool name. Truncated to keep one
# call from blowing out the log line.
_TOOL_ARG_KEYS = {
    "WebFetch": "url",
    "WebSearch": "query",
    "Bash": "command",
}
_MAX_ARG_LEN = 80


def summarize_stream_line(line: str, output_mode: str) -> str | None:
    """Turn one line of agent output into a short human-readable activity string.

    Returns None for lines that carry no useful signal (blank lines, thinking-token
    pings, unparseable JSON) so the caller can skip them.
    """
    text = line.strip()
    if not text:
        return None
    if output_mode != "stream_json":
        return text[:200]
    try:
        event = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None
    return _summarize_stream_event(event)


def _summarize_stream_event(event: dict[str, Any]) -> str | None:
    etype = event.get("type")
    if etype == "assistant":
        return _summarize_assistant(event.get("message", {}) or {})
    if etype == "result":
        if event.get("is_error"):
            return f"error: {_clean(event.get('result')) or 'agent reported failure'}"
        return "completed agent turn"
    if etype == "rate_limit_event":
        return "rate limit hit — waiting"
    return None


def _summarize_assistant(message: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for block in message.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use":
            parts.append(_summarize_tool_use(block))
        elif block.get("type") == "text":
            snippet = _first_line(block.get("text"))
            if snippet:
                parts.append(snippet[:120])
    parts = [part for part in parts if part]
    return "   ".join(parts) if parts else None


def _summarize_tool_use(block: dict[str, Any]) -> str:
    name = str(block.get("name", "tool"))
    tool_input = block.get("input", {}) or {}
    if name in _FILE_TOOL_VERBS:
        raw_path = (
            tool_input.get("file_path")
            or tool_input.get("path")
            or tool_input.get("notebook_path")
            or ""
        )
        target = Path(str(raw_path)).name if raw_path else ""
        return f"→ {_FILE_TOOL_VERBS[name]} {target}".strip()
    arg_key = _TOOL_ARG_KEYS.get(name)
    if arg_key and tool_input.get(arg_key):
        value = str(tool_input[arg_key])
        if len(value) > _MAX_ARG_LEN:
            value = value[: _MAX_ARG_LEN - 1] + "…"
        return f"→ {name} {arg_key}={value}"
    return f"→ {name}"


def extract_error(output: str, output_mode: str) -> str:
    """Pull the most informative error message out of captured step output."""
    if output_mode == "stream_json":
        message = _last_result_message(output)
        if message:
            return message
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else "no output captured"


def _last_result_message(output: str) -> str:
    message = ""
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            result = _clean(event.get("result"))
            if result:
                message = result
    return message


def _first_line(value: Any) -> str:
    cleaned = _clean(value)
    return cleaned.splitlines()[0] if cleaned else ""


def _clean(value: Any) -> str:
    return str(value).strip() if value else ""
