from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.stream_summary import extract_error, summarize_stream_line


def _tool_use_line(name: str, tool_input: dict) -> str:
    return json.dumps(
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": name, "input": tool_input}]}}
    )


def test_summarize_stream_line_maps_tool_use_and_result() -> None:
    write = json.dumps(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "/a/b/lit_review.md"}}
                ]
            },
        }
    )
    assert summarize_stream_line(write, "stream_json") == "→ Writing lit_review.md"

    fetch = _tool_use_line("WebFetch", {})
    assert summarize_stream_line(fetch, "stream_json") == "→ WebFetch"

    error = json.dumps({"type": "result", "is_error": True, "result": "You've hit your session limit"})
    assert summarize_stream_line(error, "stream_json") == "error: You've hit your session limit"

    # thinking pings and blank lines carry no signal
    assert summarize_stream_line(json.dumps({"type": "system", "subtype": "thinking_tokens"}), "stream_json") is None
    assert summarize_stream_line("", "stream_json") is None

    # plain text mode passes the line through
    assert summarize_stream_line("generation 5/100", "text") == "generation 5/100"


def test_summarize_tool_use_shows_key_argument_for_web_and_bash_tools() -> None:
    fetch = _tool_use_line("WebFetch", {"url": "https://example.com/paper"})
    assert summarize_stream_line(fetch, "stream_json") == "→ WebFetch url=https://example.com/paper"

    search = _tool_use_line("WebSearch", {"query": "SIR model literature"})
    assert summarize_stream_line(search, "stream_json") == "→ WebSearch query=SIR model literature"

    bash = _tool_use_line("Bash", {"command": "uv run pytest tests/"})
    assert summarize_stream_line(bash, "stream_json") == "→ Bash command=uv run pytest tests/"


def test_summarize_tool_use_truncates_long_arguments() -> None:
    long_command = "x" * 200
    bash = _tool_use_line("Bash", {"command": long_command})
    summary = summarize_stream_line(bash, "stream_json")
    assert summary.startswith("→ Bash command=")
    assert len(summary) < len(long_command)
    assert summary.endswith("…")


def test_summarize_tool_use_unmapped_tool_shows_bare_name_without_crashing() -> None:
    custom = _tool_use_line("SomeCustomTool", {"anything": "goes here"})
    assert summarize_stream_line(custom, "stream_json") == "→ SomeCustomTool"


def test_summarize_tool_use_missing_argument_falls_back_to_bare_name() -> None:
    fetch = _tool_use_line("WebFetch", {"not_url": "irrelevant"})
    assert summarize_stream_line(fetch, "stream_json") == "→ WebFetch"


def test_extract_error_reads_last_result_message() -> None:
    log = "\n".join(
        [
            json.dumps({"type": "system", "subtype": "init"}),
            json.dumps({"type": "result", "is_error": True, "result": "You've hit your session limit"}),
        ]
    )
    assert extract_error(log, "stream_json") == "You've hit your session limit"
    assert extract_error("boom\ntraceback line", "text") == "traceback line"
