from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.naming import derive_session_title


def test_derive_session_title_empty_prompt_falls_back() -> None:
    assert derive_session_title("") == "Untitled session"
    assert derive_session_title("   ") == "Untitled session"


def test_derive_session_title_short_prompt_is_not_truncated() -> None:
    assert derive_session_title("find an ode model") == "Find An Ode Model"


def test_derive_session_title_exactly_max_words_is_not_truncated() -> None:
    prompt = " ".join(f"w{i}" for i in range(8))
    title = derive_session_title(prompt, max_words=8)
    assert not title.endswith("…")
    assert title == " ".join(f"W{i}" for i in range(8))


def test_derive_session_title_long_prompt_is_truncated_with_ellipsis() -> None:
    prompt = " ".join(f"w{i}" for i in range(12))
    title = derive_session_title(prompt, max_words=8)
    assert title.endswith("…")
    assert title == " ".join(f"W{i}" for i in range(8)) + "…"
