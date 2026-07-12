from __future__ import annotations


def derive_session_title(prompt: str, max_words: int = 8) -> str:
    """Derive a session title from a run prompt: no run-name field needed."""
    words = prompt.strip().split()
    if not words:
        return "Untitled session"
    title = " ".join(words[:max_words]).title()
    return f"{title}…" if len(words) > max_words else title
