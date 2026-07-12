from __future__ import annotations

import streamlit as st


def render_composer() -> str | None:
    """Render the pre-run prompt composer; returns the submitted prompt, or None."""
    st.text_area(
        "What do you want to model?",
        height=220,
        placeholder="Find an ODE model for interacting populations...",
        key="composer_prompt",
        label_visibility="collapsed",
    )
    submitted = st.button("Start", type="primary", key="composer_start")
    prompt = st.session_state.get("composer_prompt", "")
    if not submitted:
        return None
    if not prompt.strip():
        st.error("Describe the system you want to model before starting.")
        return None
    return prompt
