from __future__ import annotations

import json
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.components.artifact_feed import format_equation_system, format_equation_system_latex


def test_format_equation_system_renders_readable_signed_terms() -> None:
    equations = {
        "dS/dt": {"I*S": -1.299556},
        "dI/dt": {"I*S": 1.403214, "I": -0.816322},
        "dM/dt": {"M^2": -1.0, "1": 2.5, "C*M": 0.333333},
    }
    rendered = format_equation_system(equations)
    assert rendered == (
        "dS/dt = -1.3·I·S\n"
        "dI/dt = 1.403·I·S - 0.8163·I\n"
        "dM/dt = -1·M² + 2.5 + 0.3333·C·M"
    )


def test_format_equation_system_empty_rhs_renders_zero() -> None:
    assert format_equation_system({"dX/dt": {}}) == "dX/dt = 0"


def test_format_equation_system_latex_renders_full_aligned_block() -> None:
    equations = {
        "dS/dt": {"I*S": -1.299556},
        "dI/dt": {"I*S": 1.403214, "I": -0.816322},
    }
    rendered = format_equation_system_latex(equations)
    assert rendered == (
        r"\begin{aligned}"
        r"\frac{dS}{dt} &= -1.3\,I\,S \\ "
        r"\frac{dI}{dt} &= 1.403\,I\,S - 0.8163\,I"
        r"\end{aligned}"
    )
    # every equation must be present — the whole point is not clipping any of them
    assert rendered.count("&=") == len(equations)


def test_format_equation_system_latex_handles_subscripts_and_powers() -> None:
    rendered = format_equation_system_latex(
        {"dS_y/dt": {"S_y*I_o": -1.0, "S_y^2": 0.5, "1": 2.0}}
    )
    assert rendered == (
        r"\begin{aligned}\frac{dS_{y}}{dt} &= "
        r"-1\,S_{y}\,I_{o} + 0.5\,S_{y}^{2} + 2\end{aligned}"
    )


def test_format_equation_system_latex_drops_near_zero_terms() -> None:
    rendered = format_equation_system_latex({"dX/dt": {"X": 1e-13, "Y": 2.0}})
    assert rendered == r"\begin{aligned}\frac{dX}{dt} &= 2\,Y\end{aligned}"


_FEED_SCRIPT = """
import sys
sys.path.insert(0, {repo_dir!r})
from pathlib import Path
from gui.components.artifact_feed import render_artifact_feed
render_artifact_feed(Path({session_dir!r}))
"""


def test_render_artifact_feed_renders_results_card_without_exception(tmp_path: Path) -> None:
    session_dir = tmp_path / "session_1"
    (session_dir / "search").mkdir(parents=True)
    (session_dir / "search" / "results.json").write_text(
        json.dumps(
            {
                "best_fitness": 0.9,
                "constraint_score": 0.8,
                "n_nonzero_terms": 2,
                "hard_pass": True,
                "best_equations": {"dX/dt": {"X": -1.0}},
            }
        )
    )
    repo_dir = str(Path(__file__).resolve().parents[1])
    at = AppTest.from_string(
        _FEED_SCRIPT.format(repo_dir=repo_dir, session_dir=str(session_dir)), default_timeout=30
    )
    at.run()

    assert not at.exception
