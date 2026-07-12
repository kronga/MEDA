from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "meda" / "scripts"))

from gui.components.settings_panel import WEIGHTING_STRATEGY_DESCRIPTIONS, _guess_time_column
from validation import _ALLOWED_STRATEGIES


def test_weighting_strategy_descriptions_match_validation_allowed_strategies() -> None:
    assert set(WEIGHTING_STRATEGY_DESCRIPTIONS) == set(_ALLOWED_STRATEGIES)


def test_guess_time_column_prefers_t_then_time_then_first_column() -> None:
    assert _guess_time_column(["t", "X", "Y"]) == "t"
    assert _guess_time_column(["time", "X", "Y"]) == "time"
    assert _guess_time_column(["Time", "X", "Y"]) == "Time"
    assert _guess_time_column(["timestamp", "X", "Y"]) == "timestamp"
