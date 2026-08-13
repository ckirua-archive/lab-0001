"""Scorecard helpers — thresholds must stay frozen at SCORECARD 1.0.0."""

from __future__ import annotations

from mm_prof.research.scorecard import (
    G1_SHARPE,
    G3_MAX_DD,
    G5_ADVERSE_BPS,
    SCORECARD_VERSION,
)


def test_scorecard_thresholds_frozen() -> None:
    assert SCORECARD_VERSION == "1.0.0"
    assert G1_SHARPE == 0.75
    assert G3_MAX_DD == 0.08
    assert G5_ADVERSE_BPS == 0.50
