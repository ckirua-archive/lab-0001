"""VA expand / POC tie-breaks."""

from __future__ import annotations

import numpy as np

from mm_prof.profile.va import value_area


def test_poc_and_value_area_tie_breaks() -> None:
    prices = np.array([99.0, 100.0, 101.0, 102.0], dtype=np.float64)
    volumes = np.array([3.0, 5.0, 5.0, 3.0], dtype=np.float64)

    poc, vah, val, total = value_area(prices, volumes, 0.70)

    # Equal max volume → lowest-price POC (100). Expand picks 101 then lower 99.
    assert poc == 100.0
    assert val == 99.0
    assert vah == 101.0
    assert total == 16.0


def test_value_area_empty() -> None:
    poc, vah, val, total = value_area(np.array([]), np.array([]), 0.70)
    assert poc is None and vah is None and val is None and total == 0.0
