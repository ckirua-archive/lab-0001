"""Footprint bar construction."""

from __future__ import annotations

import numpy as np

from mm_prof.flow.aggressor import classify_trades
from mm_prof.flow.footprint import BarSpec, build_bar_delta, build_footprint_levels


def _trades(n: int = 10) -> dict[str, np.ndarray]:
    return {
        "symbol": np.full(n, "BTCUSDT", dtype=object),
        "trade_id": np.arange(n, dtype=np.int64),
        "ts": np.arange(n, dtype=np.int64) * 1_000_000,
        "price": np.full(n, 100.0, dtype=np.float64),
        "quantity": np.ones(n, dtype=np.float64),
        "is_buyer_maker": np.array([False, True] * (n // 2), dtype=np.bool_),
    }


def test_tick_bars_and_delta() -> None:
    classified = classify_trades(_trades(10))
    levels = build_footprint_levels(classified, BarSpec("tick", 5))
    assert set(np.unique(levels["bar_index"])) == {0, 1}
    delta = build_bar_delta(levels)
    assert delta["bar_index"].shape[0] == 2
    # 5 buys of +1 and alternating → bar0: sides F,T,F,T,F → buy,sell,buy,sell,buy → delta +1
    assert float(delta["bar_delta"][0]) == 1.0


def test_aggressor_trusts_flag() -> None:
    classified = classify_trades(_trades(4))
    assert list(classified["aggressor_side"]) == [1, -1, 1, -1]
