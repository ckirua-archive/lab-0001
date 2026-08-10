import numpy as np

from stink_quoter.data.kraken import Trades
from trade_event_research import EventConfig, next_aggressor_fill, time_window_zscores


def test_next_aggressor_fill_uses_future_matching_side_only():
    ticks = Trades(
        pair="HYPEUSD",
        ts=np.array([1.0, 2.0, 3.0]),
        price=np.array([10.0, 11.0, 12.0]),
        volume=np.ones(3),
        side=np.array(["s", "b", "s"]),
    )
    assert next_aggressor_fill(ticks, "b", 1.0) == (2.0, 11.0)
    assert next_aggressor_fill(ticks, "s", 2.0) == (3.0, 12.0)


def test_time_window_fit_excludes_signal_tick():
    ts = np.arange(10, dtype=float)
    btc = np.arange(10, dtype=float) * 0.01
    hype = 2.0 * btc + 0.001 * np.sin(ts)
    hype[-1] += 1.0
    beta, zscore = time_window_zscores(ts, btc, hype, EventConfig(lookback_seconds=20, min_observations=5))
    assert np.isclose(beta[-1], 2.0, atol=0.01)
    assert zscore[-1] > 1.0
