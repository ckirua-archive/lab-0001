"""Stage 1 dataset builder: no-lookahead guarantees on synthetic tapes."""

from __future__ import annotations

import numpy as np
import pytest

from mm_prof.research.stack_ev_dataset import (
    FEATURE_COLUMNS,
    build_dataset,
)

US_MIN = 60_000_000
US_HOUR = 3_600_000_000

EVENT_BAR = 5


def _bars() -> dict[str, np.ndarray]:
    idx = np.arange(10, dtype=np.int64)
    return {
        "bar_index": idx,
        # Mimic the real table: bar_end = last-trade ts, just before the hour edge.
        "bar_end": (idx + 1) * US_HOUR - 500_000,
        "bar_delta": np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0]),
        "total_volume": np.linspace(100.0, 109.0, 10),
    }


def _trades(jump_at_us: int | None = None, jump_px: float = 110.0) -> tuple[np.ndarray, np.ndarray]:
    """One trade per minute at 100.0; optional price jump for ts >= jump_at_us."""
    ts = np.arange(0, 731, dtype=np.int64) * US_MIN
    px = np.full(ts.shape, 100.0, dtype=np.float64)
    if jump_at_us is not None:
        px[ts >= int(jump_at_us)] = jump_px
    return ts, px


def _stack_levels(bar_idx: int, bar_end: int) -> dict[str, np.ndarray]:
    """Balanced caps at 99/103, buy stack (ratio 3) at 100-102."""
    n = 5
    return {
        "bar_index": np.full(n, bar_idx, dtype=np.int64),
        "bar_end": np.full(n, bar_end, dtype=np.int64),
        "price": np.array([99.0, 100.0, 101.0, 102.0, 103.0]),
        "buy_volume": np.array([10.0, 30.0, 30.0, 30.0, 10.0]),
        "sell_volume": np.array([10.0, 10.0, 10.0, 10.0, 10.0]),
    }


def _concat_levels(*parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _sessions() -> dict[str, np.ndarray]:
    # First session ends before the event bar close; second ends after and
    # must be ignored (absurd values would blow up the distances if peeked).
    return {
        "session_end": np.array([4 * US_HOUR, 7 * US_HOUR], dtype=np.int64),
        "vwap": np.array([90.0, 1000.0]),
        "vwap_std": np.array([2.0, 1.0]),
        "poc": np.array([95.0, 2000.0]),
    }


def _build(ts, px, bars=None, levels=None, **kw):
    bars = bars if bars is not None else _bars()
    if levels is None:
        levels = _stack_levels(EVENT_BAR, int(bars["bar_end"][EVENT_BAR]))
    kw.setdefault("ratio_thresholds", (2.0,))
    kw.setdefault("min_stack_lengths", (3,))
    return build_dataset(levels, bars, ts, px, _sessions(), **kw)


def test_no_lookahead_jump_after_bar_end() -> None:
    bars = _bars()
    event_end = int(bars["bar_end"][EVENT_BAR])
    ts0, px0 = _trades()
    # Jump strictly AFTER bar_end (10 minutes later).
    ts1, px1 = _trades(jump_at_us=event_end + 10 * US_MIN)

    base, _ = _build(ts0, px0)
    jumped, _ = _build(ts1, px1)
    assert base["event_ts"].shape[0] == 1
    assert jumped["event_ts"].shape[0] == 1

    # Every declared feature is byte-identical despite the future jump.
    for col in FEATURE_COLUMNS:
        np.testing.assert_array_equal(base[col], jumped[col], err_msg=col)

    # Labels DO capture the jump: buy stack fades short into a +10% move.
    assert base["fade_ret_15m"][0] == pytest.approx(0.0)
    assert jumped["entry_px"][0] == pytest.approx(100.0)
    assert jumped["fade_ret_15m"][0] == pytest.approx(-0.10)
    assert jumped["fade_ret_2h"][0] == pytest.approx(-0.10)
    assert jumped["fade_mae_2h"][0] == pytest.approx(-0.10)
    assert jumped["fade_mfe_2h"][0] == pytest.approx(0.0)
    assert jumped["fade_net_15m_8bps"][0] == pytest.approx(-0.10 - 8e-4)


def test_trailing_features_ignore_future_bars() -> None:
    ts, px = _trades()
    base, _ = _build(ts, px)

    # Corrupt every bar AFTER the event bar; features must not move.
    bars_future = _bars()
    bars_future["bar_delta"][EVENT_BAR + 1 :] = 999.0
    bars_future["total_volume"][EVENT_BAR + 1 :] = 99999.0
    poisoned, _ = _build(ts, px, bars=bars_future)
    for col in FEATURE_COLUMNS:
        np.testing.assert_array_equal(base[col], poisoned[col], err_msg=col)

    # Sanity: trailing windows DO include bars at/before the event.
    bars_past = _bars()
    bars_past["bar_delta"][EVENT_BAR] = 100.0
    changed, _ = _build(ts, px, bars=bars_past)
    assert changed["delta_sum_1"][0] != base["delta_sum_1"][0]
    assert changed["delta_sum_3"][0] != base["delta_sum_3"][0]


def test_feature_values() -> None:
    ts, px = _trades()
    cols, _ = _build(ts, px)
    assert int(cols["direction"][0]) == 1
    assert int(cols["stack_length"][0]) == 3
    assert cols["ratio_min"][0] == pytest.approx(3.0)
    # Band 100-102 inside bar range 99-103 → mid 101 → position 0.5.
    assert cols["band_pos"][0] == pytest.approx(0.5)
    assert cols["mid_close"][0] == pytest.approx(100.0)
    assert cols["delta_sum_1"][0] == pytest.approx(-6.0)
    assert cols["delta_sum_3"][0] == pytest.approx(-5.0)
    assert cols["delta_sign_3"][0] == pytest.approx(-1.0 / 3.0)
    assert cols["logret_1"][0] == pytest.approx(0.0)
    assert int(cols["hour_utc"][0]) == 5


def test_prior_session_only() -> None:
    # Prior = session ending at 4h (vwap 90, std 2, poc 95); the 7h session
    # (vwap 1000, poc 2000) ends after bar_end and must be ignored.
    ts, px = _trades()
    cols, _ = _build(ts, px)
    assert cols["dist_vwap_prior"][0] == pytest.approx(5.0)
    assert cols["dist_poc_prior"][0] == pytest.approx(2.5)


def test_holdout_flag_split() -> None:
    bars = _bars()
    levels = _concat_levels(
        _stack_levels(EVENT_BAR, int(bars["bar_end"][EVENT_BAR])),
        _stack_levels(8, int(bars["bar_end"][8])),
    )
    ts, px = _trades()
    cut = int(bars["bar_end"][8])
    cols, meta = _build(ts, px, levels=levels, holdout_cut_us=cut)
    assert cols["event_ts"].shape[0] == 2
    by_bar = dict(zip(cols["bar_index"].tolist(), cols["is_holdout"].tolist()))
    assert by_bar[EVENT_BAR] is False or by_bar[EVENT_BAR] == False  # noqa: E712
    assert bool(by_bar[8])
    cfg = meta["configs"][0]
    assert cfg["n_tune"] == 1 and cfg["n_holdout"] == 1


def test_config_columns_and_dedupe() -> None:
    # Ratio-3 length-3 stack: present at thresholds 2.0 and 3.0 with
    # min_stack=3, absent at min_stack=5 — duplicates across configs expected.
    ts, px = _trades()
    cols, meta = _build(
        ts, px, ratio_thresholds=(2.0, 3.0), min_stack_lengths=(3, 5)
    )
    assert cols["event_ts"].shape[0] == 2
    assert sorted(cols["ratio_threshold"].tolist()) == [2.0, 3.0]
    assert set(cols["min_stack_length"].tolist()) == {3}
    assert np.unique(cols["event_ts"]).shape[0] == 1
    counts = {
        (c["ratio_threshold"], c["min_stack_length"]): c["n_events"]
        for c in meta["configs"]
    }
    assert counts[(2.0, 3)] == 1
    assert counts[(3.0, 3)] == 1
    assert counts[(2.0, 5)] == 0
    assert counts[(3.0, 5)] == 0


def test_sell_stack_fade_sign() -> None:
    # Sell stack (direction -1) fades long: a +10% move after bar_end is +EV.
    bars = _bars()
    event_end = int(bars["bar_end"][EVENT_BAR])
    n = 3
    levels = {
        "bar_index": np.full(n, EVENT_BAR, dtype=np.int64),
        "bar_end": np.full(n, event_end, dtype=np.int64),
        "price": np.array([100.0, 101.0, 102.0]),
        "buy_volume": np.array([10.0, 10.0, 10.0]),
        "sell_volume": np.array([30.0, 30.0, 30.0]),
    }
    ts, px = _trades(jump_at_us=event_end + 10 * US_MIN)
    cols, _ = _build(ts, px, levels=levels)
    assert int(cols["direction"][0]) == -1
    assert cols["fade_ret_1h"][0] == pytest.approx(0.10)
    assert cols["fade_mfe_2h"][0] == pytest.approx(0.10)
    assert cols["fade_mae_2h"][0] == pytest.approx(0.0)
