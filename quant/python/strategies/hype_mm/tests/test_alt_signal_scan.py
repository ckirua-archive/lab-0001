"""Causal alignment for the HYPE alt-signal scan."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hype_mm.research.alt_signal_scan import (
    HORIZONS,
    aggregate_trades_1m,
    assemble_alt_panel,
    bar_floor_ms,
    causal_diff,
    causal_rolling_z,
    extract_book_features,
    family_verdict,
    last_in_bar_books,
    run_scan,
)
from hype_mm.research.atr_ev_levels import forward_returns, time_split_mask


def _book(bid: float, ask: float, bid_sz: float = 10.0, ask_sz: float = 10.0, n: int = 5) -> tuple[list, list]:
    bids = [{"price": bid - 0.01 * i, "size": bid_sz * (1.0 - 0.05 * i)} for i in range(n)]
    asks = [{"price": ask + 0.01 * i, "size": ask_sz * (1.0 - 0.05 * i)} for i in range(n)]
    return bids, asks


def test_extract_book_features_tob_and_microprice() -> None:
    bids, asks = _book(100.0, 100.2, bid_sz=30.0, ask_sz=10.0, n=3)
    f = extract_book_features(bids, asks, depth_k=3)
    assert abs(f["mid"] - 100.1) < 1e-12
    assert abs(f["tob_imb"] - (20.0 / 40.0)) < 1e-12
    micro = (100.0 * 10.0 + 100.2 * 30.0) / 40.0
    assert abs(f["micro_bps"] - (micro - 100.1) / 100.1 * 1e4) < 1e-9
    assert f["n_bid"] == 3.0 and f["n_ask"] == 3.0
    assert math.isfinite(f["depth_imb"]) and math.isfinite(f["book_slope_bps"])


def test_extract_book_rejects_crossed() -> None:
    bids = [{"price": 101.0, "size": 1.0}]
    asks = [{"price": 100.0, "size": 1.0}]
    f = extract_book_features(bids, asks)
    assert math.isnan(f["mid"])


def test_causal_rolling_z_prefix_and_future_shock() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    full = causal_rolling_z(x, 12)
    pref = causal_rolling_z(x[:50], 12)
    m = np.isfinite(full[:50]) & np.isfinite(pref)
    assert m.any()
    assert np.max(np.abs(full[:50][m] - pref[m])) < 1e-12
    y = x.copy()
    y[-1] += 25.0
    z2 = causal_rolling_z(y, 12)
    assert np.allclose(full[:-1], z2[:-1], equal_nan=True)


def test_causal_diff_is_lag1_only() -> None:
    x = np.array([1.0, 3.0, 2.0, 8.0])
    d = causal_diff(x)
    assert math.isnan(float(d[0]))
    assert abs(float(d[1]) - 2.0) < 1e-12
    assert abs(float(d[3]) - 6.0) < 1e-12


def test_last_in_bar_keeps_latest_snapshot() -> None:
    df = pd.DataFrame(
        {
            "ts_ms": [1_700_000_000_100, 1_700_000_010_000, 1_700_000_070_000],
            "mid": [1.0, 2.0, 3.0],
            "tob_imb": [0.1, 0.9, -0.2],
        }
    )
    last = last_in_bar_books(df)
    assert len(last) == 2
    first_bar = last.iloc[0]
    assert abs(float(first_bar["mid"]) - 2.0) < 1e-12
    assert abs(float(first_bar["tob_imb"]) - 0.9) < 1e-12


def test_aggregate_trades_signed_volume_stays_in_bar() -> None:
    t0 = 1_700_000_000_000
    trades = pd.DataFrame(
        {
            "ts_ms": [t0 + 1_000, t0 + 2_000, t0 + 61_000],
            "price": [10.0, 11.0, 12.0],
            "size": [2.0, 1.0, 5.0],
            "side": ["buy", "sell", "buy"],
        }
    )
    a = aggregate_trades_1m(trades)
    assert len(a) == 2
    row0 = a.iloc[0]
    assert abs(float(row0["buy_vol"]) - 2.0) < 1e-12
    assert abs(float(row0["sell_vol"]) - 1.0) < 1e-12
    assert abs(float(row0["signed_vol"]) - 1.0) < 1e-12
    assert abs(float(row0["trade_imb"]) - (1.0 / 3.0)) < 1e-12
    # later print does not leak into the first bar
    assert int(a.iloc[1]["n_trades"]) == 1


def test_bar_floor_alignment() -> None:
    ts = np.array([60_000 + 1, 119_999, 120_000], dtype="int64")
    bars = bar_floor_ms(ts)
    assert list(bars) == [60_000, 60_000, 120_000]


def _synth_panel(n: int = 220, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mid = 50.0 + np.cumsum(rng.normal(0.0, 0.02, size=n))
    ts = 1_700_000_000_000 + np.arange(n) * 60_000
    imb = np.tanh(rng.normal(size=n) * 0.4)
    books = pd.DataFrame(
        {
            "bar_ms": ts,
            "ts_ms": ts + 59_000,
            "bid": mid - 0.01,
            "ask": mid + 0.01,
            "mid": mid,
            "bid_sz": 10.0 + imb,
            "ask_sz": 10.0 - imb,
            "spread_bps": 3.0 + np.abs(rng.normal(size=n)),
            "tob_imb": imb,
            "micro_bps": 2.0 * imb,
            "depth_imb": 0.8 * imb,
            "book_slope_bps": 1.5 * imb,
        }
    )
    signed = rng.normal(size=n)
    trades = pd.DataFrame(
        {
            "bar_ms": ts,
            "buy_vol": np.clip(5.0 + signed, 0.1, None),
            "sell_vol": np.clip(5.0 - signed, 0.1, None),
            "vol": 10.0,
            "n_trades": 8,
            "px_open": mid,
            "px_high": mid + 0.05,
            "px_low": mid - 0.05,
            "px_close": mid,
            "signed_vol": signed,
            "trade_imb": np.tanh(signed),
        }
    )
    ctx = pd.DataFrame(
        {
            "bar_ms": ts,
            "funding": 1e-5 + 1e-6 * np.cumsum(rng.normal(size=n) * 0.05),
            "mark_price": mid + 0.01,
            "oracle_price": mid,
        }
    )
    return assemble_alt_panel(books, trades, ctx)


def _synth_parts(n: int = 220, seed: int = 1):
    rng = np.random.default_rng(seed)
    mid = 50.0 + np.cumsum(rng.normal(0.0, 0.02, size=n))
    ts = 1_700_000_000_000 + np.arange(n) * 60_000
    imb = np.tanh(rng.normal(size=n) * 0.4)
    books = pd.DataFrame(
        {
            "bar_ms": ts,
            "ts_ms": ts + 59_000,
            "bid": mid - 0.01,
            "ask": mid + 0.01,
            "mid": mid,
            "bid_sz": 10.0 + imb,
            "ask_sz": 10.0 - imb,
            "spread_bps": 3.0 + np.abs(rng.normal(size=n)),
            "tob_imb": imb,
            "micro_bps": 2.0 * imb,
            "depth_imb": 0.8 * imb,
            "book_slope_bps": 1.5 * imb,
        }
    )
    signed = rng.normal(size=n)
    trades = pd.DataFrame(
        {
            "bar_ms": ts,
            "buy_vol": np.clip(5.0 + signed, 0.1, None),
            "sell_vol": np.clip(5.0 - signed, 0.1, None),
            "vol": 10.0,
            "n_trades": 8,
            "px_open": mid,
            "px_high": mid + 0.05,
            "px_low": mid - 0.05,
            "px_close": mid,
            "signed_vol": signed,
            "trade_imb": np.tanh(signed),
        }
    )
    ctx = pd.DataFrame(
        {
            "bar_ms": ts,
            "funding": 1e-5 + 1e-6 * np.cumsum(rng.normal(size=n) * 0.05),
            "mark_price": mid + 0.01,
            "oracle_price": mid,
        }
    )
    return books, trades, ctx


def test_assemble_panel_prefix_matches_full() -> None:
    books, trades, ctx = _synth_parts(160, seed=2)
    full = assemble_alt_panel(books, trades, ctx)
    pref = assemble_alt_panel(books.iloc[:90].copy(), trades.iloc[:90].copy(), ctx.iloc[:90].copy())
    cols = (
        "tob_imb",
        "micro_bps",
        "spread_z",
        "trade_imb",
        "cvd",
        "cvd_z",
        "funding_chg",
        "premium_bps",
        "z",
    )
    for col in cols:
        a = full[col].to_numpy()[:90]
        b = pref[col].to_numpy()
        m = np.isfinite(a) & np.isfinite(b)
        assert m.any(), col
        assert np.max(np.abs(a[m] - b[m])) < 1e-10, col


def test_future_book_shock_does_not_change_past_features() -> None:
    books = pd.DataFrame(
        {
            "bar_ms": [0, 60_000, 120_000],
            "ts_ms": [1, 60_001, 120_001],
            "bid": [10.0, 10.0, 10.0],
            "ask": [10.02, 10.02, 10.02],
            "mid": [10.01, 10.01, 10.01],
            "spread_bps": [2.0, 2.0, 2.0],
            "tob_imb": [0.1, 0.2, 0.3],
            "micro_bps": [0.5, 0.6, 0.7],
            "depth_imb": [0.1, 0.2, 0.3],
            "book_slope_bps": [1.0, 1.1, 1.2],
        }
    )
    trades = pd.DataFrame(
        {
            "bar_ms": [0, 60_000, 120_000],
            "buy_vol": [2.0, 2.0, 2.0],
            "sell_vol": [1.0, 1.0, 1.0],
            "vol": [3.0, 3.0, 3.0],
            "n_trades": [2, 2, 2],
            "px_open": [10.0, 10.0, 10.0],
            "px_high": [10.1, 10.1, 10.1],
            "px_low": [9.9, 9.9, 9.9],
            "px_close": [10.0, 10.0, 10.0],
            "signed_vol": [1.0, 1.0, 1.0],
            "trade_imb": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        }
    )
    ctx = pd.DataFrame(
        {
            "bar_ms": [0, 60_000, 120_000],
            "funding": [1e-5, 1e-5, 1e-5],
            "mark_price": [10.02, 10.02, 10.02],
            "oracle_price": [10.0, 10.0, 10.0],
        }
    )
    a = assemble_alt_panel(books, trades, ctx, horizons=(1,))
    books2 = books.copy()
    books2.loc[2, "tob_imb"] = 0.99
    books2.loc[2, "mid"] = 20.0
    b = assemble_alt_panel(books2, trades, ctx, horizons=(1,))
    for col in ("tob_imb", "cvd", "premium_bps"):
        assert abs(float(a[col].iloc[0]) - float(b[col].iloc[0])) < 1e-12
        assert abs(float(a[col].iloc[1]) - float(b[col].iloc[1])) < 1e-12


def test_forward_r_no_future_leak() -> None:
    close = np.array([100.0, 101.0, 102.0, 103.0, 110.0])
    high = close + 0.1
    low = close - 0.1
    fwd = forward_returns(high, low, close, horizons=(2,))
    assert abs(float(fwd["r_2"].iloc[0]) - (102.0 / 100.0 - 1.0)) < 1e-12
    mutated = close.copy()
    mutated[-1] = 1.0
    fwd2 = forward_returns(high, low, mutated, horizons=(2,))
    assert abs(float(fwd2["r_2"].iloc[0]) - float(fwd["r_2"].iloc[0])) < 1e-12
    assert abs(float(fwd2["r_2"].iloc[1]) - float(fwd["r_2"].iloc[1])) < 1e-12
    assert math.isnan(float(fwd["r_2"].iloc[-1]))


def test_cvd_is_causal_cumsum() -> None:
    panel = _synth_panel(40, seed=4)
    sv = panel["signed_vol"].to_numpy(dtype=float)
    sv = np.where(np.isfinite(sv), sv, 0.0)
    assert np.allclose(panel["cvd"].to_numpy()[:10], np.cumsum(sv)[:10])


def test_time_split_purge() -> None:
    train, hold = time_split_mask(100, train_frac=0.7, purge_bars=15, max_horizon=15)
    assert not bool(np.any(train & hold))
    last_train = int(np.where(train)[0][-1])
    first_hold = int(np.where(hold)[0][0])
    assert first_hold - last_train >= 15


def test_run_scan_synthetic_has_control_and_verdicts() -> None:
    panel = _synth_panel(240, seed=5)
    payload = run_scan(panel, horizons=(5, 15))
    fams = {v["family"] for v in payload["family_verdicts"]}
    assert {"book", "flow", "derivs", "control_atr_z"} <= fams
    specs = {(m["family"], m["feature"], m["horizon"]) for m in payload["models"]}
    assert ("control_atr_z", "z", 5) in specs
    assert ("book", "tob_imb", 5) in specs
    assert payload["tape"]["train_n"] + payload["tape"]["purge_bars"] + payload["tape"]["holdout_n"] == payload[
        "tape"
    ]["n_ready"]
    z5 = next(m for m in payload["models"] if m["feature"] == "z" and m["horizon"] == 5)
    assert "t_hac" in z5["train"] and "fee" in z5["holdout_refit"]
    v = family_verdict([], "book")
    assert v["verdict"] == "FAIL"


def test_last_trade_in_later_bar_does_not_move_past_imb() -> None:
    t0 = 1_800_000_000_000
    trades = pd.DataFrame(
        {
            "ts_ms": [t0 + 10_000, t0 + 20_000, t0 + 70_000],
            "price": [5.0, 5.0, 9.0],
            "size": [4.0, 1.0, 100.0],
            "side": ["buy", "sell", "buy"],
        }
    )
    a = aggregate_trades_1m(trades)
    trades2 = trades.copy()
    trades2.loc[2, "size"] = 1.0
    b = aggregate_trades_1m(trades2)
    assert abs(float(a.iloc[0]["signed_vol"]) - float(b.iloc[0]["signed_vol"])) < 1e-12
    assert abs(float(a.iloc[0]["trade_imb"]) - float(b.iloc[0]["trade_imb"])) < 1e-12
