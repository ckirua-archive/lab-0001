"""Unit tests: zero REST OHLC in steady state after seed (no live Kraken calls)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.kraken_rest import RateLimitState, is_rate_limit_error
from stink_quoter.live.market import OhlcBar
from stink_quoter.live.runner import (
    _bars_refresh_due,
    _steady_state_rest_ohlc_allowed,
)
from stink_quoter.live.ws_bars import minute_floor
from stink_quoter.live.ws_market import SpotWsMarketFeed


def test_bars_refresh_due_skips_fast_mid_wakes():
    t0 = 1_000.0
    assert _bars_refresh_due(0.0, now_mono=t0, interval_s=15.0) is True
    # ~2–3s WS mid wakes must not request OHLC.
    assert _bars_refresh_due(t0, now_mono=t0 + 2.5, interval_s=15.0) is False
    assert _bars_refresh_due(t0, now_mono=t0 + 14.9, interval_s=15.0) is False
    assert _bars_refresh_due(t0, now_mono=t0 + 15.0, interval_s=15.0) is True


def test_steady_state_no_rest_ohlc_when_fallback_off():
    """After seed, fallback off → never REST OHLC even if bars look stale."""
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=False,
            bars_ok=False,
            last_mono=100.0,
            now_mono=200.0,
            interval_s=15.0,
        )
        is False
    )
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=False,
            bars_ok=True,
            last_mono=100.0,
            now_mono=200.0,
            interval_s=15.0,
        )
        is False
    )


def test_steady_state_fallback_only_when_bars_unhealthy():
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=True,
            bars_ok=True,
            last_mono=100.0,
            now_mono=200.0,
            interval_s=15.0,
        )
        is False
    )
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=True,
            bars_ok=False,
            last_mono=100.0,
            now_mono=114.0,
            interval_s=15.0,
        )
        is False
    )
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=True,
            bars_ok=False,
            last_mono=100.0,
            now_mono=115.0,
            interval_s=15.0,
        )
        is True
    )


def test_ohlc_not_called_after_seed_in_ws_steady_state():
    """Simulate runner: seed once, then many mid cycles with WS bars — no REST OHLC."""
    pairs = ["XBTUSDC", "ETHUSDC", "SOLUSDC"]
    client = mock.Mock()
    client.ohlc = mock.Mock(
        side_effect=lambda pair, **_k: [
            OhlcBar(
                ts=1_700_000_000,
                open=1.0,
                high=1.0,
                low=1.0,
                close=1.0,
                volume=1.0,
                n_trades=1,
            )
        ]
    )
    client.trades = mock.Mock(return_value=([], None))
    client.rate_limit = RateLimitState()

    # Seed once per pair (allowed REST).
    for pair in pairs:
        client.ohlc(pair, interval=1)

    assert client.ohlc.call_count == len(pairs)
    client.ohlc.reset_mock()

    ws = SpotWsMarketFeed(pairs, channels=("ohlc", "trade"))
    with ws._lock:
        ws._state.connected = True
        ws._state.subscribed = True
    t_now = int(minute_floor(time.time()))
    for pair in pairs:
        ws.seed_bars(
            pair,
            [
                OhlcBar(
                    ts=t_now,
                    open=1.0,
                    high=1.0,
                    low=1.0,
                    close=1.0,
                    volume=1.0,
                    n_trades=1,
                )
            ],
        )

    rest_fallback = False
    last_bars = {p: 100.0 for p in pairs}
    interval_s = 15.0

    # 10 fast mid cycles over ~25s — must not REST OHLC (fallback off).
    for i in range(10):
        cycle_started = 100.0 + i * 2.5
        for pair in pairs:
            bars_ok = ws.bars_healthy(pair)
            ws_bars = ws.get_ohlc(pair)
            assert ws_bars  # WS supplies bars
            due = _steady_state_rest_ohlc_allowed(
                rest_fallback=rest_fallback,
                bars_ok=bars_ok,
                last_mono=last_bars[pair],
                now_mono=cycle_started,
                interval_s=interval_s,
            )
            if due:
                client.ohlc(pair, interval=1, since=None)
                last_bars[pair] = cycle_started

    assert client.ohlc.call_count == 0
    assert client.trades.call_count == 0


def test_tmr_trips_slowdown_skips_remaining_pairs_same_cycle():
    """First Too many requests must soft-fail and not storm the rest of the cycle."""
    pairs = ["A", "B", "C", "D"]
    client = mock.Mock()
    rl = RateLimitState()
    client.rate_limit = rl

    def ohlc_boom(pair, **_kwargs):
        raise RuntimeError("EGeneral:Too many requests")

    client.ohlc = mock.Mock(side_effect=ohlc_boom)

    last_bars = {p: 0.0 for p in pairs}  # all due
    cycle_started = 50.0
    bars_rl_hot = False
    warnings = 0

    for pair in pairs:
        if bars_rl_hot:
            continue
        # REST-only / fallback path still rate-limit aware.
        due = _bars_refresh_due(last_bars[pair], now_mono=cycle_started, interval_s=15.0)
        if not due:
            continue
        try:
            client.ohlc(pair, interval=1)
            last_bars[pair] = cycle_started
        except Exception as e:
            assert is_rate_limit_error(str(e))
            rl.note(str(e), cooldown_s=15.0)
            bars_rl_hot = True
            warnings += 1

    assert client.ohlc.call_count == 1
    assert warnings == 1
    assert rl.should_slow_poll()
    # Subsequent cycle while hot still skips all pairs.
    bars_rl_hot = rl.should_slow_poll()
    more = 0
    for pair in pairs:
        due = (not bars_rl_hot) and _bars_refresh_due(
            last_bars[pair], now_mono=cycle_started + 1.0, interval_s=15.0
        )
        if due:
            more += 1
    assert more == 0
