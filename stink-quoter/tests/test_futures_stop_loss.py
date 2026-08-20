"""Tests for vol-scaled futures hard stop-loss policy."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params
from stink_quoter.futures.stop_loss import (
    StopLossPolicy,
    parse_stop_loss_env,
    vol_scaled_stop_frac,
)
from stink_quoter.live.market import TickerSnap
from stink_quoter.strategy.exit_logic import ExitBook, evaluate_exit_with_fill
from stink_quoter.strategy.stink import StinkParams


def test_futures_live_params_no_hard_stop():
    p = futures_live_params(equity_usd=100.0)
    assert p.stop_loss is None
    assert p.risk_stop_frac == 0.01


def test_vol_scaled_stop_widens_with_rv_ratio():
    quiet = vol_scaled_stop_frac(0.01, 1.0, floor=0.008, cap=0.05)
    loud = vol_scaled_stop_frac(0.01, 3.0, floor=0.008, cap=0.05)
    assert quiet == 0.01
    assert loud == 0.03
    capped = vol_scaled_stop_frac(0.01, 10.0, floor=0.008, cap=0.05)
    assert capped == 0.05


def test_parse_stop_loss_env_off_by_default():
    p = futures_live_params()
    pol = parse_stop_loss_env(p, stop_loss_raw="")
    assert pol.mode == "off"
    assert pol.resolve_at_fill("PF_XBTUSD", rv_ratio=2.0, params=p) is None


def test_parse_stop_loss_env_vol_mode():
    p = futures_live_params()
    pol = parse_stop_loss_env(p, stop_loss_raw="vol")
    sl = pol.resolve_at_fill("PF_SOLUSD", rv_ratio=2.5, params=p)
    assert sl is not None
    assert abs(sl - 0.025) < 1e-9


def test_pair_override_disables_stop():
    p = futures_live_params()
    pol = parse_stop_loss_env(
        p,
        stop_loss_raw="vol",
        pairs_json='{"PF_HYPEUSD": null}',
    )
    assert pol.resolve_at_fill("PF_HYPEUSD", rv_ratio=1.0, params=p) is None
    assert pol.resolve_at_fill("PF_XBTUSD", rv_ratio=1.0, params=p) == 0.01


def test_pair_override_fixed():
    p = futures_live_params()
    pol = parse_stop_loss_env(
        p,
        stop_loss_raw="vol",
        pairs_json='{"PF_HYPEUSD": 0.04}',
    )
    assert pol.resolve_at_fill("PF_HYPEUSD", rv_ratio=1.0, params=p) == 0.04


def test_evaluate_exit_uses_per_fill_stop_override():
    p = StinkParams(stop_loss=None, exit_mode="trail", exit_horizon_m=30)
    book = ExitBook(peak_px=100.0)
    slices = evaluate_exit_with_fill(
        p,
        book,
        fill_px=100.0,
        high=100.5,
        low=97.5,
        close=98.0,
        timed_out=False,
        stop_loss_frac=0.02,
    )
    assert len(slices) == 1
    assert slices[0].reason == "sl"


def test_engine_freezes_vol_stop_at_fill():
    p = futures_live_params()
    pol = StopLossPolicy(mode="vol", vol_base_frac=0.01)
    engine = FuturesLiveEngine(p, ["PF_XBTUSD"], stop_loss_policy=pol)
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=100.0,
        size=1.0,
        depth=0.02,
        rv_ratio=2.0,
    )
    assert pos.stop_loss_frac == 0.02


def test_check_exits_fires_frozen_stop():
    p = futures_live_params()
    pol = StopLossPolicy(mode="off")
    engine = FuturesLiveEngine(p, ["PF_XBTUSD"], stop_loss_policy=pol)
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=100.0,
        size=1.0,
        depth=0.02,
        rv_ratio=1.0,
    )
    pos.stop_loss_frac = 0.015
    tick = TickerSnap(
        pair="PF_XBTUSD",
        bid=98.0,
        ask=98.1,
        last=98.0,
        mid=98.05,
        ts=pos.fill_ts + 5.0,
    )
    due = engine.check_exits({"PF_XBTUSD": tick}, now=pos.fill_ts + 60.0)
    assert len(due) == 1
    assert due[0].pending_exit_reason == "sl"
