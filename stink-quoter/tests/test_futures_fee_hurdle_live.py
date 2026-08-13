"""Tests for live fee-hurdle feature path and hurdle actions."""

from __future__ import annotations

import os

import numpy as np

from stink_quoter.futures.fee_hurdle import (
    FeeHurdlePolicy,
    LiveFeeHurdleGate,
    evaluate_fee_hurdle,
    fee_hurdle_env_enabled,
    frozen_entry_pack_gross_ridge,
    frozen_fee_hurdle_policy,
    live_fee_hurdle_feature_vector,
    live_fee_hurdle_features_safe,
    make_live_entry_size_mult,
)
from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params


def _ctx(**overrides):
    base = {
        "pair": "PF_XRPUSD",
        "side": "long",
        "depth": 0.02,
        "hour": 16,
        "us_hour": 1,
        "rv_ratio": 1.1,
        "flow_share": 0.6,
        "flow_ratio": 1.2,
        "flow_vol": 25.0,
        "dd": 0.015,
    }
    base.update(overrides)
    return base


def test_frozen_cutoffs_match_research_rule():
    pol = frozen_fee_hurdle_policy()
    assert abs(pol.skip_below_bps - 14.235803940071538) < 1e-9
    assert abs(pol.full_above_bps - 17.54475492508942) < 1e-9
    assert pol.size_multiplier(14.0) == 0.0
    assert pol.size_multiplier(14.235803940071538) == 0.5
    assert pol.size_multiplier(17.54475492508942) == 1.0


def test_live_feature_vector_parity_shape():
    x = live_fee_hurdle_feature_vector(_ctx())
    assert x.shape == (8,)
    assert np.all(np.isfinite(x))
    ok, why = live_fee_hurdle_features_safe(_ctx())
    assert ok and why == ""
    bad, reason = live_fee_hurdle_features_safe({"side": "long"})
    assert not bad and reason.startswith("missing_")


def test_evaluate_fee_hurdle_actions():
    model = frozen_entry_pack_gross_ridge()
    # Force score via shallow depth + high dd → typically skip-ish; use policy directly.
    pol = FeeHurdlePolicy(
        expected_fee_bps=10.0, reserve_bps=3.0, hurdle_mult=1.0, full_mult=1.25, safety_bps=1.0
    )
    assert pol.action(10.0) == "skip"
    assert pol.action(14.5) == "half"
    assert pol.action(20.0) == "full"
    # Unsafe features → skip, never silent 1x.
    dec = evaluate_fee_hurdle({"side": "long", "depth": 0.0}, model=model, policy=pol)
    assert dec.features_ok is False
    assert dec.size_mult == 0.0
    assert dec.action == "skip"


def test_gate_callback_and_last_decision():
    gate = LiveFeeHurdleGate(log_every=False)
    mult = gate(_ctx(depth=0.025, dd=0.005, flow_vol=100.0))
    assert mult in (0.0, 0.5, 1.0)
    assert gate.last is not None
    assert gate.last.action in ("skip", "half", "full")
    assert gate.last.size_mult == mult


def test_kill_switch_env(monkeypatch):
    monkeypatch.delenv("STINK_FEE_HURDLE", raising=False)
    assert fee_hurdle_env_enabled(True) is True
    monkeypatch.setenv("STINK_FEE_HURDLE", "0")
    assert fee_hurdle_env_enabled(True) is False
    cb, gate = make_live_entry_size_mult(enabled=False)
    assert cb is None and gate is None
    monkeypatch.setenv("STINK_FEE_HURDLE", "1")
    cb2, gate2 = make_live_entry_size_mult()
    assert cb2 is not None and gate2 is not None


def test_entry_pack_live_params():
    p = futures_live_params(equity_usd=100.0)
    assert p.sell_flow_arm is False
    assert abs(p.profile_min_depth - 0.012) < 1e-12
    assert abs(p.profile_max_depth - 0.03) < 1e-12
    assert p.exit_horizon_m == 30
    assert p.max_positions == 1


def test_engine_entry_multiplier_uses_gate():
    gate = LiveFeeHurdleGate(log_every=False)
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_XRPUSD"],
        entry_size_mult=gate,
    )
    mult = engine._entry_multiplier(**_ctx())
    assert mult == gate.last.size_mult
    assert gate.last.features_ok is True


def test_engine_entry_multiplier_passes_flow_features():
    """Regression: do not strip us_hour/flow_* before the fee-hurdle gate."""
    seen: dict = {}

    def _capture(ctx: dict) -> float:
        seen.clear()
        seen.update(ctx)
        return 1.0

    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_XRPUSD"],
        entry_size_mult=_capture,
    )
    assert engine._entry_multiplier(**_ctx()) == 1.0
    assert seen.get("flow_share") == 0.6
    assert seen.get("flow_ratio") == 1.2
    assert seen.get("flow_vol") == 25.0
    assert seen.get("us_hour") == 1
    assert seen.get("dd") == 0.015


def test_frozen_ridge_deterministic():
    m = frozen_entry_pack_gross_ridge()
    a = m.predict(_ctx())
    b = m.predict(_ctx())
    assert a == b
    assert np.isfinite(a)
