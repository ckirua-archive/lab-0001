"""Unit tests for risk-aware sizing."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.strategy.sizing import (
    compute_size,
    depth_scale,
    inventory_scale,
    position_risk_usd,
    risk_budget_usd,
    vol_scale,
)
from stink_quoter.strategy.stink import (
    DEFAULT_EQUITY_USD,
    StinkParams,
    equity_from_env,
    paper_params,
    risk_scaled_params,
    tuned_params,
)


def test_flat_matches_base_size():
    p = StinkParams(sizing_mode="flat", base_size=1.0, session_gate=False)
    d = compute_size(
        p,
        limit_px=100_000.0,
        mid_px=102_000.0,
        depth=0.02,
        size_fraction=1.0,
        hour=15,
    )
    assert d.mode == "flat"
    assert abs(d.size - 1.0) < 1e-12


def test_risk_budget_and_caps():
    p = StinkParams(
        sizing_mode="risk",
        equity_usd=100_000.0,
        risk_bps=25.0,  # $250
        max_loss_usd=250.0,
        risk_stop_frac=0.01,
        session_size_scale=False,
        vol_size_scale=False,
        depth_size_scale=False,
        mid_distance_scale=False,
        inventory_size_scale=False,
        max_notional=None,
        max_base_qty=None,
        max_open_risk=None,
    )
    assert abs(risk_budget_usd(p) - 250.0) < 1e-9
    # qty = 250 / (100k * 0.01) = 0.25 BTC
    d = compute_size(
        p,
        limit_px=100_000.0,
        mid_px=102_000.0,
        depth=0.02,
        size_fraction=1.0,
        hour=12,
    )
    assert d.mode == "risk"
    assert abs(d.size - 0.25) < 1e-9
    assert abs(d.risk_usd - 250.0) < 1e-6


def test_vol_and_depth_shrink():
    p = StinkParams(
        sizing_mode="risk",
        vol_size_floor=0.35,
        depth_size_ref=0.02,
        depth_size_floor=0.35,
    )
    assert abs(vol_scale(0.001, 0.001, p) - 1.0) < 1e-12
    assert vol_scale(0.002, 0.001, p) == 0.5
    assert abs(depth_scale(0.02, p) - 1.0) < 1e-12
    assert abs(depth_scale(0.04, p) - 0.5) < 1e-12


def test_max_open_risk_blocks():
    p = StinkParams(
        sizing_mode="risk",
        equity_usd=100_000.0,
        risk_bps=25.0,
        max_loss_usd=250.0,
        risk_stop_frac=0.01,
        session_size_scale=False,
        vol_size_scale=False,
        depth_size_scale=False,
        mid_distance_scale=False,
        inventory_size_scale=False,
        max_open_risk=100.0,
        max_notional=None,
        max_base_qty=None,
    )
    d = compute_size(
        p,
        limit_px=100_000.0,
        mid_px=102_000.0,
        depth=0.02,
        size_fraction=1.0,
        hour=12,
        open_risk_usd=100.0,
    )
    assert d.size == 0.0
    assert d.reason == "max_open_risk"


def test_inventory_scale():
    p = StinkParams(max_positions=2, inventory_size_scale=True)
    assert inventory_scale(0, p) == 1.0
    assert inventory_scale(1, p) == 0.5
    assert inventory_scale(2, p) == 0.0


def test_tuned_default_still_flat():
    p = tuned_params()
    assert p.sizing_mode == "flat"
    assert abs(position_risk_usd(1.0, 100_000.0, p) - 1000.0) < 1e-9  # 1% stop frac


def test_default_equity_is_100():
    assert DEFAULT_EQUITY_USD == 100.0
    p = StinkParams()
    assert p.equity_usd == 100.0
    assert p.risk_bps == 100.0
    assert p.max_loss_usd == 2.0
    assert p.max_notional == 40.0
    assert p.max_base_qty == 0.0015
    assert p.max_open_risk == 50.0


def test_paper_params_risk_at_100():
    p = paper_params()
    assert p.sizing_mode == "risk"
    assert p.equity_usd == 100.0
    assert abs(risk_budget_usd(p) - 1.0) < 1e-9  # 100 bps of $100
    # At $65k limit, budget $1 / 1% stop → ~0.00154 BTC, capped by max_notional $40
    d = compute_size(
        p.with_updates(
            vol_size_scale=False,
            depth_size_scale=False,
            mid_distance_scale=False,
            inventory_size_scale=False,
            session_size_scale=False,
        ),
        limit_px=65_000.0,
        mid_px=66_300.0,
        depth=0.02,
        size_fraction=1.0,
        hour=12,
    )
    assert d.mode == "risk"
    assert d.size < 0.01  # nowhere near 1 BTC
    assert d.notional <= 40.0 + 1e-6


def test_equity_from_env():
    with mock.patch.dict(os.environ, {"STINK_EQUITY_USD": "250"}, clear=False):
        assert equity_from_env() == 250.0
    with mock.patch.dict(os.environ, {"STINK_EQUITY_USD": ""}, clear=False):
        assert equity_from_env() == DEFAULT_EQUITY_USD
    p = risk_scaled_params(equity_usd=75.0)
    assert p.equity_usd == 75.0
