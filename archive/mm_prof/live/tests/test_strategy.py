"""Unit tests for mm_prof.strategy pure functions (STRATEGY_SPEC)."""

from __future__ import annotations

import numpy as np
import pytest

from mm_prof.strategy import (
    DEFAULT_SIGNAL_IDS,
    NODE_HVN,
    NODE_LVN,
    SPEC_VERSION,
    StrategyParams,
    apply_kill_latch,
    build_quote_decision,
    compute_fair_value,
    compute_skew,
    compute_spread,
    compute_spread_mult,
    inventory_zones,
    signal_fade,
    signal_h4,
    signal_h5,
)


def test_spec_version_pinned() -> None:
    assert SPEC_VERSION == "1.1.0"
    assert StrategyParams().spec_version == SPEC_VERSION
    assert set(DEFAULT_SIGNAL_IDS) == {"H1B.1", "H11"}
    p = StrategyParams()
    assert p.kappa_h11 > 0.0
    assert p.kappa_h4 == 0.0
    assert p.kappa_h5 == 0.0
    assert p.kappa_h8 == 0.0
    assert p.kappa_depth == 0.0


def test_fair_value_blend_and_confidence() -> None:
    r = compute_fair_value(
        vwap_hot=100.0,
        vwap_session=99.0,
        poc=102.0,
        mid=101.0,
        h1b1_stability=1.0,
    )
    # w_vwap0 * (0.5+0.5*1) = 0.65 within [0.35, 0.85]
    assert r.w_vwap == pytest.approx(0.65)
    assert r.w_poc == pytest.approx(0.35)
    assert r.fv == pytest.approx(0.65 * 100.0 + 0.35 * 102.0)
    assert r.fv_confidence == pytest.approx(1.0)

    low = compute_fair_value(
        vwap_hot=100.0,
        vwap_session=99.0,
        poc=102.0,
        mid=101.0,
        h1b1_stability=0.0,
    )
    assert low.w_vwap == pytest.approx(0.35)  # clipped at w_min
    assert low.fv_confidence == pytest.approx(0.0)


def test_fair_value_fallback_mid() -> None:
    r = compute_fair_value(
        vwap_hot=float("nan"),
        vwap_session=float("nan"),
        poc=float("nan"),
        mid=55.0,
        h1b1_stability=0.8,
    )
    assert r.fv == pytest.approx(55.0)
    assert r.fv_confidence == 0.0


def test_signal_h4_reversion() -> None:
    # mid above VWAP → negative signal (lean ask / sell)
    s = signal_h4(mid=102.0, vwap_ref=100.0, vwap_std=1.0, z_ref=2.0)
    assert s == pytest.approx(-1.0)  # z=2 → -z/z_ref = -1
    s2 = signal_h4(mid=98.0, vwap_ref=100.0, vwap_std=1.0, z_ref=2.0)
    assert s2 == pytest.approx(1.0)


def test_signal_h5_toward_zone() -> None:
    # zone above mid → positive (bid lean toward zone)
    s = signal_h5(mid=100.0, zone_mid=100.25, h5_bps=25.0)
    # dist = 0.0025 / mid_frac_band 0.0025 = 1
    assert s == pytest.approx(1.0)
    assert signal_h5(mid=100.0, zone_mid=float("nan"), h5_bps=25.0) == 0.0


def test_signal_fade() -> None:
    assert signal_fade(-1.0, 0.5) == pytest.approx(-0.5)
    assert signal_fade(2.0, 1.5) == pytest.approx(1.0)


def test_compute_skew_caps_and_inventory() -> None:
    # Long inventory with κ_inv < 0 → negative skew
    r = compute_skew(
        inventory=0.5,
        mid=100.0,
        vwap_ref=100.0,
        vwap_std=1.0,
        params=StrategyParams(signal_ids=("H4",)),  # no directional signals
    )
    assert r.inventory_norm == pytest.approx(0.5)
    assert r.skew < 0.0
    assert r.skew_side == -1
    assert 1.0 <= r.skew_mult <= StrategyParams().skew_mult_max

    # Huge H4 drive still capped
    p = StrategyParams(signal_ids=("H4",), kappa_h4=1.0, skew_cap=0.002)
    r2 = compute_skew(
        inventory=0.0,
        mid=110.0,
        vwap_ref=100.0,
        vwap_std=1.0,
        params=p,
    )
    assert r2.skew == pytest.approx(-0.002)


def test_spread_hvn_lvn_and_h10() -> None:
    p = StrategyParams(signal_ids=("H3", "H10", "H1B.1"))
    hvn = compute_spread_mult(node_regime=NODE_HVN, fv_confidence=1.0, params=p)
    lvn = compute_spread_mult(node_regime=NODE_LVN, fv_confidence=1.0, params=p)
    assert hvn.factors["H3"] == pytest.approx(p.h3_hvn)
    assert lvn.factors["H3"] == pytest.approx(p.h3_lvn)
    assert lvn.spread_mult > hvn.spread_mult

    wide = compute_spread_mult(
        node_regime=0,
        vah=101.0,
        val=99.0,
        poc=100.0,
        fv_confidence=1.0,
        params=p,
    )
    # width = 0.02 → 1 + 8*(0.02-0.01) = 1.08
    assert wide.factors["H10"] == pytest.approx(1.08)

    abs_spread = compute_spread(100.0, 1.0, p)
    assert abs_spread == pytest.approx(p.s0 * 100.0)


def test_inventory_soft_hard_cross() -> None:
    p = StrategyParams(max_pos=1.0, soft_inv=0.5, inv_cross=0.85, cross_frac=0.5)
    soft = inventory_zones(0.6, p)
    assert soft.in_soft and not soft.in_hard
    assert soft.inventory_pace_mult > 1.0

    hard = inventory_zones(0.9, p)
    assert hard.in_hard
    assert hard.cross_unwind == pytest.approx(-0.45)  # -sign(long)*0.5*0.9
    assert hard.inventory_pace_mult == pytest.approx(p.pace_max)

    short_hard = inventory_zones(-0.9, p)
    assert short_hard.cross_unwind == pytest.approx(0.45)


def test_kill_latch() -> None:
    p = StrategyParams()
    skew, sm, pace = apply_kill_latch(
        skew=0.001, spread_mult=1.1, inventory_pace_mult=1.2, params=p
    )
    assert skew == 0.0
    assert sm == pytest.approx(p.spread_mult_max)
    assert pace == pytest.approx(p.pace_max)


def test_build_quote_decision_integration_levers() -> None:
    d = build_quote_decision(
        mid=100.0,
        inventory=0.0,
        vwap_hot=100.0,
        vwap_session=100.0,
        vwap_std=1.0,
        poc=100.0,
        vah=101.0,
        val=99.0,
        h1b1_stability=1.0,
        depth_imbalance=0.0,
        node_regime=NODE_HVN,
    )
    assert d.spec_version == SPEC_VERSION
    assert d.ask > d.bid
    assert d.fv == pytest.approx(100.0)
    assert d.skew_mult >= 1.0
    assert d.spread_mult > 0.0
    assert d.inventory_pace_mult >= 1.0
    assert d.cross_unwind == 0.0
    assert not d.kill_latched


def test_build_quote_decision_kill_flattens() -> None:
    d = build_quote_decision(
        mid=100.0,
        inventory=0.4,
        vwap_hot=100.0,
        vwap_session=100.0,
        vwap_std=1.0,
        poc=100.0,
        kill_latched=True,
    )
    assert d.kill_latched
    assert d.skew == 0.0
    assert d.skew_side == 0
    assert d.spread_mult == pytest.approx(StrategyParams().spread_mult_max)
    assert d.cross_unwind == pytest.approx(-0.4)


def test_inactive_survivor_zeroes_factor() -> None:
    # Only H4 active — H5 zone should not move skew
    p = StrategyParams(signal_ids=("H4",))
    a = compute_skew(
        inventory=0.0,
        mid=100.0,
        vwap_ref=100.0,
        vwap_std=1.0,
        zone_mid=101.0,
        params=p,
    )
    b = compute_skew(
        inventory=0.0,
        mid=100.0,
        vwap_ref=100.0,
        vwap_std=1.0,
        zone_mid=float("nan"),
        params=p,
    )
    assert a.skew == pytest.approx(b.skew)
    assert "H5" not in a.components


def test_params_spec_version_mismatch_raises() -> None:
    bad = StrategyParams(spec_version="0.0.0")
    with pytest.raises(ValueError, match="spec_version"):
        build_quote_decision(mid=100.0, inventory=0.0, params=bad)
