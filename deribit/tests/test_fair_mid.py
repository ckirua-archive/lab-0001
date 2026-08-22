"""Unit tests for trade-aware fair mid composition."""

from __future__ import annotations

from deribit_mm.strategy.fair_mid import (
    FairMidConfig,
    FairMidState,
    compose_fair_mid,
)
from deribit_mm.strategy.mo_alpha import MoAlphaConfig


def test_compose_mid_only() -> None:
    snap = compose_fair_mid(100.0, use_micro=False, use_binance=False, use_cartea_mu=False, use_inv_skew=False)
    assert snap.fair == 100.0
    assert snap.reason == "mid"


def test_compose_micro_blend_bn() -> None:
    snap = compose_fair_mid(
        100.0,
        micro=102.0,
        bn_mid=110.0,
        bn_alpha=0.5,
        use_cartea_mu=False,
        use_inv_skew=False,
    )
    # (1-0.5)*102 + 0.5*110 = 106
    assert abs(snap.fair - 106.0) < 1e-12
    assert snap.reason == "blend"


def test_compose_bn_missing_falls_to_micro() -> None:
    snap = compose_fair_mid(
        100.0,
        micro=101.0,
        bn_mid=None,
        bn_alpha=0.5,
        use_cartea_mu=False,
        use_inv_skew=False,
    )
    assert abs(snap.fair - 101.0) < 1e-12


def test_compose_cartea_eta_raises_fair() -> None:
    snap = compose_fair_mid(
        100_000.0,
        mu_hat=2.0,
        eta_bps=0.5,
        use_micro=False,
        use_binance=False,
        use_inv_skew=False,
    )
    # eta_term = 100000 * 0.5 * 2 * 1e-4 = 10
    assert abs(snap.eta_term - 10.0) < 1e-9
    assert abs(snap.fair - 100_010.0) < 1e-9


def test_compose_inv_skew_lowers_fair_when_long() -> None:
    snap = compose_fair_mid(
        100_000.0,
        q=1.0,
        sigma=0.4,
        inv_gamma=0.1,
        inv_horizon_years=7.0 / 365.0,
        use_micro=False,
        use_binance=False,
        use_cartea_mu=False,
    )
    assert snap.inv_term > 0.0
    assert snap.fair < 100_000.0


def test_state_disabled_returns_mid() -> None:
    st = FairMidState(FairMidConfig(enabled=False))
    st.push_trade(1.0, "buy")
    f = st.update(mid=50_000.0, bid=49999.0, ask=50001.0, bid_sz=1.0, ask_sz=1.0)
    assert f == 50_000.0
    assert st.last is not None and st.last.reason == "disabled"


def test_state_trades_move_mu() -> None:
    cfg = FairMidConfig(
        enabled=True,
        bn_alpha=0.0,
        eta_bps=1.0,
        use_binance=False,
        use_inv_skew=False,
        use_micro=False,
    )
    st = FairMidState(cfg, mo_config=MoAlphaConfig(enabled=True, kappa=1.0, eta_pos=1.0, eta_neg=1.0))
    st.push_trade(1.0, "buy")
    st.push_trade(1.1, "buy")
    f = st.update(mid=100_000.0, now_s=1.1)
    assert st.mo.alpha > 0.0
    assert f > 100_000.0


def test_ema_smooth_lags() -> None:
    cfg = FairMidConfig(
        enabled=True,
        bn_alpha=0.0,
        eta_bps=0.0,
        ema_halflife_s=10.0,
        use_binance=False,
        use_cartea_mu=False,
        use_inv_skew=False,
        use_micro=True,
    )
    st = FairMidState(cfg)
    f0 = st.update(mid=100.0, bid=99.0, ask=101.0, bid_sz=1.0, ask_sz=1.0, ts_ms=0)
    assert abs(f0 - 100.0) < 1e-9  # equal sizes → mid
    f1 = st.update(mid=100.0, bid=99.0, ask=101.0, bid_sz=10.0, ask_sz=1.0, ts_ms=1000)
    # micro moves toward ask; EMA should lag raw micro
    assert st.last is not None
    assert "+ema" in st.last.reason
    assert f1 > 100.0
