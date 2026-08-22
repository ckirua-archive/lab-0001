"""Unit tests for pair residual consumer helpers (worsen-only, no OE)."""

from __future__ import annotations

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.pair_residual import (
    UnitSkewIntent,
    apply_pair_residual_intent,
    compute_kalman_sleeve_ou_epoch,
    consumer_skew_bps,
    epoch_is_fresh,
    worsen_only_shift,
)


def test_worsen_only_never_tightens_bid_ask() -> None:
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 100.0, 0.001)],
        asks=[QuoteLayer("sell", 100.1, 0.001)],
        mid=100.05,
    )
    out = worsen_only_shift(intent, 10.0)  # prices down
    assert out.bids[0].price <= 100.0
    assert out.asks[0].price >= 100.1
    out2 = worsen_only_shift(
        QuoteIntent(
            symbol="PF_XBTUSD",
            bids=[QuoteLayer("buy", 100.0, 0.001)],
            asks=[QuoteLayer("sell", 100.1, 0.001)],
        ),
        -10.0,
    )
    assert out2.bids[0].price <= 100.0
    assert out2.asks[0].price >= 100.1


def test_eth_heavy_residual_signs() -> None:
    ep = compute_kalman_sleeve_ou_epoch(
        delta_btc_usd=10.0,
        delta_eth_usd=60.0,
        beta=1.0,
        kappa_ou=0.5,
        Br_usd=70.0,
        ts_unix=1_700_000_000.0,
        epoch=1,
    )
    assert ep.residual_usd > 0
    assert consumer_skew_bps(ep, "XBT") < 0  # encourage BTC buys
    assert consumer_skew_bps(ep, "ETH") > 0  # discourage ETH buys
    assert not ep.backstop_clip


def test_apply_overlay_updates_skew() -> None:
    ep = compute_kalman_sleeve_ou_epoch(
        delta_btc_usd=-80.0,
        delta_eth_usd=10.0,
        beta=1.0,
        kappa_ou=0.8,
        Br_usd=70.0,
        ts_unix=1_700_000_000.0,
        epoch=2,
    )
    intent = QuoteIntent(
        symbol="PF_ETHUSD",
        bids=[QuoteLayer("buy", 2500.0, 0.01)],
        asks=[QuoteLayer("sell", 2501.0, 0.01)],
        skew_bps=0.0,
        reason="as_join",
    )
    out, lean = apply_pair_residual_intent(intent, ep, "ETH")
    assert abs(lean) > 0
    assert "pair_resid" in (out.reason or "")
    assert epoch_is_fresh(ep, now=1_700_000_030.0, max_age_s=120.0)
    assert not epoch_is_fresh(ep, now=1_700_000_400.0, max_age_s=120.0)


def test_unit_intent_dataclass_roundtrip() -> None:
    u = UnitSkewIntent(portfolio_skew_bps=3.5, prefer_side="sell", worsen_bid=True)
    assert u.portfolio_skew_bps == 3.5
