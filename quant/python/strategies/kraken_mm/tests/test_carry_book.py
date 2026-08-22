from __future__ import annotations

import pytest

from kraken_mm.strategy.carry_book import (
    CarryBook,
    CarryBookConfig,
    CarrySleeveConfig,
    PF_ETH,
    PF_XBT,
    compute_pair_skew_intents,
    ff_exit_slippage_bps,
)
from kraken_mm.strategy.carry_target import CarryTargetConfig
from kraken_mm.strategy.pair_residual import consumer_skew_bps


def _rich_ff_mids(step_i: int) -> dict[str, float]:
    pf_btc, pf_eth = 100_000.0, 3_000.0
    bump = 1.0 + 0.0001 * step_i
    return {
        PF_XBT: pf_btc,
        PF_ETH: pf_eth,
        "FF_XBTUSD_260925": pf_btc * bump,
        "FF_XBTUSD_261225": pf_btc * bump * 1.00005,
        "FF_ETHUSD_260925": pf_eth * bump,
    }


def test_sleeve_targets_are_delta_neutral():
    cfg = CarryBookConfig(
        basis_enabled=True,
        sleeves=(
            CarrySleeveConfig(
                sleeve_id="eth_sep",
                pf_symbol=PF_ETH,
                ff_symbol="FF_ETHUSD_260925",
                carry=CarryTargetConfig(
                    enabled=True,
                    entry_z=0.1,
                    min_persistence=0.01,
                    fast_halflife_s=10.0,
                    slow_halflife_s=600.0,
                    persistence_halflife_s=10.0,
                    max_gross_coin=0.016,
                ),
            ),
        ),
    )
    book = CarryBook(cfg)
    out = None
    for i in range(30):
        out = book.update(i * 60_000, _rich_ff_mids(i), spreads_bps={"FF_ETHUSD_260925": 4.0})
    assert out is not None
    pf_t = out.target_coin.get(PF_ETH, 0.0)
    ff_t = out.target_coin.get("FF_ETHUSD_260925", 0.0)
    assert pf_t + ff_t == pytest.approx(0.0, abs=1e-9)


def test_convergence_gate_blocks_flatten():
    cfg = CarryBookConfig(basis_enabled=True, convergence_hold=True)
    book = CarryBook(cfg)
    out = book.update(
        0,
        _rich_ff_mids(50),
        spreads_bps={"FF_XBTUSD_260925": 20.0, "FF_XBTUSD_261225": 20.0, "FF_ETHUSD_260925": 20.0},
    )
    assert any(not v for v in out.allow_flatten.values())
    assert not book.portfolio_flatten_allowed(out)


def test_pair_skew_only_worsens():
    ep = compute_pair_skew_intents(
        delta_btc_usd=10.0,
        delta_eth_usd=80.0,
        beta=1.0,
        kappa_ou=0.6,
        Br_usd=70.0,
    )
    assert ep.residual_usd > 0
    assert consumer_skew_bps(ep, "XBT") <= 0
    assert consumer_skew_bps(ep, "ETH") >= 0


def test_ff_exit_slippage_bounded():
    assert ff_exit_slippage_bps(0.0) == pytest.approx(1.0)
    assert ff_exit_slippage_bps(200.0) == pytest.approx(5.0)
    assert ff_exit_slippage_bps(40.0) == pytest.approx(2.0)


def test_portfolio_delta_beta_adjusted_not_sum():
    cfg = CarryBookConfig(basis_enabled=True)
    book = CarryBook(cfg)
    mids = _rich_ff_mids(10)
    # Mixed book: BTC long $100, ETH long $50 — old bug summed to $150
    pos = {"PF_XBTUSD": 0.001, "PF_ETHUSD": 50.0 / 3000.0}
    out = book.update(60_000, mids, positions_coin=pos)
    assert out.net_btc_usd == pytest.approx(100.0, rel=1e-3)
    assert out.net_eth_usd == pytest.approx(50.0, rel=1e-3)
    assert out.portfolio_delta_usd != pytest.approx(out.net_btc_usd + out.net_eth_usd, abs=1.0)


def test_per_underlying_hard_band():
    cfg = CarryBookConfig(portfolio_hard_usd=100.0)
    book = CarryBook(cfg)
    mids = _rich_ff_mids(0)
    pos = {"PF_XBTUSD": 0.002}  # ~$200 BTC delta
    out = book.update(0, mids, positions_coin=pos)
    assert book.per_underlying_hard_breach(out)
    assert not book.delta_in_hard_band(out)
