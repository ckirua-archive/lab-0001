"""Portfolio bands, flatten targets, select_portfolio."""

from __future__ import annotations

from kraken_mm.strategy.instruments import DEFAULT_SPAIN_CATALOG
from kraken_mm.strategy.portfolio import (
    band_mode,
    build_delta_state,
    futures_deltas,
    hedge_side,
    position_size_coin,
    select_portfolio,
    soft_band_coin,
    soft_hard_bands,
    target_flatten_sizes,
)


def test_soft_hard_bands_frac():
    soft, hard = soft_hard_bands(hard_band=0.002, soft_band=None)
    assert hard == 0.002
    assert soft == soft_band_coin(0.002)
    assert 0 < soft < hard
    assert band_mode(soft * 0.5, soft, hard) == "ok"
    assert band_mode(0.5 * (soft + hard), soft, hard) == "soft"
    assert band_mode(hard, soft, hard) == "hard"


def test_hedge_side():
    assert hedge_side(0.1) == "ask"
    assert hedge_side(-0.1) == "bid"
    assert hedge_side(0.0) is None


def test_position_size_coin_prefers_signed_balance():
    assert position_size_coin({"balance": -0.0004, "size": 0.0004, "side": "short"}) == -0.0004
    assert position_size_coin({"balance": 0.0002, "size": 0.0002, "side": "long"}) == 0.0002


def test_position_size_coin_applies_side_when_size_absolute():
    assert position_size_coin({"size": 0.0004, "side": "short"}) == -0.0004
    assert position_size_coin({"size": 0.0001, "side": "long"}) == 0.0001


def test_futures_deltas_short_inventory_negative():
    pos = [
        {"symbol": "FF_XBTUSD_260925", "balance": -0.0001, "size": 0.0001, "side": "short"},
        {"symbol": "FF_XBTUSD_261225", "balance": -0.0004, "size": 0.0004, "side": "short"},
    ]
    d = futures_deltas(pos)
    assert d["FF_XBTUSD_260925"] == -0.0001
    assert d["FF_XBTUSD_261225"] == -0.0004
    assert sum(d.values()) == -0.0005
    out = target_flatten_sizes(list(d), d, target_abs_net=0.00012, min_clip=0.0001)
    assert out
    assert all(v > 0 for v in out.values())  # buys to cover shorts


def test_target_flatten_greedy():
    sizes = {"PF_XBTUSD": 0.003, "FF_XBTUSD_260925": 0.001}
    out = target_flatten_sizes(
        list(sizes), sizes, target_abs_net=0.0, min_clip=0.0001
    )
    assert abs(sum(sizes[k] + out.get(k, 0.0) for k in sizes)) < 1e-9
    assert out["PF_XBTUSD"] < 0


def test_select_portfolio_auto_prefers_perp():
    xbt = [i for i in DEFAULT_SPAIN_CATALOG if i.underlying == "XBT"]
    picked, reason = select_portfolio(xbt, mode="auto", max_n=2, min_names=2, underlying="XBT")
    assert reason.startswith("auto")
    assert len(picked) == 2
    assert picked[0].symbol == "PF_XBTUSD"


def test_build_delta_state_band():
    hard = 0.002
    soft = soft_band_coin(hard)
    st = build_delta_state(net=0.5 * (soft + hard), hard_coin=hard, soft_coin=soft)
    assert st.band == "soft"
    assert st.hedge == "ask"
