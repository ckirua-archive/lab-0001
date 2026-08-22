"""Focused tests for ETH features-equity sim harness (catalog + clip scale)."""

from __future__ import annotations

import pytest

from kraken_mm.research.run_features_equity_sim import (
    CLIP_USD,
    HARD_USD,
    LIVE_CLIP,
    LIVE_HARD,
    LIVE_MAX_POS,
    MAX_POS_USD,
    normalize_underlying,
    resolve_sim_params,
    usd_freeze_to_coin,
)
from kraken_mm.strategy.instruments import catalog_from_symbols


def test_normalize_underlying_aliases():
    assert normalize_underlying("eth") == "ETH"
    assert normalize_underlying("BTC") == "XBT"
    assert normalize_underlying("XBT") == "XBT"
    with pytest.raises(ValueError):
        normalize_underlying("SOL")


def test_eth_catalog_tick_and_size_decimals():
    specs = {s.symbol: s for s in catalog_from_symbols(["PF_ETHUSD", "FF_ETHUSD_260925"])}
    assert specs["PF_ETHUSD"].tick_size == pytest.approx(0.1)
    assert specs["PF_ETHUSD"].size_decimals == 3
    assert specs["FF_ETHUSD_260925"].tick_size == pytest.approx(0.1)
    assert specs["FF_ETHUSD_260925"].size_decimals == 3
    assert specs["PF_ETHUSD"].underlying == "ETH"


def test_xbt_catalog_unchanged():
    specs = {s.symbol: s for s in catalog_from_symbols(["PF_XBTUSD", "FF_XBTUSD_260925"])}
    assert specs["PF_XBTUSD"].tick_size == pytest.approx(1.0)
    assert specs["PF_XBTUSD"].size_decimals == 4


def test_usd_freeze_to_coin_scales_with_mid():
    clip, max_pos, hard = usd_freeze_to_coin(4_000.0)
    assert clip == pytest.approx(CLIP_USD / 4_000.0)
    assert max_pos == pytest.approx(MAX_POS_USD / 4_000.0)
    assert hard == pytest.approx(HARD_USD / 4_000.0)
    # Same USD notionals as BTC freeze @ $100k reference.
    assert CLIP_USD == pytest.approx(LIVE_CLIP * 100_000.0)
    assert clip > LIVE_CLIP  # ETH coin size larger than BTC coin at typical mids


def test_resolve_sim_params_eth_outputs_and_symbols():
    p = resolve_sim_params("ETH", spot_mid=3_500.0)
    assert p.underlying == "ETH"
    assert p.symbols == ("PF_ETHUSD", "FF_ETHUSD_260925")
    assert p.binance_symbol == "ETHUSDT"
    assert p.tick == pytest.approx(0.1)
    assert p.size_decimals == 3
    assert p.clip_coin == pytest.approx(CLIP_USD / 3_500.0)
    assert p.hard_coin == pytest.approx(HARD_USD / 3_500.0)
    assert p.json_out.name.startswith("eth_")
    assert p.json_out.parent.name == "out"
    assert "eth_" in p.png_out.name


def test_resolve_sim_params_xbt_default_regression():
    p = resolve_sim_params("XBT")
    assert p.underlying == "XBT"
    assert p.symbols == ("PF_XBTUSD", "FF_XBTUSD_260925")
    assert p.binance_symbol == "BTCUSDT"
    assert p.clip_coin == LIVE_CLIP
    assert p.max_pos_coin == LIVE_MAX_POS
    assert p.hard_coin == LIVE_HARD
    assert p.json_out.name == "kraken_features_equity_summary.json"
    assert p.json_out.parent.name == "research"
