from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import pandas as pd

SPEC = importlib.util.spec_from_file_location("basis_research", Path(__file__).with_name("deribit_btc_basis_research.py"))
assert SPEC and SPEC.loader
research = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = research
SPEC.loader.exec_module(research)


def test_expiry_parser_excludes_perpetual() -> None:
    assert research.expiry_ms("future:BTC_USDC-28AUG26") is not None
    assert research.expiry_ms("future:BTC_USDC-PERPETUAL") is None


def test_cash_carry_sim_uses_executable_crosses_and_costs() -> None:
    expiry = research.expiry_ms("future:BTC_USDC-28AUG26")
    assert expiry is not None
    entry = expiry - 20 * 86_400_000
    exit_ = entry + 3_600_000
    quotes = pd.DataFrame([
        {"ts_ms": entry, "instrument_key": "spot:BTC_USDC", "bid": 99.9, "ask": 100.0},
        {"ts_ms": entry, "instrument_key": "future:BTC_USDC-28AUG26", "bid": 100.8, "ask": 100.9},
        {"ts_ms": exit_, "instrument_key": "spot:BTC_USDC", "bid": 100.5, "ask": 100.6},
        {"ts_ms": exit_, "instrument_key": "future:BTC_USDC-28AUG26", "bid": 100.55, "ask": 100.6},
    ])
    trades = research.simulate_pair(quotes, "future:BTC_USDC-28AUG26", "spot:BTC_USDC", "USDC", expiry, entry_annualized=0.1, exit_annualized=0.05)
    assert len(trades) == 1
    trade = trades[0]
    assert trade.exit_reason == "basis_compressed"
    assert trade.gross_return_bps == pytest.approx(70.0)
    assert trade.costs_bps == 24.0
    assert trade.net_return_bps == pytest.approx(46.0)


def test_binance_fair_price_is_backward_rolling_vwap() -> None:
    trades = pd.DataFrame([
        {"trade_id": 1, "price": 100.0, "quantity": 1.0, "quote_quantity": 100.0, "time_us": 1_000_000, "is_buyer_maker": False},
        {"trade_id": 2, "price": 110.0, "quantity": 2.0, "quote_quantity": 220.0, "time_us": 3_000_000, "is_buyer_maker": False},
    ])
    fair = research.binance_trade_fair_price(trades, window_seconds=5)
    assert fair.loc[fair.ts_ms == 3_000, "binance_vwap"].item() == pytest.approx(320 / 3)
    assert fair.loc[fair.ts_ms == 3_000, "binance_flow_imbalance"].item() == pytest.approx(1.0)
    joined = research.attach_binance_fair_price(pd.Series([3_500, 6_000]), fair, max_age_ms=1_000)
    assert joined.loc[joined.ts_ms == 3_500, "binance_vwap"].notna().item()
    assert joined.loc[joined.ts_ms == 6_000, "binance_vwap"].isna().item()
