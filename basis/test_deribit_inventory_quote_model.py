from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location('inventory_ladder', Path(__file__).with_name('deribit_inventory_quote_model.py'))
assert SPEC and SPEC.loader
model = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = model
SPEC.loader.exec_module(model)


def book() -> dict[str, float]:
    return {
        'bid_price_0': 100.0, 'bid_size_0': 3.0, 'ask_price_0': 100.5, 'ask_size_0': 1.0,
        'bid_price_1': 99.5, 'bid_size_1': 2.0, 'ask_price_1': 101.0, 'ask_size_1': 2.0,
        'bid_price_2': 99.0, 'bid_size_2': 1.0, 'ask_price_2': 101.5, 'ask_size_2': 1.0,
    }


def prints() -> pd.DataFrame:
    return pd.DataFrame({'ts_ms': [1_000, 1_100, 1_200], 'price': [100.0, 100.0, 100.0], 'size': [1.0, 2.0, 1.0]})


def test_microprice_and_vwap_are_observable_only() -> None:
    assert model.microprice(book()) == pytest.approx(100.375)
    assert model.rolling_vwap(prints(), 1_100) == pytest.approx(100.0)
    assert model.rolling_vwap(prints(), 999) is None


def test_flat_inventory_can_ladder_only_toward_higher_naked_poc() -> None:
    state = {'naked_pocs': (102.0,)}
    intents = model.quote_ladder(book(), state, prints(), 1_200, 0.0)
    assert [item.side for item in intents] == ['bid', 'bid', 'bid']
    assert [item.level for item in intents] == [0, 1, 2]


def test_inventory_cap_removes_risk_increasing_side_and_keeps_unwind_side() -> None:
    state = {'naked_pocs': (102.0,)}
    intents = model.quote_ladder(book(), state, prints(), 1_200, model.INVENTORY_CAP_BTC)
    assert [item.side for item in intents] == ['ask', 'ask', 'ask']
    assert all(item.inventory_before_btc == model.INVENTORY_CAP_BTC for item in intents)


def test_fill_path_is_hard_capped() -> None:
    state = {'naked_pocs': (102.0,)}
    bids = model.quote_ladder(book(), state, prints(), 1_200, 0.0)
    assert model.apply_fills(0.0, bids) == pytest.approx(model.INVENTORY_CAP_BTC)
    with pytest.raises(ValueError, match='breaches inventory cap'):
        model.apply_fills(model.INVENTORY_CAP_BTC, bids[:1])
