"""Regression tests for inventory MM runner config loading."""

from __future__ import annotations

import os
from unittest import mock

import pytest

from stink_quoter.futures.inventory_mm.runner import _load_signal_inventory_config


def test_load_signal_inventory_config_tight_inventory_no_name_error() -> None:
    """STINK_MM_TIGHT_INVENTORY=1 must not raise NameError for TIGHT_MAX_INVENTORY."""
    pairs = ["PF_XBTUSD", "PF_ETHUSD", "PF_HYPEUSD"]
    with mock.patch.dict(os.environ, {"STINK_MM_TIGHT_INVENTORY": "1"}, clear=False):
        params, pair_max = _load_signal_inventory_config(pairs)
    assert pair_max["PF_XBTUSD"] == pytest.approx(0.08)
    assert pair_max["PF_ETHUSD"] == pytest.approx(0.08)
    assert pair_max["PF_HYPEUSD"] == pytest.approx(0.04)
    assert "basis_skip_bps" not in params


def test_load_signal_inventory_config_basis_skip_bps() -> None:
    pairs = ["PF_XBTUSD"]
    with mock.patch.dict(
        os.environ,
        {"STINK_MM_BASIS_SKIP_BPS": "15", "STINK_MM_TIGHT_INVENTORY": "0"},
        clear=False,
    ):
        params, pair_max = _load_signal_inventory_config(pairs)
    assert params["basis_skip_bps"] == pytest.approx(15.0)
    assert pair_max == {}


def test_load_signal_inventory_config_pair_override() -> None:
    pairs = ["PF_XBTUSD"]
    with mock.patch.dict(
        os.environ,
        {"STINK_MM_MAX_INVENTORY_XBTUSD": "0.12", "STINK_MM_TIGHT_INVENTORY": "0"},
        clear=False,
    ):
        _, pair_max = _load_signal_inventory_config(pairs)
    assert pair_max["PF_XBTUSD"] == pytest.approx(0.12)
