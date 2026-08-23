"""Exchange min clamp + live gate helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.exchange import clamp_to_exchange_mins
from stink_quoter.live.kraken_private import PairMeta
from stink_quoter.live.runner import _live_allowed, _orders_allowed, main


def _meta(ordermin: float, costmin: float = 0.5) -> PairMeta:
    return PairMeta(
        altname="XBTUSDC",
        pair_key="XBTUSDC",
        base="XXBT",
        quote="USDC",
        ordermin=ordermin,
        costmin=costmin,
        tick_size=0.1,
        pair_decimals=1,
        lot_decimals=8,
        status="online",
    )


def test_clamp_bumps_to_ordermin():
    c = clamp_to_exchange_mins(0.00001, 65000.0, _meta(0.00005), max_notional=40.0)
    assert c.size == pytest.approx(0.00005)
    assert c.bumped
    assert not c.skip_reason


def test_clamp_skips_when_min_exceeds_cap():
    # absurd ordermin
    c = clamp_to_exchange_mins(0.001, 65000.0, _meta(1.0), max_notional=40.0)
    assert c.size == 0.0
    assert "exceeds cap" in c.skip_reason


def test_live_gates_default_off():
    with mock.patch.dict(os.environ, {"STINK_LIVE": "", "STINK_LIVE_ORDERS": ""}, clear=False):
        ok, _ = _live_allowed()
        assert not ok
        ok2, _ = _orders_allowed()
        assert not ok2


def test_live_refuses_without_env():
    with mock.patch.dict(os.environ, {"STINK_LIVE": "", "STINK_LIVE_ORDERS": ""}, clear=False):
        rc = main(["--live", "--cycles", "1", "--poll", "1"])
        assert rc == 2
