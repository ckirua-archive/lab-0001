"""Spot broker OpenOrders sync gating (no network / no services)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.broker import LiveBroker
from stink_quoter.live.engine import MultipairEngine, vol5_lb48_lvn_params
from stink_quoter.live.kraken_private import PairMeta
from stink_quoter.live.portfolio import Portfolio


def _meta(pair: str = "XBTUSDC") -> PairMeta:
    return PairMeta(
        altname=pair,
        pair_key=pair,
        base="XXBT",
        quote="USDC",
        ordermin=0.00005,
        costmin=0.5,
        tick_size=0.1,
        pair_decimals=1,
        lot_decimals=8,
        status="online",
    )


def test_sync_open_orders_gated_and_single_fetch(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STINK_ORDER_SYNC_MIN_S", "10")
    params = vol5_lb48_lvn_params(equity_usd=100.0)
    engine = MultipairEngine(params, ["XBTUSDC"], pair_meta={"XBTUSDC": _meta()})
    port = Portfolio(state_path=tmp_path / "st.json")
    client = mock.MagicMock()
    client.open_orders.return_value = {
        "TX1": {
            "status": "open",
            "vol": "1.0",
            "vol_exec": "0",
            "userref": 71001,
            "descr": {"type": "buy", "pair": "XBTUSDC", "price": "100"},
        }
    }
    broker = LiveBroker(
        client,
        engine,
        {"XBTUSDC": _meta()},
        portfolio=port,
        state_path=tmp_path / "st.json",
    )
    assert broker.order_sync_min_s == 10.0

    broker.detect_fills()
    broker.detect_fills()
    broker.sync_open_orders()
    # One REST OpenOrders for three syncs within the gate window (no double-fetch).
    assert client.open_orders.call_count == 1
    assert "TX1" in broker.state.open_buys

    broker.sync_open_orders(force=True)
    assert client.open_orders.call_count == 2


def test_sync_open_orders_soft_fail_keeps_book(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("STINK_ORDER_SYNC_MIN_S", "0")
    params = vol5_lb48_lvn_params(equity_usd=100.0)
    engine = MultipairEngine(params, ["XBTUSDC"], pair_meta={"XBTUSDC": _meta()})
    port = Portfolio(state_path=tmp_path / "st.json")
    client = mock.MagicMock()
    client.open_orders.side_effect = [
        {
            "TX1": {
                "status": "open",
                "vol": "1.0",
                "vol_exec": "0",
                "userref": 71001,
                "descr": {"type": "buy", "pair": "XBTUSDC", "price": "100"},
            }
        },
        RuntimeError("EAPI:Rate limit exceeded"),
    ]
    broker = LiveBroker(
        client,
        engine,
        {"XBTUSDC": _meta()},
        portfolio=port,
        state_path=tmp_path / "st.json",
    )
    broker.sync_open_orders(force=True)
    assert "TX1" in broker.state.open_buys
    broker.sync_open_orders(force=True)
    assert "TX1" in broker.state.open_buys
    assert client.open_orders.call_count == 2


def test_futures_book_poll_gated_when_ws_unhealthy(monkeypatch):
    from stink_quoter.futures.live_broker import FuturesLiveBroker
    from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params

    monkeypatch.setenv("STINK_FUTURES_BOOK_SYNC_MIN_S", "10")
    engine = FuturesLiveEngine(futures_live_params(equity_usd=100.0), ["PF_XBTUSD"])
    client = mock.MagicMock()
    client.private_ws_status.return_value = {"healthy": False}
    client.open_orders.return_value = []
    client.open_positions.return_value = []
    broker = FuturesLiveBroker(client, engine, dry_run=False)
    assert broker.book_sync_min_s == 10.0
    broker.detect_fills()
    broker.detect_fills()
    assert client.open_orders.call_count == 1

    # Healthy WS → every cycle may refresh (gateway serves memory, not REST).
    client.private_ws_status.return_value = {"healthy": True}
    broker.detect_fills()
    assert client.open_orders.call_count == 2
