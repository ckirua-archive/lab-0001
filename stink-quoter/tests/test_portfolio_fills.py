"""Partial-fill accounting, remainder cancel policy, inventory-correct exits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.broker import LiveBroker
from stink_quoter.live.engine import DesiredOrder, MultipairEngine, vol5_lb48_lvn_params
from stink_quoter.live.kraken_private import PairMeta
from stink_quoter.live.portfolio import EntryLeg, Portfolio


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


def test_entry_leg_remaining():
    leg = EntryLeg(txid="T1", pair="XBTUSDC", desired_qty=1.0, filled_qty=0.35)
    assert leg.remaining_qty == pytest.approx(0.65)


def test_sync_partial_promotes_and_requests_cancel(tmp_path: Path):
    port = Portfolio(
        cancel_remainder_on_partial=True,
        state_path=tmp_path / "stink_live_state.json",
    )
    port.track_entry("T1", "XBTUSDC", desired_qty=1.0, depth=0.02, limit=65000.0, ref_high=66000.0)
    r = port.sync_order("T1", vol=1.0, vol_exec=0.4, avg_price=64990.0, status="open")
    assert r.kind == "promote"
    assert r.cancel_remainder is True
    assert r.filled_delta == pytest.approx(0.4)
    assert port.inventory_qty("XBTUSDC") == pytest.approx(0.4)
    assert port.inventory["XBTUSDC"].avg_entry == pytest.approx(64990.0)
    assert port.entries["T1"].remaining_qty == pytest.approx(0.6)


def test_sync_incremental_resize(tmp_path: Path):
    port = Portfolio(state_path=tmp_path / "s.json")
    port.track_entry("T1", "ETHUSDC", desired_qty=2.0, limit=2000.0)
    port.sync_order("T1", vol=2.0, vol_exec=0.5, avg_price=1999.0, status="open")
    r2 = port.sync_order("T1", vol=2.0, vol_exec=0.8, avg_price=1998.5, status="open")
    assert r2.kind == "resize"
    assert r2.filled_delta == pytest.approx(0.3)
    assert port.inventory_qty("ETHUSDC") == pytest.approx(0.8)
    assert port.inventory["ETHUSDC"].avg_entry == pytest.approx(1998.5)


def test_canceled_partial_still_promotes(tmp_path: Path):
    """Kraken status=canceled with vol_exec>0 must become inventory (bugfix)."""
    port = Portfolio(state_path=tmp_path / "s.json")
    port.track_entry("T1", "SOLUSDC", desired_qty=10.0, limit=70.0)
    r = port.sync_order("T1", vol=10.0, vol_exec=3.5, avg_price=69.5, status="canceled")
    assert r.kind == "promote"
    assert port.inventory_qty("SOLUSDC") == pytest.approx(3.5)
    # Remainder already gone — do not request another cancel
    assert r.cancel_remainder is False


def test_exit_qty_uses_filled_not_desired(tmp_path: Path):
    port = Portfolio(state_path=tmp_path / "s.json")
    port.track_entry("T1", "XBTUSDC", desired_qty=1.0, limit=65000.0)
    port.sync_order("T1", vol=1.0, vol_exec=0.25, avg_price=65000.0, status="open")
    assert port.exit_qty("XBTUSDC", frac=1.0) == pytest.approx(0.25)
    assert port.exit_qty("XBTUSDC", frac=0.5) == pytest.approx(0.125)
    taken = port.apply_exit("XBTUSDC", 0.25)
    assert taken == pytest.approx(0.25)
    assert port.inventory_qty("XBTUSDC") == 0.0


def test_persist_roundtrip(tmp_path: Path):
    path = tmp_path / "stink_live_state.json"
    port = Portfolio(cancel_remainder_on_partial=True, state_path=path)
    port.track_entry("T9", "XBTUSDC", desired_qty=0.01, depth=0.015, limit=64000.0, ref_high=65000.0)
    port.sync_order("T9", vol=0.01, vol_exec=0.004, avg_price=63950.0, status="open")
    port.mark_remainder_cancelled("T9")
    lot = port.inventory["XBTUSDC"]
    lot.exit_ts = 1_700_000_000.0
    lot.trail_armed = True
    lot.peak_px = 64100.0
    port.save()

    raw = json.loads(path.read_text())
    assert raw["version"] == 1
    assert raw["policy"]["cancel_remainder_on_partial"] is True
    assert raw["entries"][0]["filled_qty"] == pytest.approx(0.004)
    assert raw["entries"][0]["remaining_qty"] == pytest.approx(0.006)
    assert raw["inventory"][0]["qty"] == pytest.approx(0.004)

    loaded = Portfolio.load(path)
    assert loaded.inventory_qty("XBTUSDC") == pytest.approx(0.004)
    assert loaded.entries["T9"].remainder_cancelled is True
    assert loaded.inventory["XBTUSDC"].trail_armed is True
    assert loaded.inventory["XBTUSDC"].peak_px == pytest.approx(64100.0)


def test_keep_remainder_policy(tmp_path: Path):
    port = Portfolio(cancel_remainder_on_partial=False, state_path=tmp_path / "s.json")
    port.track_entry("T1", "XBTUSDC", desired_qty=1.0, limit=100.0)
    r = port.sync_order("T1", vol=1.0, vol_exec=0.2, avg_price=100.0, status="open")
    assert r.kind == "promote"
    assert r.cancel_remainder is False


def test_broker_partial_fill_cancels_remainder_and_sizes_exit(tmp_path: Path):
    params = vol5_lb48_lvn_params(equity_usd=100.0)
    engine = MultipairEngine(params, ["XBTUSDC"], pair_meta={"XBTUSDC": _meta()})
    port = Portfolio(state_path=tmp_path / "stink_live_state.json")
    client = mock.MagicMock()
    # Open order with partial fill
    client.open_orders.return_value = {
        "TX-PARTIAL": {
            "status": "open",
            "vol": "1.0",
            "vol_exec": "0.3",
            "avg_price": "65000",
            "userref": 71001,
            "descr": {"type": "buy", "pair": "XBTUSDC", "price": "64900"},
        }
    }
    client.query_orders.return_value = {}
    client.cancel_order.return_value = {"count": 1}

    broker = LiveBroker(
        client,
        engine,
        {"XBTUSDC": _meta()},
        portfolio=port,
        state_path=tmp_path / "stink_live_state.json",
    )
    broker.state.pending_entry_txids["TX-PARTIAL"] = DesiredOrder(
        pair="XBTUSDC",
        depth=0.02,
        limit=64900.0,
        size=1.0,
        ref_high=66000.0,
        risk_usd=10.0,
        sizing="test",
    )
    broker.portfolio.track_entry(
        "TX-PARTIAL", "XBTUSDC", desired_qty=1.0, depth=0.02, limit=64900.0, ref_high=66000.0
    )

    broker.detect_fills()

    pos = engine.open_position_for("XBTUSDC")
    assert pos is not None
    assert pos.size == pytest.approx(0.3)
    assert pos.fill_px == pytest.approx(65000.0)
    # Intended size must NOT be used
    assert pos.size != pytest.approx(1.0)
    client.cancel_order.assert_called()
    assert port.entries["TX-PARTIAL"].remainder_cancelled is True
    assert port.exit_qty("XBTUSDC") == pytest.approx(0.3)

    # Exit path uses filled qty
    pos.pending_exit_frac = 1.0
    pos.pending_exit_reason = "trail"
    client.add_market_order.return_value = {"txid": ["EX1"]}
    client.query_orders.return_value = {"EX1": {"avg_price": "65100", "vol_exec": "0.3"}}
    from stink_quoter.live.market import TickerSnap

    tickers = {
        "XBTUSDC": TickerSnap(
            pair="XBTUSDC", bid=65090.0, ask=65110.0, last=65100.0, mid=65100.0, ts=1.0
        )
    }
    broker.execute_exits([pos], tickers)
    # Market sell volume string should reflect 0.3 not 1.0
    args, kwargs = client.add_market_order.call_args
    assert kwargs["volume"] == "0.30000000" or float(kwargs["volume"]) == pytest.approx(0.3)
    assert not pos.open
    assert port.inventory_qty("XBTUSDC") == 0.0


def test_broker_restores_inventory_on_init(tmp_path: Path):
    path = tmp_path / "stink_live_state.json"
    port = Portfolio(state_path=path)
    port.track_entry("T1", "ETHUSDC", desired_qty=1.0, limit=2000.0, ref_high=2100.0)
    port.sync_order("T1", vol=1.0, vol_exec=0.5, avg_price=1990.0, status="canceled")
    port.mark_remainder_cancelled("T1")
    lot = port.inventory["ETHUSDC"]
    lot.exit_ts = 1_800_000_100.0
    lot.fill_ts = 1_800_000_000.0
    lot.trail_armed = True
    lot.peak_px = 2005.0
    port.save()

    params = vol5_lb48_lvn_params(equity_usd=100.0)
    engine = MultipairEngine(params, ["ETHUSDC"], pair_meta={"ETHUSDC": _meta("ETHUSDC")})
    client = mock.MagicMock()
    client.open_orders.return_value = {}
    loaded = Portfolio.load(path)
    broker = LiveBroker(
        client,
        engine,
        {"ETHUSDC": _meta("ETHUSDC")},
        portfolio=loaded,
        state_path=path,
    )
    pos = engine.open_position_for("ETHUSDC")
    assert pos is not None
    assert pos.size == pytest.approx(0.5)
    assert pos.fill_px == pytest.approx(1990.0)
    assert pos.exit_ts == pytest.approx(1_800_000_100.0)
    assert pos.exit_book is not None
    assert pos.exit_book.trail_armed is True
    assert broker.portfolio.inventory_qty("ETHUSDC") == pytest.approx(0.5)


def test_engine_register_fill_resizes_same_txid():
    params = vol5_lb48_lvn_params(equity_usd=100.0)
    engine = MultipairEngine(params, ["XBTUSDC"], pair_meta={"XBTUSDC": _meta()})
    p1 = engine.register_fill("XBTUSDC", fill_px=100.0, size=0.2, depth=0.02, entry_txid="T1")
    p2 = engine.register_fill("XBTUSDC", fill_px=99.0, size=0.5, depth=0.02, entry_txid="T1")
    assert p1 is p2
    assert p2.size == pytest.approx(0.5)
    assert p2.fill_px == pytest.approx(99.0)
    assert len(engine.state.open_positions) == 1
