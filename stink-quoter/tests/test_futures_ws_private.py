"""Unit tests for Futures private WS signing / cache / fill cursor / fee PnL."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_engine import net_pnl_usd
from stink_quoter.gateway.futures_ws_private import (
    FuturesPrivateWs,
    normalize_account_log,
    normalize_fill,
    normalize_order,
    normalize_position,
    rest_fill_to_ws_row,
    sign_challenge,
)


def test_sign_challenge_kraken_vector():
    # https://docs.kraken.com/exchange/guides/futures/websockets#sign-challenge
    challenge = "c100b894-1729-464d-ace1-52dbce11db42"
    api_secret = (
        "7zxMEF5p/Z8l2p2U7Ghv6x14Af+Fx+92tPgUdVQ748FOIrEoT9bgT+bTRfXc5pz8na+hL/QdrCVG7bh9KpT0eMTm"
    )
    expected = "4JEpF3ix66GA2B+ooK128Ift4XQVtc137N9yeg4Kqsn9PI0Kpzbysl9M1IeCEdjg0zl00wkVqcsnG4bmnlMb3A=="
    assert sign_challenge(api_secret, challenge) == expected


def test_normalize_order_and_position():
    order = normalize_order(
        {
            "instrument": "PF_XBTUSD",
            "order_id": "abc",
            "direction": 0,
            "qty": 1.5,
            "filled": 0.0,
            "limit_price": 100.0,
            "cliOrdId": "skf123",
        }
    )
    assert order is not None
    assert order["symbol"] == "PF_XBTUSD"
    assert order["side"] == "buy"
    assert order["cliOrdId"] == "skf123"

    pos = normalize_position(
        {"instrument": "PF_ETHUSD", "balance": -2.0, "entry_price": 2000.0}
    )
    assert pos is not None
    assert pos["side"] == "short"
    assert pos["size"] == pytest.approx(2.0)
    assert pos["entryPrice"] == pytest.approx(2000.0)


def test_snapshot_apply_and_fill_ring_cursor():
    # Bypass credential load — construct with dummy keys, never start socket.
    ws = FuturesPrivateWs(api_key="k", api_secret="c2VjcmV0")  # base64 "secret"

    class _Ready:
        def set(self) -> None:
            return None

    class _Transport:
        def send(self, *_a, **_k) -> None:
            return None

    ws._handle_message(
        {
            "feed": "open_orders_snapshot",
            "orders": [
                {
                    "instrument": "PF_XBTUSD",
                    "order_id": "o1",
                    "direction": 1,
                    "qty": 0.01,
                    "filled": 0,
                    "limit_price": 50000,
                }
            ],
        },
        _Transport(),  # type: ignore[arg-type]
        _Ready(),  # type: ignore[arg-type]
    )
    ws._handle_message(
        {
            "feed": "open_positions",
            "positions": [
                {"instrument": "PF_XBTUSD", "balance": 0.01, "entry_price": 49900}
            ],
        },
        _Transport(),  # type: ignore[arg-type]
        _Ready(),  # type: ignore[arg-type]
    )
    with ws._lock:
        ws._state.connected = True
        ws._state.subscribed = {"fills", "open_orders", "open_positions"}
        ws._state.last_msg_ts = time.time()

    assert len(ws.open_orders()) == 1
    assert ws.open_orders()[0]["side"] == "sell"
    assert len(ws.open_positions()) == 1
    assert ws.is_healthy()

    # Flat/quiet books: snapshots ok ⇒ healthy even if last_msg is ancient
    # (avoids REST open_orders storms + reconnect loops).
    with ws._lock:
        ws._state.last_msg_ts = time.time() - 10_000.0
    assert ws.is_healthy()

    ws._ingest_fill(
        {
            "fill_id": "f1",
            "order_id": "o1",
            "instrument": "PF_XBTUSD",
            "price": 49900,
            "qty": 0.01,
            "buy": False,
            "fill_type": "maker",
            "fee_paid": -0.01,
            "fee_currency": "USD",
            "time": 1_700_000_000_000,
            "cliOrdId": "skf1",
        }
    )
    ws._ingest_fill(
        {
            "fill_id": "f2",
            "order_id": "o2",
            "instrument": "PF_ETHUSD",
            "price": 2000,
            "qty": 0.1,
            "buy": True,
            "fill_type": "taker",
            "fee_paid": 0.05,
            "fee_currency": "USD",
            "time": 1_700_000_001_000,
        }
    )
    # duplicate fill_id ignored
    ws._ingest_fill(
        {
            "fill_id": "f1",
            "order_id": "o1",
            "instrument": "PF_XBTUSD",
            "price": 49900,
            "qty": 0.01,
            "buy": False,
        }
    )

    batch1 = ws.fills_since(0)
    assert len(batch1["fills"]) == 2
    cur = batch1["cursor"]
    batch2 = ws.fills_since(cur)
    assert batch2["fills"] == []
    assert batch2["cursor"] == cur
    assert batch1["fills"][0]["fee_paid"] == pytest.approx(-0.01)
    assert batch1["fills"][0]["cliOrdId"] == "skf1"

    # Regression: status() must read ``_state.fills`` (not ``.fill``) when buffer nonempty.
    st = ws.status()
    assert st["n_fills_buffered"] == 2
    assert st["fill_cursor"] == cur
    assert st["healthy"] is True
    assert "fills" in st["subscribed"]


def test_normalize_fill_fields():
    f = normalize_fill(
        {
            "fill_id": "x",
            "order_id": "o",
            "instrument": "PF_SOLUSD",
            "price": 100,
            "qty": 2,
            "buy": True,
            "fill_type": "maker",
            "fee_paid": 0.1,
            "fee_currency": "USD",
            "time": 1_700_000_000_500,
            "cliOrdId": "c1",
        },
        seq=7,
    )
    assert f is not None
    assert f["seq"] == 7
    assert f["side"] == "buy"
    assert f["time"] == pytest.approx(1_700_000_000.5)


def test_fee_aware_net_pnl():
    net, gross, src = net_pnl_usd(
        side="long",
        entry_px=100.0,
        exit_px=101.0,
        qty=2.0,
        entry_fee=0.04,
        exit_fee=0.06,
    )
    assert gross == pytest.approx(2.0)
    assert net == pytest.approx(2.0 - 0.04 - 0.06)
    assert src == "exchange_fees"

    net2, gross2, src2 = net_pnl_usd(
        side="short",
        entry_px=100.0,
        exit_px=99.0,
        qty=1.0,
    )
    assert gross2 == pytest.approx(1.0)
    assert src2 == "approx_maker_taker"
    assert net2 < gross2

    net3, _, src3 = net_pnl_usd(
        side="long",
        entry_px=100.0,
        exit_px=101.0,
        qty=1.0,
        fee_source="approx_timeout",
    )
    assert src3 == "approx_timeout"
    assert net3 < 1.0


def test_account_log_ring_and_since():
    ws = FuturesPrivateWs(api_key="k", api_secret="c2VjcmV0")
    assert "account_log" in ws.feeds

    ws._handle_message(
        {
            "feed": "account_log_snapshot",
            "logs": [
                {
                    "id": 10,
                    "date": "2024-01-01T00:00:00.000Z",
                    "asset": "xbt",
                    "info": "funding rate change",
                    "booking_uid": "b1",
                    "realized_funding": -0.001,
                    "fee": 0.0,
                }
            ],
        },
        type("T", (), {"send": lambda *a, **k: None})(),  # type: ignore[arg-type]
        type("R", (), {"set": lambda self: None})(),  # type: ignore[arg-type]
    )
    ws._handle_message(
        {
            "feed": "account_log",
            "new_entry": {
                "id": 11,
                "date": "2024-01-01T01:00:00.000Z",
                "asset": "xbt",
                "info": "funding rate change",
                "booking_uid": "b2",
                "realized_funding": 0.002,
                "fee": 0.0,
            },
        },
        type("T", (), {"send": lambda *a, **k: None})(),  # type: ignore[arg-type]
        type("R", (), {"set": lambda self: None})(),  # type: ignore[arg-type]
    )
    # duplicate id ignored
    assert ws._ingest_account_log(
        {
            "id": 10,
            "date": "2024-01-01T00:00:00.000Z",
            "asset": "xbt",
            "info": "funding rate change",
            "booking_uid": "b1",
            "realized_funding": -0.001,
        }
    ) is False

    batch = ws.account_log_since(0)
    assert len(batch["logs"]) == 2
    cur = batch["cursor"]
    assert ws.account_log_since(cur)["logs"] == []
    st = ws.status()
    assert st["n_account_log_buffered"] == 2
    assert st["account_log_cursor"] == cur

    norm = normalize_account_log(
        {
            "id": 99,
            "date": "2024-06-01T12:00:00.000Z",
            "asset": "eth",
            "info": "futures trade",
            "booking_uid": "u",
            "realized_funding": -1.5e-6,
        },
        seq=1,
    )
    assert norm is not None
    assert norm["ts"] > 0
    assert norm["realized_funding"] == pytest.approx(-1.5e-6)


def test_rest_fills_backfill_dedupes():
    ws = FuturesPrivateWs(api_key="k", api_secret="c2VjcmV0")
    ws._ingest_fill(
        {
            "fill_id": "f-ws",
            "order_id": "o1",
            "instrument": "PF_XBTUSD",
            "price": 50000,
            "qty": 0.01,
            "buy": True,
            "fee_paid": 0.01,
            "time": 1_700_000_000_000,
        }
    )
    rest_batch = [
        {
            "fill_id": "f-ws",  # already in ring
            "order_id": "o1",
            "symbol": "PF_XBTUSD",
            "price": 50000,
            "size": 0.01,
            "side": "buy",
            "fillType": "maker",
            "fillTime": "2023-11-14T22:13:20.000Z",
        },
        {
            "fill_id": "f-rest",
            "order_id": "o2",
            "symbol": "PF_ETHUSD",
            "price": 2000,
            "size": 0.1,
            "side": "sell",
            "fillType": "taker",
            "fillTime": "2023-11-14T22:13:21.000Z",
            "fee_paid": 0.05,
        },
        {
            "fill_id": "f-rest",  # dupe within REST batch
            "order_id": "o2",
            "symbol": "PF_ETHUSD",
            "price": 2000,
            "size": 0.1,
            "side": "sell",
            "fillTime": "2023-11-14T22:13:21.000Z",
        },
    ]
    added = ws.backfill_rest_fills(rest_batch)
    assert added == 1
    batch = ws.fills_since(0)
    ids = {f["fill_id"] for f in batch["fills"]}
    assert ids == {"f-ws", "f-rest"}
    assert ws.status()["rest_reconcile_count"] == 1
    assert ws.status()["last_rest_reconcile_n"] == 1

    mapped = rest_fill_to_ws_row(rest_batch[1])
    assert mapped["instrument"] == "PF_ETHUSD"
    assert mapped["qty"] == 0.1
    assert mapped["fill_type"] == "taker"
