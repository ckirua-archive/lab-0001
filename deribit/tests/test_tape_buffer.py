"""Print buffer + public-trade parse + bus wiring tests."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from deribit_mm.tape.buffer import PrintBuffer
from deribit_mm.tape.bus import TapeBusServer
from deribit_mm.tape.client import TapeClient
from deribit_mm.tape.models import PrintEvent
from deribit_mm.tape.ws import parse_public_trade


def test_print_buffer_ttl_and_dedupe() -> None:
    buf = PrintBuffer(window_s=2.0, max_prints=100)
    assert buf.push(PrintEvent(1.0, 100.0, 10.0, "buy", "BTC-PERPETUAL", "a")) is not None
    assert buf.push(PrintEvent(1.1, 101.0, 10.0, "buy", "BTC-PERPETUAL", "a")) is None  # dup
    assert buf.push(PrintEvent(1.2, 99.0, 5.0, "sell", "BTC-PERPETUAL", "b")) is not None
    recent = buf.recent("BTC-PERPETUAL", now=1.5, window_s=2.0)
    assert len(recent) == 2
    assert recent[0].trade_id == "a"
    # Expired
    assert buf.recent("BTC-PERPETUAL", now=10.0, window_s=2.0) == []


def test_parse_public_trade_direction() -> None:
    ev = parse_public_trade(
        {
            "trade_id": "x1",
            "instrument_name": "BTC-PERPETUAL",
            "price": 50000.0,
            "amount": 20.0,
            "direction": "sell",
            "timestamp": 1_700_000_000_000,
        }
    )
    assert ev is not None
    assert ev.side == "sell"
    assert ev.ts == 1_700_000_000.0
    assert ev.size == 20.0


def test_tape_bus_roundtrip(tmp_path) -> None:
    sock_path = tmp_path / "tape.sock"
    url = f"unix://{sock_path}"
    buf = PrintBuffer(window_s=30.0)
    buf.push(PrintEvent(time.time(), 1.0, 1.0, "buy", "BTC-PERPETUAL", "t1"))
    server = TapeBusServer(buf, url=url)
    server.bind()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Wait for listen
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        client = TapeClient(url)
        h = client.health()
        assert h.get("ok") is True
        assert h.get("push_count", 0) >= 1
        prints = client.recent_prints("BTC-PERPETUAL", window_s=30.0)
        assert len(prints) == 1
        assert prints[0].trade_id == "t1"
        # Cursor advances — second drain empty
        assert client.recent_prints("BTC-PERPETUAL", window_s=30.0) == []
        client.close()
    finally:
        server.stop()


def test_engine_mo_alpha_dedupes_replay(monkeypatch) -> None:
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA", "1")
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA_NO_TRADE_ABS", "2")
    from datetime import datetime, timezone

    from deribit_mm.strategy.engine import EngineConfig, MarketMakerEngine

    eng = MarketMakerEngine(EngineConfig.from_env())
    now = datetime.now(timezone.utc)
    prints = [
        PrintEvent(now.timestamp(), 50000.0, 100.0, "buy", "BTC-PERPETUAL", "z1"),
        PrintEvent(now.timestamp() + 0.01, 50001.0, 100.0, "buy", "BTC-PERPETUAL", "z2"),
        PrintEvent(now.timestamp() + 0.02, 50002.0, 100.0, "buy", "BTC-PERPETUAL", "z3"),
    ]
    d1 = eng._mo_alpha_adjust("BTC-PERPETUAL", now=now, recent_prints=prints)
    a1 = eng._mo_alpha["BTC-PERPETUAL"].alpha
    d2 = eng._mo_alpha_adjust("BTC-PERPETUAL", now=now, recent_prints=prints)
    a2 = eng._mo_alpha["BTC-PERPETUAL"].alpha
    assert a2 == pytest.approx(a1)  # no double-count
    assert d1 is not None and d2 is not None
    # Count weight=1 (not size=100) → alpha ~3 after three buys
    assert a1 == pytest.approx(3.0, abs=0.2)


def test_binance_mid_buffer_and_rpc(tmp_path) -> None:
    from deribit_mm.tape.binance_buffer import BinanceMidBuffer
    from deribit_mm.tape.binance_ws import parse_book_ticker
    from deribit_mm.tape.models import BinanceMid

    now = time.time()
    parsed = parse_book_ticker(
        {
            "s": "BTCUSDT",
            "b": "50000.0",
            "a": "50010.0",
            "B": "1.5",
            "A": "2.0",
            "E": int(now * 1000),
        },
        recv_ts=now,
    )
    assert parsed is not None
    assert parsed.mid == pytest.approx(50005.0)
    assert parsed.bid_sz == pytest.approx(1.5)

    buf = BinanceMidBuffer(stale_s=30.0)
    assert buf.push(parsed) is not None
    latest = buf.latest("BTCUSDT", now=now + 0.5)
    assert latest is not None
    assert latest.mid == pytest.approx(50005.0)

    sock_path = tmp_path / "tape-bn.sock"
    url = f"unix://{sock_path}"
    prints = PrintBuffer(window_s=30.0)
    server = TapeBusServer(prints, url=url, binance_buffer=buf)
    server.bind()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        client = TapeClient(url)
        h = client.health()
        assert h.get("ok") is True
        assert h.get("binance_mid") == pytest.approx(50005.0)
        row = client.binance_mid("BTCUSDT", max_age_s=60.0)
        assert row is not None
        assert row["mid"] == pytest.approx(50005.0)
        assert row["ok"] is True
        client.close()
    finally:
        server.stop()


def test_signed_markout_bps() -> None:
    from deribit_mm.markout import signed_markout_bps

    # Buy fill, mid rises → positive maker markout
    assert signed_markout_bps(side="buy", mid_at_fill=100.0, mid_later=100.1) == pytest.approx(10.0)
    # Sell fill, mid rises → negative
    assert signed_markout_bps(side="sell", mid_at_fill=100.0, mid_later=100.1) == pytest.approx(-10.0)
    assert signed_markout_bps(side="buy", mid_at_fill=100.0, mid_later=None) is None
