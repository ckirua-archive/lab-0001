"""Gateway rate limiter + JSON-RPC happy path (no live exchange)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.gateway.client import GatewayClient
from stink_quoter.gateway.handlers import GatewayHandlers
from stink_quoter.gateway.rate_limiter import BucketConfig, TokenBucket, VenueRateLimiter
from stink_quoter.gateway.rpc import parse_url
from stink_quoter.gateway.server import GatewayServer


def test_parse_url_unix_and_tcp():
    assert parse_url("unix:///tmp/gw.sock") == ("unix", "/tmp/gw.sock")
    assert parse_url("/tmp/gw.sock") == ("unix", "/tmp/gw.sock")
    kind, target = parse_url("tcp://127.0.0.1:18765")
    assert kind == "tcp"
    assert target == ("127.0.0.1", 18765)


def test_token_bucket_min_interval():
    b = TokenBucket(BucketConfig(rate=100.0, burst=5.0, min_interval=0.05))
    t0 = time.monotonic()
    b.acquire()
    b.acquire()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.045


def test_token_bucket_remote_cooldown():
    b = TokenBucket(BucketConfig(rate=50.0, burst=10.0, min_interval=0.0))
    b.acquire()
    assert b.snapshot()["tokens"] < 10.0
    b.note_remote_limit("rate", cooldown_s=0.2)
    assert b.should_slow_poll()
    assert b.cooldown_remaining() > 0
    assert b.poll_delay(1.0) >= 1.0
    # Reactive path empties the bucket so the next acquire waits.
    assert b.snapshot()["tokens"] < 0.5


def test_venue_limiter_status():
    lim = VenueRateLimiter(
        {
            "spot_private": BucketConfig(rate=3.0, burst=6.0, min_interval=0.0),
            "kraken_public": BucketConfig(rate=1.0, burst=3.0, min_interval=0.0),
        }
    )
    lim.acquire("spot_private")
    st = lim.status()
    assert "spot_private" in st
    assert st["spot_private"]["tokens"] < st["spot_private"]["burst"]


def test_public_venues_share_one_bucket():
    lim = VenueRateLimiter(
        {
            "spot_private": BucketConfig(rate=10.0, burst=10.0, min_interval=0.0),
            "futures_private": BucketConfig(rate=10.0, burst=10.0, min_interval=0.0),
            "kraken_public": BucketConfig(rate=1.0, burst=3.0, min_interval=0.0),
            "spot_public": BucketConfig(rate=1.0, burst=3.0, min_interval=0.0),
            "futures_public": BucketConfig(rate=1.0, burst=3.0, min_interval=0.0),
        }
    )
    assert lim.bucket("spot_public") is lim.bucket("futures_public")
    assert lim.bucket("spot_public") is lim.bucket("kraken_public")
    lim.acquire("spot_public")
    lim.acquire("futures_public")
    lim.acquire("kraken_public")
    # burst=3 → empty after three shared takes
    assert lim.bucket("spot_public").snapshot()["tokens"] == 0.0


def test_public_bucket_config_env(monkeypatch):
    from stink_quoter.gateway import rate_limiter as rl

    monkeypatch.setenv("STINK_KRAKEN_REST_RPS", "0.5")
    monkeypatch.setenv("STINK_KRAKEN_REST_BURST", "2")
    cfg = rl.public_bucket_config()
    assert cfg.rate == 0.5
    assert cfg.burst == 2.0
    assert cfg.min_interval == pytest.approx(2.0)


def test_acquire_logs_when_waiting(monkeypatch, caplog):
    import logging

    b = TokenBucket(
        BucketConfig(rate=1.0, burst=1.0, min_interval=2.1),
        name="kraken_public",
    )
    b.acquire()
    # Long waits (>2s) still INFO; short local pacing is DEBUG.
    with caplog.at_level(logging.INFO, logger="stink_quoter.gateway.rate_limiter"):
        waited = b.acquire(timeout=5.0)
    assert waited >= 2.0
    assert any("rate_limiter" in r.message for r in caplog.records)


class _FakeSpotPriv:
    def __init__(self):
        self.open_orders_calls = 0

    def balance(self):
        return {"USDC": 100.0, "XXBT": 0.01}

    def open_orders(self):
        self.open_orders_calls += 1
        return {"TX1": {"descr": {"pair": "XBTUSDC", "type": "buy", "price": "1"}}}

    def cancel_all(self):
        return {"count": 0}


def test_spot_open_orders_ttl_cache():
    """Burst OpenOrders RPCs coalesce into one REST call within TTL."""
    priv = _FakeSpotPriv()
    h = GatewayHandlers(
        spot_private=priv,
        own_deadman=False,
        enable_private_ws=False,
    )
    h._oo_cache_ttl_s = 5.0
    a = h._spot_open_orders({})
    b = h._spot_open_orders({})
    assert a == b
    assert "TX1" in a
    assert priv.open_orders_calls == 1
    h._invalidate_spot_oo_cache()
    h._spot_open_orders({})
    assert priv.open_orders_calls == 2


class _FakeSpotPub:
    def ticker(self, pair: str):
        from stink_quoter.live.market import TickerSnap

        return TickerSnap(pair=pair, mid=100.0, bid=99.5, ask=100.5, last=100.0, ts=time.time())


class _FakeFutRest:
    def __init__(self):
        self.deadman_calls = 0

    def flex_margin(self):
        return {
            "available_margin": 50.0,
            "portfolio_value": 50.0,
            "balance_value": 50.0,
            "collateral_value": 50.0,
            "pnl": 0.0,
        }

    def open_positions(self):
        return []

    def open_orders(self):
        return []

    def cancel_all_orders(self, symbol=None):
        return {"result": "success", "cancelStatus": {"receivedTime": "x"}}

    def cancel_all_orders_after(self, timeout_s: int):
        self.deadman_calls += 1
        return {"result": "success", "status": {"currentTime": "x", "triggerTime": "y"}}

    def instrument_meta(self, symbols):
        from stink_quoter.futures.rest import FutInstrumentMeta

        return {
            s: FutInstrumentMeta(
                symbol=s,
                tick_size=0.1,
                size_decimals=4,
                contract_size=1.0,
                initial_margin=0.05,
                tradeable=True,
            )
            for s in symbols
        }


def test_gateway_rpc_happy_path(tmp_path):
    sock = tmp_path / "gw.sock"
    url = f"unix://{sock}"
    handlers = GatewayHandlers(
        spot_private=_FakeSpotPriv(),
        spot_public=_FakeSpotPub(),
        futures_rest=_FakeFutRest(),
        own_deadman=False,
        enable_private_ws=False,
    )
    server = GatewayServer(url, handlers=handlers)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    # wait for listen
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.02)
    assert sock.exists()

    try:
        client = GatewayClient(url, timeout=5.0)
        assert client.ping()["ok"] is True
        bal = client.call("spot.balance")
        assert bal["USDC"] == 100.0
        assert client.call("spot.ticker", {"pair": "XBTUSDC"})["mid"] == 100.0
        margin = client.call("futures.flex_margin")
        assert margin["available_margin"] == 50.0
        meta = client.call("futures.instrument_meta", {"symbols": ["PF_XBTUSD"]})
        assert meta["PF_XBTUSD"]["tradeable"] is True
        health = client.health()
        assert health["ok"] is True
        client.close()
    finally:
        server.stop()
        t.join(timeout=2.0)


class _FakePrivWs:
    def __init__(self):
        self._orders = [
            {
                "order_id": "ws-o1",
                "orderId": "ws-o1",
                "symbol": "PF_XBTUSD",
                "side": "buy",
                "size": 0.01,
                "price": 50000.0,
            }
        ]
        self._positions = [
            {
                "symbol": "PF_XBTUSD",
                "side": "long",
                "size": 0.01,
                "price": 49900.0,
                "entryPrice": 49900.0,
            }
        ]
        self._fills = [
            {
                "seq": 1,
                "fill_id": "f1",
                "order_id": "ws-o1",
                "symbol": "PF_XBTUSD",
                "price": 49900.0,
                "qty": 0.01,
                "side": "buy",
                "fee_paid": 0.02,
                "fill_type": "maker",
            }
        ]
        self._cursor = 1

    def is_healthy(self):
        return True

    def connected(self):
        return True

    def open_orders(self):
        return list(self._orders)

    def open_positions(self):
        return list(self._positions)

    def fills_since(self, cursor=None):
        cur = int(cursor or 0)
        fills = [f for f in self._fills if f["seq"] > cur]
        return {"cursor": self._cursor, "fills": fills}

    def status(self):
        return {
            "connected": True,
            "healthy": True,
            "n_orders": len(self._orders),
            "n_positions": len(self._positions),
        }

    def start(self):
        return None

    def stop(self, timeout=3.0):
        return None


def test_gateway_private_ws_cache_rpc(tmp_path):
    from stink_quoter.gateway.client import GatewayFuturesRest

    sock = tmp_path / "gw-priv.sock"
    url = f"unix://{sock}"
    rest = _FakeFutRest()
    # If REST is hit, these empty lists would make the assertion fail.
    handlers = GatewayHandlers(
        spot_private=_FakeSpotPriv(),
        spot_public=_FakeSpotPub(),
        futures_rest=rest,
        private_ws=_FakePrivWs(),
        enable_private_ws=False,
        own_deadman=False,
    )
    server = GatewayServer(url, handlers=handlers)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.02)
    try:
        gw = GatewayClient(url, timeout=5.0)
        fut = GatewayFuturesRest(gw, gateway_owns_deadman=False)
        orders = fut.open_orders()
        assert orders and orders[0]["order_id"] == "ws-o1"
        positions = fut.open_positions()
        assert positions and positions[0]["symbol"] == "PF_XBTUSD"
        drained = fut.fills_since(0)
        assert len(drained["fills"]) == 1
        assert drained["fills"][0]["fee_paid"] == 0.02
        assert fut.fills_since(drained["cursor"])["fills"] == []
        st = fut.private_ws_status()
        assert st["healthy"] is True
        gw.close()
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_gateway_spot_and_futures_facades(tmp_path):
    from stink_quoter.gateway.client import GatewayFuturesRest, GatewaySpotPrivate, GatewaySpotPublic

    sock = tmp_path / "gw2.sock"
    url = f"unix://{sock}"
    handlers = GatewayHandlers(
        spot_private=_FakeSpotPriv(),
        spot_public=_FakeSpotPub(),
        futures_rest=_FakeFutRest(),
        own_deadman=True,
        deadman_default_s=60,
        enable_private_ws=False,
    )
    server = GatewayServer(url, handlers=handlers)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.02)

    try:
        gw = GatewayClient(url, timeout=5.0)
        spot = GatewaySpotPrivate(gw)
        pub = GatewaySpotPublic(gw)
        fut = GatewayFuturesRest(gw, gateway_owns_deadman=True)
        assert spot.balance()["USDC"] == 100.0
        assert pub.ticker("XBTUSDC").mid == 100.0
        assert fut.flex_margin()["available_margin"] == 50.0
        assert "PF_ETHUSD" in fut.instrument_meta(["PF_ETHUSD"])
        arm = fut.cancel_all_orders_after(60)
        assert arm.get("armed") is True or "result" in arm
        gw.close()
    finally:
        server.stop()
        t.join(timeout=2.0)


class _CountingSpotPriv:
    def __init__(self):
        self.open_orders_calls = 0
        self._acquire_fn = None
        self._on_rate_limit = None
        self.acquire_calls = 0

    def _acquire(self):
        if self._acquire_fn is not None:
            self._acquire_fn()
        self.acquire_calls += 1

    def open_orders(self):
        self._acquire()
        self.open_orders_calls += 1
        return {
            "TX-1": {
                "status": "open",
                "vol": "1",
                "vol_exec": "0",
                "descr": {"type": "buy", "pair": "XBTUSDC", "price": "1"},
            }
        }

    def balance(self):
        return {"USDC": 1.0}

    def cancel_all(self):
        return {"count": 0}


def test_spot_open_orders_private_acquire_and_cache(monkeypatch):
    monkeypatch.setenv("STINK_OPEN_ORDERS_CACHE_TTL_S", "30")
    lim = VenueRateLimiter(
        {
            "spot_private": BucketConfig(rate=100.0, burst=10.0, min_interval=0.0),
            "futures_private": BucketConfig(rate=100.0, burst=10.0, min_interval=0.0),
            "kraken_public": BucketConfig(rate=100.0, burst=10.0, min_interval=0.0),
        }
    )
    spot = _CountingSpotPriv()
    h = GatewayHandlers(
        spot_private=spot,
        futures_rest=_FakeFutRest(),
        limiter=lim,
        own_deadman=False,
        enable_private_ws=False,
    )
    assert h._oo_cache_ttl_s == 30.0
    # Injected client gets limiter hooks on first spot_private() access.
    h.spot_private()
    assert spot._acquire_fn is not None

    r1 = h.dispatch("spot.open_orders", {})
    r2 = h.dispatch("spot.open_orders", {})
    assert r1["TX-1"]["status"] == "open"
    assert r2 == r1
    assert spot.open_orders_calls == 1
    assert spot.acquire_calls == 1
    # Private bucket drained once for the underlying REST call.
    assert lim.bucket("spot_private").snapshot()["tokens"] < 10.0


def test_spot_open_orders_soft_fail_on_rate_limit(monkeypatch):
    monkeypatch.setenv("STINK_OPEN_ORDERS_CACHE_TTL_S", "0")

    class _RLSpot:
        def __init__(self):
            self.n = 0

        def open_orders(self):
            self.n += 1
            if self.n == 1:
                return {"TX-CACHED": {"status": "open", "descr": {"type": "buy"}}}
            raise RuntimeError("Kraken private request failed after retries: EAPI:Rate limit exceeded")

    spot = _RLSpot()
    lim = VenueRateLimiter(
        {
            "spot_private": BucketConfig(rate=100.0, burst=10.0, min_interval=0.0),
            "kraken_public": BucketConfig(rate=100.0, burst=10.0, min_interval=0.0),
        }
    )
    h = GatewayHandlers(
        spot_private=spot,
        limiter=lim,
        own_deadman=False,
        enable_private_ws=False,
    )
    # Seed cache manually (ttl=0 skips read cache but write still stores).
    h._oo_cache_ttl_s = 0.0
    first = h._spot_open_orders({})
    assert "TX-CACHED" in first
    # Force soft-fail path with stale cache present.
    h._oo_cache_ttl_s = 0.0
    soft = h._spot_open_orders({})
    assert soft == first
    assert lim.bucket("spot_private").hits >= 1
    # Empty-cache soft-fail returns {} without raising.
    h._invalidate_spot_oo_cache()
    empty = h._spot_open_orders({})
    assert empty == {}


def test_fut_arm_deadman_skips_repeat_rest():
    """Runner renews every cycle; only first arm (or timeout change) hits REST."""
    rest = _FakeFutRest()
    h = GatewayHandlers(
        futures_rest=rest,
        own_deadman=False,
        enable_private_ws=False,
        deadman_default_s=90,
    )
    a = h.dispatch("futures.arm_deadman", {"timeout_s": 90})
    b = h.dispatch("futures.arm_deadman", {"timeout_s": 90})
    c = h.dispatch("futures.arm_deadman", {"timeout_s": 60})
    assert a["armed"] is True
    assert b["result"].get("status") == "already_armed"
    assert rest.deadman_calls == 2  # first 90 + timeout change to 60
    assert c["timeout_s"] == 60


def test_fut_disarm_deadman_stops_loop_when_exchange_is_unavailable():
    """Local disarm must stick even when Kraken rejects the timeout=0 request."""

    class _UnavailableFutRest(_FakeFutRest):
        def cancel_all_orders_after(self, timeout_s: int):
            self.deadman_calls += 1
            raise RuntimeError("Futures HTTP 503: Service Unavailable")

    rest = _UnavailableFutRest()
    h = GatewayHandlers(
        futures_rest=rest,
        own_deadman=False,
        enable_private_ws=False,
        deadman_default_s=90,
    )
    with h._deadman_lock:
        h._deadman_armed = True
        h._deadman_s = 90

    result = h.dispatch("futures.disarm_deadman", {})

    assert result["armed"] is False
    assert "503" in result["result"]["error"]
    with h._deadman_lock:
        assert h._deadman_armed is False
        assert h._deadman_s == 0
    assert rest.deadman_calls == 1


def test_futures_open_orders_prefers_ws_skips_rest():
    class _RestBoom(_FakeFutRest):
        def open_orders(self):
            raise AssertionError("REST open_orders must not be called when WS healthy")

    h = GatewayHandlers(
        futures_rest=_RestBoom(),
        private_ws=_FakePrivWs(),
        own_deadman=False,
        enable_private_ws=False,
    )
    orders = h.dispatch("futures.open_orders", {})
    assert orders[0]["order_id"] == "ws-o1"
