"""OE router — risk fuses, dry-run tagging, cancel-on-stop (no live venue)."""

from __future__ import annotations

import errno
import os
import threading
import time
from typing import Any

import pytest

from deribit_mm.gateway.client import GatewayClient, via_oe_router
from deribit_mm.gateway.handlers import GatewayHandlers
from deribit_mm.gateway.rpc import RpcError
from deribit_mm.gateway.server import GatewayServer
from deribit_mm.oe_router.config import OeRouterConfig
from deribit_mm.oe_router.risk import OeRiskEngine
from deribit_mm.oe_router.server import OeRouterServer
from deribit_mm.ws_client import BBO


class FakeWs:
    connected = True
    access_token = "t"
    url = "wss://test.deribit.com/ws/api/v2"
    last_error = None
    instruments = ["BTC-PERPETUAL"]
    buys: list[dict[str, Any]] = []

    def __init__(self) -> None:
        self.buys = []

    def start(self):
        pass

    def wait_ready(self, timeout=None):
        return True

    def stop(self):
        pass

    def list_instruments(self):
        return [{"instrument_name": "BTC-PERPETUAL", "kind": "future"}]

    def refresh_instruments(self):
        return self.list_instruments()

    def get_bbo(self, name):
        return BBO(instrument_name=name, bid=1.0, ask=2.0)

    def get_book(self, name):
        return {"instrument_name": name, "bids": [[1, 1]], "asks": [[2, 1]]}

    def list_positions(self):
        return []

    def list_open_orders(self, name=None):
        return []

    def fetch_positions(self):
        return []

    def fetch_open_orders(self, name=None):
        return []

    def buy(self, **params):
        self.buys.append(params)
        return {"order": {"order_id": f"oid-{len(self.buys)}", **params}}

    def sell(self, **params):
        return {"order": {"order_id": "s1", **params}}

    def edit(self, **params):
        return {"order": params}

    def cancel(self, **params):
        return {"cancelled": True, **params}

    def cancel_all(self, **params):
        return {"cancelled_all": True}


def _start_gateway(tmp_path, monkeypatch, ws=None):
    monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "1")  # fake venue accepts mutates
    sock = tmp_path / "gw.sock"
    url = f"unix://{sock}"
    ws = ws or FakeWs()
    handlers = GatewayHandlers(ws_client=ws)
    # Force live path in handlers
    monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "1")
    server = GatewayServer(url=url, handlers=handlers)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.05)
    return server, t, url, ws


def _start_router(tmp_path, upstream_url, **cfg_kw):
    sock = tmp_path / "oe.sock"
    listen = f"unix://{sock}"
    cfg = OeRouterConfig(
        listen_url=listen,
        upstream_url=upstream_url,
        rate_limit_n=cfg_kw.get("rate_limit_n", 40),
        rate_limit_window_s=cfg_kw.get("rate_limit_window_s", 1.0),
        max_net_delta_btc=cfg_kw.get("max_net_delta_btc", 0.01),
        kill=cfg_kw.get("kill", False),
        force_dry_run=cfg_kw.get("force_dry_run", False),
        cancel_on_stop=cfg_kw.get("cancel_on_stop", True),
    )
    risk = OeRiskEngine(cfg)
    upstream = GatewayClient(
        url=upstream_url,
        timeout=5.0,
        attach_shm_notify=False,
        bypass_client_dry_run=True,
    )
    server = OeRouterServer(cfg, upstream=upstream, risk=risk)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.05)
    return server, t, listen, risk


def test_risk_kill_and_rate():
    cfg = OeRouterConfig(rate_limit_n=2, rate_limit_window_s=10.0, max_net_delta_btc=0.0, kill=True)
    eng = OeRiskEngine(cfg)
    ok, reason = eng.check_mutate("s1", "buy", {"amount": 0.001})
    assert ok is False and reason == "oe_kill"
    ok, reason = eng.check_mutate("s1", "cancel", {})
    assert ok is True

    cfg2 = OeRouterConfig(rate_limit_n=2, rate_limit_window_s=10.0, max_net_delta_btc=0.0, kill=False)
    eng2 = OeRiskEngine(cfg2)
    assert eng2.check_mutate("s1", "buy", {"amount": 0.001})[0]
    assert eng2.check_mutate("s1", "buy", {"amount": 0.001})[0]
    ok, reason = eng2.check_mutate("s1", "buy", {"amount": 0.001})
    assert ok is False and reason == "oe_rate_limit"


def test_risk_max_net():
    cfg = OeRouterConfig(rate_limit_n=100, max_net_delta_btc=0.002, kill=False)
    eng = OeRiskEngine(cfg)
    # Prefer amount_btc (BTC units — Deribit amount is USD)
    assert eng.check_mutate("s1", "buy", {"amount_btc": 0.001, "amount": 10, "price": 10000})[0]
    eng.record_submit("s1", "buy", {"amount_btc": 0.001}, dry_run=True)
    assert eng.check_mutate("s1", "buy", {"amount_btc": 0.001})[0]
    eng.record_submit("s1", "buy", {"amount_btc": 0.001}, dry_run=True)
    ok, reason = eng.check_mutate("s1", "buy", {"amount_btc": 0.001})
    assert ok is False and reason == "oe_max_net"


def test_risk_max_net_usd_via_price():
    cfg = OeRouterConfig(rate_limit_n=100, max_net_delta_btc=0.002, kill=False)
    eng = OeRiskEngine(cfg)
    # $10 @ 10000 → 0.001 BTC
    assert eng.check_mutate("s1", "buy", {"amount": 10.0, "price": 10000.0})[0]
    eng.record_submit("s1", "buy", {"amount": 10.0, "price": 10000.0}, dry_run=True)
    ok, reason = eng.check_mutate("s1", "buy", {"amount": 20.0, "price": 10000.0})
    assert ok is False and reason == "oe_max_net"


def test_risk_max_net_rejects_usd_without_btc():
    cfg = OeRouterConfig(rate_limit_n=100, max_net_delta_btc=0.002, kill=False)
    eng = OeRiskEngine(cfg)
    ok, reason = eng.check_mutate("s1", "buy", {"amount": 10.0})
    assert ok is False and reason == "oe_max_net_no_btc"


def test_intent_ring_publish_consume(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIBIT_OE_SHM", "1")
    name = f"deribit_oe_test_{os.getpid()}"
    monkeypatch.setenv("DERIBIT_OE_SHM_INTENT_NAME", name)
    from deribit_mm.oe_router.intent_ring import OeIntentRing

    consumer = OeIntentRing(name=name, create=True, slot_count=8, slot_size=256)
    try:
        pub = OeIntentRing(name=name, create=False)
        assert pub.try_publish({"method": "buy", "strategy_id": "paper-x", "amount_btc": 0.001})
        got = consumer.try_consume()
        assert got is not None
        assert got["method"] == "buy"
        assert got["strategy_id"] == "paper-x"
        pub.close()
    finally:
        consumer.close(unlink=True)


def test_via_oe_router_env(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_VIA_OE_ROUTER", raising=False)
    monkeypatch.setenv("DERIBIT_GATEWAY_URL", "unix:///tmp/deribit-gateway.sock")
    assert via_oe_router() is False
    monkeypatch.setenv("DERIBIT_GATEWAY_URL", "unix:///tmp/deribit-oe-router.sock")
    assert via_oe_router() is True
    monkeypatch.setenv("DERIBIT_GATEWAY_URL", "unix:///tmp/deribit-gateway.sock")
    monkeypatch.setenv("DERIBIT_MM_VIA_OE_ROUTER", "1")
    assert via_oe_router() is True


def test_router_dry_run_tags_strategy(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "0")
    gw, gt, gw_url, ws = _start_gateway(tmp_path, monkeypatch)
    try:
        # Upstream handlers need live to accept; router still dry-runs paper session.
        monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "1")
        rt, rth, listen, risk = _start_router(tmp_path, gw_url)
        try:
            monkeypatch.setenv("DERIBIT_MM_VIA_OE_ROUTER", "1")
            monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "0")
            monkeypatch.setenv("DERIBIT_MM_STRATEGY_ID", "paper-discrete-hedge")
            client = GatewayClient(url=listen, timeout=5.0, attach_shm_notify=False)
            h = client.health()
            assert h.get("router") == "deribit-oe-router"
            assert h.get("ok") is True
            out = client.buy(instrument_name="BTC-PERPETUAL", amount=0.001, price=1.0)
            assert out.get("dry_run") is True
            assert out.get("strategy_id") == "paper-discrete-hedge"
            assert out["params"]["label"].startswith("oe:")
            # Upstream must not have received a live buy.
            assert ws.buys == []
            snap = risk.snapshot()
            assert snap["stats"]["dry_run"] >= 1
            assert "paper-discrete-hedge" in snap["strategies"]
            client.close()
        finally:
            rt.stop()
            rth.join(timeout=2.0)
    finally:
        gw.stop()
        gt.join(timeout=2.0)


def test_router_kill_rejects(tmp_path, monkeypatch):
    gw, gt, gw_url, _ws = _start_gateway(tmp_path, monkeypatch)
    try:
        rt, rth, listen, _risk = _start_router(tmp_path, gw_url, kill=True)
        try:
            client = GatewayClient(
                url=listen, timeout=5.0, attach_shm_notify=False, bypass_client_dry_run=True
            )
            client.call("register", {"strategy_id": "s1", "live_orders": False})
            out = client.call(
                "buy",
                {
                    "strategy_id": "s1",
                    "dry_run": True,
                    "instrument_name": "BTC-PERPETUAL",
                    "amount": 0.001,
                    "price": 1.0,
                },
            )
            assert out.get("rejected") is True
            assert out.get("error") == "oe_kill"
            client.close()
        finally:
            rt.stop()
            rth.join(timeout=2.0)
    finally:
        gw.stop()
        gt.join(timeout=2.0)


def test_cancel_on_stop_dry_no_upstream_cancel(tmp_path, monkeypatch):
    gw, gt, gw_url, ws = _start_gateway(tmp_path, monkeypatch)
    try:
        rt, rth, listen, risk = _start_router(tmp_path, gw_url)
        try:
            client = GatewayClient(
                url=listen, timeout=5.0, attach_shm_notify=False, bypass_client_dry_run=True
            )
            client.call("register", {"strategy_id": "paper-x", "live_orders": False})
            client.call(
                "buy",
                {
                    "strategy_id": "paper-x",
                    "dry_run": True,
                    "instrument_name": "BTC-PERPETUAL",
                    "amount": 0.001,
                    "price": 1.0,
                },
            )
            client.close()
            time.sleep(0.2)
            assert risk.snapshot()["stats"]["cancel_on_stop"] >= 1
            assert ws.buys == []
        finally:
            rt.stop()
            rth.join(timeout=2.0)
    finally:
        gw.stop()
        gt.join(timeout=2.0)


def _router_with_upstream(upstream, *, upstream_url="unix:///tmp/oe-upstream-absent.sock"):
    """Router wired to a stub upstream (GatewayClient connects eagerly, so a
    genuinely missing socket cannot be used to build a real client)."""
    cfg = OeRouterConfig(
        listen_url="unix:///tmp/oe-router-unused.sock",
        upstream_url=upstream_url,
        rate_limit_n=100,
        max_net_delta_btc=0.01,
        kill=False,
    )
    return OeRouterServer(cfg, upstream=upstream, risk=OeRiskEngine(cfg))


def test_upstream_socket_gone_returns_specific_rpc_error():
    """Aug 21: the gateway socket vanished and every oe-router request surfaced
    an unhandled FileNotFoundError traceback. It must now come back as a
    specific JSON-RPC error that names the missing upstream."""
    from deribit_mm.oe_router.server import UPSTREAM_UNAVAILABLE

    class _Gone:
        def call(self, method, params):
            raise FileNotFoundError(errno.ENOENT, "No such file or directory")

    url = "unix:///tmp/oe-upstream-gone.sock"
    router = _router_with_upstream(_Gone(), upstream_url=url)
    with pytest.raises(RpcError) as exc:
        router._forward("open_orders", {})
    assert exc.value.code == UPSTREAM_UNAVAILABLE
    assert "upstream gateway unavailable" in exc.value.message
    assert url in exc.value.message
    assert exc.value.data["method"] == "open_orders"
    assert exc.value.data["errno"] == errno.ENOENT


def test_upstream_connection_refused_also_remapped():
    from deribit_mm.oe_router.server import UPSTREAM_UNAVAILABLE

    class _Refused:
        def call(self, method, params):
            raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

    router = _router_with_upstream(_Refused())
    with pytest.raises(RpcError) as exc:
        router._forward("cancel_all", {})
    assert exc.value.code == UPSTREAM_UNAVAILABLE


def test_upstream_errors_that_are_not_socket_loss_still_propagate():
    """Only socket-absent/refused errnos are remapped; real errors stay real."""

    class _Boom:
        def call(self, method, params):
            raise OSError(errno.EACCES, "permission denied")

    router = _router_with_upstream(_Boom())
    with pytest.raises(OSError) as exc:
        router._forward("open_orders", {})
    assert exc.value.errno == errno.EACCES
