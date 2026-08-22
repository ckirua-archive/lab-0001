"""Gateway client unit tests (mocked transport)."""

from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import MagicMock

import pytest

from kraken_mm.gateway.client import GatewayClient, live_orders_enabled
from kraken_mm.gateway.rpc import (
    RpcError,
    default_gateway_url,
    encode_request,
    parse_message,
    parse_url,
)


def test_default_gateway_url_xdg(monkeypatch):
    monkeypatch.delenv("KRAKEN_GATEWAY_URL", raising=False)
    monkeypatch.delenv("STINK_GATEWAY_URL", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert default_gateway_url() == "unix:///run/user/1000/kraken-gateway.sock"


def test_default_gateway_url_env(monkeypatch):
    monkeypatch.setenv("KRAKEN_GATEWAY_URL", "unix:///tmp/custom.sock")
    assert default_gateway_url() == "unix:///tmp/custom.sock"


def test_parse_url_unix():
    assert parse_url("unix:///tmp/x.sock") == ("unix", "/tmp/x.sock")
    assert parse_url("/tmp/x.sock") == ("unix", "/tmp/x.sock")


def test_encode_roundtrip():
    raw = encode_request("health", {}, 7)
    assert raw.endswith(b"\n")
    obj = parse_message(raw.strip())
    assert obj["method"] == "health"
    assert obj["id"] == 7


def test_live_orders_default_off(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_LIVE_ORDERS", raising=False)
    assert live_orders_enabled() is False
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    assert live_orders_enabled() is False
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    assert live_orders_enabled() is True


class _FakeSock:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, _n: int) -> bytes:
        if not self._replies:
            return b""
        msg = self._replies.pop(0)
        return (json.dumps(msg) + "\n").encode()

    def settimeout(self, _t: float) -> None:
        pass

    def close(self) -> None:
        pass


def test_client_call_health(monkeypatch):
    sock = _FakeSock([{"jsonrpc": "2.0", "id": 1, "result": {"ok": True, "impl": "test"}}])
    monkeypatch.setattr("kraken_mm.gateway.client.connect", lambda url, timeout=10.0: sock)
    gw = GatewayClient("unix:///tmp/fake.sock", timeout=5.0)
    h = gw.health()
    assert h["ok"] is True
    assert b"health" in sock.sent[0]
    gw.close()


def test_client_futures_helpers(monkeypatch):
    replies = [
        {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}},  # connect unused after
    ]
    # GatewayClient.__init__ does not call health; only connect.
    # First call is whatever method we invoke — build replies per call.
    sock = _FakeSock([])

    def connect(_url: str, timeout: float = 10.0):  # noqa: ARG001
        return sock

    monkeypatch.setattr("kraken_mm.gateway.client.connect", connect)
    gw = GatewayClient("unix:///tmp/fake.sock")

    def _reply(result: Any) -> None:
        # next call id = current _next_id
        rid = gw._next_id
        sock._replies.append({"jsonrpc": "2.0", "id": rid, "result": result})

    _reply({"PF_XBTUSD": {"pair": "PF_XBTUSD", "bid": 1.0, "ask": 2.0, "mid": 1.5, "last": 1.5, "ts": 0}})
    tickers = gw.tickers(["PF_XBTUSD"])
    assert "PF_XBTUSD" in tickers

    _reply(
        [
            {
                "symbol": "FF_XBTUSD_261225",
                "bid": 10.0,
                "ask": 11.0,
                "markPrice": 10.5,
            },
            {"symbol": "PF_XBTUSD", "bid": 1.0, "ask": 2.0},
        ]
    )
    listed = gw.tickers(["FF_XBTUSD_261225"])
    assert listed["FF_XBTUSD_261225"]["bid"] == 10.0
    assert "PF_XBTUSD" not in listed

    _reply([{"symbol": "PF_XBTUSD", "size": 0.001}])
    assert gw.open_positions()[0]["size"] == 0.001

    _reply({"sendStatus": {"order_id": "oid1", "status": "placed"}})
    sent = gw.send_order(symbol="PF_XBTUSD", side="buy", size=0.0001, orderType="lmt", limitPrice=1.0)
    assert sent["sendStatus"]["order_id"] == "oid1"

    _reply({"editStatus": {"orderId": "oid1", "status": "edited"}})
    edited = gw.edit_order(
        order_id="oid1",
        cli_ord_id="km-xbt-b-aaaaaa",
        size=0.0001,
        limit_price=99999.0,
        qty_mode="RELATIVE",
    )
    assert edited["editStatus"]["status"] == "edited"
    edit_req = json.loads(sock.sent[-1])
    assert edit_req["method"] == "futures.edit_order"
    assert edit_req["params"]["orderId"] == "oid1"
    assert edit_req["params"]["cliOrdId"] == "km-xbt-b-aaaaaa"
    assert edit_req["params"]["qtyMode"] == "RELATIVE"
    assert edit_req["params"]["limitPrice"] == 99999.0
    assert "postOnly" not in edit_req["params"]

    _reply({"cancelStatus": "cancelled"})
    assert gw.cancel_all_orders()["cancelStatus"] == "cancelled"

    _reply({"armed": True})
    assert gw.arm_deadman(90)["armed"] is True
    gw.close()


def test_client_rpc_error(monkeypatch):
    sock = _FakeSock([])
    monkeypatch.setattr("kraken_mm.gateway.client.connect", lambda url, timeout=10.0: sock)
    gw = GatewayClient("unix:///tmp/fake.sock")
    rid = gw._next_id
    sock._replies.append(
        {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "boom"}}
    )
    with pytest.raises(RpcError, match="boom"):
        gw.call("health")
    gw.close()


def test_wait_healthy(monkeypatch):
    sock = _FakeSock([])
    monkeypatch.setattr("kraken_mm.gateway.client.connect", lambda url, timeout=10.0: sock)
    monkeypatch.setenv("KRAKEN_GATEWAY_HEALTH_POLL_S", "0.01")
    gw = GatewayClient("unix:///tmp/fake.sock")

    # first poll fail, second ok
    rid1 = gw._next_id
    sock._replies.append({"jsonrpc": "2.0", "id": rid1, "result": {"ok": False}})
    # wait_healthy will call again — id increments inside call
    def _side_effect(*_a, **_k):
        # After first health returns ok:false, next health should be ok
        pass

    # Manually: wait_healthy loops calling health(). Seed two responses with correct ids.
    # Easier: patch health method
    calls = {"n": 0}

    def health_stub() -> dict:
        calls["n"] += 1
        if calls["n"] < 2:
            return {"ok": False}
        return {"ok": True, "impl": "test"}

    monkeypatch.setattr(gw, "health", health_stub)
    h = gw.wait_healthy(timeout_s=2.0, poll_s=0.01, require_deadman=False, require_fut_ws=False)
    assert h["ok"] is True
    gw.close()
