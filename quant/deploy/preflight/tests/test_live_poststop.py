"""Tests for the post-stop cancel-all verification hook.

A stub line-delimited JSON-RPC gateway stands in for kraken-gateway-cpp so these
run fully offline and never touch a real venue or the live kraken-mm book.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path

import pytest

GATE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATE_DIR))
sys.path.insert(0, "/home/dev/dev/lab/quant/python/strategies")

from live_poststop import ADAPTERS, run  # noqa: E402


class StubGateway:
    """Answers cancel/open_orders over a unix socket; records what was called."""

    def __init__(self, path: Path, *, open_orders: list[dict], fail_cancel_times: int = 0):
        self.path = str(path)
        self.open_orders = open_orders
        self.fail_cancel_times = fail_cancel_times
        self.calls: list[str] = []
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(self.path)
        self._srv.listen(8)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> StubGateway:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        Path(self.path).unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        buf = b""
        try:
            while not self._stop.is_set():
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        conn.sendall(self._reply(json.loads(line)))
        except OSError:
            return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _reply(self, req: dict) -> bytes:
        method = req.get("method", "")
        self.calls.append(method)
        rid = req.get("id")

        def ok(result):
            return (json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n").encode()

        def err(msg):
            return (
                json.dumps(
                    {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": msg}}
                )
                + "\n"
            ).encode()

        if "cancel" in method:
            if self.fail_cancel_times > 0:
                self.fail_cancel_times -= 1
                return err("gateway busy")
            self.open_orders = []
            return ok({"result": "success", "cancelled": True})
        if "deadman" in method or "disarm" in method:
            return ok({"armed": False})
        if "order" in method:
            return ok({"openOrders": self.open_orders, "orders": self.open_orders})
        return ok({"ok": True})


@pytest.fixture
def adapter():
    return ADAPTERS["kraken"]


def test_absent_gateway_is_retried_then_reported_loudly(adapter, capsys):
    """The Aug 21 failure mode: the stop hook talked to a gateway already gone."""
    rc = run(
        adapter,
        url="unix:///tmp/preflight-test-absent.sock",
        attempts=3,
        backoff_s=0.01,
        strict=True,
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert err.count("attempt=") == 3, "must retry rather than give up once"
    assert "cancel_all NEVER SUCCEEDED" in err
    assert "VERIFY THE BOOK BY HAND" in err


def test_absent_gateway_still_exits_zero_for_execstoppost(adapter):
    rc = run(
        adapter,
        url="unix:///tmp/preflight-test-absent.sock",
        attempts=2,
        backoff_s=0.01,
        strict=False,
    )
    assert rc == 0, "ExecStopPost must not trip Restart= or block the next start"


def test_clean_book_is_verified(adapter, tmp_path, capsys):
    with StubGateway(tmp_path / "gw.sock", open_orders=[{"id": "a"}]) as gw:
        rc = run(
            adapter, url=f"unix://{gw.path}", attempts=3, backoff_s=0.01, strict=True
        )
    assert rc == 0
    out = capsys.readouterr().out
    assert "post-stop verified: 0 resting orders" in out
    assert any("cancel" in c for c in gw.calls)
    assert any("order" in c for c in gw.calls), "must read the book back, not trust cancel"


def test_residual_orders_are_reported(adapter, tmp_path, capsys):
    """cancel_all reports success but the book is not actually empty."""
    with StubGateway(tmp_path / "gw.sock", open_orders=[]) as gw:
        gw.open_orders = [{"id": "x"}, {"id": "y"}]

        def _reply(req, _orig=gw._reply):
            method = req.get("method", "")
            if "cancel" in method:
                gw.calls.append(method)
                rid = req.get("id")
                return (
                    json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"result": "success"}})
                    + "\n"
                ).encode()
            return _orig(req)

        gw._reply = _reply
        rc = run(
            adapter, url=f"unix://{gw.path}", attempts=2, backoff_s=0.01, strict=True
        )
    assert rc == 1
    err = capsys.readouterr().err
    assert "POST-STOP BOOK NOT CLEAN" in err
    assert "2 order(s) still resting" in err


def test_transient_cancel_failure_is_retried(adapter, tmp_path, capsys):
    with StubGateway(
        tmp_path / "gw.sock", open_orders=[{"id": "a"}], fail_cancel_times=2
    ) as gw:
        rc = run(
            adapter, url=f"unix://{gw.path}", attempts=5, backoff_s=0.01, strict=True
        )
    assert rc == 0
    captured = capsys.readouterr()
    assert "cancel_all failed" in captured.err
    assert "cancel_all ok" in captured.out
