"""Gateway Unix RPC round-trip with a fake ws_client."""

from __future__ import annotations

import threading
import time

from deribit_mm.gateway.client import GatewayClient
from deribit_mm.gateway.handlers import GatewayHandlers
from deribit_mm.gateway.server import GatewayServer
from deribit_mm.ws_client import BBO


class FakeWs:
    connected = True
    access_token = "t"
    url = "wss://test.deribit.com/ws/api/v2"
    last_error = None
    instruments = ["BTC-PERPETUAL"]

    def start(self):
        pass

    def wait_ready(self, timeout=None):
        return True

    def stop(self):
        pass

    def list_instruments(self):
        return [{"instrument_name": "BTC-PERPETUAL", "kind": "future", "base_currency": "BTC"}]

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


def test_gateway_rpc_health_and_bbo(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "0")
    sock = tmp_path / "gw.sock"
    url = f"unix://{sock}"
    handlers = GatewayHandlers(ws_client=FakeWs())
    server = GatewayServer(url=url, handlers=handlers)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        for _ in range(50):
            if sock.exists():
                break
            time.sleep(0.05)
        client = GatewayClient(url=url, timeout=5.0)
        health = client.health()
        assert health["ok"] is True
        assert health["live_orders"] is False
        inst = client.instruments()
        assert inst[0]["instrument_name"] == "BTC-PERPETUAL"
        bbo = client.bbo("BTC-PERPETUAL")
        assert bbo["bid"] == 1.0
        dry = client.buy(instrument_name="BTC-PERPETUAL", amount=1, price=1)
        assert dry["dry_run"] is True
        client.close()
    finally:
        server.stop()
        t.join(timeout=2.0)
