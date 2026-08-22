"""Live reconcile uses edit (not cancel+send) when a resting order exists."""

from __future__ import annotations

import time
from typing import Any

import pytest

from kraken_mm.config import MmConfig
from kraken_mm.runner import (
    MarketMakerRunner,
    _edit_status,
    _post_only_safe,
)
from kraken_mm.strategy import LastFill
from kraken_mm.strategy.engine import QuoteLayer


@pytest.fixture(autouse=True)
def _isolated_antifarm_state(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "KRAKEN_MM_ANTIFARM_STATE_PATH", str(tmp_path / "antifarm.json")
    )


class RecordingGateway:
    url = "unix:///tmp/fake-kraken-gateway.sock"

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.edit_status = "edited"
        self.orders: list[dict[str, Any]] = []

    def edit_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("edit_order", dict(params)))
        return {
            "editStatus": {
                "orderId": params.get("order_id") or params.get("orderId"),
                "cliOrdId": params.get("cli_ord_id") or params.get("cliOrdId"),
                "status": self.edit_status,
            }
        }

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("send_order", dict(params)))
        return {"sendStatus": {"order_id": "new-oid", "status": "placed"}}

    def cancel_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("cancel_order", dict(params)))
        return {"cancelStatus": "cancelled"}

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        self.calls.append(("cancel_all_orders", {"symbol": symbol}))
        return {"cancelStatus": "cancelled"}

    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return [
            order
            for order in self.orders
            if symbol is None or order.get("symbol") == symbol
        ]


def _runner(gw: RecordingGateway) -> MarketMakerRunner:
    cfg = MmConfig(
        symbols=("PF_XBTUSD",),
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=1,
        clip_coin=0.0001,
        max_net_delta_coin=0.01,
    )
    return MarketMakerRunner(gateway=gw, cfg=cfg, dry_run=False)  # type: ignore[arg-type]


def _resting(
    *,
    oid: str = "oid-rest",
    cli: str = "km-xbt-b-aaaaaa",
    px: float = 100_000.0,
    size: float = 0.0001,
    side: str = "buy",
    reduce_only: bool = False,
    symbol: str = "PF_XBTUSD",
) -> dict[str, Any]:
    return {
        "order_id": oid,
        "orderId": oid,
        "cliOrdId": cli,
        "limitPrice": px,
        "unfilledSize": size,
        "size": size,
        "side": side,
        "symbol": symbol,
        "reduceOnly": reduce_only,
    }


def test_post_only_safe_and_edit_status():
    assert _post_only_safe("buy", 99_999.0, bid=99_998.0, ask=100_001.0)
    assert not _post_only_safe("buy", 100_001.0, bid=99_998.0, ask=100_001.0)
    assert _post_only_safe("sell", 100_002.0, bid=100_000.0, ask=100_003.0)
    assert not _post_only_safe("sell", 99_999.0, bid=100_000.0, ask=100_003.0)
    assert not _post_only_safe("buy", 99_999.0, bid=None, ask=None)
    assert _edit_status({"editStatus": {"status": "postWouldExecute"}}) == "postWouldExecute"
    assert _edit_status({"sendStatus": {"status": "placed"}}) == ""


def test_reconcile_edits_resting_keeps_cli():
    gw = RecordingGateway()
    r = _runner(gw)
    desired = [QuoteLayer(side="buy", price=99_990.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(cli="km-xbt-b-aaaaaa", px=100_000.0)],
        tick=1.0,
        size_decimals=4,
        bid=99_980.0,
        ask=100_010.0,
    )
    kinds = [c[0] for c in gw.calls]
    assert kinds == ["edit_order"]
    params = gw.calls[0][1]
    assert params["order_id"] == "oid-rest"
    assert params["cli_ord_id"] == "km-xbt-b-aaaaaa"
    assert params["qty_mode"] == "RELATIVE"
    assert params["size"] == 0.0001
    assert params["limit_price"] == 99_990.0
    assert "cliOrdId" not in params or params.get("cli_ord_id") == "km-xbt-b-aaaaaa"


def test_reconcile_skips_within_tick():
    gw = RecordingGateway()
    r = _runner(gw)
    desired = [QuoteLayer(side="buy", price=100_000.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(px=100_000.0, size=0.0001)],
        tick=1.0,
        size_decimals=4,
        bid=99_990.0,
        ask=100_010.0,
    )
    assert gw.calls == []


def test_reconcile_reduce_only_mismatch_cancels_and_replaces():
    gw = RecordingGateway()
    r = _runner(gw)
    desired = [
        QuoteLayer(
            side="buy",
            price=100_000.0,
            size=0.0001,
            reduce_only=True,
        )
    ]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(px=100_000.0, size=0.0001, reduce_only=False)],
        tick=1.0,
        size_decimals=4,
        bid=99_990.0,
        ask=100_010.0,
    )
    assert [kind for kind, _ in gw.calls] == ["cancel_order", "send_order"]
    assert gw.calls[1][1]["reduceOnly"] == "true"


def test_reconcile_sends_when_no_resting():
    gw = RecordingGateway()
    r = _runner(gw)
    desired = [QuoteLayer(side="buy", price=99_990.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_980.0,
        ask=100_010.0,
    )
    assert [c[0] for c in gw.calls] == ["send_order"]
    sent = gw.calls[0][1]
    assert sent["postOnly"] == "true"
    assert sent["orderType"] == "lmt"
    assert "cliOrdId" in sent


def test_reconcile_cancels_excess_and_dead_side():
    gw = RecordingGateway()
    r = _runner(gw)
    r._reconcile_side(
        name="PF_XBTUSD",
        side="sell",
        desired=[],
        resting=[_resting(oid="oid-dead", cli="km-xbt-s-dead01", side="sell")],
        tick=1.0,
        size_decimals=4,
    )
    assert [c[0] for c in gw.calls] == ["cancel_order"]
    assert gw.calls[0][1]["order_id"] == "oid-dead"


def test_reconcile_post_would_execute_skip_when_unsafe():
    gw = RecordingGateway()
    gw.edit_status = "postWouldExecute"
    r = _runner(gw)
    # Buy at/through the ask is not post-only safe.
    desired = [QuoteLayer(side="buy", price=100_010.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(px=99_990.0)],
        tick=1.0,
        size_decimals=4,
        bid=100_000.0,
        ask=100_010.0,
    )
    assert [c[0] for c in gw.calls] == ["cancel_order"]


def test_reconcile_post_would_execute_replace_when_safe():
    gw = RecordingGateway()
    gw.edit_status = "postWouldExecute"
    r = _runner(gw)
    desired = [QuoteLayer(side="buy", price=99_990.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(px=99_980.0)],
        tick=1.0,
        size_decimals=4,
        bid=99_970.0,
        ask=100_000.0,
    )
    assert [c[0] for c in gw.calls] == ["cancel_order", "send_order"]
    sent = gw.calls[1][1]
    assert sent["postOnly"] == "true"
    assert sent["limitPrice"] == 99_990.0


def test_reconcile_order_for_edit_not_found_replace_when_safe():
    gw = RecordingGateway()
    gw.edit_status = "orderForEditNotFound"
    r = _runner(gw)
    desired = [QuoteLayer(side="buy", price=99_990.0, size=0.0001)]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[_resting(px=99_980.0)],
        tick=1.0,
        size_decimals=4,
        bid=99_970.0,
        ask=100_000.0,
    )
    assert [c[0] for c in gw.calls] == ["cancel_order", "send_order"]
    sent = gw.calls[1][1]
    assert sent["postOnly"] == "true"
    assert sent["limitPrice"] == 99_990.0


def test_reconcile_cancels_unsafe_l0_but_keeps_safe_outer():
    gw = RecordingGateway()
    r = _runner(gw)
    r._last_fill["PF_XBTUSD"] = LastFill(
        "PF_XBTUSD", "sell", 100_000.0, mono=time.monotonic(), ts=time.time()
    )
    desired = [
        QuoteLayer(side="buy", price=100_000.0, size=0.0001, layer=0),
        QuoteLayer(side="buy", price=99_000.0, size=0.0001, layer=1),
    ]
    resting = [
        _resting(oid="unsafe-l0", px=100_000.0),
        _resting(oid="safe-l1", px=99_000.0),
    ]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=resting,
        tick=1.0,
        size_decimals=4,
        bid=99_999.0,
        ask=100_001.0,
    )
    # Unsafe resting L0 cancelled; desired L0 stepped to antifarm bound and sent.
    kinds = [c[0] for c in gw.calls]
    assert "cancel_order" in kinds
    assert gw.calls[0][1]["order_id"] == "unsafe-l0"
    assert "send_order" in kinds or "edit_order" in kinds
    sent_px = [
        c[1].get("limitPrice")
        for c in gw.calls
        if c[0] == "send_order"
    ]
    assert sent_px, "antifarm should step L0 to bound, not go dark"
    assert all(float(px) <= 99_955.0 + 1e-9 for px in sent_px)


def test_antifarm_bound_caps_side_to_one_layer_then_restores_l1():
    gw = RecordingGateway()
    r = _runner(gw)
    r._fill_memory["PF_XBTUSD"] = [
        LastFill(
            "PF_XBTUSD",
            "sell",
            100_000.0,
            mono=time.monotonic(),
            ts=time.time(),
        )
    ]
    desired = [
        QuoteLayer(side="buy", price=100_000.0, size=0.0001, layer=0),
        QuoteLayer(side="buy", price=99_000.0, size=0.0001, layer=1),
    ]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_999.0,
        ask=100_001.0,
    )
    assert [kind for kind, _ in gw.calls] == ["send_order"]

    gw.calls.clear()
    r._fill_memory.clear()
    r._last_fill.clear()
    r._reconcile_side(
        name="PF_XBTUSD",
        side="buy",
        desired=desired,
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_999.0,
        ask=100_001.0,
    )
    assert [kind for kind, _ in gw.calls] == ["send_order", "send_order"]
    assert [call[1]["limitPrice"] for call in gw.calls] == [100_000.0, 99_000.0]


def test_antifarm_cap_is_per_symbol_and_side():
    gw = RecordingGateway()
    r = _runner(gw)
    r._fill_memory["PF_XBTUSD"] = [
        LastFill(
            "PF_XBTUSD",
            "sell",
            100_000.0,
            mono=time.monotonic(),
            ts=time.time(),
        )
    ]
    sell_layers = [
        QuoteLayer(side="sell", price=100_010.0, size=0.0001, layer=0),
        QuoteLayer(side="sell", price=101_000.0, size=0.0001, layer=1),
    ]
    r._reconcile_side(
        name="PF_XBTUSD",
        side="sell",
        desired=sell_layers,
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_999.0,
        ask=100_001.0,
    )
    other_symbol_layers = [
        QuoteLayer(side="buy", price=100_000.0, size=0.0001, layer=0),
        QuoteLayer(side="buy", price=99_000.0, size=0.0001, layer=1),
    ]
    r._reconcile_side(
        name="FF_XBTUSD_260925",
        side="buy",
        desired=other_symbol_layers,
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_999.0,
        ask=100_001.0,
    )
    assert [kind for kind, _ in gw.calls] == [
        "send_order",
        "send_order",
        "send_order",
        "send_order",
    ]


def test_fill_state_survives_runner_restart(monkeypatch, tmp_path):
    state_path = tmp_path / "antifarm.json"
    monkeypatch.setenv("KRAKEN_MM_ANTIFARM_STATE_PATH", str(state_path))
    first = _runner(RecordingGateway())
    now = time.time()
    assert first._note_fill(
        symbol="PF_XBTUSD",
        side="sell",
        price=73_000.0,
        fill_id="fill-1",
        wall_ts=now,
    )
    second = _runner(RecordingGateway())
    restored = second._last_fill["PF_XBTUSD"]
    assert restored.side == "sell"
    assert restored.price == 73_000.0
    assert abs(restored.ts - now) < 0.01
    assert time.monotonic() - restored.mono < 2.0


@pytest.mark.parametrize("fill_side,order_side", [("sell", "buy"), ("buy", "sell")])
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_final_gate_steps_near_price_to_bound(fill_side, order_side, layer):
    """Unsafe touch is not dropped dark — stepped to antifarm-safe bound."""
    gw = RecordingGateway()
    r = _runner(gw)
    fill = LastFill(
        "PF_XBTUSD", fill_side, 100_000.0, mono=time.monotonic() - 120.0, ts=time.time()
    )
    r._fill_memory["PF_XBTUSD"] = [fill]
    price = 99_990.0 if order_side == "buy" else 100_010.0
    r._reconcile_side(
        name="PF_XBTUSD",
        side=order_side,
        desired=[QuoteLayer(order_side, price, 0.0001, layer)],
        resting=[],
        tick=1.0,
        size_decimals=4,
        bid=99_980.0,
        ask=100_020.0,
    )
    assert len(gw.calls) == 1 and gw.calls[0][0] == "send_order"
    sent = float(gw.calls[0][1]["limitPrice"])
    if order_side == "buy":
        assert sent <= 99_955.0 + 1e-9
    else:
        assert sent >= 100_045.0 - 1e-9


def test_price_memory_survives_cooldown_and_same_side_fill():
    gw = RecordingGateway()
    r = _runner(gw)
    old_sell = LastFill(
        "PF_XBTUSD", "sell", 100_000.0, mono=time.monotonic() - 120.0, ts=time.time() - 120
    )
    newer_sell = LastFill(
        "PF_XBTUSD", "sell", 100_100.0, mono=time.monotonic(), ts=time.time()
    )
    r._fill_memory["PF_XBTUSD"] = [old_sell, newer_sell]
    allowed, reason = r._final_safety_gate(
        symbol="PF_XBTUSD",
        side="buy",
        price=99_970.0,
        layer=2,
        source="stale_desired",
    )
    assert not allowed and reason == "antifarm"
    allowed, _ = r._final_safety_gate(
        symbol="PF_XBTUSD",
        side="buy",
        price=99_930.0,
        layer=2,
        source="fair_move",
    )
    assert allowed


def test_confirmed_fill_immediately_cancels_unsafe_resting():
    gw = RecordingGateway()
    gw.orders = [
        _resting(oid="unsafe", cli="kmm-unsafe", px=100_000.0, side="buy"),
        _resting(oid="safe", cli="kmm-safe", px=99_900.0, side="buy"),
        _resting(oid="same-side", cli="kmm-same", px=100_010.0, side="sell"),
    ]
    r = _runner(gw)
    assert r._note_fill(
        symbol="PF_XBTUSD",
        side="sell",
        price=100_000.0,
        fill_id="journal-pattern-sell-fill",
        wall_ts=time.time(),
    )
    cancels = [params for kind, params in gw.calls if kind == "cancel_order"]
    assert [params["order_id"] for params in cancels] == ["unsafe"]


def test_stop_drains_queued_wake_and_blocks_all_mutations():
    gw = RecordingGateway()
    r = _runner(gw)
    r._events.notify("fill", {"symbol": "PF_XBTUSD"})
    r.stop()
    assert r._events.drain_pending() == []
    assert r._events.wait_events() == "idle"
    send = r._send(
        symbol="PF_XBTUSD",
        side="buy",
        size=0.0001,
        price=99_990.0,
        order_type="lmt",
        layer=0,
        source="queued_reconcile",
    )
    edit = r._edit(
        _resting(),
        symbol="PF_XBTUSD",
        side="buy",
        size=0.0001,
        price=99_990.0,
        layer=0,
        source="queued_edit",
    )
    assert "blocked:stopping" in str(send)
    assert "blocked:stopping" in str(edit)
    assert gw.calls == []
