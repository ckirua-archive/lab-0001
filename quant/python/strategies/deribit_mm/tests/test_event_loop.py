"""Event-loop coalesce / drift-gate tests."""

from __future__ import annotations

import time

from deribit_mm.event_loop import MmEventLoop, MmEventLoopConfig
from deribit_mm.gateway.handlers import GatewayHandlers, live_orders_enabled


def _loop(**kwargs) -> MmEventLoop:
    defaults = dict(
        requote_min_ms=0.0,
        mid_drift_bps=10.0,
        max_idle_s=15.0,
        order_wake_requote=False,
        inflight_guard=False,
    )
    defaults.update(kwargs)
    return MmEventLoop(config=MmEventLoopConfig(**defaults))


def test_drift_gate_requires_bps():
    loop = _loop()
    assert loop.should_requote("X", 100.0, "ticker")  # first quote
    loop.mark_quoted("X", 100.0)
    assert not loop.should_requote("X", 100.01, "ticker")  # ~1 bps
    assert loop.should_requote("X", 100.2, "ticker")  # ~20 bps


def test_book_same_mid_drift_gate():
    loop = _loop()
    loop.mark_quoted("X", 100.0)
    assert not loop.should_requote("X", 100.0, "book")
    assert loop.should_requote("X", 100.2, "book")


def test_fill_always_coalesced():
    loop = _loop(requote_min_ms=50.0, mid_drift_bps=100.0)
    loop.mark_quoted("X", 100.0)
    assert not loop.should_requote("X", 100.0, "fill")
    time.sleep(0.06)
    assert loop.should_requote("X", 100.0, "fill")


def test_order_wake_default_no_requote_flat_mid():
    """Order wakes: default off → no coalesce-only requote on flat mid."""
    loop = _loop(order_wake_requote=False)
    loop.mark_quoted("X", 100.0)
    assert not loop.should_requote("X", 100.0, "order")


def test_order_wake_mid_drift_still_requotes():
    loop = _loop(order_wake_requote=False)
    loop.mark_quoted("X", 100.0)
    assert loop.should_requote("X", 100.2, "order")


def test_order_wake_requote_env_coalesce_bypass():
    loop = _loop(order_wake_requote=True, requote_min_ms=50.0, mid_drift_bps=100.0)
    loop.mark_quoted("X", 100.0)
    assert not loop.should_requote("X", 100.0, "order")
    time.sleep(0.06)
    assert loop.should_requote("X", 100.0, "order")


def test_idle_requires_mid_drift_or_max_idle():
    loop = _loop(max_idle_s=1.0, requote_min_ms=0.0)
    loop.mark_quoted("X", 100.0)
    # Fresh idle, flat mid → no requote.
    assert not loop.should_requote("X", 100.0, "idle")
    # Mid drift → requote.
    assert loop.should_requote("X", 100.2, "idle")
    # Elapsed ≥ max_idle_s, flat mid → requote (coalesce still applies).
    loop.last_reconcile_mono["X"] = time.monotonic() - 1.05
    assert loop.should_requote("X", 100.0, "idle")


def test_idle_elapsed_still_coalesce_gated():
    loop = _loop(max_idle_s=0.05, requote_min_ms=200.0)
    loop.mark_quoted("X", 100.0)
    loop.last_reconcile_mono["X"] = time.monotonic() - 0.06  # idle ok, coalesce not
    assert not loop.should_requote("X", 100.0, "idle")
    time.sleep(0.16)  # now elapsed ≥ requote_min_ms and ≥ max_idle_s
    assert loop.should_requote("X", 100.0, "idle")


def test_should_requote_matrix():
    """Phase 2b wake-gate matrix (coalesce open, prior quote at 100)."""
    loop = _loop(requote_min_ms=0.0, mid_drift_bps=10.0, max_idle_s=1.0)
    loop.mark_quoted("X", 100.0)
    flat, drifted = 100.0, 100.2

    # book / ticker: mid drift only
    assert not loop.should_requote("X", flat, "book")
    assert loop.should_requote("X", drifted, "book")
    assert not loop.should_requote("X", flat, "ticker")
    assert loop.should_requote("X", drifted, "ticker")

    # fill: coalesce bypass (no mid gate)
    assert loop.should_requote("X", flat, "fill")

    # order: default no flat-mid requote; mid drift ok
    assert not loop.should_requote("X", flat, "order")
    assert loop.should_requote("X", drifted, "order")

    # idle: mid drift or elapsed ≥ max_idle_s
    assert not loop.should_requote("X", flat, "idle")
    assert loop.should_requote("X", drifted, "idle")
    loop.last_reconcile_mono["X"] = time.monotonic() - 1.1
    assert loop.should_requote("X", flat, "idle")


def test_from_env_defaults(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_MAX_IDLE_S", raising=False)
    monkeypatch.delenv("DERIBIT_MM_ORDER_WAKE_REQUOTE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_REQUOTE_MIN_MS", raising=False)
    monkeypatch.delenv("DERIBIT_MM_MID_DRIFT_BPS", raising=False)
    cfg = MmEventLoopConfig.from_env()
    assert cfg.max_idle_s == 15.0
    assert cfg.order_wake_requote is False


def test_from_env_order_wake_requote(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_ORDER_WAKE_REQUOTE", "1")
    monkeypatch.setenv("DERIBIT_MM_MAX_IDLE_S", "20")
    cfg = MmEventLoopConfig.from_env()
    assert cfg.order_wake_requote is True
    assert cfg.max_idle_s == 20.0


def test_notify_classifies_fill():
    loop = MmEventLoop(config=MmEventLoopConfig(max_idle_s=0.05, prefer_shm_notify=False))
    loop.notify("fill", {"trades": []})
    assert loop.wait_events() == "fill"


def test_wait_events_prefers_shm_notify(monkeypatch):
    import deribit_mm.gateway.shm_notify as shm_notify

    monkeypatch.setattr(shm_notify, "notify_ring_available", lambda: True)
    monkeypatch.setattr(
        shm_notify,
        "drain_notifications",
        lambda **kw: [{"kind": "fill", "seq": 1}],
    )
    loop = MmEventLoop(config=MmEventLoopConfig(max_idle_s=0.05, prefer_shm_notify=True))
    assert loop.wait_events() == "fill"


def test_wait_events_falls_back_when_shm_unavailable(monkeypatch):
    import deribit_mm.gateway.shm_notify as shm_notify

    monkeypatch.setattr(shm_notify, "notify_ring_available", lambda: False)
    loop = MmEventLoop(config=MmEventLoopConfig(max_idle_s=0.05, prefer_shm_notify=True))
    assert loop.wait_events() == "idle"


def test_default_gateway_url_is_cpp_sock(monkeypatch):
    from deribit_mm.gateway.client import default_gateway_url

    monkeypatch.delenv("DERIBIT_GATEWAY_URL", raising=False)
    assert default_gateway_url() == "unix:///tmp/deribit-gateway.sock"


def test_live_orders_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_LIVE_ORDERS", raising=False)
    assert live_orders_enabled() is False


def test_handlers_dry_run_orders(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_LIVE_ORDERS", "0")
    h = GatewayHandlers(ws_client=object())
    result = h.handle_buy({"instrument_name": "BTC-PERPETUAL", "amount": 10, "price": 1})
    assert result["dry_run"] is True
    assert result["method"] == "buy"
