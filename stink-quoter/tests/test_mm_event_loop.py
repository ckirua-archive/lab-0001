"""Tests for event-driven inventory MM loop."""

from __future__ import annotations

import time
from unittest import mock

import pytest

from stink_quoter.futures.inventory_mm.event_loop import MmEventLoop, MmEventLoopConfig
from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
from stink_quoter.futures.rest import FutInstrumentMeta


def _meta() -> dict[str, FutInstrumentMeta]:
    return {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }


def _make_loop(**cfg_kw) -> MmEventLoop:
    sig = InventorySignalEngine(pairs=["PF_XBTUSD"])
    sig.set_last_target("PF_XBTUSD", 0.1)
    engine = InventoryMmEngine(["PF_XBTUSD"], _meta(), signal_engine=sig, pair_cap_usd=10.0)
    engine.set_target("PF_XBTUSD", 0.1, 50000.0)
    broker = mock.Mock()
    broker.sync_positions = mock.Mock()
    broker.sync_positions_on_wake = mock.Mock()
    broker.apply_fill_wake = mock.Mock(return_value=0)
    broker.reconcile = mock.Mock(return_value=[])
    kraken = mock.Mock()
    kraken.connected = mock.Mock(return_value=True)
    kraken.wait = mock.Mock(return_value=True)
    kraken.notify = mock.Mock()
    kraken.tickers = mock.Mock(return_value={"PF_XBTUSD": mock.Mock(mid=50000.0)})
    kraken.bars = mock.Mock(return_value=[])
    binance = mock.Mock()
    defaults = {"requote_min_ms": 750.0, "mid_drift_bps": 5.0, "max_idle_s": 5.0}
    defaults.update(cfg_kw)
    config = MmEventLoopConfig(**defaults)
    return MmEventLoop(
        pairs=["PF_XBTUSD"],
        kraken=kraken,
        binance=binance,
        sig=sig,
        engine=engine,
        broker=broker,
        dry_run=True,
        config=config,
    )


def test_should_requote_coalesce_blocks_burst() -> None:
    loop = _make_loop()
    loop.last_reconcile_mono["PF_XBTUSD"] = time.monotonic()
    loop.last_quote_mid["PF_XBTUSD"] = 49900.0
    assert loop.should_requote("PF_XBTUSD", 50000.0, "ticker") is False


def test_should_requote_after_coalesce_window() -> None:
    loop = _make_loop(requote_min_ms=10.0)
    loop.last_reconcile_mono["PF_XBTUSD"] = time.monotonic() - 0.05
    loop.last_quote_mid["PF_XBTUSD"] = 49900.0
    assert loop.should_requote("PF_XBTUSD", 50000.0, "ticker") is True


def test_should_requote_on_inventory_change_after_fill() -> None:
    loop = _make_loop(requote_min_ms=0.0)
    loop.last_inv_frac_at_quote["PF_XBTUSD"] = 0.0
    loop.engine.update_inventory("PF_XBTUSD", 0.0001, 50000.0)
    assert loop.should_requote("PF_XBTUSD", 50000.0, "fill") is True


def test_should_requote_idle_heartbeat() -> None:
    loop = _make_loop(requote_min_ms=0.0)
    loop.last_quote_mid["PF_XBTUSD"] = 50000.0
    assert loop.should_requote("PF_XBTUSD", 50000.0, "idle") is True


def test_new_bar_triggers_signal_not_ticker_only() -> None:
    loop = _make_loop(requote_min_ms=0.0)
    bar = mock.Mock(ts=1_700_000_000, open=100, high=101, low=99, close=100.5, volume=10.0)
    loop.kraken.bars = mock.Mock(return_value=[bar] * 35)
    loop.refresh_signal = mock.Mock(return_value=0.12)
    loop.refresh_quotes = mock.Mock()

    loop.run_once("ticker")

    loop.refresh_signal.assert_called_once_with("PF_XBTUSD")
    loop.refresh_quotes.assert_called_once()
    assert loop.refresh_quotes.call_args[0][2] == "bar"


def test_ticker_only_skips_signal() -> None:
    loop = _make_loop(requote_min_ms=0.0)
    loop.last_bar["PF_XBTUSD"] = 1_700_000_000
    bar = mock.Mock(ts=1_700_000_000, open=100, high=101, low=99, close=100.5, volume=10.0)
    loop.kraken.bars = mock.Mock(return_value=[bar] * 35)
    loop.refresh_signal = mock.Mock()
    loop.refresh_quotes = mock.Mock()
    loop.last_quote_mid["PF_XBTUSD"] = 49900.0

    loop.run_once("ticker")

    loop.refresh_signal.assert_not_called()
    loop.refresh_quotes.assert_called_once()
    assert loop.refresh_quotes.call_args[0][2] == "ticker"


def test_fill_syncs_positions() -> None:
    loop = _make_loop(requote_min_ms=0.0)
    loop.last_bar["PF_XBTUSD"] = 1_700_000_000
    bar = mock.Mock(ts=1_700_000_000)
    loop.kraken.bars = mock.Mock(return_value=[bar] * 35)
    loop.last_quote_mid["PF_XBTUSD"] = 50000.0
    loop.run_once("fill")
    loop.broker.sync_positions_on_wake.assert_called_once()


def test_schedule_ticker_sets_wake() -> None:
    loop = _make_loop()
    loop.schedule_ticker()
    assert loop._ticker_wake.is_set()
    loop.kraken.notify.assert_called_once()


def test_wait_events_returns_fill_from_notify(monkeypatch) -> None:
    loop = _make_loop()
    import stink_quoter.gateway.shm_binder as shm_binder

    monkeypatch.setattr(shm_binder, "notify_ring_available", lambda: True)
    monkeypatch.setattr(
        shm_binder,
        "drain_notifications",
        lambda **kw: [{"kind": "fill", "seq": 1}],
    )
    assert loop.wait_events() == "fill"


def test_wait_events_returns_idle_on_timeout(monkeypatch) -> None:
    loop = _make_loop()
    import stink_quoter.gateway.shm_binder as shm_binder

    monkeypatch.setattr(shm_binder, "notify_ring_available", lambda: False)
    loop.kraken.wait = mock.Mock(return_value=False)
    assert loop.wait_events() == "idle"


def test_config_from_env(monkeypatch) -> None:
    monkeypatch.setenv("STINK_MM_REQUOTE_MIN_MS", "800")
    monkeypatch.setenv("STINK_MM_MID_DRIFT_BPS", "6")
    monkeypatch.setenv("STINK_MM_MAX_IDLE_S", "7")
    cfg = MmEventLoopConfig.from_env()
    assert cfg.requote_min_ms == pytest.approx(800.0)
    assert cfg.mid_drift_bps == pytest.approx(6.0)
    assert cfg.max_idle_s == pytest.approx(7.0)
