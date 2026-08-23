"""Tests for tick MM bot (mm_prof spec 1.1.0 integration)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest import mock

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_MM_PROF = _ROOT.parent / "mm_prof"
for p in (_ROOT, _MM_PROF):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mm_prof.strategy.params import SPEC_VERSION, StrategyParams

from stink_quoter.futures.rest import FutInstrumentMeta
from stink_quoter.futures.tick_mm.broker import TickMmBroker
from stink_quoter.futures.tick_mm.engine import TickMmEngine
from stink_quoter.futures.tick_mm.event_loop import TickMmEventLoop, TickMmEventLoopConfig
from stink_quoter.futures.tick_mm.profile_bridge import TickMmProfileBridge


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


def test_engine_pins_spec_version() -> None:
    params = StrategyParams()
    assert params.spec_version == SPEC_VERSION == "1.1.0"
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"], params=params)
    engine = TickMmEngine(["PF_XBTUSD"], _meta(), bridge=bridge, params=params)
    quotes = engine.desired_quotes("PF_XBTUSD", mid=50_000.0)
    assert quotes
    assert quotes[0].decision.spec_version == SPEC_VERSION


def test_engine_two_sided_quotes() -> None:
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"])
    engine = TickMmEngine(["PF_XBTUSD"], _meta(), bridge=bridge)
    quotes = engine.desired_quotes("PF_XBTUSD", mid=50_000.0)
    sides = {q.side for q in quotes}
    assert "buy" in sides and "sell" in sides
    for q in quotes:
        assert q.price > 0
        assert q.decision.fv > 0


def test_profile_bridge_ingests_trades() -> None:
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"])
    binance = mock.Mock()
    binance.drain_trades = mock.Mock(
        return_value=([(1_700_000_000_000, 50_000.0, 0.01, False)], 1)
    )
    binance.toxicity_snapshot = mock.Mock(
        return_value={"valid": True, "absorption": 0.5, "signed_notional_60": 1000.0}
    )
    binance.band_depths = mock.Mock(return_value={"valid": False})
    bridge.ingest_binance(binance, now_ms=1_700_000_000_500)
    st = bridge._state["PF_XBTUSD"]
    assert st.vwap.sum_q > 0
    assert st.h11_fade_sign != 0.0


def test_event_loop_coalesce() -> None:
    params = StrategyParams()
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"], params=params)
    engine = TickMmEngine(["PF_XBTUSD"], _meta(), bridge=bridge)
    broker = mock.Mock()
    broker.sync_positions = mock.Mock()
    broker.reconcile = mock.Mock(return_value=[])
    kraken = mock.Mock()
    kraken.connected = mock.Mock(return_value=True)
    kraken.wait = mock.Mock(return_value=True)
    kraken.notify = mock.Mock()
    kraken.tickers = mock.Mock(return_value={"PF_XBTUSD": mock.Mock(mid=50_000.0)})
    binance = mock.Mock()
    binance.drain_trades = mock.Mock(return_value=([], 0))
    binance.toxicity_snapshot = mock.Mock(return_value={"valid": False})
    binance.band_depths = mock.Mock(return_value={"valid": False})
    loop = TickMmEventLoop(
        pairs=["PF_XBTUSD"],
        kraken=kraken,
        binance=binance,
        engine=engine,
        broker=broker,
        bridge=bridge,
        dry_run=True,
        config=TickMmEventLoopConfig(requote_min_ms=500.0, mid_drift_bps=5.0),
    )
    loop.last_reconcile_mono["PF_XBTUSD"] = time.monotonic()
    loop.last_quote_mid["PF_XBTUSD"] = 49_900.0
    assert loop.should_requote("PF_XBTUSD", 50_000.0, "ticker") is False


def test_broker_dry_run_reconcile() -> None:
    bridge = TickMmProfileBridge(pairs=["PF_XBTUSD"])
    engine = TickMmEngine(["PF_XBTUSD"], _meta(), bridge=bridge)
    router = mock.Mock()
    router.submit = mock.Mock(return_value={"result": "dry_run"})
    router.cancel_order = mock.Mock(return_value={"result": "dry_run"})
    broker = TickMmBroker(client=mock.Mock(), engine=engine, router=router, dry_run=True)
    quotes = engine.desired_quotes("PF_XBTUSD", mid=50_000.0)
    out = broker.reconcile(quotes, bar_ts=int(time.time()), reason="test")
    assert router.submit.called
    assert out[0]["result"] == "dry_run"
