"""Live runner dry-run behavior with a fake gateway."""

from __future__ import annotations

from typing import Any

from kraken_mm.config import MmConfig
from kraken_mm.runner import (
    MarketMakerRunner,
    layer_within_tick,
    preferred_pf_symbols,
)
from kraken_mm.strategy.engine import MarketMakerEngine
from kraken_mm.strategy.instruments import catalog_from_symbols


class FakeGateway:
    url = "unix:///tmp/fake-kraken-gateway.sock"

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._orders: list[dict[str, Any]] = []
        self._positions: list[dict[str, Any]] = [
            {"symbol": "PF_XBTUSD", "size": 0.0},
            {"symbol": "FF_XBTUSD_260925", "size": 0.0},
        ]
        self.closed = False

    def wait_healthy(self, **_kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "impl": "fake"}

    def arm_deadman(self, timeout_s: int) -> dict[str, Any]:
        self.calls.append(("arm_deadman", {"timeout_s": timeout_s}))
        return {"armed": True}

    def disarm_deadman(self) -> dict[str, Any]:
        self.calls.append(("disarm_deadman", {}))
        return {"armed": False}

    def instrument_meta(self, symbols: list[str]) -> dict[str, Any]:
        return {
            s: {
                "symbol": s,
                "tick_size": 1.0 if "XBT" in s else 0.1,
                "size_decimals": 4,
                "contract_size": 1.0,
                "tradeable": True,
            }
            for s in symbols
        }

    def tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
        syms = symbols or ["PF_XBTUSD", "FF_XBTUSD_260925"]
        out = {}
        for s in syms:
            mid = 100_000.0 if "XBT" in s else 3500.0
            out[s] = {
                "pair": s,
                "bid": mid - 5,
                "ask": mid + 5,
                "mid": mid,
                "last": mid,
                "ts": 0.0,
            }
        return out

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if symbol:
            return [o for o in self._orders if o.get("symbol") == symbol]
        return list(self._orders)

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("send_order", dict(params)))
        raise AssertionError("send_order must not be called in dry_run")

    def edit_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("edit_order", dict(params)))
        raise AssertionError("edit_order must not be called in dry_run")

    def cancel_order(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("cancel_order", dict(params)))
        raise AssertionError("cancel_order must not be called in dry_run")

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        self.calls.append(("cancel_all_orders", {"symbol": symbol}))
        raise AssertionError("cancel_all must not be called in dry_run")

    def close(self) -> None:
        self.closed = True


def test_layer_within_tick():
    assert layer_within_tick(
        opx=100.0, oamt=0.0002, price=100.0, amount=0.0002, tick=1.0, size_decimals=4
    )
    assert not layer_within_tick(
        opx=100.0, oamt=0.0002, price=102.0, amount=0.0002, tick=1.0, size_decimals=4
    )


def test_preferred_pf_symbol_is_per_underlying():
    selected = catalog_from_symbols(
        [
            "PF_XBTUSD",
            "FF_XBTUSD_260925",
            "PF_ETHUSD",
            "FF_ETHUSD_260925",
        ]
    )
    assert preferred_pf_symbols(selected) == {
        "XBT": "PF_XBTUSD",
        "ETH": "PF_ETHUSD",
    }


def test_preferred_pf_symbol_preserves_xbt_only_behavior():
    selected = catalog_from_symbols(["PF_XBTUSD", "FF_XBTUSD_260925"])
    assert preferred_pf_symbols(selected) == {"XBT": "PF_XBTUSD"}


def test_runner_dry_poll_no_oe(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    monkeypatch.setenv("KRAKEN_MM_ARM_DEADMAN", "1")
    monkeypatch.setenv("KRAKEN_MM_INSTRUMENTS", "PF_XBTUSD,FF_XBTUSD_260925")
    monkeypatch.setenv("KRAKEN_MM_PORTFOLIO", "all")
    monkeypatch.setenv("KRAKEN_MM_PORTFOLIO_MIN_NAMES", "1")
    monkeypatch.setenv("KRAKEN_MM_PORTFOLIO_MAX_N", "2")

    gw = FakeGateway()
    cfg = MmConfig(
        live=False,
        mode="live",
        symbols=("PF_XBTUSD", "FF_XBTUSD_260925"),
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=2,
        clip_coin=0.0002,
        max_net_delta_coin=0.01,
        equity_usd=500.0,
    )
    runner = MarketMakerRunner(
        gateway=gw,  # type: ignore[arg-type]
        cfg=cfg,
        dry_run=True,
        run_seconds=0.01,
    )
    runner._poll_s = 0.0
    runner._arm_deadman = True
    runner._deadman_s = 60
    # Drive a single cycle without full run() sleep loop complexity
    runner._selected = runner._select_portfolio()
    runner._meta = {s.symbol: s for s in runner._selected}
    runner._poll_and_requote()

    oe = [c for c in gw.calls if c[0] in ("send_order", "edit_order", "cancel_order", "cancel_all_orders")]
    assert oe == []


def test_runner_dry_flatten_logs_no_oe(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_AUTO_FLATTEN", "1")
    monkeypatch.setenv("KRAKEN_MM_FLATTEN_COOLDOWN_S", "0")
    gw = FakeGateway()
    gw._positions = [
        {"symbol": "PF_XBTUSD", "size": 0.005},
        {"symbol": "FF_XBTUSD_260925", "size": 0.0},
    ]
    cfg = MmConfig(
        symbols=("PF_XBTUSD", "FF_XBTUSD_260925"),
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=2,
        max_net_delta_coin=0.002,
        soft_net_delta_frac=0.6,
        clip_coin=0.0002,
    )
    runner = MarketMakerRunner(gateway=gw, cfg=cfg, dry_run=True)  # type: ignore[arg-type]
    runner._selected = runner._select_portfolio()
    runner._meta = {s.symbol: s for s in runner._selected}
    runner._poll_and_requote()
    oe = [c for c in gw.calls if c[0] == "send_order"]
    assert oe == []


def test_runner_run_seconds_dry(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    monkeypatch.setenv("KRAKEN_MM_INSTRUMENTS", "PF_XBTUSD,FF_XBTUSD_260925")
    monkeypatch.setenv("KRAKEN_MM_PORTFOLIO", "all")
    monkeypatch.setenv("KRAKEN_MM_PORTFOLIO_MIN_NAMES", "1")
    gw = FakeGateway()
    cfg = MmConfig(
        symbols=("PF_XBTUSD", "FF_XBTUSD_260925"),
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=2,
        clip_coin=0.0002,
        max_net_delta_coin=0.01,
    )
    runner = MarketMakerRunner(
        gateway=gw,  # type: ignore[arg-type]
        cfg=cfg,
        dry_run=True,
        run_seconds=0.05,
    )
    runner._poll_s = 0.01
    runner.run()
    assert gw.closed is True
    assert any(c[0] == "arm_deadman" for c in gw.calls)
    assert any(c[0] == "disarm_deadman" for c in gw.calls)
    assert not any(c[0] == "send_order" for c in gw.calls)
