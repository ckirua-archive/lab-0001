"""Flatten path: venue-valid sizes, dust termination, reject breaker.

Regression cover for the 2026-08-20 23:46 -> 00:02 CEST deadlock, where the
flatten order size was taken straight from the delta gap (0.00038 BTC, not a
multiple of the 0.0001 lot), the venue answered ``invalidSize``, and the reject
never reached the control flow — so the runner resent the identical order 184
times while holding over-hard-band risk and quoting nothing.
"""

from __future__ import annotations

from typing import Any

import pytest

from kraken_mm.config import MmConfig
from kraken_mm.runner import MarketMakerRunner
from kraken_mm.strategy.venue import (
    is_lot_aligned,
    is_reject,
    order_status,
    plan_flatten_size,
)

INCIDENT_POSITIONS = {"PF_XBTUSD": 0.0, "FF_XBTUSD_261225": 0.0005}
SYMBOLS = ("PF_XBTUSD", "FF_XBTUSD_261225")


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch, tmp_path):
    monkeypatch.setenv("KRAKEN_MM_ANTIFARM_STATE_PATH", str(tmp_path / "antifarm.json"))
    monkeypatch.setenv("KRAKEN_MM_FLATTEN_COOLDOWN_S", "0")
    monkeypatch.setenv("KRAKEN_MM_AUTO_FLATTEN", "1")
    monkeypatch.setenv("KRAKEN_MM_CLICKHOUSE", "0")


class FlattenGateway:
    """Kraken-like venue: rejects any size that is not a whole 0.0001 lot."""

    url = "unix:///tmp/fake-kraken-gateway.sock"

    def __init__(self, positions: dict[str, float] | None = None) -> None:
        self.sends: list[dict[str, Any]] = []
        self.cancels: list[Any] = []
        self.positions = dict(positions if positions is not None else INCIDENT_POSITIONS)
        self.force_status: str | None = None

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.sends.append(dict(params))
        size = float(params.get("size") or 0.0)
        if self.force_status is not None:
            return {"sendStatus": {"order_id": "oid", "status": self.force_status}}
        if not is_lot_aligned(size, 4) or size <= 0.0:
            return {"sendStatus": {"order_id": "oid", "status": "invalidSize"}}
        return {"sendStatus": {"order_id": "oid", "status": "placed"}}

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        self.cancels.append(symbol)
        return {"cancelStatus": "cancelled"}

    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    def open_positions(self) -> list[dict[str, Any]]:
        return [{"symbol": s, "balance": v} for s, v in self.positions.items()]


def _runner(gw: FlattenGateway, *, hard: float = 0.0004) -> MarketMakerRunner:
    cfg = MmConfig(
        symbols=SYMBOLS,
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=2,
        clip_coin=0.0001,
        max_net_delta_coin=hard,
        soft_net_delta_frac=0.6,
    )
    runner = MarketMakerRunner(gateway=gw, cfg=cfg, dry_run=False)  # type: ignore[arg-type]
    runner._selected = runner._select_portfolio()
    runner._meta = {s.symbol: s for s in runner._selected}
    # Seed mids so maker/post-only flatten can price without live tickers.
    for sym in SYMBOLS:
        runner._last_mids[sym] = 100_000.5
    return runner


def _flatten(runner: MarketMakerRunner, gw: FlattenGateway, *, hard: float = 0.0004) -> None:
    runner._flatten_mono = 0.0
    runner._auto_flatten(
        list(SYMBOLS),
        dict(gw.positions),
        reason="max_net_delta",
        soft=hard * 0.6,
        hard=hard,
        underlying="XBT",
    )


# --- sizing -----------------------------------------------------------------


def test_incident_delta_gap_snaps_to_a_venue_valid_size():
    """0.00038 delta gap must leave as a whole lot, not as ``invalidSize``."""
    plan = plan_flatten_size(delta=-0.00038, position=0.0005, size_decimals=4)
    assert plan.sendable
    assert plan.size == pytest.approx(0.0004)
    assert is_lot_aligned(plan.size, 4)


@pytest.mark.parametrize(
    "delta, position, expected",
    [
        (-0.00038, 0.0005, 0.0004),  # ceil the gap, we hold enough
        (-0.00038, 0.00038, 0.0003),  # clamp to the lots we actually hold
        (-0.00025, 0.0005, 0.0003),
        (-0.0009, 0.0005, 0.0005),  # never larger than the exposure
        (0.00038, -0.0005, 0.0004),  # short side is symmetric
    ],
)
def test_snapped_sizes_are_lot_aligned_and_never_overshoot(delta, position, expected):
    plan = plan_flatten_size(delta=delta, position=position, size_decimals=4)
    assert plan.sendable
    assert plan.size == pytest.approx(expected)
    assert is_lot_aligned(plan.size, 4)
    assert plan.size <= abs(position) + 1e-12


def test_rounding_never_lands_on_zero_while_a_lot_is_held():
    """A sub-lot *request* against a real position still sends one lot."""
    plan = plan_flatten_size(delta=-0.00001, position=0.0005, size_decimals=4)
    assert plan.sendable
    assert plan.size == pytest.approx(0.0001)


def test_dust_residual_is_not_tradeable():
    plan = plan_flatten_size(delta=-0.00008, position=0.00008, size_decimals=4)
    assert not plan.sendable
    assert plan.status == "dust"


def test_dated_and_perp_use_their_own_lot():
    """ETH lots are 0.001; the same gap must snap differently per instrument."""
    xbt = plan_flatten_size(delta=-0.00038, position=0.0005, size_decimals=4)
    eth = plan_flatten_size(delta=-0.0038, position=0.005, size_decimals=3)
    assert xbt.size == pytest.approx(0.0004)
    assert eth.size == pytest.approx(0.004)


# --- flatten path -----------------------------------------------------------


def test_flatten_sends_a_size_the_venue_accepts():
    gw = FlattenGateway()
    runner = _runner(gw)
    _flatten(runner, gw)
    assert len(gw.sends) == 1
    sent = gw.sends[0]
    assert sent["symbol"] == "FF_XBTUSD_261225"
    assert sent["side"] == "sell"
    assert sent["reduceOnly"] == "true"
    assert is_lot_aligned(float(sent["size"]), 4)
    assert float(sent["size"]) == pytest.approx(0.0001)  # clip-sized, not soft*0.5
    assert sent.get("orderType") == "lmt"
    assert sent.get("postOnly") == "true"
    assert sent.get("limitPrice") is not None
    assert "mkt" not in str(sent.get("orderType", "")).lower()
    assert runner.flatten_blocked_for("XBT") is None


def test_sub_minimum_dust_terminates_instead_of_looping():
    gw = FlattenGateway({"PF_XBTUSD": 0.0, "FF_XBTUSD_261225": 0.00008})
    runner = _runner(gw, hard=0.00005)
    for _ in range(10):
        _flatten(runner, gw, hard=0.00005)
    assert gw.sends == []
    block = runner.flatten_blocked_for("XBT")
    assert block is not None and block.kind == "dust"


def test_three_consecutive_rejects_trip_the_breaker():
    gw = FlattenGateway()
    gw.force_status = "invalidSize"
    runner = _runner(gw)
    for _ in range(10):
        _flatten(runner, gw)
    # 3 attempts, then the breaker latches and no further order is sent.
    assert len(gw.sends) == 3
    block = runner.flatten_blocked_for("XBT")
    assert block is not None
    assert block.kind == "reject"
    assert block.status == "invalidSize"
    assert block.count == 3
    assert "invalidSize" in runner._last_error_text()


def test_accepted_flatten_resets_the_reject_counter():
    gw = FlattenGateway()
    gw.force_status = "invalidSize"
    runner = _runner(gw)
    _flatten(runner, gw)
    _flatten(runner, gw)
    gw.force_status = None
    _flatten(runner, gw)
    assert runner.flatten_blocked_for("XBT") is None
    assert runner._flatten_rejects.get("FF_XBTUSD_261225") is None


def test_breaker_degrades_to_reduce_only_quoting_not_darkness():
    """While blocked the runner must still work the position off passively."""
    gw = FlattenGateway()
    gw.force_status = "invalidSize"
    runner = _runner(gw)
    for _ in range(4):
        _flatten(runner, gw)
    assert runner.flatten_blocked_for("XBT") is not None

    intent = runner.engine.compute_quotes(
        runner._meta["FF_XBTUSD_261225"],
        bid=100_000.0,
        ask=100_001.0,
        spot=100_000.0,
        position_size=0.0005,
        n_instruments=2,
        portfolio_net_delta=0.0005,
        equity_coin=0.005,
        degrade_hard_band=True,
    )
    assert intent.degraded_hard_band
    assert not intent.flatten_required
    assert not intent.cancel_all
    reduce_only_asks = [ly for ly in intent.asks if ly.reduce_only]
    assert reduce_only_asks, "must keep a reduce-only correcting clip"
    assert not intent.bids, "must not add on the inventory-increasing side"


def test_hard_band_still_goes_dark_when_flatten_is_healthy():
    gw = FlattenGateway()
    runner = _runner(gw)
    intent = runner.engine.compute_quotes(
        runner._meta["FF_XBTUSD_261225"],
        bid=100_000.0,
        ask=100_001.0,
        spot=100_000.0,
        position_size=0.0005,
        n_instruments=2,
        portfolio_net_delta=0.0005,
        equity_coin=0.005,
    )
    assert intent.flatten_required and intent.cancel_all and intent.no_trade


def test_send_refuses_a_sub_lot_size_instead_of_letting_the_venue_reject():
    """Choke-point guard for any future unsnapped caller."""
    gw = FlattenGateway()
    runner = _runner(gw, hard=0.01)
    res = runner._send(
        symbol="PF_XBTUSD",
        side="sell",
        size=0.00008,
        price=None,
        order_type="mkt",
        reduce_only=True,
    )
    assert gw.sends == []
    assert order_status(res) == "blocked:sub_lot_size"


def test_send_snaps_residue_and_keeps_price_passive():
    gw = FlattenGateway()
    runner = _runner(gw, hard=0.01)
    runner._send(
        symbol="PF_XBTUSD",
        side="sell",
        size=0.00038,
        price=100_000.4,
        order_type="lmt",
        reduce_only=True,
    )
    assert len(gw.sends) == 1
    assert float(gw.sends[0]["size"]) == pytest.approx(0.0003)
    # Sell rounds up to the tick: never inward across the touch.
    assert float(gw.sends[0]["limitPrice"]) == pytest.approx(100_001.0)


def test_sim_flatten_models_the_venue_lot():
    """The sim used to fill unsnapped deltas, which is why it never caught this."""
    from kraken_mm.strategy.venue import is_lot_aligned, snap_flatten_deltas

    deltas = {"FF_XBTUSD_261225": -0.00038, "PF_XBTUSD": -0.00008}
    positions = {"FF_XBTUSD_261225": 0.0005, "PF_XBTUSD": 0.00008}
    out = snap_flatten_deltas(
        deltas,
        positions,
        size_decimals={"FF_XBTUSD_261225": 4, "PF_XBTUSD": 4},
    )
    assert set(out) == {"FF_XBTUSD_261225"}, "sub-lot dust must not be 'filled'"
    assert out["FF_XBTUSD_261225"] == pytest.approx(-0.0004)
    assert is_lot_aligned(abs(out["FF_XBTUSD_261225"]), 4)


def test_sim_run_only_applies_lot_aligned_flatten_deltas(monkeypatch):
    from kraken_mm.sim import gateway as sim_gateway
    from kraken_mm.sim.runner import run_sim
    from kraken_mm.strategy.venue import is_lot_aligned

    seen: list[float] = []
    original = sim_gateway.SimAccount.apply_flatten

    def record(self, deltas, marks, ts):  # type: ignore[no-untyped-def]
        seen.extend(float(v) for v in deltas.values())
        return original(self, deltas, marks, ts)

    monkeypatch.setattr(sim_gateway.SimAccount, "apply_flatten", record)
    summary = run_sim(
        MmConfig(
            live=False,
            sim_steps=40,
            seed=1,
            max_net_delta_coin=0.001,
            clip_coin=0.0001,
            portfolio_max_n=3,
            portfolio_min_names=2,
            use_public_md=False,
        ),
        verbose=False,
    )
    assert summary.flatten_events >= 1
    assert seen, "sim never exercised the flatten path"
    assert all(is_lot_aligned(abs(v), 4) for v in seen)


class PollGateway(FlattenGateway):
    """FlattenGateway plus the reads a full ``_poll_and_requote`` cycle needs."""

    def __init__(self, positions: dict[str, float] | None = None) -> None:
        super().__init__(positions)
        self.orders: list[dict[str, Any]] = []

    def tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
        return {
            s: {
                "pair": s,
                "bid": 100_000.0,
                "ask": 100_001.0,
                "mid": 100_000.5,
                "last": 100_000.5,
                "source": "rest",
                "ts": 0.0,
            }
            for s in (symbols or list(SYMBOLS))
        }

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        return {"cursor": int(cursor or 0), "fills": []}

    def cancel_order(self, **params: Any) -> dict[str, Any]:
        self.cancels.append(dict(params))
        return {"cancelStatus": "cancelled"}


def test_deadlock_regression_over_band_book_does_not_go_silent(monkeypatch):
    """End-to-end: venue keeps rejecting, so we must quote reduce-only, not idle.

    This is the incident shape. Before the fix the runner cancelled the book,
    resent the same rejected market order forever, and placed no quotes.
    """
    monkeypatch.setenv("KRAKEN_MM_ANTIFARM", "0")
    gw = PollGateway()
    gw.force_status = "invalidSize"
    runner = _runner(gw)
    runner._poll_s = 0.0
    for _ in range(6):
        runner._flatten_mono = 0.0
        runner._events.last_quote_mid.clear()
        runner._events.last_reconcile_mono.clear()
        runner._poll_and_requote()

    block = runner.flatten_blocked_for("XBT")
    assert block is not None and block.kind == "reject"
    # Retry storm is bounded by the breaker.
    market_sends = [s for s in gw.sends if s.get("orderType") == "mkt"]
    assert market_sends == []  # flatten is maker/post-only by default
    flatten_limits = [
        s for s in gw.sends
        if s.get("orderType") == "lmt" and s.get("reduceOnly") == "true"
        and s.get("symbol") == "FF_XBTUSD_261225"
    ]
    assert len(flatten_limits) >= 3  # flatten retries + optional RO quotes
    # And the book is not dark: a reduce-only correcting quote went out.
    limit_sends = [s for s in gw.sends if s.get("orderType") == "lmt"]
    assert limit_sends, "must quote passively while the flatten breaker is tripped"
    assert all(s.get("reduceOnly") == "true" for s in limit_sends)
    assert all(s.get("side") == "sell" for s in limit_sends)


# --- quote path (same bug class) --------------------------------------------


def test_quote_side_reject_breaker_pauses_instead_of_spinning():
    """Repeated quote rejects must pause the side, not re-send every cycle."""
    from kraken_mm.strategy.engine import QuoteLayer

    class RejectingGateway(FlattenGateway):
        def send_order(self, **params: Any) -> dict[str, Any]:
            self.sends.append(dict(params))
            return {"sendStatus": {"order_id": "oid", "status": "invalidSize"}}

        def cancel_order(self, **params: Any) -> dict[str, Any]:
            self.cancels.append(dict(params))
            return {"cancelStatus": "cancelled"}

    gw = RejectingGateway()
    runner = _runner(gw, hard=0.01)
    desired = [QuoteLayer(side="buy", price=99_990.0, size=0.0001)]
    for _ in range(8):
        runner._reconcile_side(
            name="PF_XBTUSD",
            side="buy",
            desired=list(desired),
            resting=[],
            tick=1.0,
            size_decimals=4,
            bid=99_995.0,
            ask=100_005.0,
        )
    assert len(gw.sends) == 3
    assert runner._quote_send_suppressed("PF_XBTUSD", "buy")
    assert not runner._quote_send_suppressed("PF_XBTUSD", "sell")


# --- reject classification --------------------------------------------------


def test_venue_rejects_are_distinguished_from_local_gating():
    assert is_reject(order_status({"sendStatus": {"status": "invalidSize"}}))
    assert is_reject(order_status({"sendStatus": {"status": "wouldNotReducePosition"}}))
    assert not is_reject(order_status({"sendStatus": {"status": "placed"}}))
    assert not is_reject(order_status({"sendStatus": {"status": "blocked:antifarm"}}))
    assert not is_reject(order_status({"editStatus": {"status": "cancelledUnsafeInward"}}))
    assert not is_reject(order_status({"dry_run": True}))



# --- maker / clip / cancel-own safeguards (Sept ETH incident) ---------------


def test_flatten_defaults_to_maker_not_mkt():
    gw = FlattenGateway()
    runner = _runner(gw)
    _flatten(runner, gw)
    assert gw.sends, "expected a maker flatten"
    assert all(s.get("orderType") == "lmt" for s in gw.sends)
    assert all(s.get("postOnly") == "true" for s in gw.sends)
    assert not any(s.get("orderType") == "mkt" for s in gw.sends)


def test_flatten_size_is_clip_not_half_soft_band():
    """Net 0.0005 / soft 0.00024 used to request ~0.00038 in one shot; now one clip."""
    gw = FlattenGateway()
    runner = _runner(gw, hard=0.0004)
    _flatten(runner, gw, hard=0.0004)
    assert len(gw.sends) == 1
    assert float(gw.sends[0]["size"]) == pytest.approx(0.0001)


def test_flatten_cancel_is_symbol_scoped_not_account_wide(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_CANCEL_ALL_ACCOUNT", raising=False)
    gw = FlattenGateway()
    runner = _runner(gw)
    _flatten(runner, gw)
    assert gw.cancels, "expected cancel_own"
    assert "*" not in gw.cancels and None not in gw.cancels
    assert set(gw.cancels) <= set(SYMBOLS)


def test_flatten_mkt_only_when_explicitly_enabled(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_FLATTEN_MKT", "1")
    gw = FlattenGateway()
    runner = _runner(gw)
    # Rebuild flatten cfg from env after monkeypatch.
    from kraken_mm.strategy.risk import FlattenConfig
    runner._flatten_cfg = FlattenConfig.from_env()
    _flatten(runner, gw)
    assert gw.sends
    assert all(s.get("orderType") == "mkt" for s in gw.sends)
