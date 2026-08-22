"""Hold-to-earn carry replay — primary economic test (funding + basis MTM - execution)."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from kraken_mm.research.carry_book.funding import (
    PF_SYMBOLS,
    FundingEvent,
    accrue_pf_funding_usd,
)
from kraken_mm.strategy.carry_book import (
    FF_ETH_SEP,
    FF_XBT_DEC,
    FF_XBT_SEP,
    PF_ETH,
    PF_XBT,
    ff_exit_slippage_bps,
)
from kraken_mm.strategy.carry_target import CarryTargetConfig, CausalCarryTarget

SLEEVES = (
    ("xbt_sep", PF_XBT, FF_XBT_SEP),
    ("xbt_dec", PF_XBT, FF_XBT_DEC),
    ("eth_sep", PF_ETH, FF_ETH_SEP),
)
ALL_SYMBOLS = tuple({s for _, pf, ff in SLEEVES for s in (pf, ff)})

ARM_NAMES = (
    "hold_carry",
    "hold_carry_no_funding",
    "hold_basis_threshold",
    "random_entry_control",
)


@dataclass
class SleeveState:
    sleeve_id: str
    pf_symbol: str
    ff_symbol: str
    tracker: CausalCarryTarget
    exit_z: float = 0.25
    max_ff_spread_bps: float = 15.0
    open: bool = False
    round_trips: int = 0


@dataclass
class HoldReplayParams:
    max_gross_coin: float = 0.016
    entry_z: float = 0.75
    min_persistence: float = 0.35
    fast_halflife_s: float = 300.0
    slow_halflife_s: float = 3600.0
    persistence_halflife_s: float = 120.0
    taker_fee_bps: float = 5.0
    basis_threshold_bps: float = 8.0
    random_seed: int = 42


@dataclass
class PnLWaterfall:
    funding_pnl: float = 0.0
    basis_mtm_pnl: float = 0.0
    execution_pnl: float = 0.0
    by_sleeve: dict[str, float] = field(default_factory=dict)

    @property
    def net_pnl(self) -> float:
        return self.funding_pnl + self.basis_mtm_pnl + self.execution_pnl

    def to_dict(self) -> dict[str, Any]:
        return {
            "funding_pnl": self.funding_pnl,
            "basis_mtm_pnl": self.basis_mtm_pnl,
            "execution_pnl": self.execution_pnl,
            "net_pnl": self.net_pnl,
            "by_sleeve": dict(self.by_sleeve),
        }


def _carry_cfg(p: HoldReplayParams) -> CarryTargetConfig:
    return CarryTargetConfig(
        enabled=True,
        fast_halflife_s=p.fast_halflife_s,
        slow_halflife_s=p.slow_halflife_s,
        persistence_halflife_s=p.persistence_halflife_s,
        entry_z=p.entry_z,
        min_persistence=p.min_persistence,
        max_gross_coin=p.max_gross_coin,
    )


def _taker_px(mid: float, side: str, spread_bps: float) -> float:
    slip = ff_exit_slippage_bps(spread_bps) * 1e-4
    return mid * (1.0 + slip if side == "buy" else 1.0 - slip)


def _equity(pos: dict[str, float], cash: float, mids: dict[str, float]) -> float:
    return cash + sum(pos[s] * mids[s] for s in ALL_SYMBOLS)


def _round_trip_cost_bps(spread_bps: float) -> float:
    return 2.0 * ff_exit_slippage_bps(spread_bps) + 10.0


def hold_replay(
    arm: str,
    grid: pd.DataFrame,
    funding_events: dict[str, list[FundingEvent]] | None = None,
    params: HoldReplayParams | None = None,
) -> dict[str, Any]:
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm}")
    p = params or HoldReplayParams()
    rng = random.Random(p.random_seed)

    pos = {s: 0.0 for s in ALL_SYMBOLS}
    cash = 0.0
    sleeves = [
        SleeveState(sid, pf, ff, CausalCarryTarget(_carry_cfg(p)))
        for sid, pf, ff in SLEEVES
    ]
    wf = PnLWaterfall()
    fills: list[dict[str, Any]] = []
    prev_ts = int(grid.iloc[0].ts_ms)
    funding_events = funding_events or {}
    use_funding = arm != "hold_carry_no_funding"

    def execute(sym: str, side: str, px: float, size: float, ts: int, kind: str, sleeve_id: str) -> None:
        nonlocal cash
        signed = size if side == "buy" else -size
        fee = size * px * p.taker_fee_bps * 1e-4
        pos[sym] += signed
        cash -= signed * px + fee
        wf.execution_pnl -= fee
        wf.by_sleeve[sleeve_id] = wf.by_sleeve.get(sleeve_id, 0.0) - fee
        fills.append(
            {"ts_ms": ts, "symbol": sym, "side": side, "size": size, "price": px, "fee_usd": fee, "kind": kind, "sleeve": sleeve_id}
        )

    def enter_sleeve(sl: SleeveState, row: pd.Series, ts: int, out) -> None:
        pf_mid = float(row[sl.pf_symbol])
        ff_mid = float(row[sl.ff_symbol])
        sp = float(row.get(f"{sl.ff_symbol}_spread_bps", 5.0))
        strength = min(1.0, max(0.0, abs(out.z) - p.entry_z))
        q = 0.5 * p.max_gross_coin * strength * (1.0 if out.z > 0 else -1.0)
        if abs(q) < 1e-6:
            return
        pf_side = "buy" if q > 0 else "sell"
        ff_side = "sell" if q > 0 else "buy"
        execute(sl.pf_symbol, pf_side, _taker_px(pf_mid, pf_side, 2.0), abs(q), ts, "entry", sl.sleeve_id)
        execute(sl.ff_symbol, ff_side, _taker_px(ff_mid, ff_side, sp), abs(q), ts, "entry", sl.sleeve_id)
        sl.open = True

    def exit_sleeve(sl: SleeveState, row: pd.Series, ts: int) -> None:
        q_pf = pos[sl.pf_symbol]
        if abs(q_pf) < 1e-9:
            sl.open = False
            return
        pf_mid = float(row[sl.pf_symbol])
        ff_mid = float(row[sl.ff_symbol])
        sp = float(row.get(f"{sl.ff_symbol}_spread_bps", 5.0))
        pf_side = "sell" if q_pf > 0 else "buy"
        ff_side = "buy" if q_pf > 0 else "sell"
        execute(sl.pf_symbol, pf_side, _taker_px(pf_mid, pf_side, 2.0), abs(q_pf), ts, "exit", sl.sleeve_id)
        execute(sl.ff_symbol, ff_side, _taker_px(ff_mid, ff_side, sp), abs(pos[sl.ff_symbol]), ts, "exit", sl.sleeve_id)
        sl.open = False
        sl.round_trips += 1

    equity_curve: list[float] = []
    z_paths: dict[str, list[float]] = {sl.sleeve_id: [] for sl in sleeves}

    for i in range(len(grid)):
        row = grid.iloc[i]
        ts = int(row.ts_ms)
        mids = {s: float(row[s]) for s in ALL_SYMBOLS}

        if use_funding:
            for sym in PF_SYMBOLS:
                evs = funding_events.get(sym, [])
                pay = accrue_pf_funding_usd(pos, mids, evs, since_ms=prev_ts, until_ms=ts)
                if pay:
                    cash += pay
                    wf.funding_pnl += pay

        for sl in sleeves:
            pf_mid = float(row[sl.pf_symbol])
            ff_mid = float(row[sl.ff_symbol])
            sp = float(row.get(f"{sl.ff_symbol}_spread_bps", 5.0))
            out = sl.tracker.update(ts, pf_mid, ff_mid)
            z_paths[sl.sleeve_id].append(out.z)

            if sl.open:
                if abs(out.z) <= sl.exit_z and sp <= sl.max_ff_spread_bps:
                    exit_sleeve(sl, row, ts)
                continue

            should_enter = False
            if arm == "random_entry_control":
                should_enter = rng.random() < 1.0 / 7200.0
            elif arm == "hold_basis_threshold":
                rt_cost = _round_trip_cost_bps(sp)
                exp_move = abs(out.basis_bps - out.lagged_mean_bps)
                should_enter = out.active and exp_move > rt_cost
            else:
                should_enter = out.active

            if should_enter:
                enter_sleeve(sl, row, ts, out)

        equity_curve.append(_equity(pos, cash, mids))
        prev_ts = ts

    last = grid.iloc[-1]
    for sl in sleeves:
        if sl.open:
            exit_sleeve(sl, last, int(last.ts_ms))

    terminal_eq = _equity(pos, cash, {s: float(last[s]) for s in ALL_SYMBOLS})
    wf.basis_mtm_pnl = terminal_eq - wf.funding_pnl - wf.execution_pnl

    return {
        "arm": arm,
        "net_pnl_usd": wf.net_pnl,
        "terminal_equity_usd": terminal_eq,
        "waterfall": wf.to_dict(),
        "round_trips": sum(sl.round_trips for sl in sleeves),
        "fills": len(fills),
        "equity_curve": equity_curve,
        "basis_z_path": z_paths,
        "parameters": asdict(p),
    }


def slices(grid: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t0, t1 = int(grid.ts_ms.min()), int(grid.ts_ms.max())
    out: dict[str, pd.DataFrame] = {}
    for name, lo, hi in (("train", 0.0, 0.5), ("validation", 0.5, 0.75), ("holdout", 0.75, 1.000001)):
        a, b = t0 + int((t1 - t0) * lo), t0 + int((t1 - t0) * hi)
        out[name] = grid[(grid.ts_ms >= a) & (grid.ts_ms < b)].reset_index(drop=True)
    return out
