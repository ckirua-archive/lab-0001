"""5-leg passive MM replay for cross-sectional carry book."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from kraken_mm.research.carry_book.attribution import (
    AttributionSummary,
    FillAttribution,
    infer_sleeve,
)
from kraken_mm.research.carry_book.funding import PF_SYMBOLS, accrue_pf_funding_usd
from kraken_mm.strategy.carry_book import (
    CarryBook,
    CarryBookConfig,
    CarrySleeveConfig,
    FF_ETH_SEP,
    FF_XBT_DEC,
    FF_XBT_SEP,
    PF_ETH,
    PF_XBT,
    ff_exit_slippage_bps,
)
from kraken_mm.strategy.carry_target import CarryTargetConfig, leg_action
from kraken_mm.strategy.pair_residual import consumer_skew_bps

LEG_SYMBOLS = (PF_XBT, FF_XBT_SEP, FF_XBT_DEC, PF_ETH, FF_ETH_SEP)
PF_SYMBOLS = (PF_XBT, PF_ETH)
FF_SYMBOLS = (FF_XBT_SEP, FF_XBT_DEC, FF_ETH_SEP)

ARM_SPECS: dict[str, dict[str, bool]] = {
    "baseline_mm": {"basis": False, "pair": False, "hold": False, "taker_basis": False},
    "basis_only": {"basis": True, "pair": False, "hold": False, "taker_basis": False},
    "pair_only": {"basis": False, "pair": True, "hold": False, "taker_basis": False},
    "carry_book": {"basis": True, "pair": True, "hold": True, "taker_basis": False},
    "carry_book_no_hold": {"basis": True, "pair": True, "hold": False, "taker_basis": False},
    "taker_basis": {"basis": True, "pair": False, "hold": False, "taker_basis": True},
}


@dataclass(frozen=True)
class ReplayParams:
    clip: float = 0.004
    soft_usd: float = 120.0
    hard_usd: float = 200.0
    max_pos: float = 0.021
    leg_band: float = 0.004
    max_gross_target: float = 0.016
    entry_z: float = 0.75
    min_persistence: float = 0.35
    fast_halflife_s: float = 300.0
    slow_halflife_s: float = 3600.0
    persistence_halflife_s: float = 120.0
    l0_widen_bps: float = 8.0
    early_soft_frac: float = 0.5
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    tick_btc: float = 1.0
    tick_eth: float = 0.1
    pair_br_usd: float = 70.0


def _tick(sym: str, p: ReplayParams) -> float:
    return p.tick_eth if sym == PF_ETH else p.tick_btc


def _arm_config(arm: str, p: ReplayParams) -> CarryBookConfig:
    spec = ARM_SPECS[arm]
    carry_cfg = CarryTargetConfig(
        enabled=spec["basis"],
        fast_halflife_s=p.fast_halflife_s,
        slow_halflife_s=p.slow_halflife_s,
        persistence_halflife_s=p.persistence_halflife_s,
        entry_z=p.entry_z,
        min_persistence=p.min_persistence,
        max_gross_coin=p.max_gross_target,
        max_net_coin=p.leg_band,
        leg_band_coin=p.leg_band,
    )
    sleeves = tuple(
        CarrySleeveConfig(sleeve_id=sid, pf_symbol=pf, ff_symbol=ff, carry=carry_cfg)
        for sid, pf, ff in (
            ("xbt_sep", PF_XBT, FF_XBT_SEP),
            ("xbt_dec", PF_XBT, FF_XBT_DEC),
            ("eth_sep", PF_ETH, FF_ETH_SEP),
        )
    )
    return CarryBookConfig(
        sleeves=sleeves,
        basis_enabled=spec["basis"],
        pair_skew_enabled=spec["pair"],
        convergence_hold=spec["hold"],
        pair_br_usd=p.pair_br_usd,
        portfolio_soft_usd=p.soft_usd,
        portfolio_hard_usd=p.hard_usd,
    )


def _future_mid(grid: pd.DataFrame, i: int, seconds: int, symbol: str) -> float | None:
    j = i + seconds
    if j >= len(grid):
        return None
    return float(grid.iloc[j][symbol])


def replay(
    arm: str,
    grid: pd.DataFrame,
    trades: pd.DataFrame | None,
    params: ReplayParams | None = None,
    funding_events: dict | None = None,
) -> dict[str, Any]:
    p = params or ReplayParams()
    spec = ARM_SPECS[arm]
    book = CarryBook(_arm_config(arm, p))
    pos = {s: 0.0 for s in LEG_SYMBOLS}
    cash = {s: 0.0 for s in LEG_SYMBOLS}
    fills: list[FillAttribution] = []
    attr = AttributionSummary()
    hard_events = 0
    delta_in_band = 0
    basis_z_path: dict[str, list[float]] = {sid: [] for sid in ("xbt_sep", "xbt_dec", "eth_sep")}
    residual_path: list[float] = []
    delta_path: list[float] = []
    equity_curve: list[float] = []
    funding_pnl = 0.0
    prev_ts = int(grid.iloc[0].ts_ms) if len(grid) else 0
    funding_events: dict = {}
    last_hard = False
    fills_this_step = 0
    max_fills_per_step = 3
    funding_events = funding_events or {}

    trades_by_second: dict[tuple[int, str], pd.DataFrame] = {}
    if trades is not None and not trades.empty:
        work = trades.copy()
        work["bucket"] = (work.ts_ms // 1000).astype(np.int64)
        for key, g in work.groupby(["bucket", "instrument"]):
            trades_by_second[(int(key[0]), str(key[1]))] = g

    def execute(
        sym: str,
        side: str,
        px: float,
        size: float,
        ts: int,
        kind: str,
        i: int,
        *,
        cross: bool = False,
        targets: dict[str, float] | None = None,
    ) -> None:
        signed = size if side == "buy" else -size
        fee_rate = p.maker_fee_bps * 1e-4 if kind == "maker" else p.taker_fee_bps * 1e-4
        fee = size * px * fee_rate
        pos[sym] += signed
        cash[sym] -= signed * px + fee
        sleeve = infer_sleeve(sym, targets or {}, pos)
        sp_col = f"{sym}_spread_bps"
        ff_sp = float(grid.iloc[i][sp_col]) if sp_col in grid.columns else None
        rec = FillAttribution(
            ts_ms=ts,
            symbol=sym,
            side=side,
            price=px,
            size=size,
            fee_usd=fee,
            kind=kind,
            basis_sleeve_id=sleeve,
            cross_section=cross,
            ff_spread_bps=ff_sp if sym in FF_SYMBOLS else None,
        )
        for horizon in (5, 60):
            mid = _future_mid(grid, i, horizon, sym)
            val = None if mid is None else signed * (mid - px) - fee
            if horizon == 5:
                rec.markout_5s_usd = val
            else:
                rec.markout_60s_usd = val
        fills.append(rec)
        attr.add(rec)

    n = len(grid) - 1
    for i in range(n):
        row = grid.iloc[i]
        ts = int(row.ts_ms)
        mids = {s: float(row[s]) for s in LEG_SYMBOLS}
        spreads = {
            s: float(row.get(f"{s}_spread_bps", 2.0)) for s in LEG_SYMBOLS
        }
        step = book.update(ts, mids, spreads_bps=spreads, positions_coin=pos)
        if funding_events:
            for sym in PF_SYMBOLS:
                pay = accrue_pf_funding_usd(pos, mids, funding_events.get(sym, []), since_ms=prev_ts, until_ms=ts)
                if pay:
                    cash[sym] += pay
                    funding_pnl += pay
                    attr.add_funding(pay)
        prev_ts = ts
        targets = step.target_coin
        for sid, z in step.basis_z.items():
            basis_z_path.setdefault(sid, []).append(z)
        residual_path.append(step.residual_usd)
        delta_path.append(step.portfolio_delta_usd)

        hard_now = book.per_underlying_hard_breach(step)
        if hard_now and not last_hard:
            hard_events += 1
        last_hard = hard_now

        if hard_now and book.portfolio_flatten_allowed(step, emergency=True):
            for sym in LEG_SYMBOLS:
                if abs(pos[sym]) < 1e-12:
                    continue
                side = "sell" if pos[sym] > 0 else "buy"
                sp = spreads.get(sym, 2.0)
                slip = (
                    ff_exit_slippage_bps(sp) * 1e-4
                    if sym in FF_SYMBOLS
                    else 3.0 * 1e-4
                )
                px = float(row[sym]) * (1.0 - slip if side == "sell" else 1.0 + slip)
                execute(sym, side, px, abs(pos[sym]), ts, "hard_flatten", i, targets=targets)
            equity_curve.append(sum(cash[s] + pos[s] * mids[s] for s in LEG_SYMBOLS))
            continue

        delta_in_band += int(book.delta_in_soft_band(step))

        pair_on = spec["pair"] and step.pair_epoch is not None
        controls_on = pair_on or spec["basis"]

        fills_this_step = 0
        for sym in LEG_SYMBOLS:
            mid = float(row[sym])
            tick = _tick(sym, p)
            target = float(targets.get(sym, 0.0))
            action = leg_action(pos[sym], target, p.leg_band)
            allow_buy = not controls_on or action in ("buy", "hold")
            allow_sell = not controls_on or action in ("sell", "hold")
            inv_dev = pos[sym] - target
            prog = min(1.0, abs(inv_dev) / max(p.leg_band, 1e-12))
            widen_buy = pair_on and inv_dev > 0
            widen_sell = pair_on and inv_dev < 0
            if pair_on and prog >= p.early_soft_frac:
                allow_buy = allow_buy and not widen_buy
                allow_sell = allow_sell and not widen_sell

            lean = 0.0
            if pair_on and sym in PF_SYMBOLS:
                ul = "XBT" if sym == PF_XBT else "ETH"
                lean = consumer_skew_bps(step.pair_epoch, ul)

            buy_px = mid - tick
            sell_px = mid + tick
            if lean > 0:
                buy_px *= 1.0 - lean * 1e-4
            elif lean < 0:
                sell_px *= 1.0 - lean * 1e-4
            if widen_buy:
                buy_px *= 1.0 - p.l0_widen_bps * prog * 1e-4
            if widen_sell:
                sell_px *= 1.0 + p.l0_widen_bps * prog * 1e-4

            bucket = ts // 1000 + 1
            prints = trades_by_second.get((bucket, sym))
            if prints is None or prints.empty:
                next_mid = float(grid.iloc[i + 1][sym])
                low, high, size = next_mid, next_mid, p.clip
            else:
                low, high = float(prints.price.min()), float(prints.price.max())
                volume_cap = max(0.0, 0.25 * float(prints["size"].sum()))
                size = min(p.clip, volume_cap)
            if size < 0.001 - 1e-12:
                continue

            if spec["taker_basis"] and sym in FF_SYMBOLS and abs(target) > 1e-9:
                side = "buy" if target > pos[sym] else "sell"
                sp = spreads.get(sym, 5.0)
                slip = ff_exit_slippage_bps(sp) * 1e-4
                px = mid * (1.0 + slip if side == "buy" else 1.0 - slip)
                if abs(pos[sym] - target) >= 0.001:
                    execute(sym, side, px, min(size, abs(target - pos[sym])), ts + 500, "taker", i, targets=targets)
                continue

            if fills_this_step >= max_fills_per_step:
                continue
            if allow_buy and low <= buy_px - tick and pos[sym] + size <= p.max_pos:
                execute(sym, "buy", buy_px, size, ts + 1000, "maker", i, cross=pair_on and sym in PF_SYMBOLS, targets=targets)
                fills_this_step += 1
            elif allow_sell and high >= sell_px + tick and pos[sym] - size >= -p.max_pos:
                execute(sym, "sell", sell_px, size, ts + 1000, "maker", i, cross=pair_on and sym in PF_SYMBOLS, targets=targets)
                fills_this_step += 1

        equity_curve.append(sum(cash[s] + pos[s] * mids[s] for s in LEG_SYMBOLS))

    last = grid.iloc[-1]
    for sym in LEG_SYMBOLS:
        if abs(pos[sym]) < 1e-12:
            continue
        side = "sell" if pos[sym] > 0 else "buy"
        sp = float(last.get(f"{sym}_spread_bps", 2.0))
        slip = ff_exit_slippage_bps(sp) * 1e-4 if sym in FF_SYMBOLS else 3.0 * 1e-4
        px = float(last[sym]) * (1.0 - slip if side == "sell" else 1.0 + slip)
        execute(sym, side, px, abs(pos[sym]), int(last.ts_ms), "terminal_flatten", len(grid) - 1)

    markout_5 = sum(f.markout_5s_usd or 0.0 for f in fills)
    markout_60 = sum(f.markout_60s_usd or 0.0 for f in fills)
    curve = np.asarray(equity_curve or [0.0])
    peak = np.maximum.accumulate(curve)
    maker_fills = [f for f in fills if f.kind == "maker"]

    return {
        "arm": arm,
        "fee_pnl_usd": float(sum(cash.values())),
        "fees_usd": float(sum(f.fee_usd for f in fills)),
        "markout_5s_usd": markout_5,
        "markout_60s_usd": markout_60,
        "max_drawdown_usd": float(np.max(peak - curve)) if len(curve) else 0.0,
        "hard_events": hard_events,
        "delta_in_band_frac": delta_in_band / max(1, n),
        "maker_fills": len(maker_fills),
        "flatten_fills": len(fills) - len(maker_fills),
        "equity_curve": curve.tolist(),
        "basis_z_path": basis_z_path,
        "residual_path": residual_path,
        "delta_path": delta_path,
        "funding_pnl_usd": funding_pnl,
        "attribution": attr.to_dict(),
        "parameters": asdict(p),
        "fills": [f.to_dict() for f in fills],
    }


def score(result: dict[str, Any]) -> float:
    return (
        float(result["fee_pnl_usd"])
        + 0.25 * float(result["markout_60s_usd"])
        - 2.0 * float(result["max_drawdown_usd"])
        - 2.0 * float(result["hard_events"])
    )


def slices(grid: pd.DataFrame, trades: pd.DataFrame | None) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]:
    t0, t1 = int(grid.ts_ms.min()), int(grid.ts_ms.max())
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame | None]] = {}
    for name, lo, hi in (("train", 0.0, 0.5), ("validation", 0.5, 0.75), ("holdout", 0.75, 1.000001)):
        a, b = t0 + int((t1 - t0) * lo), t0 + int((t1 - t0) * hi)
        g = grid[(grid.ts_ms >= a) & (grid.ts_ms < b)].reset_index(drop=True)
        t = None
        if trades is not None and not trades.empty:
            t = trades[(trades.ts_ms >= a) & (trades.ts_ms < b)].reset_index(drop=True)
        out[name] = (g, t)
    return out
