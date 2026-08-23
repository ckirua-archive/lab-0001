#!/usr/bin/env python3
"""Cross-sectional delta-hedge sim vs cartea_fixed + baseline (research only).

Arms (same holdout tape, maker fees ON equity):
  1. baseline_as_l3 — fat AS L3 reference
  2. cartea_fixed — bake-off winner (MO-α reservation skew)
  3. xs_delta_hedge — cartea + XS netting + inv_withdraw + RO close-side + soft/hard

Uses real ``MarketMakerEngine.compute_quotes`` (XS flags via env). Does **not**
start Deribit LIVE. No ClickHouse MCP — native ``~/.env`` HTTP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_xs_delta_hedge_sim.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy.mo_alpha import (  # noqa: E402
    MoAlphaConfig,
    MoAlphaTracker,
)
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

import run_layer_step_binance_mid as _LS  # noqa: E402

WINDOW_HOURS = 4.0
HOLDOUT_FRAC = 0.5
AS_EQUITY = _LS.AS_EQUITY
AS_LAYERS = _LS.AS_LAYERS
AS_GAMMA_FAT = 1.0
AS_GAMMA_JOIN = 0.1
AS_KAPPA = _LS.AS_KAPPA
AS_HORIZON_S = _LS.AS_HORIZON_S
TICK_SIZE = _LS.TICK_SIZE
CONTRACT_SIZE = _LS.CONTRACT_SIZE
REQUOTE_MS = _LS.REQUOTE_MS
VOL_SPOT_NAME = _LS.VOL_SPOT_NAME
EQUITY_STRIDE_MS = 2_000
FILL_SLACK_BPS = _LS.FILL_SLACK_BPS
FILL_SLACK_PAD = _LS.FILL_SLACK_PAD_TICKS
JOIN_BUFFER_BPS = 1.0

PATH_OUT = REPO / "research" / "xs_delta_hedge_sim_summary.json"
PNG_EQ = REPO / "research" / "xs_delta_hedge_sim_equity.png"
MD_OUT = REPO / "research" / "XS_DELTA_HEDGE.md"
BP = 1e-4


@dataclass
class Arm:
    name: str
    quote_model: str  # as | join_as
    gamma: float
    mo_alpha: bool = False
    xs_delta: bool = False
    inv_withdraw: bool = False
    notes: str = ""


ARMS = [
    Arm(
        "baseline_as_l3",
        "as",
        AS_GAMMA_FAT,
        notes="AS L3 γ=1 research REFERENCE (fees ON)",
    ),
    Arm(
        "cartea_fixed",
        "as",
        AS_GAMMA_FAT,
        mo_alpha=True,
        notes="Bake-off winner: AS L3 + fixed Cartea MO-α",
    ),
    Arm(
        "xs_delta_hedge",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        notes="Cartea + XS net Δ + inv_withdraw + RO close-side + join_as fee/BBO",
    ),
]


def _slack_ticks(mid: float) -> float:
    return default_fee_floor_slack_ticks(
        mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD
    )


def _set_arm_env(arm: Arm) -> None:
    os.environ["DERIBIT_MM_QUOTE_MODEL"] = arm.quote_model
    os.environ["DERIBIT_MM_AS_GAMMA"] = str(arm.gamma)
    os.environ["DERIBIT_MM_AS_KAPPA"] = str(AS_KAPPA)
    os.environ["DERIBIT_MM_AS_HORIZON_S"] = str(AS_HORIZON_S)
    os.environ["DERIBIT_MM_MO_ALPHA"] = "1" if arm.mo_alpha else "0"
    os.environ["DERIBIT_MM_XS_DELTA_HEDGE"] = "1" if arm.xs_delta else "0"
    os.environ["DERIBIT_MM_INVENTORY_WITHDRAW"] = "1" if arm.inv_withdraw else "0"
    os.environ["DERIBIT_MM_XS_REDUCE_ONLY"] = "1" if arm.xs_delta else "0"
    os.environ["DERIBIT_MM_BOOK_JOIN_BUFFER_BPS"] = str(JOIN_BUFFER_BPS)


def _build_events(books: pd.DataFrame, trades: pd.DataFrame) -> list:
    events: list = []
    for r in books.itertuples(index=False):
        events.append(
            (
                int(r.ts_ms),
                0,
                str(r.instrument),
                float(r.bid),
                float(r.ask),
                float(r.mid),
            )
        )
    for r in trades.itertuples(index=False):
        events.append(
            (
                int(r.ts_ms),
                1,
                str(r.instrument),
                float(r.price),
                float(r.size),
                str(r.side),
            )
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return events


def run_arm(arm: Arm, books: pd.DataFrame, trades: pd.DataFrame) -> dict:
    t0 = time.time()
    _set_arm_env(arm)
    soft, hard = _LS._scaled_bands(AS_EQUITY)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))
    fees = FeeSchedule()
    maker_rate = float(fees.maker_rate)
    fee_floor_bps = float(fees.min_half_spread_bps)

    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=AS_LAYERS if arm.quote_model == "as" else 1,
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
        quote_model=arm.quote_model,
        book_join_buffer_bps=JOIN_BUFFER_BPS,
    )
    eng = MarketMakerEngine(cfg)
    metas = {
        n: InstrumentMeta(instrument_name=n, tick_size=TICK_SIZE, contract_size=CONTRACT_SIZE)
        for n in names
    }
    eng.ensure_symbols(names)

    events = _build_events(books, trades)
    pos = {n: 0.0 for n in names}
    cash = 0.0
    fees_paid = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list] = {n: [] for n in names}
    q_asks: dict[str, list] = {n: [] for n in names}
    last_mid = {
        n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names
    }
    fills: list[dict] = []
    path: list[dict] = []
    n_quote = 0
    n_hard = 0
    n_ro = 0
    n_xs = 0
    cum_fills = 0
    last_eq = -(10**18)

    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if arm.mo_alpha
        else None
    )
    recent_prints: list[dict] = []
    print_seq = 0

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0

        if kind == 0:
            bid, ask, mid = ev[3], ev[4], ev[5]
            last_mid[name] = mid
            if ts - last_quote_ts[name] < REQUOTE_MS:
                if ts - last_eq >= EQUITY_STRIDE_MS or not path:
                    last_eq = ts
                    path.append(
                        {
                            "ts_ms": ts,
                            "equity_usd": mark_equity(),
                            "cash_usd": float(cash),
                            "fees_paid_usd": float(fees_paid),
                            "portfolio_net_delta": net_delta(),
                            "n_fills": cum_fills,
                        }
                    )
                continue

            n_quote += 1
            now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
            eng.update_vol_from_mids(
                spot=float(last_mid.get(VOL_SPOT_NAME, mid)),
                mids={n: last_mid[n] for n in names},
                now=now,
            )
            net = net_delta()
            # Keep last ~30s of aggressor prints for engine Cartea path.
            cutoff = ts_s - 30.0
            while recent_prints and float(recent_prints[0]["ts"]) < cutoff:
                recent_prints.pop(0)
            intent = eng.compute_quotes(
                metas[name],
                bid=bid,
                ask=ask,
                spot=mid,
                equity_btc=AS_EQUITY,
                position_size=pos[name],
                n_instruments=n_inst,
                portfolio_net_delta_btc=net,
                now=now,
                recent_prints=list(recent_prints) if arm.mo_alpha else None,
            )
            last_quote_ts[name] = ts
            if intent.flatten_required or intent.reason == "max_net_delta":
                n_hard += 1
            if getattr(intent, "xs_reason", ""):
                n_xs += 1
            if any(getattr(x, "reduce_only", False) for x in intent.bids + intent.asks):
                n_ro += 1

            if intent.no_trade or intent.cancel_all or intent.flatten_required:
                q_bids[name] = []
                q_asks[name] = []
            else:
                q_bids[name] = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.bids
                ]
                q_asks[name] = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.asks
                ]

            if ts - last_eq >= EQUITY_STRIDE_MS or not path:
                last_eq = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": mark_equity(),
                        "cash_usd": float(cash),
                        "fees_paid_usd": float(fees_paid),
                        "portfolio_net_delta": net_delta(),
                        "n_fills": cum_fills,
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            if arm.mo_alpha:
                print_seq += 1
                recent_prints.append(
                    {
                        "ts": ts_s,
                        "side": side,
                        "price": px,
                        "trade_id": f"{name}:{ts}:{print_seq}",
                        "weight": 1.0,
                    }
                )
                if mo_tr is not None:
                    mo_tr.push_aggressor(ts_s, side=side)
            slack = _slack_ticks(last_mid[name])
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list = []
                for layer_i, qpx, qamt, ro in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt, ro))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_asks.append((layer_i, qpx, qamt, ro))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    if ro and btc > abs(pos[name]) + 1e-12 and pos[name] > 0:
                        btc = abs(pos[name])
                        fill_usd = btc * qpx
                    fee = fill_usd * maker_rate
                    pos[name] -= btc
                    cash += fill_usd - fee
                    fees_paid += fee
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "sell",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "fee_usd": fee,
                            "layer": int(layer_i),
                            "reduce_only": ro,
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_asks.append((layer_i, qpx, left, ro))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                rem = float(sz)
                new_bids: list = []
                for layer_i, qpx, qamt, ro in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt, ro))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_bids.append((layer_i, qpx, qamt, ro))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    if ro and btc > abs(pos[name]) + 1e-12 and pos[name] < 0:
                        btc = abs(pos[name])
                        fill_usd = btc * qpx
                    fee = fill_usd * maker_rate
                    pos[name] += btc
                    cash -= fill_usd + fee
                    fees_paid += fee
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "buy",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "fee_usd": fee,
                            "layer": int(layer_i),
                            "reduce_only": ro,
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left, ro))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills) if fills else pd.DataFrame()
    summ = {
        "status": "ok",
        "arm": arm.name,
        "notes": arm.notes,
        "n_fills": len(fills),
        "final_pnl_usd": mark_equity(),
        "fees_paid_usd": float(fees_paid),
        "final_net_delta": net_delta(),
        "n_quote_attempts": n_quote,
        "n_hard_fuse": n_hard,
        "hard_fuse_rate": (n_hard / n_quote) if n_quote else 0.0,
        "n_ro_quotes": n_ro,
        "n_xs_reasons": n_xs,
        "fee_floor_bps": fee_floor_bps,
        "ro_fill_frac": (
            float(sum(1 for f in fills if f.get("reduce_only"))) / len(fills)
            if fills
            else 0.0
        ),
    }
    if "equity_usd" in path_df.columns:
        path_df = path_df.assign(pnl_usd=path_df["equity_usd"])
    met = _LS.compute_grid_metrics(path_df, fill_df, books, summ)
    eq = (
        path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(path_df)
        else np.array([])
    )
    met["final_equity_usd"] = float(eq[-1]) if len(eq) else float(summ["final_pnl_usd"])
    if len(eq):
        peak = np.maximum.accumulate(eq)
        met["max_drawdown_usd"] = float(np.max(peak - eq))
    else:
        met["max_drawdown_usd"] = 0.0
    met["max_abs_net_delta"] = (
        float(path_df["portfolio_net_delta"].abs().max()) if len(path_df) else 0.0
    )
    curve = []
    if len(path_df):
        df = path_df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
        if len(df) > 600:
            idx = np.linspace(0, len(df) - 1, 600).astype(int)
            df = df.iloc[idx]
        for r in df.itertuples(index=False):
            curve.append(
                {
                    "ts_ms": int(r.ts_ms),
                    "equity_usd": float(r.equity_usd),
                    "net_delta": float(r.portfolio_net_delta),
                    "n_fills": int(r.n_fills),
                    "fees_paid_usd": float(getattr(r, "fees_paid_usd", 0.0) or 0.0),
                }
            )
    met["equity_curve"] = curve
    met["runtime_s"] = round(time.time() - t0, 2)
    met["params"] = {
        "quote_model": arm.quote_model,
        "gamma": arm.gamma,
        "mo_alpha": arm.mo_alpha,
        "xs_delta": arm.xs_delta,
        "inv_withdraw": arm.inv_withdraw,
        "fee_floor_bps": fee_floor_bps,
        "soft_btc": soft,
        "hard_btc": hard,
    }
    print(
        f"  [{met['runtime_s']:.1f}s] {arm.name}: equity={met['final_equity_usd']:.4f} "
        f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={met['n_fills']} fees={fees_paid:.4f} "
        f"max|net|={met['max_abs_net_delta']:.6g} maxDD={met['max_drawdown_usd']:.4f}"
    )
    return met


def verdict(arm: dict, baseline: dict, cartea: dict) -> tuple[str, str]:
    name = arm["arm"]
    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    base_adj = float(baseline.get("markout_adj_pnl_usd", float("nan")))
    car_adj = float(cartea.get("markout_adj_pnl_usd", float("nan")))
    fills = float(arm.get("n_fills", 0))
    max_net = float(arm.get("max_abs_net_delta", float("nan")))
    car_net = float(cartea.get("max_abs_net_delta", float("nan")))
    fuse = float(arm.get("hard_fuse_rate", 0.0))

    if name == "baseline_as_l3":
        return "REFERENCE", "AS L3 γ=1 research freeze"
    if name == "cartea_fixed":
        if math.isfinite(adj) and adj > base_adj:
            return "PASS", f"adj {adj:.4f} > baseline {base_adj:.4f}"
        return "FAIL", "did not beat baseline adj"
    # xs_delta_hedge
    reasons = []
    if not math.isfinite(adj):
        return "CONDITIONAL", "non-finite adj"
    if adj + 1e-9 < car_adj - 0.5:
        reasons.append(f"adj {adj:.4f} << cartea {car_adj:.4f}")
    if fills < 0.5 * float(cartea.get("n_fills", 1) or 1):
        reasons.append("fills < 0.5× cartea")
    if math.isfinite(max_net) and math.isfinite(car_net) and max_net > car_net * 1.25 + 1e-12:
        reasons.append(f"max|net| {max_net:.6g} > 1.25× cartea")
    if fuse > float(cartea.get("hard_fuse_rate", 0.0)) + 0.05:
        reasons.append("hard fuse rate up")
    if reasons:
        # Still useful if better than baseline on adj + |net|
        if adj > base_adj and (
            not math.isfinite(car_net) or max_net <= car_net * 1.01 + 1e-12
        ):
            return "CONDITIONAL", "; ".join(reasons) + " (beats baseline)"
        return "FAIL", "; ".join(reasons)
    if adj >= car_adj - 1e-9 or (
        adj > base_adj and max_net <= car_net + 1e-12
    ):
        return "PASS", (
            f"adj={adj:.4f} vs cartea={car_adj:.4f}; "
            f"max|net|={max_net:.6g} vs {car_net:.6g}"
        )
    return "CONDITIONAL", f"adj={adj:.4f} cartea={car_adj:.4f}"


def write_md(payload: dict) -> None:
    arms = payload["arms"]
    by = {a["arm"]: a for a in arms}
    lines = [
        "# Cross-sectional delta hedge (Deribit)",
        "",
        f"**Run:** {payload.get('run_ts', '')}",
        "",
        "**LIVE untouched — research/sim + paper dual unit only.**",
        "",
        "## Architecture",
        "",
        "- Portfolio net Δ in BTC across perp + dated futures (`xs_delta_hedge.py`)",
        "- Soft/hard bands + inventory_withdraw adverse-side cancel before hard fuse",
        "- Prefer reduce-only closing-side quotes on names that shrink |net|",
        "- Cartea fixed MO-α overlay (tape prints); paper only",
        "- Quote placement: `join_as` fee-aware BBO join (never fat γ=1 drought; never mid-cut)",
        "- Optional antifarm reverse-fill guard (`antifarm.py`)",
        "",
        "## Sim freeze",
        "",
        f"- Window {payload.get('window_hours')}h holdout frac={payload.get('holdout_frac')}",
        f"- Equity={AS_EQUITY} BTC; fee floor slack ON; maker fees on equity",
        f"- Data: {payload.get('data_note', '')}",
        "",
        "## Verdict table",
        "",
        "| arm | verdict | equity | markout-adj | fills | fees | max\\|net\\| | notes |",
        "|-----|---------|-------:|------------:|------:|-----:|----------:|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | **{a['verdict']}** | {a['final_equity_usd']:.4f} | "
            f"{float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | {a['n_fills']} | "
            f"{float(a.get('fees_paid_usd', 0)):.4f} | {float(a.get('max_abs_net_delta', 0)):.6g} | "
            f"{a.get('verdict_note', a.get('notes', ''))} |"
        )
    xs = by.get("xs_delta_hedge", {})
    car = by.get("cartea_fixed", {})
    lines += [
        "",
        "## Sim verdict vs cartea-only",
        "",
        f"- **XS arm:** `{xs.get('verdict', '?')}` — {xs.get('verdict_note', '')}",
        f"- Cartea adj={float(car.get('markout_adj_pnl_usd', float('nan'))):.4f} "
        f"fills={car.get('n_fills')}; XS adj="
        f"{float(xs.get('markout_adj_pnl_usd', float('nan'))):.4f} fills={xs.get('n_fills')}",
        "",
        "## Paper unit",
        "",
        "- `deribit-mm-paper-xs-delta` — LIVE_ORDERS=0, MO_ALPHA=1, XS_DELTA_HEDGE=1, "
        "INVENTORY_WITHDRAW=1, QUOTE_MODEL=join_as, ANTIFARM=1; mutate gate dry_run",
        "- Dual soak vs existing `deribit-mm-paper-cartea` (do not fight that unit)",
        "",
        "## Key paths",
        "",
        "- `quant/python/strategies/deribit_mm/strategy/xs_delta_hedge.py`",
        "- `quant/python/strategies/deribit_mm/strategy/antifarm.py`",
        "- `quant/python/strategies/deribit_mm/strategy/engine.py` (XS + join BBO wire)",
        "- `deribit/deploy/deribit-mm-paper-xs-delta.service`",
        "- `deribit/research/run_xs_delta_hedge_sim.py`",
        "",
        "## Bake-off pointer",
        "",
        "- Prior winner `cartea_fixed` + PASS `inventory_withdraw`: see `DERIBIT_STRAT_BAKEOFF.md`",
        "- This XS arm composes both with portfolio RO close-side selection",
        "",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    print("=== XS delta hedge sim (LIVE untouched) ===")
    books, trades, dmeta = _LS.load_deribit(WINDOW_HOURS)
    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = datetime.fromtimestamp(int(books_h["ts_ms"].iloc[0]) / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(int(books_h["ts_ms"].iloc[-1]) / 1000, tz=timezone.utc)
    print(
        f"DATA {WINDOW_HOURS}h holdout books={len(books_h)} trades={len(trades_h)} "
        f"{t0} → {t1}"
    )
    results = []
    for arm in ARMS:
        print(f"-- {arm.name}")
        met = run_arm(arm, books_h, trades_h)
        results.append(met)

    by = {r["arm"]: r for r in results}
    baseline = by["baseline_as_l3"]
    cartea = by["cartea_fixed"]
    for r in results:
        v, note = verdict(r, baseline, cartea)
        r["verdict"] = v
        r["verdict_note"] = note

    # Equity chart
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = {
        "baseline_as_l3": "#7f8c8d",
        "cartea_fixed": "#8e44ad",
        "xs_delta_hedge": "#27ae60",
    }
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(xs, ys, label=f"{r['arm']} ({r['verdict']})", color=colors.get(r["arm"]))
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("equity USD (fees on)")
    ax.set_title("XS delta hedge vs cartea_fixed / baseline")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PNG_EQ, dpi=120)
    plt.close(fig)

    payload = {
        "run_ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window_hours": WINDOW_HOURS,
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": (
            f"books={len(books_h)} trades={len(trades_h)} {t0} → {t1}"
        ),
        "arms": [
            {
                k: v
                for k, v in r.items()
                if k not in ("equity_curve", "quote_trace", "fills_sample")
            }
            for r in results
        ],
        "png_equity": str(PNG_EQ),
        "md": str(MD_OUT),
    }
    # attach curves for notebook
    payload["equity_curves"] = {r["arm"]: r.get("equity_curve") for r in results}
    PATH_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_md(payload)
    print(f"Wrote {PATH_OUT}")
    print(f"Wrote {MD_OUT}")
    print(f"Wrote {PNG_EQ}")
    xs = by["xs_delta_hedge"]
    print(
        f"VERDICT xs_delta_hedge={xs['verdict']} "
        f"adj={float(xs.get('markout_adj_pnl_usd', float('nan'))):.4f} "
        f"vs cartea={float(cartea.get('markout_adj_pnl_usd', float('nan'))):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
