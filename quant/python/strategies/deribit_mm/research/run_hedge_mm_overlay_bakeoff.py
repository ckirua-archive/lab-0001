#!/usr/bin/env python3
"""Hedge-MM overlay bake-off on join_as + cartea + xs_delta_hedge (research only).

Arms (same holdout tape, maker fees ON equity):
  - cartea_fixed          — bake-off winner reference
  - xs_delta_hedge        — CONDITIONAL baseline stack
  - xs_skew_damp          — price-reading inventory skew damp
  - xs_impact_beta        — score-driven Kyle β → widen/soften
  - xs_cont_phi           — Cont φ soft size (≠ ρ hard pause)
  - xs_queue_ahead        — whale touch → join next tick

LIVE untouched. No ClickHouse MCP — native ~/.env HTTP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_hedge_mm_overlay_bakeoff.py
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
from deribit_mm.strategy.hedge_mm_overlays import (  # noqa: E402
    ImpactBetaTracker,
    MarkoutReadingTracker,
    OverlayConfig,
    apply_overlay_quotes,
    evaluate_overlays,
)
from deribit_mm.strategy.mo_alpha import MoAlphaConfig, MoAlphaTracker  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

import run_layer_step_binance_mid as _LS  # noqa: E402
import run_mm_papers_steals_sim as _ST  # noqa: E402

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
MARKOUT_RESOLVE_MS = 2_000
CLIP_USD = 10.0

PATH_OUT = REPO / "research" / "hedge_mm_overlay_bakeoff_summary.json"
PNG_EQ = REPO / "research" / "hedge_mm_overlay_bakeoff_equity.png"
MD_OUT = REPO / "research" / "HEDGE_MM_OVERLAY_BAKEOFF.md"
NB_OUT = REPO / "notebooks" / "hedge_mm_overlay_bakeoff.ipynb"


@dataclass
class Arm:
    name: str
    quote_model: str
    gamma: float
    mo_alpha: bool = False
    xs_delta: bool = False
    inv_withdraw: bool = False
    overlay: OverlayConfig | None = None
    notes: str = ""


def _xs_base(**overlay_kwargs) -> OverlayConfig:
    return OverlayConfig(
        skew_damp=False,
        impact_beta=False,
        cont_phi=False,
        queue_ahead=False,
        **overlay_kwargs,
    )


ARMS = [
    Arm(
        "cartea_fixed",
        "as",
        AS_GAMMA_FAT,
        mo_alpha=True,
        notes="Bake-off winner reference: AS L3 + fixed Cartea MO-α",
    ),
    Arm(
        "xs_delta_hedge",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        notes="Stack baseline: join_as + cartea + XS + inv_withdraw",
    ),
    Arm(
        "xs_skew_damp",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        overlay=OverlayConfig(skew_damp=True),
        notes="XS stack + price-reading skew damp on inventory-adding side",
    ),
    Arm(
        "xs_impact_beta",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        overlay=OverlayConfig(impact_beta=True),
        notes="XS stack + score-driven impact β widen/soften",
    ),
    Arm(
        "xs_cont_phi",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        overlay=OverlayConfig(cont_phi=True),
        notes="XS stack + Cont φ soft size (not ρ hard pause)",
    ),
    Arm(
        "xs_queue_ahead",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        overlay=OverlayConfig(queue_ahead=True),
        notes="XS stack + queue-ahead join-next on whale touch",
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
    # Overlays applied in-sim (not engine env) — clear masters.
    for k in (
        "DERIBIT_MM_SKEW_DAMP",
        "DERIBIT_MM_IMPACT_BETA",
        "DERIBIT_MM_CONT_PHI",
        "DERIBIT_MM_QUEUE_AHEAD",
    ):
        os.environ[k] = "0"


def _build_events(books: pd.DataFrame, trades: pd.DataFrame) -> list:
    has_sz = "bid_size" in books.columns and "ask_size" in books.columns
    events: list = []
    for r in books.itertuples(index=False):
        bid_sz = float(getattr(r, "bid_size", 0.0) or 0.0) if has_sz else 0.0
        ask_sz = float(getattr(r, "ask_size", 0.0) or 0.0) if has_sz else 0.0
        events.append(
            (
                int(r.ts_ms),
                0,
                str(r.instrument),
                float(r.bid),
                float(r.ask),
                float(r.mid),
                bid_sz,
                ask_sz,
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
    ov_cfg = arm.overlay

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
    last_bbo = {n: (0.0, 0.0, 0.0, 0.0) for n in names}
    fills: list[dict] = []
    path: list[dict] = []
    n_quote = 0
    n_hard = 0
    n_ro = 0
    n_ov = 0
    cum_fills = 0
    last_eq = -(10**18)

    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if arm.mo_alpha
        else None
    )
    recent_prints: list[dict] = []
    print_seq = 0
    reading_tr = (
        MarkoutReadingTracker(halflife_s=ov_cfg.reading_halflife_s)
        if ov_cfg and ov_cfg.skew_damp
        else None
    )
    beta_tr = (
        ImpactBetaTracker(kappa=ov_cfg.beta_kappa)
        if ov_cfg and ov_cfg.impact_beta
        else None
    )
    pending_mo: list[dict] = []

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    def resolve_pending(ts: int) -> None:
        if reading_tr is None:
            return
        keep: list[dict] = []
        for p in pending_mo:
            if ts < int(p["resolve_ms"]):
                keep.append(p)
                continue
            mid_now = last_mid.get(p["instrument"], p["mid0"])
            if p["side"] == "buy":
                mo = (mid_now - p["price"]) * p["size_btc"]
            else:
                mo = (p["price"] - mid_now) * p["size_btc"]
            reading_tr.push_fill_markout(ts / 1000.0, mo)
        pending_mo[:] = keep

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0
        resolve_pending(ts)

        if kind == 0:
            bid, ask, mid, bid_sz, ask_sz = ev[3], ev[4], ev[5], ev[6], ev[7]
            last_mid[name] = mid
            last_bbo[name] = (bid, ask, bid_sz, ask_sz)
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
            if any(getattr(x, "reduce_only", False) for x in intent.bids + intent.asks):
                n_ro += 1

            if intent.no_trade or intent.cancel_all or intent.flatten_required:
                q_bids[name] = []
                q_asks[name] = []
            else:
                qb = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.bids
                ]
                qa = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.asks
                ]
                if ov_cfg is not None and ov_cfg.any_enabled:
                    dec = evaluate_overlays(
                        config=ov_cfg,
                        reading=reading_tr.reading if reading_tr else 0.0,
                        beta=beta_tr.beta if beta_tr else 0.0,
                        bid_sz=bid_sz,
                        ask_sz=ask_sz,
                        clip_usd=CLIP_USD,
                        local_btc=pos[name],
                        net_delta=net,
                    )
                    if dec.reason != "ok":
                        n_ov += 1
                    qb, qa = apply_overlay_quotes(
                        qb,
                        qa,
                        decision=dec,
                        mid=mid,
                        tick=TICK_SIZE,
                        best_bid=bid,
                        best_ask=ask,
                    )
                q_bids[name] = qb
                q_asks[name] = qa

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
            if beta_tr is not None:
                beta_tr.on_print(last_mid[name], side)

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
                    if reading_tr is not None:
                        pending_mo.append(
                            {
                                "resolve_ms": ts + MARKOUT_RESOLVE_MS,
                                "instrument": name,
                                "side": "sell",
                                "price": qpx,
                                "size_btc": btc,
                                "mid0": last_mid[name],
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
                    if reading_tr is not None:
                        pending_mo.append(
                            {
                                "resolve_ms": ts + MARKOUT_RESOLVE_MS,
                                "instrument": name,
                                "side": "buy",
                                "price": qpx,
                                "size_btc": btc,
                                "mid0": last_mid[name],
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
        "n_overlay_active": n_ov,
        "fee_floor_bps": fee_floor_bps,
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
        "overlay": (
            {
                "skew_damp": ov_cfg.skew_damp,
                "impact_beta": ov_cfg.impact_beta,
                "cont_phi": ov_cfg.cont_phi,
                "queue_ahead": ov_cfg.queue_ahead,
            }
            if ov_cfg
            else None
        ),
        "fee_floor_bps": fee_floor_bps,
    }
    print(
        f"  [{met['runtime_s']:.1f}s] {arm.name}: equity={met['final_equity_usd']:.4f} "
        f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={met['n_fills']} fees={fees_paid:.4f} "
        f"max|net|={met['max_abs_net_delta']:.6g} maxDD={met['max_drawdown_usd']:.4f} "
        f"ov={n_ov}"
    )
    return met


def verdict(arm: dict, xs_base: dict, cartea: dict) -> tuple[str, str]:
    name = arm["arm"]
    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    xs_adj = float(xs_base.get("markout_adj_pnl_usd", float("nan")))
    car_adj = float(cartea.get("markout_adj_pnl_usd", float("nan")))
    fills = float(arm.get("n_fills", 0))
    xs_fills = float(xs_base.get("n_fills", 1) or 1)
    max_net = float(arm.get("max_abs_net_delta", float("nan")))
    xs_net = float(xs_base.get("max_abs_net_delta", float("nan")))
    fuse = float(arm.get("hard_fuse_rate", 0.0))
    xs_fuse = float(xs_base.get("hard_fuse_rate", 0.0))

    if name == "cartea_fixed":
        return "REFERENCE", "cartea bake-off winner"
    if name == "xs_delta_hedge":
        if adj + 1e-9 < car_adj - 0.5:
            return "CONDITIONAL", f"adj {adj:.4f} << cartea {car_adj:.4f}"
        return "REFERENCE", "XS stack baseline for overlays"

    reasons: list[str] = []
    if not math.isfinite(adj):
        return "FAIL", "non-finite adj"
    if fills < 0.7 * xs_fills:
        reasons.append(f"fills {fills:.0f} < 0.7× xs {xs_fills:.0f}")
    if math.isfinite(max_net) and math.isfinite(xs_net) and max_net > xs_net * 1.25 + 1e-12:
        reasons.append(f"max|net| {max_net:.6g} > 1.25× xs")
    if fuse > xs_fuse + 0.05:
        reasons.append("hard fuse up")
    # Primary gate: beat XS twin on markout-adj
    if not math.isfinite(xs_adj) or adj + 1e-9 < xs_adj:
        reasons.append(f"adj {adj:.4f} ≤ xs {xs_adj:.4f}")
        if reasons:
            # Still useful if beats cartea and keeps inventory
            if adj > car_adj and (
                not math.isfinite(xs_net) or max_net <= xs_net * 1.1 + 1e-12
            ):
                return "CONDITIONAL", "; ".join(reasons) + " (beats cartea)"
            return "FAIL", "; ".join(reasons)
    if reasons:
        return "CONDITIONAL", "; ".join(reasons)
    # Clear PASS: adj ≥ xs and ≥ cartea − small slack, fills OK, inv OK
    if adj >= car_adj - 0.05 or adj >= xs_adj + 0.05:
        return "PASS", (
            f"adj={adj:.4f} > xs={xs_adj:.4f}; cartea={car_adj:.4f}; "
            f"fills={fills:.0f}; max|net|={max_net:.6g}"
        )
    return "CONDITIONAL", f"adj={adj:.4f} xs={xs_adj:.4f} cartea={car_adj:.4f}"


def write_md(payload: dict) -> None:
    arms = payload["arms"]
    by = {a["arm"]: a for a in arms}
    lines = [
        "# Hedge-MM overlay bake-off (Deribit)",
        "",
        f"**Run:** {payload.get('run_ts', '')}",
        "",
        "**LIVE untouched — research/sim only.** Paper promote only on clear PASS.",
        "",
        "## Stack",
        "",
        "Overlays on `join_as` + `cartea_fixed` MO-α + `xs_delta_hedge` + `inventory_withdraw`.",
        "Fee-ON equity + markout-adj; same holdout as prior bake-offs.",
        "",
        "## Literature shortlist (Phase A → simmed)",
        "",
        "| rank | idea | source | mechanism |",
        "|-----:|------|--------|-----------|",
        "| 1 | skew_damp | mega-papers `adverse-selection-price-reading-2508.20225` | damp inv-adding size when adverse markout EWMA high |",
        "| 2 | impact_beta | mega-papers `27-time-varying-trade-information-content` | Kyle β spike → widen + soften |",
        "| 3 | cont_phi | mega-papers `17-short-term-price-prediction-order-events` | φ soft size (≠ ρ pause FAIL) |",
        "| 4 | queue_ahead | mega-papers `14-fill-probabilities-lob` + `QUOTE_PLACEMENT_OB` §D | whale touch → join next |",
        "",
        "## Data",
        "",
        f"- {payload.get('data', {})}",
        f"- Holdout books={payload.get('holdout_books')} trades={payload.get('holdout_trades')}",
        f"- Size coverage={payload.get('size_coverage')}",
        "",
        "## Freeze",
        "",
        f"- Equity={AS_EQUITY}, join γ={AS_GAMMA_JOIN}, cartea γ={AS_GAMMA_FAT}, "
        f"κ={AS_KAPPA}, T=7d, fee floor slack ON, maker fees ON",
        "",
        "## Verdict table (holdout)",
        "",
        "| arm | verdict | equity | markout-adj | fills | fees | max\\|net\\| | maxDD | notes |",
        "|-----|---------|-------:|------------:|------:|-----:|----------:|------:|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | **{a['verdict']}** | {a['final_equity_usd']:.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | {a['n_fills']} | "
            f"{a.get('fees_paid_usd', 0):.4f} | {a['max_abs_net_delta']:.6g} | "
            f"{a.get('max_drawdown_usd', 0):.4f} | {a.get('verdict_notes', '')} |"
        )
    xs = by.get("xs_delta_hedge", {})
    car = by.get("cartea_fixed", {})
    lines += [
        "",
        "## Promote rules",
        "",
        "- **PASS** → propose paper unit flags only (no LIVE). Dual soak vs `paper-xs-delta`.",
        "- **CONDITIONAL** → keep research; do not start new paper unit.",
        "- **FAIL** → park; do not reopen without new evidence.",
        "",
        "### Baselines this run",
        "",
        f"- cartea_fixed adj={car.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={car.get('n_fills')}",
        f"- xs_delta_hedge adj={xs.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={xs.get('n_fills')} max|net|={xs.get('max_abs_net_delta', float('nan')):.6g}",
        "",
        "## Paper flags (only if PASS)",
        "",
        "```",
        "DERIBIT_MM_QUOTE_MODEL=join_as",
        "DERIBIT_MM_MO_ALPHA=1",
        "DERIBIT_MM_XS_DELTA_HEDGE=1",
        "DERIBIT_MM_INVENTORY_WITHDRAW=1",
        "# plus one overlay master from PASS arm:",
        "DERIBIT_MM_SKEW_DAMP=1   # or IMPACT_BETA / CONT_PHI / QUEUE_AHEAD",
        "```",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.name}`",
        f"- Equity PNG: `{PNG_EQ.name}`",
        f"- Notebook: `notebooks/{NB_OUT.name}`",
        f"- Module: `quant/.../deribit_mm/strategy/hedge_mm_overlays.py`",
        f"- Runner: `research/run_hedge_mm_overlay_bakeoff.py`",
        "",
        "## Honesty",
        "",
        "- Overlays applied post-`compute_quotes` in sim (engine masters remain default off).",
        "- Queue slack is research participation proxy, not LIVE routing.",
        "- Do not reopen ρ hard-pause / RV widen / tox_ofi hard / stink from vibes.",
        "",
    ]
    promote = [a for a in arms if a.get("verdict") == "PASS"]
    if promote:
        lines += [
            "## Clear PASS — paper next",
            "",
        ]
        for a in promote:
            lines.append(
                f"- `{a['arm']}`: {a.get('verdict_notes', '')} "
                f"(adj={a.get('markout_adj_pnl_usd'):.4f})"
            )
        lines.append("")
    else:
        lines += [
            "## No clear PASS",
            "",
            "Keep soaking `paper-cartea` + `paper-xs-delta`. Do not start overlay paper units.",
            "",
        ]
    MD_OUT.write_text("\n".join(lines) + "\n")


def write_notebook(payload: dict) -> None:
    arms = payload["arms"]
    rows = "\n".join(
        f"| `{a['arm']}` | **{a['verdict']}** | {a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
        f"{a['n_fills']} | {a['max_abs_net_delta']:.6g} |"
        for a in arms
    )
    md = f"""# Hedge-MM overlay bake-off

**Run:** {payload.get('run_ts', '')}

LIVE untouched. Overlays on join_as + cartea + xs_delta_hedge.

| arm | verdict | markout-adj | fills | max\\|net\\| |
|-----|---------|------------:|------:|----------:|
{rows}

See `research/HEDGE_MM_OVERLAY_BAKEOFF.md`.
"""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)},
            {
                "cell_type": "code",
                "metadata": {},
                "outputs": [],
                "execution_count": None,
                "source": [
                    "import json\n",
                    "from pathlib import Path\n",
                    "p = Path('/home/dev/dev/lab/quant/python/strategies/deribit_mm/research/hedge_mm_overlay_bakeoff_summary.json')\n",
                    "d = json.loads(p.read_text())\n",
                    "for a in d['arms']:\n",
                    "    print(a['arm'], a['verdict'], a.get('markout_adj_pnl_usd'), a['n_fills'])\n",
                ],
            },
        ],
    }
    NB_OUT.write_text(json.dumps(nb, indent=1) + "\n")


def main() -> int:
    print("=== Hedge-MM overlay bake-off (LIVE untouched) ===")
    print("loading deribit with BBO sizes…")
    books, trades, dmeta = _ST.load_deribit_with_sizes(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta.get('source', 'deribit_btc')} books={len(books):,} "
        f"trades={len(trades):,} window {t0} → {t1}"
    )
    size_cov = float(dmeta.get("size_coverage", float("nan")))
    if not math.isfinite(size_cov):
        n_sz = int(((books.get("bid_size", 0) > 0) | (books.get("ask_size", 0) > 0)).sum())
        size_cov = n_sz / max(len(books), 1)

    _, _, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,} size_cov={size_cov:.1%}")

    results: list[dict] = []
    for arm in ARMS:
        print(f"\n--- {arm.name} ---")
        results.append(run_arm(arm, b_hold, t_hold))

    by = {r["arm"]: r for r in results}
    cartea = by["cartea_fixed"]
    xs = by["xs_delta_hedge"]
    for r in results:
        v, note = verdict(r, xs, cartea)
        r["verdict"] = v
        r["verdict_notes"] = note

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "data": dmeta,
        "holdout_books": len(b_hold),
        "holdout_trades": len(t_hold),
        "size_coverage": f"{size_cov:.1%}",
        "window": f"{t0} → {t1}",
        "arms": results,
    }
    # Drop bulky curves from printed summary but keep in JSON
    PATH_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs_t = [c["ts_ms"] for c in curve]
        ys = [c["equity_usd"] for c in curve]
        t0m = xs_t[0]
        ax.plot([(t - t0m) / 3600000 for t in xs_t], ys, label=f"{r['arm']} ({r['verdict']})")
    ax.set_xlabel("holdout hours")
    ax.set_ylabel("equity USD (fees ON)")
    ax.set_title("Hedge-MM overlay bake-off")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PNG_EQ, dpi=120)
    plt.close(fig)

    write_md(payload)
    write_notebook(payload)
    print(f"\nWrote {PATH_OUT}")
    print(f"Wrote {PNG_EQ}")
    print(f"Wrote {MD_OUT}")
    print(f"Wrote {NB_OUT}")
    print("\n=== VERDICTS ===")
    for r in results:
        print(
            f"  {r['arm']:16s} {r['verdict']:12s} "
            f"adj={r.get('markout_adj_pnl_usd', float('nan')):.4f} "
            f"fills={r['n_fills']} — {r.get('verdict_notes', '')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
