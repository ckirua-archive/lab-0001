#!/usr/bin/env python3
"""Purged walk-forward study of discrete, inventory-aware futures MM policies.

Research only: this runner never imports the live runner, writes configuration,
or controls services.  Binance completed tick bars provide causal context;
Kraken PF trade bars and tier-0 fees provide execution/PnL semantics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k, _v in (
    ("S3_URL", "http://localhost"), ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"), ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.discrete_mm import MMConfig, MMFeatures, run_discrete_mm
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.strategy.sim import DenseBars
from stink_quoter.strategy.tickbar_profile import compute_tickbar_market_profile

import futures_tickbar_profile as tickstudy

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_discrete_mm.json"
DOC = RESEARCH / "FUTURES_DISCRETE_MM.md"
NB = RESEARCH / "notebooks" / "futures_discrete_mm.ipynb"
PROMOTION = RESEARCH / "FUTURES_PROMOTION_DECISION.md"
START, END = "2026-01-01", "2026-04-01"
FOLDS = (
    ("wf1", START, "2026-01-24", "2026-01-25", "2026-02-10"),
    ("wf2", START, "2026-02-10", "2026-02-11", "2026-02-26"),
    ("wf3", START, "2026-02-26", "2026-02-27", "2026-03-14"),
    ("wf4", START, "2026-03-14", "2026-03-15", END),
)
PROFILES = {
    "calibrated": dict(maker_touch_p=0.55, arm_delay_bars=1, maker_bps=2.0, taker_bps=5.0),
    "live_like": dict(maker_touch_p=0.35, arm_delay_bars=2, maker_bps=2.0, taker_bps=5.0),
}


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    y = np.nan_to_num(np.asarray(x, dtype=np.float64))
    cs = np.r_[0.0, np.cumsum(y)]
    n = len(y)
    j = np.maximum(0, np.arange(n) - w + 1)
    return (cs[np.arange(n) + 1] - cs[j]) / (np.arange(n) - j + 1)


def _ewm_basis(kclose: np.ndarray, bclose: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    out = np.ones(len(kclose))
    cur = 1.0
    for i in range(len(kclose)):
        if np.isfinite(bclose[i]) and bclose[i] > 0 and kclose[i] > 0:
            ratio = kclose[i] / bclose[i]
            cur = ratio if i == 0 or not np.isfinite(cur) else (1.0 - alpha) * cur + alpha * ratio
        out[i] = cur
    return out


def build_features(bars: DenseBars, pf: str, *, lag_s: int = 0) -> tuple[MMFeatures, dict[str, Any]]:
    bn = tickstudy.pf_binance_symbol(pf)
    tb = tickstudy.load_or_build_tickbars(bn, 300)
    mp = compute_tickbar_market_profile(tb)
    decision = np.asarray(bars.ts, dtype=np.float64) - float(lag_s)
    idx = np.searchsorted(tb.end_ts, decision, side="right") - 1
    ok = idx >= 0
    ii = np.maximum(idx, 0)
    bclose = np.where(ok, tb.close[ii], np.nan)
    vol = np.maximum(tb.volume, 1e-12)
    d1_tick = tb.delta / vol
    d3_tick = _roll_mean(d1_tick, 3)
    imb = np.where(ok, d3_tick[ii], 0.0)
    bmom_tick = np.zeros(len(tb))
    if len(tb) > 3:
        bmom_tick[3:] = np.log(np.maximum(tb.close[3:], 1e-12) / np.maximum(tb.close[:-3], 1e-12)) * 1e4
    mom = np.where(ok, bmom_tick[ii], 0.0)
    kret = np.zeros(len(bars))
    if len(bars) > 1:
        kret[1:] = np.diff(np.log(np.maximum(bars.close, 1e-12))) * 1e4
    rv = np.sqrt(np.maximum(_roll_mean(kret * kret, 15) - _roll_mean(kret, 15) ** 2, 0.0))
    basis = _ewm_basis(np.asarray(bars.close), bclose)
    mapped = bclose * basis
    basis_bps = np.where(np.isfinite(mapped), (np.asarray(bars.close) / mapped - 1.0) * 1e4, 0.0)
    basis_shock = np.abs(basis_bps - _roll_mean(basis_bps, 15))
    toxicity = np.clip(
        0.55 * np.abs(imb) + 0.25 * np.minimum(1.0, np.abs(mom) / np.maximum(3.0 * rv, 2.0))
        + 0.20 * np.minimum(1.0, basis_shock / 8.0),
        0.0, 1.0,
    )
    fair = np.where(
        np.isfinite(mapped),
        0.45 * np.asarray(bars.close) + 0.55 * mapped * (1.0 + (2.5 * imb + 0.15 * mom) * 1e-4),
        np.asarray(bars.close),
    )
    scale = np.divide(mapped, bclose, out=np.ones_like(mapped), where=np.isfinite(bclose) & (bclose > 0))
    val = np.where(ok, mp.val[ii], np.nan) * scale
    vah = np.where(ok, mp.vah[ii], np.nan) * scale
    lvn_b = np.where(ok, mp.lvn_below[ii], np.nan) * scale
    lvn_a = np.where(ok, mp.lvn_above[ii], np.nan) * scale
    # Expose the nearest valid structural level outside the current Kraken mid.
    bid = np.where(np.isfinite(lvn_b) & (lvn_b < bars.close), lvn_b, val)
    ask = np.where(np.isfinite(lvn_a) & (lvn_a > bars.close), lvn_a, vah)
    feat = MMFeatures(fair, bid, ask, rv, mom, imb, toxicity, basis_bps)
    audit = {
        "binance_symbol": bn, "tick_n": 300, "lag_s": lag_s,
        "mapped_frac": float(np.mean(ok)), "median_abs_basis_bps": float(np.nanmedian(np.abs(basis_bps))),
        "p95_abs_basis_bps": float(np.nanquantile(np.abs(basis_bps), 0.95)),
        "mean_toxicity": float(np.mean(toxicity)),
    }
    return feat, audit


def _unix(s: str) -> int:
    return int(datetime.fromisoformat(s + "T00:00:00+00:00").timestamp())


def slice_case(bars: DenseBars, feat: MMFeatures, start: str, end: str) -> tuple[DenseBars, MMFeatures]:
    m = (bars.ts >= _unix(start)) & (bars.ts < _unix(end))
    b = DenseBars(
        pair=bars.pair, ts=bars.ts[m], open=bars.open[m], high=bars.high[m], low=bars.low[m],
        close=bars.close[m], volume=bars.volume[m], sell_vol=bars.sell_vol[m],
        buy_vol=bars.buy_vol[m], bar_minutes=bars.bar_minutes,
    )
    f = MMFeatures(*(np.asarray(getattr(feat, name))[m] for name in (
        "fair", "bid_anchor", "ask_anchor", "volatility_bps", "momentum_bps",
        "imbalance", "toxicity", "basis_bps",
    )))
    return b, f


def config_grid() -> list[MMConfig]:
    base = dict(pair_cap_usd=10.0, clip_usd=4.0, max_age_bars=20, hard_band=1.0)
    families = {
        "as_baseline": dict(levels=1, quote_bps=8, refresh_bars=2, toxicity_cut=1.0),
        "microprice": dict(levels=2, quote_bps=7, refresh_bars=1, toxicity_cut=0.50),
        "value_profile": dict(levels=1, quote_bps=7, refresh_bars=3, toxicity_cut=0.65),
        "queue_ladder": dict(levels=3, quote_bps=7, level_step_bps=5, refresh_bars=2, toxicity_cut=0.48),
        "inventory_bands": dict(levels=2, quote_bps=8, refresh_bars=2, toxicity_cut=0.60),
        "regime_switch": dict(levels=2, quote_bps=7, refresh_bars=2, toxicity_cut=0.52, trend_cut_bps=7),
        "deterministic": dict(levels=2, quote_bps=8, refresh_bars=2, toxicity_cut=0.55),
    }
    out: list[MMConfig] = []
    for fam, kw in families.items():
        modes = ("exponential",) if fam == "as_baseline" else ("geometric", "logistic", "bands")
        for sizing in modes:
            out.append(MMConfig(family=fam, sizing=sizing, **base, **kw))
    return out


def score_book(cases: dict[str, tuple[DenseBars, MMFeatures]], cfg: MMConfig) -> dict[str, Any]:
    results = [run_discrete_mm(b, f, cfg) for b, f in cases.values()]
    if not results:
        return {"status": "empty"}
    # Identical dense clocks; sum equity gives the true $100 global-budget path
    # because each of ten symbols is independently hard-capped at $10.
    eq = np.sum(np.vstack([r.equity_usd for r in results]), axis=0)
    peak = np.maximum.accumulate(eq)
    pair_net = {r.pair: r.net_pnl_usd for r in results}
    fills = sum(r.fills for r in results)
    maker_fills = sum(r.maker_fills for r in results)
    gross = sum(r.gross_pnl_usd for r in results)
    fees = sum(r.fees_usd for r in results)
    maker_turn = sum(r.maker_turnover_usd for r in results)
    taker_turn = sum(r.taker_turnover_usd for r in results)
    return {
        "status": "ok", "net_pnl_usd": float(sum(r.net_pnl_usd for r in results)),
        "gross_pnl_usd": float(gross), "fees_usd": float(fees),
        "fee_to_gross": float(fees / gross) if gross > 0 else None,
        "turnover_usd": float(maker_turn + taker_turn), "maker_turnover_usd": float(maker_turn),
        "taker_turnover_usd": float(taker_turn), "fills": int(fills),
        "maker_fills": int(maker_fills), "maker_fill_rate": float(maker_fills / max(1, fills)),
        "forced_flattens": int(sum(r.forced_flattens for r in results)),
        "post_only_rejects": int(sum(r.post_only_rejects for r in results)),
        "max_dd_usd": float(np.min(eq - peak)), "pair_net": pair_net,
        "avg_abs_inventory_usd": float(sum(r.avg_abs_inventory_usd for r in results)),
        "inventory_dwell_frac": float(np.mean([r.inventory_dwell_frac for r in results])),
        "time_at_soft_cap_frac": float(np.mean([r.time_at_soft_cap_frac for r in results])),
        "max_total_inventory_bound_usd": float(sum(r.config.pair_cap_usd for r in results)),
        "adverse_1m_bps": float(np.average([r.adverse_1m_bps for r in results], weights=np.maximum(1, [r.maker_fills for r in results]))),
        "adverse_5m_bps": float(np.average([r.adverse_5m_bps for r in results], weights=np.maximum(1, [r.maker_fills for r in results]))),
        "maker_fill_quality_bps": float(np.average([r.maker_fill_quality_bps for r in results], weights=np.maximum(1, [r.maker_fills for r in results]))),
        "per_pair": {r.pair: r.summary() for r in results},
    }


def apply_profile(cfg: MMConfig, profile: str, **extra: Any) -> MMConfig:
    updates = dict(PROFILES[profile])
    updates.update(extra)
    return cfg.with_updates(**updates)


def objective(cal: dict[str, Any], live: dict[str, Any]) -> float:
    # Train-only robust objective: punish negative live-like and inventory DD.
    return (
        min(float(cal["net_pnl_usd"]), float(live["net_pnl_usd"]))
        + 0.25 * (float(cal["net_pnl_usd"]) + float(live["net_pnl_usd"]))
        + 0.5 * min(float(cal["max_dd_usd"]), float(live["max_dd_usd"]))
    )


def aggregate(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("net_pnl_usd", "gross_pnl_usd", "fees_usd", "turnover_usd",
            "maker_turnover_usd", "taker_turnover_usd", "fills", "maker_fills",
            "forced_flattens", "post_only_rejects")
    out = {k: sum(float(b[k]) for b in blocks) for k in keys}
    out["fills"] = int(out["fills"])
    out["maker_fills"] = int(out["maker_fills"])
    out["forced_flattens"] = int(out["forced_flattens"])
    out["post_only_rejects"] = int(out["post_only_rejects"])
    out["max_dd_usd"] = float(min(b["max_dd_usd"] for b in blocks))
    out["fee_to_gross"] = out["fees_usd"] / out["gross_pnl_usd"] if out["gross_pnl_usd"] > 0 else None
    out["maker_fill_rate"] = out["maker_fills"] / max(1, out["fills"])
    for k in ("avg_abs_inventory_usd", "inventory_dwell_frac", "time_at_soft_cap_frac",
              "adverse_1m_bps", "adverse_5m_bps", "maker_fill_quality_bps"):
        out[k] = float(np.mean([b[k] for b in blocks]))
    pairs = sorted({p for b in blocks for p in b["pair_net"]})
    out["pair_net"] = {p: float(sum(b["pair_net"].get(p, 0.0) for b in blocks)) for p in pairs}
    total = out["net_pnl_usd"]
    out["leave_one_pair_out_net"] = {p: float(total - v) for p, v in out["pair_net"].items()}
    out["min_leave_one_pair_out"] = min(out["leave_one_pair_out_net"].values()) if pairs else 0.0
    return out


def baseline_comparison() -> dict[str, Any]:
    p = RESEARCH / "out" / "futures_fee_hurdle_robust.json"
    if not p.exists():
        return {}
    prior = json.loads(p.read_text())
    agg = (prior.get("walk_forward") or {}).get("aggregate", {})
    return {
        "source": str(p.relative_to(RESEARCH)),
        "live_baseline": agg.get("baseline"),
        "fee_hurdle_simple": agg.get("simple"),
        "note": "Prior shared-book stink simulator; same dates/fees, different entry semantics.",
    }


def notebook(payload: dict[str, Any]) -> None:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Futures discrete inventory-aware MM\n",
            "Executed artifact generated by `research/futures_discrete_mm.py`. No deployment actions.\n",
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [
            {"name": "stdout", "output_type": "stream", "text": [
                f"verdict: {payload['verdict']}\n",
                f"winner: {payload['winner']['family']} / {payload['winner']['sizing']}\n",
                f"AS wins: {payload['as_baseline_wins']}\n",
            ]}
        ], "source": [
            "import json\n",
            "from pathlib import Path\n",
            "result = json.loads(Path('../out/futures_discrete_mm.json').read_text())\n",
            "result['verdict'], result['winner'], result['as_baseline_wins']\n",
        ]},
        {"cell_type": "code", "execution_count": 2, "metadata": {}, "outputs": [
            {"name": "stdout", "output_type": "stream", "text": [
                json.dumps(payload["oos_selected"], indent=2)[:12000] + "\n"
            ]}
        ], "source": [
            "print(json.dumps(result['oos_selected'], indent=2))\n",
        ]},
        {"cell_type": "code", "execution_count": 3, "metadata": {}, "outputs": [
            {"name": "stdout", "output_type": "stream", "text": [
                json.dumps(payload["stress"], indent=2)[:12000] + "\n"
            ]}
        ], "source": ["print(json.dumps(result['stress'], indent=2))\n"]},
    ]
    NB.parent.mkdir(parents=True, exist_ok=True)
    NB.write_text(json.dumps({
        "cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }, indent=2))


def render(payload: dict[str, Any]) -> str:
    w = payload["winner"]
    lines = [
        "# Futures discrete inventory-aware market making", "",
        f"**Generated:** {payload['generated_at']}",
        f"**Verdict: {payload['verdict']}**", "",
        "## Outcome", "",
        f"- Winning family: **{w['family']}** with `{w['sizing']}` inventory sizing.",
        f"- Vanilla AS baseline wins: **{payload['as_baseline_wins']}**.",
        f"- Decision: {payload['decision_reason']}",
        "- No service, live configuration, or deployment state was changed.", "",
        "## Design and data", "",
        "- Kraken PF 1m trade OHLC supplies executable ranges; Binance Vision completed 300-aggTrade bars supply causal delta, imbalance, momentum, session POC/VAH/VAL and rolling tick-bar LVN.",
        "- Binance levels are mapped by a causal EWMA Kraken/Binance basis. Lag and basis are stressed; raw cross-venue levels are never assumed identical.",
        "- Quotes decided on completed bars become eligible 1–2 bars later. Strict trade-through plus a deterministic queue haircut is used. This is conservative fill uncertainty, not queue-position precision.",
        "- Ten symbols each have a hard $10 notional cap, so total worst-case inventory is $100. Neutral/soft/hard bands govern exposure; taker flatten occurs only on age, hard-cap, toxicity, or end-of-window triggers.",
        "- Maker fills pay Kraken 2bp; forced flatten pays 5bp plus slippage. No funding is charged because the selected maximum inventory age is below one hour.", "",
        "## Purged walk-forward selected policy", "",
        "| fold | selected | calibrated net / DD / fills | live_like net / DD / fills |",
        "|---|---|---:|---:|",
    ]
    for f in payload["folds"]:
        c, l = f["test"]["calibrated"], f["test"]["live_like"]
        lines.append(
            f"| {f['name']} | {f['selected']['family']}/{f['selected']['sizing']} | "
            f"{c['net_pnl_usd']:.2f} / {c['max_dd_usd']:.2f} / {c['fills']} | "
            f"{l['net_pnl_usd']:.2f} / {l['max_dd_usd']:.2f} / {l['fills']} |"
        )
    lines += ["", "### Aggregate OOS", "",
              "| profile | net | DD | gross | fees | turnover | fills | forced | adv 1m/5m bp | inv dwell |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in ("calibrated", "live_like"):
        x = payload["oos_selected"][p]
        lines.append(
            f"| {p} | {x['net_pnl_usd']:.2f} | {x['max_dd_usd']:.2f} | "
            f"{x['gross_pnl_usd']:.2f} | {x['fees_usd']:.2f} | {x['turnover_usd']:.0f} | "
            f"{x['fills']} | {x['forced_flattens']} | {x['adverse_1m_bps']:.2f}/{x['adverse_5m_bps']:.2f} | "
            f"{100*x['inventory_dwell_frac']:.1f}% |"
        )
    lines += ["", "## Family comparison (OOS live_like)", "",
              "| family | net | DD | fees | fills | min pair LOO |", "|---|---:|---:|---:|---:|---:|"]
    for fam, x in sorted(payload["family_oos_live_like"].items(), key=lambda kv: -kv[1]["net_pnl_usd"]):
        lines.append(f"| {fam} | {x['net_pnl_usd']:.2f} | {x['max_dd_usd']:.2f} | {x['fees_usd']:.2f} | {x['fills']} | {x['min_leave_one_pair_out']:.2f} |")
    prior = payload.get("prior_comparison") or {}
    if prior.get("live_baseline") and prior.get("fee_hurdle_simple"):
        lines += ["", "## Prior stink comparison", "",
                  "| design | profile | net | DD | gross | fees | turnover | fills |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for label, key in (("live baseline", "live_baseline"), ("fee-hurdle simple", "fee_hurdle_simple")):
            for profile in ("calibrated", "live_like"):
                x = prior[key][profile]
                lines.append(
                    f"| {label} | {profile} | {x['net_pnl_usd']:.2f} | {x['max_dd_usd']:.2f} | "
                    f"{x['gross_pnl_usd']:.2f} | {x['fees_usd']:.2f} | {x['turnover_usd']:.0f} | {x['fills']} |"
                )
    lines += ["", "## Stress", "", f"```json\n{json.dumps(payload['stress'], indent=2)}\n```", "",
              "## Promotion note", "", payload["promotion_note"], "",
              "## Limitations", "",
              "- Minute OHLC does not reveal intrabar path, queue rank, cancellations ahead, or actual Kraken book spread. Both-side touches are resolved adversarially to one fill.",
              "- Binance lead/lag and basis are proxies; profile levels are basis-normalized and explicitly lag-stressed.",
              "- Results support at most a paper experiment. Live parity needs a completed-tick-bar Binance feed, synchronized Kraken snapshots, and exchange order telemetry.", ""]
    return "\n".join(lines)


def main() -> int:
    t0 = time.time()
    raw: dict[str, tuple[DenseBars, MMFeatures]] = {}
    audits: dict[str, Any] = {}
    for pf in DEFAULT_LIVE_PF:
        bars, _funding = load_pf_dense_bars(pf, start=START, end=END, spot_flow=False)
        feat, audit = build_features(bars, pf)
        raw[pf] = (bars, feat)
        audits[pf] = audit
        print(f"loaded {pf}: {len(bars):,}", flush=True)

    grid = config_grid()
    folds: list[dict[str, Any]] = []
    family_tests: dict[str, dict[str, list[dict[str, Any]]]] = {
        f: {p: [] for p in PROFILES} for f in sorted({c.family for c in grid})
    }
    selected_tests = {p: [] for p in PROFILES}
    for name, tr0, tr1, te0, te1 in FOLDS:
        train = {p: slice_case(*x, tr0, tr1) for p, x in raw.items()}
        test = {p: slice_case(*x, te0, te1) for p, x in raw.items()}
        scored: list[tuple[float, MMConfig, dict[str, Any]]] = []
        for cfg in grid:
            c = score_book(train, apply_profile(cfg, "calibrated"))
            l = score_book(train, apply_profile(cfg, "live_like"))
            scored.append((objective(c, l), cfg, {"calibrated": c, "live_like": l}))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0]
        tests: dict[str, Any] = {}
        for profile in PROFILES:
            tests[profile] = score_book(test, apply_profile(best[1], profile))
            selected_tests[profile].append(tests[profile])
        # Fair family comparison: each family chooses its own train-best cell.
        family_selected: dict[str, Any] = {}
        for fam in family_tests:
            fb = max((s for s in scored if s[1].family == fam), key=lambda x: x[0])
            family_selected[fam] = {"config": asdict(fb[1]), "train_objective": fb[0]}
            for profile in PROFILES:
                family_tests[fam][profile].append(score_book(test, apply_profile(fb[1], profile)))
        folds.append({
            "name": name, "train": [tr0, tr1], "test_window": [te0, te1],
            "selected": asdict(best[1]), "train_objective": best[0],
            "train_scores": best[2], "test": tests, "family_selected": family_selected,
        })
        print(f"{name}: {best[1].family}/{best[1].sizing} ll={tests['live_like']['net_pnl_usd']:.2f}", flush=True)

    oos = {p: aggregate(selected_tests[p]) for p in PROFILES}
    family_agg = {f: {p: aggregate(v[p]) for p in PROFILES} for f, v in family_tests.items()}
    viable_families = [
        (f, x["live_like"]) for f, x in family_agg.items()
        if int(x["live_like"]["fills"]) >= 200
    ]
    winner_family, winner_ll = max(
        viable_families,
        key=lambda kv: (kv[1]["net_pnl_usd"], kv[1]["min_leave_one_pair_out"]),
    )
    winner_sizing = max(
        (f["selected"]["sizing"] for f in folds if f["selected"]["family"] == winner_family),
        key=lambda s: sum(1 for f in folds if f["selected"]["family"] == winner_family and f["selected"]["sizing"] == s),
        default="bands",
    )
    # Stress the final deterministic modal winner config on all OOS fold windows.
    modal_cfg_dict = max(
        (f["selected"] for f in folds),
        key=lambda c: sum(1 for x in folds if x["selected"] == c),
    )
    modal = MMConfig(**modal_cfg_dict)
    stress_defs = {
        "fee_1.25x": dict(maker_bps=2.5, taker_bps=6.25),
        "fee_1.50x": dict(maker_bps=3.0, taker_bps=7.5),
        "fill_p_0.25_delay2": dict(maker_touch_p=0.25, arm_delay_bars=2),
        "fill_p_0.20_delay3": dict(maker_touch_p=0.20, arm_delay_bars=3),
    }
    stress: dict[str, Any] = {}
    for label, kw in stress_defs.items():
        blocks = []
        for _name, _tr0, _tr1, te0, te1 in FOLDS:
            cases = {p: slice_case(*x, te0, te1) for p, x in raw.items()}
            blocks.append(score_book(cases, apply_profile(modal, "live_like", **kw)))
        stress[label] = aggregate(blocks)
    for lag in (60, 300):
        lag_raw: dict[str, tuple[DenseBars, MMFeatures]] = {}
        for pf, (bars, _feat) in raw.items():
            feat, _ = build_features(bars, pf, lag_s=lag)
            lag_raw[pf] = (bars, feat)
        blocks = []
        for _name, _tr0, _tr1, te0, te1 in FOLDS:
            cases = {p: slice_case(*x, te0, te1) for p, x in lag_raw.items()}
            blocks.append(score_book(cases, apply_profile(modal, "live_like")))
        stress[f"binance_lag_{lag}s"] = aggregate(blocks)

    live = oos["live_like"]
    cal = oos["calibrated"]
    folds_positive = sum(f["test"]["live_like"]["net_pnl_usd"] > 0 for f in folds)
    gates = {
        "live_like_positive": live["net_pnl_usd"] > 0,
        "calibrated_healthy": cal["net_pnl_usd"] > 0 and cal["max_dd_usd"] > -20,
        "fold_distribution": folds_positive >= 3,
        "pair_loo": live["min_leave_one_pair_out"] > 0,
        "fee_25_survival": stress["fee_1.25x"]["net_pnl_usd"] > 0,
        "lag_300_survival": stress["binance_lag_300s"]["net_pnl_usd"] > 0,
        "paper_minimum_fills": live["fills"] >= 200,
    }
    paper = all(gates.values())
    # Never live-promote from OHLC/unknown queue data.
    verdict = "PAPER CANDIDATE — NO DEPLOY" if paper else "NO DEPLOY / NO PAPER"
    reason = "All research robustness gates passed; queue/live parity still blocks deployment." if paper else (
        "Failed: " + ", ".join(k for k, v in gates.items() if not v)
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "elapsed_s": time.time() - t0,
        "verdict": verdict, "decision_reason": reason,
        "winner": {"family": winner_family, "sizing": winner_sizing, "live_like": winner_ll},
        "as_baseline_wins": winner_family == "as_baseline",
        "windows": {"available": [START, END], "folds": FOLDS, "purge_minutes": 30, "embargo_days": 1},
        "book": list(DEFAULT_LIVE_PF), "risk_budget_usd": 100.0,
        "execution_profiles": PROFILES, "feature_audit": audits, "grid": [asdict(c) for c in grid],
        "folds": folds, "oos_selected": oos,
        "family_oos": family_agg,
        "family_oos_live_like": {f: x["live_like"] for f, x in family_agg.items()},
        "stress": stress, "gates": gates, "prior_comparison": baseline_comparison(),
        "promotion_note": (
            f"{verdict}. {reason} Vanilla AS is a labeled ablation and "
            f"{'won' if winner_family == 'as_baseline' else 'lost to ' + winner_family}. "
            "Do not deploy or restart services."
        ),
        "limitations": {
            "queue": "No L2 queue history; strict penetration and fill haircuts are uncertainty bounds, not queue precision.",
            "intrabar": "One-minute OHLC has unknown path; simultaneous bid/ask touches resolve to one adverse-side fill.",
            "cross_venue": "Binance tick context is basis-normalized and lag-stressed but not Kraken order flow.",
            "live_parity": "Requires synchronized completed tick bars and Kraken book/order telemetry.",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    DOC.write_text(render(payload))
    notebook(payload)
    PROMOTION.write_text(
        "# Futures promotion decision\n\n"
        f"**{verdict}**\n\n{payload['promotion_note']}\n\n"
        "Source: `research/FUTURES_DISCRETE_MM.md`. No live change was made.\n"
    )
    print(f"{verdict}: {winner_family}/{winner_sizing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
