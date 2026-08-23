#!/usr/bin/env python3
"""Explicit fee-hurdle campaign for futures stink-quoter (research only)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.fee_hurdle import FeeHurdlePolicy, expected_round_trip_bps
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    FILL_PROFILES,
    arm_context_features,
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_ev_skip as ev
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_fee_hurdle_edge.json"
EQUITY = RESEARCH / "out" / "futures_fee_hurdle_edge_equity.npz"
DOC = RESEARCH / "FUTURES_FEE_HURDLE_EDGE.md"
NB = RESEARCH / "notebooks" / "futures_fee_hurdle_edge.ipynb"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"
PROMOTION = RESEARCH / "FUTURES_PROMOTION_DECISION.md"
LIVE_LOG = RESEARCH.parent / "logs" / "futures_trades.jsonl"
EV_CLEAN = RESEARCH / "out" / "futures_ev_clean.json"

FEATURE_NAMES = ev.FEATURE_NAMES
FILL_PROFILES_USED = ("calibrated", "live_like")
HURDLE_MULTS = (1.0, 1.25, 1.5, 2.0)
SAFETY_BPS = 1.0


@dataclass(frozen=True)
class RidgeModel:
    target: str
    feature_names: tuple[str, ...]
    intercept: float
    coef: tuple[float, ...]
    l2: float
    validation_mae: float

    def predict(self, row: dict[str, Any]) -> float:
        return float(self.intercept + ev._feature_vector(row, self.feature_names) @ np.asarray(self.coef))

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "feature_names": list(self.feature_names),
            "intercept": self.intercept,
            "coef": list(self.coef),
            "l2": self.l2,
            "validation_mae": self.validation_mae,
        }


def _fit_fixed(X: np.ndarray, y: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xs = (X - mu) / sd
    yc = y - y.mean()
    coef_s = np.linalg.solve(xs.T @ xs + float(l2) * np.eye(X.shape[1]), xs.T @ yc)
    coef = coef_s / sd
    return float(y.mean() - (mu / sd) @ coef_s), coef


def fit_ridge(rows: list[dict[str, Any]], target: str) -> RidgeModel:
    rows = sorted(rows, key=lambda r: int(r["fill_ts"]))
    X = np.vstack([ev._feature_vector(r) for r in rows])
    y = np.asarray([float(r[target]) for r in rows])
    cut = max(20, int(0.75 * len(rows)))
    best = (float("inf"), 10.0)
    for l2 in (0.1, 1.0, 10.0, 100.0):
        a, b = _fit_fixed(X[:cut], y[:cut], l2)
        mae = float(np.mean(np.abs(y[cut:] - (a + X[cut:] @ b)))) if cut < len(y) else 0.0
        if mae < best[0]:
            best = (mae, l2)
    a, b = _fit_fixed(X, y, best[1])
    return RidgeModel(target, FEATURE_NAMES, a, tuple(float(x) for x in b), best[1], best[0])


def _mfe_bps(pos, st) -> float:
    lo = max(0, int(pos.fill_i))
    hi = min(len(st.bars.close) - 1, max(lo, int(pos.exit_i)))
    if hi < lo or pos.fill_px <= 0:
        return 0.0
    if pos.side == "long":
        return float((np.nanmax(st.bars.high[lo : hi + 1]) - pos.fill_px) / pos.fill_px * 1e4)
    return float((pos.fill_px - np.nanmin(st.bars.low[lo : hi + 1])) / pos.fill_px * 1e4)


def harvest(res, states, profile: str) -> list[dict[str, Any]]:
    by_pair = {st.pair: st for st in states}
    delay = int(FILL_PROFILES[profile].arm_delay_bars)
    out: list[dict[str, Any]] = []
    for pos in res.positions:
        st = by_pair[pos.pair]
        j = max(0, int(pos.fill_i) - delay)
        mid = float(st.bars.close[j])
        ref = float(st.feat_short.ref_low[j] if pos.side == "short" else st.feat_long.ref_high[j])
        ctx = arm_context_features(st, side=pos.side, j=j, depth=pos.depth, mid=mid, ref=ref)
        ntl = max(abs(float(pos.size) * float(pos.fill_px)), 1e-12)
        gross = float(pos.pnl_usd + pos.fees_usd - pos.funding_usd)
        out.append(
            {
                **ctx,
                "profile": profile,
                "fill_ts": int(pos.fill_ts),
                "gross_usd": gross,
                "gross_bps": gross / ntl * 1e4,
                "net_bps": float(pos.pnl_usd) / ntl * 1e4,
                "mfe_bps": _mfe_bps(pos, st),
                "fees_bps": float(pos.fees_usd) / ntl * 1e4,
                "notional": ntl,
                "entry_is_taker": bool(pos.entry_is_taker),
            }
        )
    return out


def metrics(res) -> dict[str, Any]:
    ps = list(res.positions)
    gross = float(sum(p.pnl_usd + p.fees_usd - p.funding_usd for p in ps))
    fees = float(sum(p.fees_usd for p in ps))
    net = float(res.net_pnl_usd)
    return {
        "status": "ok",
        "net_pnl_usd": net,
        "gross_pnl_usd": gross,
        "fees_usd": fees,
        "funding_usd": float(res.funding_usd),
        "fee_to_gross": float(fees / gross) if gross > 0 else None,
        "fills": int(res.fills),
        "avg_net_per_trade": float(net / len(ps)) if ps else 0.0,
        "win_rate": float(res.win_rate),
        "max_dd_usd": float(res.max_dd_usd),
        "entry_maker_share": float(np.mean([not p.entry_is_taker for p in ps])) if ps else 0.0,
    }


def run_bt(states, params, fp: Any, fn: Callable | None = None):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
        entry_size_mult=fn,
    )


def score(states, params, fn=None, *, equity=False) -> tuple[dict[str, Any], dict[str, Any]]:
    scores, eq = {}, {}
    for fp in FILL_PROFILES_USED:
        res = run_bt(states, params, fp, fn)
        scores[fp] = metrics(res)
        if equity:
            idx = np.linspace(0, max(0, len(res.equity_ts) - 1), min(2500, len(res.equity_ts))).astype(int)
            eq[fp] = {"ts": np.asarray(res.equity_ts)[idx], "equity": np.asarray(res.equity_usd)[idx]}
    return scores, eq


def cost_model(rows_by_profile: dict[str, list[dict[str, Any]]], model: RidgeModel) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fp, rows in rows_by_profile.items():
        maker_p = float(np.mean([not r["entry_is_taker"] for r in rows]))
        fee_bps = expected_round_trip_bps(maker_entry_p=maker_p)
        resid = np.asarray([r["gross_bps"] - model.predict(r) for r in rows])
        downside = float(max(0.0, -np.quantile(resid, 0.25)))
        out[fp] = {
            "n": len(rows),
            "entry_maker_p_empirical": maker_p,
            "entry_taker_p_empirical": 1.0 - maker_p,
            "maker_touch_p_config": float(FILL_PROFILES[fp].maker_touch_p),
            "taker_cross_p_config": float(FILL_PROFILES[fp].taker_cross_p),
            "taker_cross_fill": bool(FILL_PROFILES[fp].taker_cross_fill),
            "maker_fee_bps": 2.0,
            "taker_fee_bps": 5.0,
            "exit_taker_p": 1.0,
            "expected_round_trip_fee_bps": fee_bps,
            "adverse_residual_q25_bps": downside,
        }
    out["robust"] = {
        "expected_round_trip_fee_bps": max(v["expected_round_trip_fee_bps"] for v in out.values()),
        # A quarter of the q25 miss is used as reserve; the full q25 is reported and stressed.
        "adverse_reserve_bps": 0.25 * max(v["adverse_residual_q25_bps"] for v in out.values()),
        "safety_bps": SAFETY_BPS,
        "rule": "max profile fee + 25% of worst profile q25 residual + 1bp safety",
    }
    return out


def make_fn(model: RidgeModel, policy: FeeHurdlePolicy):
    def _fn(ctx: dict[str, Any]) -> float:
        return policy.size_multiplier(model.predict(ctx))
    return _fn


def candidate_grid(cost: dict[str, Any]) -> list[dict[str, Any]]:
    c = cost["robust"]
    rows = []
    for i, mult in enumerate(HURDLE_MULTS):
        full = HURDLE_MULTS[min(i + 1, len(HURDLE_MULTS) - 1)]
        if full <= mult:
            full = mult + 0.5
        pol = FeeHurdlePolicy(
            expected_fee_bps=c["expected_round_trip_fee_bps"],
            reserve_bps=c["adverse_reserve_bps"],
            hurdle_mult=mult,
            full_mult=full,
            safety_bps=c["safety_bps"],
        )
        rows.append({"hurdle_mult": mult, "full_mult": full, "policy": pol})
    return rows


def train_select(train, params, model, cost, baseline_train, *, label: str):
    board = []
    for c in candidate_grid(cost):
        fn = make_fn(model, c["policy"])
        scores, _ = score(train, params, fn)
        cal = scores["calibrated"]
        ll = scores["live_like"]
        cal_floor = cal["net_pnl_usd"] >= 0.8 * baseline_train["calibrated"]["net_pnl_usd"]
        robust_net = min(
            cal["avg_net_per_trade"] - baseline_train["calibrated"]["avg_net_per_trade"],
            ll["avg_net_per_trade"] - baseline_train["live_like"]["avg_net_per_trade"],
        )
        board.append(
            {
                "label": f"{label}_h{c['hurdle_mult']}_full{c['full_mult']}",
                "hurdle_mult": c["hurdle_mult"],
                "full_mult": c["full_mult"],
                "thresholds": {
                    "skip_below_bps": c["policy"].skip_below_bps,
                    "full_above_bps": c["policy"].full_above_bps,
                },
                "train": scores,
                "cal_floor_train": cal_floor,
                "cal_retention_train": float(
                    cal["net_pnl_usd"] / max(baseline_train["calibrated"]["net_pnl_usd"], 1e-12)
                ),
                "robust_avg_trade_delta": robust_net,
                "_policy": c["policy"],
            }
        )
    board.sort(
        key=lambda r: (
            bool(r["cal_floor_train"]),
            bool(r["train"]["live_like"]["net_pnl_usd"] >= 0),
            float(r["cal_retention_train"]),
            float(r["train"]["live_like"]["net_pnl_usd"]),
            float(r["robust_avg_trade_delta"]),
        ),
        reverse=True,
    )
    return board


def model_diagnostics(rows: list[dict[str, Any]], gross: RidgeModel, mfe: RidgeModel, hurdle: float):
    rows = sorted(rows, key=lambda r: int(r["fill_ts"]))
    cut = max(20, int(0.75 * len(rows)))
    test = rows[cut:]
    y = np.asarray([r["gross_bps"] for r in test])
    pred = np.asarray([gross.predict(r) for r in test])
    hit = y >= hurdle
    # Ridge score passed through a fixed logistic link; diagnostic only, no action tuning.
    prob = 1.0 / (1.0 + np.exp(-np.clip((pred - hurdle) / 10.0, -30, 30)))
    # Transparent depth x RV median-bin baseline.
    train = rows[:cut]
    depth_mid = float(np.median([r["depth"] for r in train]))
    rv_mid = float(np.nanmedian([r["rv_ratio"] for r in train]))
    bins: dict[tuple[int, int], float] = {}
    for a in (0, 1):
        for b in (0, 1):
            vals = [
                r["gross_bps"] for r in train
                if int(r["depth"] >= depth_mid) == a and int((r["rv_ratio"] if np.isfinite(r["rv_ratio"]) else 1) >= rv_mid) == b
            ]
            bins[(a, b)] = float(np.mean(vals)) if vals else float(np.mean([r["gross_bps"] for r in train]))
    bp = np.asarray([
        bins[(int(r["depth"] >= depth_mid), int((r["rv_ratio"] if np.isfinite(r["rv_ratio"]) else 1) >= rv_mid))]
        for r in test
    ])
    return {
        "validation_n": len(test),
        "gross_ridge_mae_bps": float(np.mean(np.abs(y - pred))) if len(y) else None,
        "bin_baseline_mae_bps": float(np.mean(np.abs(y - bp))) if len(y) else None,
        "clear_hurdle_rate": float(np.mean(hit)) if len(hit) else None,
        "clear_hurdle_brier": float(np.mean((prob - hit) ** 2)) if len(hit) else None,
        "mfe_ridge_mae_bps": mfe.validation_mae,
    }


def live_counterfactual(model: RidgeModel, policy: FeeHurdlePolicy, params) -> dict[str, Any]:
    raw = []
    if LIVE_LOG.exists():
        for line in LIVE_LOG.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("exit_px") and r.get("size"):
                raw.append(r)
    states: dict[str, Any] = {}
    errors = []
    for pair in sorted({r["pair"] for r in raw if r.get("arm_ts")}):
        try:
            bars, funding = load_pf_dense_bars(pair, start="2026-08-07", end="2026-08-12")
            states[pair] = prepare_fut_pair(
                pair, bars, funding, params, start="2026-08-07", end="2026-08-12", btc_mid=100000.0
            )
        except Exception as exc:
            errors.append(f"{pair}: {exc}")
    rows = []
    for i, r in enumerate(raw, 1):
        funding = float(r.get("funding_usd") or 0.0)
        gross = float(r.get("gross_pnl") or 0.0)
        net = float(r.get("net_pnl") or 0.0)
        item = {
            "trade": i,
            "pair": r.get("pair"),
            "side": r.get("side"),
            "gross_pnl": gross,
            # Net identity is more complete when an old ledger row lacks entry_fee.
            "fees": gross + funding - net,
            "net_pnl": net,
            "scorable": False,
            "pass": None,
        }
        st = states.get(r.get("pair"))
        if st is not None and r.get("arm_ts"):
            j = int(np.searchsorted(st.bars.ts, int(float(r["arm_ts"])), side="right") - 1)
            if 0 <= j < len(st.bars.ts):
                side = str(r.get("side") or "long")
                mid = float(st.bars.close[j])
                ref = float(st.feat_short.ref_low[j] if side.startswith("s") else st.feat_long.ref_high[j])
                ctx = arm_context_features(
                    st, side=side, j=j, depth=float(r.get("depth_at_arm") or 0.0), mid=mid, ref=ref
                )
                pred = model.predict(ctx)
                mult = policy.size_multiplier(pred)
                item.update({"scorable": True, "predicted_gross_bps": pred, "size_mult": mult, "pass": mult > 0})
        rows.append(item)
    passed = [r for r in rows if r["scorable"] and r["pass"]]
    scorable = [r for r in rows if r["scorable"]]
    return {
        "n": len(rows),
        "scorable_n": len(scorable),
        "passed_n": len(passed),
        "rows": rows,
        "passed_scorable_actuals": {
            "gross_pnl_usd": float(sum(r["gross_pnl"] * r["size_mult"] for r in passed)),
            "fees_usd": float(sum(r["fees"] * r["size_mult"] for r in passed)),
            "net_pnl_usd": float(sum(r["net_pnl"] * r["size_mult"] for r in passed)),
        },
        "all_15_actuals": {
            "gross_pnl_usd": float(sum(r["gross_pnl"] for r in rows)),
            "fees_usd": float(sum(r["fees"] for r in rows)),
            "net_pnl_usd": float(sum(r["net_pnl"] for r in rows)),
        },
        "errors": errors,
        "note": "Tiny-sample counterfactual. Trades without arm telemetry are not classified.",
    }


def _fmt(m):
    ratio = "n/a" if m["fee_to_gross"] is None else f"{100*m['fee_to_gross']:.1f}%"
    return (
        f"net {m['net_pnl_usd']:.2f}, gross {m['gross_pnl_usd']:.2f}, fees {m['fees_usd']:.2f}, "
        f"fee/gross {ratio}, fills {m['fills']}, avg/trade {m['avg_net_per_trade']:.4f}, "
        f"win {100*m['win_rate']:.1f}%, DD {m['max_dd_usd']:.2f}"
    )


def write_doc(p):
    b, best = p["baseline"]["holdout"], p["best_candidate"]["holdout"]
    e = p["ev_clean_reference"]
    lines = [
        "# Futures fee hurdle: more edge, fewer trades",
        "",
        f"**Generated:** {p['generated_at']}",
        "",
        "## Verdict",
        "",
        f"**{p['verdict']}**",
        "",
        p["plain_language_rule"],
        "",
        "Research/paper only. No live parameters, services, or deployment were changed.",
        "",
        "## Cost model",
        "",
        "Kraken tier-0 fees are 2 bps maker and 5 bps taker. Exits remain immediate "
        "reduce-only taker. Calibrated uses maker-on-touch p=0.7 then taker on trade-through; "
        "live_like delays one bar and fills touched entries, charging taker when crossed.",
        "",
        "| profile | empirical maker/taker | expected RT fee | q25 adverse miss |",
        "|---|---:|---:|---:|",
    ]
    for fp in FILL_PROFILES_USED:
        c = p["cost_model"][fp]
        lines.append(
            f"| {fp} | {100*c['entry_maker_p_empirical']:.1f}% / {100*c['entry_taker_p_empirical']:.1f}% | "
            f"{c['expected_round_trip_fee_bps']:.2f} bps | {c['adverse_residual_q25_bps']:.2f} bps |"
        )
    r = p["cost_model"]["robust"]
    lines += [
        "",
        f"Deployable rule uses the harsher profile fee ({r['expected_round_trip_fee_bps']:.2f} bps), "
        f"a {r['adverse_reserve_bps']:.2f} bps reserve, and {r['safety_bps']:.2f} bp safety margin.",
        "",
        "## Holdout scorecard",
        "",
        "| case | profile | net | gross | fees | fee/gross | fills | avg net/trade | win | maxDD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for who, block in (("baseline", b), ("best fee hurdle", best)):
        for fp in FILL_PROFILES_USED:
            m = block[fp]
            ratio = "n/a" if m["fee_to_gross"] is None else f"{100*m['fee_to_gross']:.1f}%"
            lines.append(
                f"| {who} | {fp} | {m['net_pnl_usd']:.2f} | {m['gross_pnl_usd']:.2f} | "
                f"{m['fees_usd']:.2f} | {ratio} | {m['fills']} | {m['avg_net_per_trade']:.4f} | "
                f"{100*m['win_rate']:.1f}% | {m['max_dd_usd']:.2f} |"
            )
    lines += [
        "",
        "## Comparison with EV cleaner",
        "",
        f"EV-clean reference `{e.get('label')}`: calibrated {e['calibrated']['net_pnl_usd']:.2f} / "
        f"{e['calibrated']['max_dd_usd']:.2f}; live_like {e['live_like']['net_pnl_usd']:.2f} / "
        f"{e['live_like']['max_dd_usd']:.2f}. Fee/gross was "
        f"{100*e['calibrated']['fee_to_gross']:.1f}% calibrated and "
        f"{100*e['live_like']['fee_to_gross']:.1f}% live_like, versus "
        f"{100*best['calibrated']['fee_to_gross']:.1f}% and "
        f"{100*best['live_like']['fee_to_gross']:.1f}% for the explicit hurdle.",
        "",
        p["ev_clean_comparison"],
        "",
        "## Model and leakage controls",
        "",
        "- Causal arm-time features only: depth, RV ratio, flow share/ratio/volume, drawdown, US session, side.",
        "- Targets: gross PnL bps under current exit, MFE bps, and whether gross clears the explicit hurdle.",
        "- Ridge regularization chosen on the final chronological 25% of train; all reported holdout stayed untouched.",
        f"- Diagnostics: `{json.dumps(p['model_diagnostics'], sort_keys=True)}`.",
        "",
        "## Hurdle leaderboard (train-selected, holdout scored)",
        "",
        "| substrate/rule | skip/full thresholds | cal net/DD/fills | ll net/DD/fills |",
        "|---|---:|---:|---:|",
    ]
    for row in p["leaderboard"]:
        cal, ll = row["holdout"]["calibrated"], row["holdout"]["live_like"]
        lines.append(
            f"| `{row['label']}` | {row['thresholds']['skip_below_bps']:.1f}/{row['thresholds']['full_above_bps']:.1f} bps | "
            f"{cal['net_pnl_usd']:.2f}/{cal['max_dd_usd']:.2f}/{cal['fills']} | "
            f"{ll['net_pnl_usd']:.2f}/{ll['max_dd_usd']:.2f}/{ll['fills']} |"
        )
    live = p["live_counterfactual"]
    pa = live["passed_scorable_actuals"]
    lines += [
        "",
        "## Live 15-trade counterfactual",
        "",
        f"All 15 actual closes: gross ${live['all_15_actuals']['gross_pnl_usd']:.3f}, "
        f"fees ${live['all_15_actuals']['fees_usd']:.3f}, net "
        f"${live['all_15_actuals']['net_pnl_usd']:.3f}.",
        "",
        f"**Tiny-sample evidence:** {live['scorable_n']}/{live['n']} had enough arm telemetry; "
        f"{live['passed_n']} of those passed. Sized counterfactual gross/fees/net = "
        f"${pa['gross_pnl_usd']:.3f} / ${pa['fees_usd']:.3f} / ${pa['net_pnl_usd']:.3f}. "
        "Missing-telemetry trades are unclassified, not assumed skipped.",
        "",
        "| # | pair | score bps | action | actual gross/fees/net |",
        "|---:|---|---:|---:|---:|",
    ]
    for x in live["rows"]:
        score = "n/a" if not x["scorable"] else f"{x['predicted_gross_bps']:.1f}"
        action = "unclassified" if not x["scorable"] else f"{x['size_mult']:.1f}x"
        lines.append(
            f"| {x['trade']} | {x['pair']} | {score} | {action} | "
            f"{x['gross_pnl']:.3f}/{x['fees']:.3f}/{x['net_pnl']:.3f} |"
        )
    lines += [
        "",
        "## Sensitivity and promotion",
        "",
        f"Maker-touch sensitivity p={{0.5,0.7,0.9}}: `{json.dumps(p['sensitivity'], sort_keys=True)}`.",
        "",
        f"**Decision: {p['promotion_status']}**",
        "",
        "Paper research only; no deploy/restart/live-param changes.",
    ]
    DOC.write_text("\n".join(lines) + "\n")


def write_notebook(p, png_b64):
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(
        f"# Futures fee hurdle edge\n\n**Verdict:** {p['verdict']}\n\nExecuted research artifact."
    )]
    for i, (name, obj) in enumerate(
        (
            ("leaderboard", p["leaderboard"]),
            ("holdout_fee_efficiency", {
                "baseline": p["baseline"]["holdout"],
                "best": p["best_candidate"]["holdout"],
            }),
            ("live_15_counterfactual", p["live_counterfactual"]),
        ),
        1,
    ):
        c = nbf.v4.new_code_cell(name)
        c.execution_count = i
        c.outputs = [nbf.v4.new_output("execute_result", data={"text/plain": json.dumps(obj, indent=2)}, execution_count=i)]
        cells.append(c)
    c = nbf.v4.new_code_cell("# Holdout equity")
    c.execution_count = 4
    c.outputs = [nbf.v4.new_output("display_data", data={"image/png": png_b64, "text/plain": "<equity curves>"})]
    cells.append(c)
    nb.cells = cells
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.parse_args()
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for sym in symbols:
        proxy = default_spot_proxy(sym)
        if proxy:
            PF_TO_SPOT[sym] = proxy
    btc, _ = load_pf_dense_bars("PF_XBTUSD", start=harness.TRAIN_START, end=harness.HOLDOUT_END)
    cache = ev.StateCache(params, btc_mid=float(np.nanmedian(btc.close)))
    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    train1, hold1 = cache.book(symbols, min_depth=0.012, max_depth=0.03)
    p1 = params.with_updates(**ev.ENTRY_PACK_KNOBS)
    substrates = {
        "baseline": (train0, hold0, params),
        "entry_pack": (train1, hold1, p1),
    }
    base_train, _ = score(train0, params)
    base_hold, base_eq = score(hold0, params, equity=True)
    entry_train, _ = score(train1, p1)
    entry_hold, entry_eq = score(hold1, p1, equity=True)

    all_rows = {}
    all_models = {}
    train_boards = {}
    for name, (train, _, pp) in substrates.items():
        by_fp = {}
        for fp in FILL_PROFILES_USED:
            by_fp[fp] = harvest(run_bt(train, pp, fp), train, fp)
        pooled = by_fp["calibrated"] + by_fp["live_like"]
        gross = fit_ridge(pooled, "gross_bps")
        mfe = fit_ridge(pooled, "mfe_bps")
        cost = cost_model(by_fp, gross)
        board = train_select(
            train, pp, gross, cost, base_train if name == "baseline" else entry_train, label=name
        )
        all_rows[name] = by_fp
        all_models[name] = {"gross": gross, "mfe": mfe, "cost": cost}
        train_boards[name] = board

    leaderboard = []
    equity_arrays = {}
    # Holdout all four explicit hurdle multipliers for both requested substrates.
    for name, (_, hold, pp) in substrates.items():
        model = all_models[name]["gross"]
        for row in train_boards[name]:
            fn = make_fn(model, row["_policy"])
            hs, _ = score(hold, pp, fn)
            leaderboard.append({k: v for k, v in row.items() if k != "_policy"} | {"substrate": name, "holdout": hs})
    # Freeze substrate and hurdle entirely on train. Holdout never chooses the headline rule.
    train_winner = max(
        (r for board in train_boards.values() for r in board),
        key=lambda r: (
            bool(r["cal_floor_train"]),
            bool(r["train"]["live_like"]["net_pnl_usd"] >= 0),
            float(r["train"]["calibrated"]["net_pnl_usd"]),
            float(r["train"]["live_like"]["net_pnl_usd"]),
        ),
    )
    best = next(r for r in leaderboard if r["label"] == train_winner["label"])
    best_model = all_models[best["substrate"]]["gross"]
    best_policy = next(r["_policy"] for r in train_boards[best["substrate"]] if r["label"] == best["label"])
    _, best_hold_states, best_pp = substrates[best["substrate"]]
    best_scores, best_eq = score(best_hold_states, best_pp, make_fn(best_model, best_policy), equity=True)
    best["holdout"] = best_scores

    # Calibrated maker-touch sensitivity.
    sensitivity = {}
    for touch in (0.5, 0.7, 0.9):
        fp = resolve_fill_profile("calibrated", maker_touch_p=touch)
        sensitivity[str(touch)] = metrics(run_bt(best_hold_states, best_pp, fp, make_fn(best_model, best_policy)))

    live = live_counterfactual(best_model, best_policy, best_pp)
    ev_ref = {}
    if EV_CLEAN.exists():
        ep = json.loads(EV_CLEAN.read_text()).get("best_candidate") or {}
        def _ev_metrics(fp: str) -> dict[str, Any]:
            m = dict(ep.get("scores", {}).get("holdout", {}).get(fp, {}))
            gross = float(m.get("net_pnl_usd", 0.0) + m.get("fees_usd", 0.0) - m.get("funding_usd", 0.0))
            m["gross_pnl_usd"] = gross
            m["fee_to_gross"] = float(m.get("fees_usd", 0.0) / gross) if gross > 0 else None
            return m
        ev_ref = {
            "label": ep.get("label"),
            "calibrated": _ev_metrics("calibrated"),
            "live_like": _ev_metrics("live_like"),
        }
    else:
        ev_ref = {
            "label": "entry_pack_r5__skip_half__skip=-0.048__half=-0.015",
            "calibrated": {"net_pnl_usd": 26.63, "max_dd_usd": -1.31},
            "live_like": {"net_pnl_usd": -1.09, "max_dd_usd": -2.91},
        }

    cal = best_scores["calibrated"]
    ll = best_scores["live_like"]
    cal_floor = cal["net_pnl_usd"] >= 0.8 * base_hold["calibrated"]["net_pnl_usd"]
    ll_ok = ll["net_pnl_usd"] >= 0
    sens_ok = all(v["net_pnl_usd"] > 0 for v in sensitivity.values())
    promote_eligible = bool(cal_floor and ll_ok and sens_ok and min(cal["fills"], ll["fills"]) >= 100)
    status = "PAPER CANDIDATE; NO LIVE PROMOTE" if promote_eligible else "RESEARCH ONLY; NO LIVE PROMOTE"
    verdict = (
        "EXPLICIT FEE HURDLE ADDS VALUE"
        if ll["net_pnl_usd"] > ev_ref["live_like"]["net_pnl_usd"] and cal_floor
        else "EXPLICIT FEE HURDLE DOES NOT BEAT THE EV CLEANER ROBUSTLY"
    )
    comparison = (
        "The fee hurdle is economically distinct because it predicts gross edge and subtracts an explicit "
        "cost/reserve floor; however, similar rankings indicate the old net-EV cleaner already encoded much "
        "of the same fee information."
    )
    if ll["net_pnl_usd"] <= ev_ref["live_like"]["net_pnl_usd"]:
        comparison += " It does not improve the live_like reference while preserving the calibrated floor."

    diag = model_diagnostics(
        all_rows[best["substrate"]]["calibrated"] + all_rows[best["substrate"]]["live_like"],
        best_model,
        all_models[best["substrate"]]["mfe"],
        best_policy.skip_below_bps,
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {
            "train": [harness.TRAIN_START, harness.TRAIN_END],
            "holdout": [harness.TRAIN_END, harness.HOLDOUT_END],
        },
        "baseline": {"train": base_train, "holdout": base_hold},
        "entry_pack_baseline": {"train": entry_train, "holdout": entry_hold},
        "models": {
            k: {"gross": v["gross"].to_dict(), "mfe": v["mfe"].to_dict()}
            for k, v in all_models.items()
        },
        "cost_models": {k: v["cost"] for k, v in all_models.items()},
        "cost_model": all_models[best["substrate"]]["cost"],
        "model_diagnostics": diag,
        "leaderboard": sorted(
            leaderboard,
            key=lambda r: (r["holdout"]["live_like"]["net_pnl_usd"], r["holdout"]["calibrated"]["net_pnl_usd"]),
            reverse=True,
        ),
        "best_candidate": best,
        "best_rule": {
            "substrate": best["substrate"],
            "model": "pooled-profile ridge gross_bps",
            "hurdle_mult": best["hurdle_mult"],
            "full_mult": best["full_mult"],
            "skip_below_bps": best_policy.skip_below_bps,
            "full_above_bps": best_policy.full_above_bps,
            "expected_fee_bps": best_policy.expected_fee_bps,
            "reserve_bps": best_policy.reserve_bps,
            "safety_bps": best_policy.safety_bps,
        },
        "plain_language_rule": (
            f"On `{best['substrate']}`, skip unless predicted gross edge is at least "
            f"{best_policy.skip_below_bps:.1f} bps; use 0.5× until {best_policy.full_above_bps:.1f} bps, "
            "then 1×. The thresholds include expected entry+5 bps exit fees, adverse reserve, and 1 bp safety."
        ),
        "sensitivity": sensitivity,
        "ev_clean_reference": ev_ref,
        "ev_clean_comparison": comparison,
        "live_counterfactual": live,
        "verdict": verdict,
        "promotion_status": status,
        "paper_worthy": promote_eligible,
        "promote_eligible": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    for who, eq in (("baseline", base_eq), ("entry_pack", entry_eq), ("best", best_eq)):
        for fp, arr in eq.items():
            equity_arrays[f"{who}_{fp}_ts"] = arr["ts"]
            equity_arrays[f"{who}_{fp}_eq"] = arr["equity"]
    np.savez_compressed(EQUITY, **equity_arrays)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, fp in zip(axes, FILL_PROFILES_USED):
        for who, color in (("baseline", "tab:gray"), ("entry_pack", "tab:blue"), ("best", "tab:green")):
            ax.plot(equity_arrays[f"{who}_{fp}_ts"], equity_arrays[f"{who}_{fp}_eq"], label=who, color=color)
        ax.set_title(fp)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=130)
    plt.close(fig)
    write_doc(payload)
    write_notebook(payload, base64.b64encode(bio.getvalue()).decode())

    note = (
        f"fee hurdle best={best['label']}; cal={cal['net_pnl_usd']:.2f}/{cal['max_dd_usd']:.2f}; "
        f"ll={ll['net_pnl_usd']:.2f}/{ll['max_dd_usd']:.2f}; {status}"
    )
    ledger_line = (
        f"| 2026-08-11 | fee_hurdle_edge | {note} | pending | pending | pending | pending | "
        f"{ll['net_pnl_usd']:.2f} / {ll['max_dd_usd']:.2f} | "
        f"{cal['net_pnl_usd']:.2f} / {cal['max_dd_usd']:.2f} | {ll['fills']} | "
        "calibrated+live_like | N | FUTURES_FEE_HURDLE_EDGE.md / out/futures_fee_hurdle_edge.json |"
    )
    old_ledger = LEDGER.read_text()
    kept = [line for line in old_ledger.splitlines() if "| fee_hurdle_edge |" not in line]
    LEDGER.write_text("\n".join(kept).rstrip() + "\n" + ledger_line + "\n")
    promo_block = (
        f"### Fee hurdle edge *(2026-08-11)* — **{status}**\n\n"
        f"{note}. See [`FUTURES_FEE_HURDLE_EDGE.md`](FUTURES_FEE_HURDLE_EDGE.md).\n"
    )
    old_promo = re.sub(
        r"\n*### Fee hurdle edge .*?(?=\n### |\n## |\Z)",
        "",
        PROMOTION.read_text(),
        flags=re.S,
    )
    PROMOTION.write_text(old_promo.rstrip() + "\n\n\n" + promo_block)
    print(f"\n{verdict}\n{payload['plain_language_rule']}\n{_fmt(cal)}\n{_fmt(ll)}\n{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
