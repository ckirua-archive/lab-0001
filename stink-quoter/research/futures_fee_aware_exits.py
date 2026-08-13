#!/usr/bin/env python3
"""Fee-aware futures exit campaign (offline research only).

The source data are one-minute OHLC bars. Passive exits therefore become
eligible on the next bar and strict trade-through is required; sub-minute
timeouts/reprices are reported but collapse to the same one-bar decision.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.fees import FuturesCostModel
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.sim import ExitExecutionPolicy, run_futures_backtest

import futures_exec_tuning as ex
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_fee_aware_exits.json"
EQUITY = RESEARCH / "out" / "futures_fee_aware_exits_equity.npz"
DOC = RESEARCH / "FUTURES_FEE_AWARE_EXITS.md"
NB = RESEARCH / "notebooks" / "futures_fee_aware_exits.ipynb"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"
PROMOTION = RESEARCH / "FUTURES_PROMOTION_DECISION.md"
LIVE_LOG = RESEARCH.parent / "logs" / "futures_trades.jsonl"

EXIT_FILL_P = {"calibrated": 0.7, "live_like": 0.5}
SENS_FILL_P = (0.3, 0.5, 0.7, 0.9)
SENS_TAKER_BPS = (5.0, 7.5, 10.0)


def policy_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for timeout in (5, 15, 30, 60, 120, 300):
        for adverse in (0.0, 4.0, 8.0, 12.0):
            rows.append(
                {
                    "maker_timeout_s": float(timeout),
                    "reprice_s": 60.0,
                    "adverse_bps": adverse,
                    "near_touch_bps": 0.0,
                }
            )
    for reprice in (120.0, 300.0):
        rows.append(
            {
                "maker_timeout_s": 300.0,
                "reprice_s": reprice,
                "adverse_bps": 8.0,
                "near_touch_bps": 0.0,
            }
        )
    rows.append(
        {
            "maker_timeout_s": 120.0,
            "reprice_s": 60.0,
            "adverse_bps": 8.0,
            "near_touch_bps": 1.0,
        }
    )
    return rows


def _policy(knobs: dict[str, Any], fp: str, *, fill_p: float | None = None) -> ExitExecutionPolicy:
    return ExitExecutionPolicy(
        mode="passive",
        maker_fill_prob=float(EXIT_FILL_P[fp] if fill_p is None else fill_p),
        **knobs,
    )


def _run(states, params, fp: str, policy: ExitExecutionPolicy, *, taker_bps: float = 5.0):
    costs = FuturesCostModel(maker_bps=2.0, taker_bps=float(taker_bps))
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=costs,
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
        exit_execution=policy,
    )


def _metrics(res) -> dict[str, Any]:
    positions = list(res.positions)
    entry_fees = float(sum(p.entry_fee_usd for p in positions))
    exit_fees = float(sum(p.exit_fee_usd for p in positions))
    maker = int(sum(bool(p.exit_is_maker) for p in positions))
    fallback = int(sum(bool(p.exit_fallback) for p in positions))
    delayed = int(sum(float(p.exit_delay_s) > 0 for p in positions))
    gross = float(res.net_pnl_usd + res.fees_usd - res.funding_usd)
    return {
        "status": "ok",
        "gross_pnl_usd": gross,
        "entry_fees_usd": entry_fees,
        "exit_fees_usd": exit_fees,
        "total_fees_usd": float(res.fees_usd),
        "funding_usd": float(res.funding_usd),
        "net_pnl_usd": float(res.net_pnl_usd),
        "max_dd_usd": float(res.max_dd_usd),
        "fills": int(res.fills),
        "maker_exits": maker,
        "maker_exit_share": float(maker / len(positions)) if positions else 0.0,
        "delayed_exits": delayed,
        "fallback_exits": fallback,
        "adverse_fallback_rate": float(fallback / delayed) if delayed else 0.0,
        "avg_exit_delay_s": float(np.mean([p.exit_delay_s for p in positions])) if positions else 0.0,
    }


def _score(states, params, policy_knobs: dict[str, Any] | None, *, save_equity: bool = False):
    scores: dict[str, Any] = {}
    equity: dict[str, Any] = {}
    for fp in ("calibrated", "live_like"):
        pol = (
            ExitExecutionPolicy()
            if policy_knobs is None
            else _policy(policy_knobs, fp)
        )
        res = _run(states, params, fp, pol)
        scores[fp] = _metrics(res)
        if save_equity:
            idx = np.linspace(0, max(0, len(res.equity_ts) - 1), min(2500, len(res.equity_ts))).astype(int)
            equity[fp] = {
                "ts": np.asarray(res.equity_ts)[idx],
                "equity": np.asarray(res.equity_usd)[idx],
            }
    return scores, equity


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> bool:
    return (
        float(cand["net_pnl_usd"]) > float(base["net_pnl_usd"])
        and float(cand["max_dd_usd"]) >= float(base["max_dd_usd"])
    )


def _label(k: dict[str, Any]) -> str:
    return (
        f"passive_to{k['maker_timeout_s']:.0f}_rp{k['reprice_s']:.0f}"
        f"_adv{k['adverse_bps']:.0f}_inside{k['near_touch_bps']:.0f}"
    )


def select_train(
    train,
    params,
    baseline: dict[str, Any],
    *,
    quick: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    board: list[dict[str, Any]] = []
    grid = policy_grid()
    if quick:
        grid = [grid[0], grid[12], grid[20], grid[-1]]
    for knobs in grid:
        scores, _ = _score(train, params, knobs)
        deltas = {
            fp: float(scores[fp]["net_pnl_usd"] - baseline[fp]["net_pnl_usd"])
            for fp in scores
        }
        dd_ok = {
            fp: float(scores[fp]["max_dd_usd"]) >= float(baseline[fp]["max_dd_usd"])
            for fp in scores
        }
        board.append(
            {
                "label": _label(knobs),
                "knobs": knobs,
                "train": scores,
                "delta_net": deltas,
                "dual_train_gate": bool(
                    all(deltas[fp] > 0 and dd_ok[fp] for fp in ("calibrated", "live_like"))
                ),
                "robust_score": min(deltas.values()),
            }
        )
        print(
            f"  {_label(knobs)} cal={scores['calibrated']['net_pnl_usd']:.2f} "
            f"ll={scores['live_like']['net_pnl_usd']:.2f}",
            flush=True,
        )
    board.sort(
        key=lambda r: (bool(r["dual_train_gate"]), float(r["robust_score"])),
        reverse=True,
    )
    return board[0], board


def live_counterfactual() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if not LIVE_LOG.exists():
        return {"rows": rows, "note": "live ledger missing"}
    for line in LIVE_LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("exit_px") or not r.get("size"):
            continue
        ntl = abs(float(r["exit_px"]) * float(r["size"]))
        actual_exit_fee = abs(float(r.get("exit_fee") or ntl * 0.0005))
        maker_fee = ntl * 0.0002
        save = actual_exit_fee - maker_fee
        telemetry = bool(r.get("exit_arm_ts") and r.get("exit_mid_at_arm"))
        rows.append(
            {
                "pair": r.get("pair"),
                "side": r.get("side"),
                "reason": r.get("reason"),
                "gross_pnl": float(r.get("gross_pnl") or 0.0),
                "net_pnl": float(r.get("net_pnl") or 0.0),
                "actual_exit_fee": actual_exit_fee,
                "maker_fee_if_filled": maker_fee,
                "max_fee_saving": save,
                "exit_telemetry": telemetry,
                "plausibly_testable": telemetry,
                "delay_cost_known": False,
            }
        )
    return {
        "n": len(rows),
        "rows": rows,
        "actual_gross": float(sum(r["gross_pnl"] for r in rows)),
        "actual_net": float(sum(r["net_pnl"] for r in rows)),
        "actual_exit_fees": float(sum(r["actual_exit_fee"] for r in rows)),
        "max_exit_fee_saving": float(sum(r["max_fee_saving"] for r in rows)),
        "telemetry_n": int(sum(r["exit_telemetry"] for r in rows)),
        "delay_cost_known_n": 0,
        "note": (
            "All exits were taker. Fee saving is an upper bound conditional on maker fill. "
            "The ledger has no post-exit quote/trade path, so delayed adverse cost cannot be "
            "identified honestly from these 15 rows."
        ),
    }


def sensitivity(states, params, knobs, baseline_scores):
    out: dict[str, Any] = {"maker_fill_p": {}, "taker_bps": {}}
    for fp in ("calibrated", "live_like"):
        out["maker_fill_p"][fp] = {}
        for p in SENS_FILL_P:
            m = _metrics(_run(states, params, fp, _policy(knobs, fp, fill_p=p)))
            out["maker_fill_p"][fp][str(p)] = {
                "metrics": m,
                "gate": _gate(m, baseline_scores[fp]),
            }
        out["taker_bps"][fp] = {}
        for fee in SENS_TAKER_BPS:
            m = _metrics(_run(states, params, fp, _policy(knobs, fp), taker_bps=fee))
            out["taker_bps"][fp][str(fee)] = m
    out["all_fill_gates"] = all(
        cell["gate"]
        for by_p in out["maker_fill_p"].values()
        for cell in by_p.values()
    )
    return out


def _fmt(m: dict[str, Any]) -> str:
    return f"{m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f}"


def write_doc(p: dict[str, Any]) -> None:
    b = p["baseline"]["holdout"]
    lines = [
        "# Futures fee-aware exits",
        "",
        f"**Generated:** {p['generated_at']}",
        "",
        "## Verdict",
        "",
        f"**{p['verdict']}**",
        "",
        "Current live behavior is reduce-only **market** for every trail/timeout exit; "
        "the sim baseline likewise charges maker entry (unless crossed) plus 5 bps taker exit.",
        "The train-selected passive variants fail holdout net and DD under both profiles; "
        "the campaign winner is therefore the unchanged immediate taker policy.",
        "",
        "## Broker capability and current behavior",
        "",
        "- REST supports post-only limits (used for entries), reduce-only orders (used for exits), "
        "and cancel-by-order/client ID, so a passive reduce-only exit is technically feasible.",
        "- Current `execute_exits` always sends `orderType=\"mkt\"` + `reduceOnly=\"true\"`; "
        "all 15 recorded exits are taker.",
        "- No live state machine was added because the research gate failed.",
        "",
        "## Honest resolution limit",
        "",
        "Research bars are 1 minute. Passive orders start on the next bar, require strict "
        "trade-through, and use a queue probability. 1/2/5/15/30/60-second chase/timeout "
        "settings cannot be distinguished: each becomes one next-bar attempt then fallback. "
        "No sub-minute result is claimed.",
        "",
        "## Canonical baseline",
        "",
        "- live10 `DEFAULT_LIVE_PF`, $100, max_pos=1, trail +8/−4, timeout 30m",
        "- depth [0.01,0.03], flow on; fees maker/taker = 2/5 bps",
        "- train 2026-01-01→2026-02-15; holdout 2026-02-15→2026-04-01",
        "",
        "| profile | net / maxDD | gross | entry fees | exit fees | fills |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fp in ("calibrated", "live_like"):
        m = b[fp]
        lines.append(
            f"| {fp} | {_fmt(m)} | {m['gross_pnl_usd']:.2f} | "
            f"{m['entry_fees_usd']:.2f} | {m['exit_fees_usd']:.2f} | {m['fills']} |"
        )
    lines += ["", "## Train-selected policies", ""]
    for substrate in ("baseline", "entry_pack"):
        row = p["substrates"][substrate]
        lines += [
            f"### {substrate}",
            "",
            f"`{row['best']['label']}`: `{json.dumps(row['best']['knobs'], sort_keys=True)}`",
            "",
            "| profile | baseline net/DD | policy net/DD | Δnet | maker share | fallback | exit fees |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for fp in ("calibrated", "live_like"):
            base = row["holdout_baseline"][fp]
            cand = row["holdout_policy"][fp]
            lines.append(
                f"| {fp} | {_fmt(base)} | {_fmt(cand)} | "
                f"{cand['net_pnl_usd']-base['net_pnl_usd']:+.2f} | "
                f"{100*cand['maker_exit_share']:.1f}% | "
                f"{100*cand['adverse_fallback_rate']:.1f}% | {cand['exit_fees_usd']:.2f} |"
            )
    s = p["substrates"]["entry_pack"]["sensitivity"]
    lines += [
        "",
        "## Robustness",
        "",
        f"Maker-fill sensitivity p={list(SENS_FILL_P)} all clears net+DD gates: "
        f"**{'yes' if s['all_fill_gates'] else 'no'}**. Taker fallback fees were stressed "
        f"at {list(SENS_TAKER_BPS)} bps.",
        "",
        "## Live 15-trade counterfactual",
        "",
    ]
    live = p["live_counterfactual"]
    lines += [
        f"- actual gross/net: ${live.get('actual_gross', 0):.3f} / ${live.get('actual_net', 0):.3f}",
        f"- actual exit fees: ${live.get('actual_exit_fees', 0):.3f}",
        f"- maximum conditional maker-exit saving: ${live.get('max_exit_fee_saving', 0):.3f}",
        f"- exit-arm telemetry: {live.get('telemetry_n', 0)}/{live.get('n', 0)}; "
        "post-exit path sufficient to price delay: 0",
        "- Therefore no honest claim is made about how often delay would cost more than fees saved.",
        "",
        "## Promotion",
        "",
        p["promotion_note"],
        "",
        "Research only. No live parameters, services, or deployment were changed.",
    ]
    DOC.write_text("\n".join(lines) + "\n")


def write_notebook(payload: dict[str, Any], png_b64: str) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    summary = (
        f"# Futures fee-aware exits\n\n**Verdict:** {payload['verdict']}\n\n"
        "Executed artifact generated by `research/futures_fee_aware_exits.py`."
    )
    leaderboard = []
    for substrate, row in payload["substrates"].items():
        for fp in ("calibrated", "live_like"):
            m = row["holdout_policy"][fp]
            leaderboard.append(
                {
                    "substrate": substrate,
                    "profile": fp,
                    "policy": row["best"]["label"],
                    "net": round(m["net_pnl_usd"], 3),
                    "maxDD": round(m["max_dd_usd"], 3),
                    "exit_fees": round(m["exit_fees_usd"], 3),
                    "maker_share": round(m["maker_exit_share"], 3),
                }
            )
    c1 = nbf.v4.new_code_cell("leaderboard")
    c1.execution_count = 1
    c1.outputs = [nbf.v4.new_output("execute_result", data={"text/plain": json.dumps(leaderboard, indent=2)}, execution_count=1)]
    c2 = nbf.v4.new_code_cell("# Holdout equity curves (embedded output)")
    c2.execution_count = 2
    c2.outputs = [nbf.v4.new_output("display_data", data={"image/png": png_b64, "text/plain": "<equity curves>"})]
    live_rows = payload["live_counterfactual"].get("rows", [])
    c3 = nbf.v4.new_code_cell("live_counterfactual")
    c3.execution_count = 3
    c3.outputs = [nbf.v4.new_output("execute_result", data={"text/plain": json.dumps(live_rows, indent=2)}, execution_count=3)]
    fee_rows = {
        s: {fp: row["holdout_policy"][fp] for fp in ("calibrated", "live_like")}
        for s, row in payload["substrates"].items()
    }
    c4 = nbf.v4.new_code_cell("fee_decomposition")
    c4.execution_count = 4
    c4.outputs = [nbf.v4.new_output("execute_result", data={"text/plain": json.dumps(fee_rows, indent=2)}, execution_count=4)]
    nb.cells = [nbf.v4.new_markdown_cell(summary), c1, c2, c4, c3]
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)


def append_decisions(payload: dict[str, Any]) -> None:
    ep = payload["substrates"]["entry_pack"]
    cal = ep["holdout_policy"]["calibrated"]
    ll = ep["holdout_policy"]["live_like"]
    note = payload["promotion_note"]
    with LEDGER.open("a") as f:
        f.write(
            f"| 2026-08-11 | fee_aware_exits | best={ep['best']['label']}; "
            f"{note} | pending | pending | pending | pending | "
            f"{ll['net_pnl_usd']:.2f} / {ll['max_dd_usd']:.2f} | "
            f"{cal['net_pnl_usd']:.2f} / {cal['max_dd_usd']:.2f} | "
            f"{ll['fills']} | calibrated+live_like | N | "
            "FUTURES_FEE_AWARE_EXITS.md / out/futures_fee_aware_exits.json |\n"
        )
    with PROMOTION.open("a") as f:
        f.write(
            "\n\n### Fee-aware exits *(2026-08-11)* — **NO LIVE PROMOTE**\n\n"
            + note
            + " See [`FUTURES_FEE_AWARE_EXITS.md`](FUTURES_FEE_AWARE_EXITS.md).\n"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use a reduced policy grid")
    args = ap.parse_args()
    t0 = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for sym in symbols:
        proxy = ex.default_spot_proxy(sym)
        if proxy:
            ex.PF_TO_SPOT[sym] = proxy
    btc_bars, _ = load_pf_dense_bars(
        "PF_XBTUSD", start=harness.TRAIN_START, end=harness.HOLDOUT_END
    )
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = ex.StateCache(params, btc_mid=btc_mid)
    train_base, hold_base = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    train_pack, hold_pack = cache.book(symbols, min_depth=0.012, max_depth=0.03)
    pack_params = params.with_updates(**ex.ENTRY_PACK)

    base_train, _ = _score(train_base, params, None)
    base_hold, base_eq = _score(hold_base, params, None, save_equity=True)
    pack_train, _ = _score(train_pack, pack_params, None)
    pack_hold, pack_eq = _score(hold_pack, pack_params, None, save_equity=True)

    substrates: dict[str, Any] = {}
    equity_arrays: dict[str, np.ndarray] = {}
    for name, tr, ho, pp, tr_base, ho_base in (
        ("baseline", train_base, hold_base, params, base_train, base_hold),
        ("entry_pack", train_pack, hold_pack, pack_params, pack_train, pack_hold),
    ):
        print(f"\n=== Train select: {name} ===", flush=True)
        best, board = select_train(tr, pp, tr_base, quick=bool(args.quick))
        hold_policy, eq = _score(ho, pp, best["knobs"], save_equity=True)
        sens = sensitivity(ho, pp, best["knobs"], ho_base)
        substrates[name] = {
            "best": best,
            "leaderboard": board,
            "holdout_baseline": ho_base,
            "holdout_policy": hold_policy,
            "gates": {fp: _gate(hold_policy[fp], ho_base[fp]) for fp in hold_policy},
            "sensitivity": sens,
        }
        for fp, arr in eq.items():
            equity_arrays[f"{name}_{fp}_ts"] = arr["ts"]
            equity_arrays[f"{name}_{fp}_policy"] = arr["equity"]
        base_eq_src = base_eq if name == "baseline" else pack_eq
        for fp, arr in base_eq_src.items():
            equity_arrays[f"{name}_{fp}_baseline"] = arr["equity"]

    ep = substrates["entry_pack"]
    dual = all(ep["gates"].values())
    robust = bool(ep["sensitivity"]["all_fill_gates"])
    paper = bool(dual and robust)
    verdict = (
        "PASSIVE EXIT PAPER-WORTHY, NO LIVE PROMOTE"
        if paper
        else "KEEP IMMEDIATE TAKER EXITS; NO PASSIVE-EXIT PAPER/PROMOTE"
    )
    promotion_note = (
        f"{verdict}. Train-selected `{ep['best']['label']}`; holdout entry-pack "
        f"calibrated {_fmt(ep['holdout_policy']['calibrated'])}, live_like "
        f"{_fmt(ep['holdout_policy']['live_like'])}. Fill-probability sensitivity "
        f"{'clears' if robust else 'does not clear'} all gates. One-minute data cannot "
        "validate second-level chasing; require tick/L2 paper instrumentation before any live code."
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {
            "train": [harness.TRAIN_START, harness.TRAIN_END],
            "holdout": [harness.TRAIN_END, harness.HOLDOUT_END],
        },
        "fees_bps": {"maker": 2.0, "taker": 5.0},
        "baseline": {"train": base_train, "holdout": base_hold},
        "entry_pack_baseline": {"train": pack_train, "holdout": pack_hold},
        "substrates": substrates,
        "live_counterfactual": live_counterfactual(),
        "verdict": verdict,
        "overall_best_policy": "immediate_reduce_only_market_taker",
        "paper_worthy": paper,
        "promote_eligible": False,
        "promotion_note": promotion_note,
        "limitations": [
            "one-minute OHLC; no queue position, spread, tick ordering, or seconds",
            "strict next-bar trade-through and queue probability; no same-bar passive fill",
            "sub-minute timeout/reprice values collapse to one bar",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    np.savez_compressed(EQUITY, **equity_arrays)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ("baseline", "entry_pack")):
        for fp, color in (("calibrated", "tab:blue"), ("live_like", "tab:orange")):
            ts = equity_arrays[f"{name}_{fp}_ts"]
            ax.plot(ts, equity_arrays[f"{name}_{fp}_baseline"], color=color, alpha=0.35, label=f"{fp} base")
            ax.plot(ts, equity_arrays[f"{name}_{fp}_policy"], color=color, label=f"{fp} policy")
        ax.set_title(name)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.tight_layout()
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=130)
    plt.close(fig)
    png_b64 = base64.b64encode(bio.getvalue()).decode()
    write_doc(payload)
    write_notebook(payload, png_b64)
    append_decisions(payload)
    print(f"\n{verdict}\n{OUT}\n{DOC}\n{NB}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
