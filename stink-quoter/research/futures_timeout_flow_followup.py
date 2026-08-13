#!/usr/bin/env python3
"""Follow-up: timeout 30m/45m + flow_off/looser share, with maker_touch_p sensitivity.

Offline only — does not touch live systemd / env.
Reuses depth_exit_flow helpers + research_loop ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import _load_states, slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import resolve_fill_profile, run_futures_backtest

import futures_depth_exit_flow as deflow
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_timeout_flow_followup.json"
OUT_MD = RESEARCH / "FUTURES_TIMEOUT_FLOW_FOLLOWUP.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

BASELINE_HOLDOUT_NET = 37.80
BASELINE_HOLDOUT_MAXDD = -2.14

SENSITIVITY_P = (0.5, 0.7, 0.9)


def _run(states, params, *, maker_touch_p: float):
    fp = resolve_fill_profile("calibrated", maker_touch_p=float(maker_touch_p))
    pp = params.with_updates(max_positions=1)
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
    )


def _gate(ho: dict[str, Any], *, is_baseline: bool = False) -> dict[str, Any]:
    net = float(ho["net_pnl_usd"])
    dd = float(ho["max_dd_usd"])
    return {
        "holdout_net_delta": net - BASELINE_HOLDOUT_NET,
        "holdout_maxdd_delta": dd - BASELINE_HOLDOUT_MAXDD,
        "net_beats": net > BASELINE_HOLDOUT_NET,
        "maxdd_beats": dd > BASELINE_HOLDOUT_MAXDD,
        "gate_pass": (not is_baseline)
        and (net > BASELINE_HOLDOUT_NET)
        and (dd > BASELINE_HOLDOUT_MAXDD),
    }


def _score(
    train_st,
    hold_st,
    params,
    *,
    maker_touch_p: float,
    is_baseline: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {"maker_touch_p": float(maker_touch_p)}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        res = _run(split_states, params, maker_touch_p=maker_touch_p)
        m = deflow._metrics(res)
        row[split_name] = m
        print(
            f"       p={maker_touch_p:g} {split_name}: fills={m['fills']} "
            f"net=${m['net_pnl_usd']:.2f} maxDD={m['max_dd_usd']:.2f} "
            f"sharpe={m['sharpe_like']:.3f}",
            flush=True,
        )
    row["vs_baseline"] = _gate(row["holdout"], is_baseline=is_baseline)
    row["gate_pass"] = bool(row["vs_baseline"]["gate_pass"])
    return row


def _candidate_specs() -> list[dict[str, Any]]:
    """Single-knob candidates + baseline twin (max_pos=1, shared depth 0.01/0.03)."""
    return [
        {
            "label": "baseline_+8/-4_to=15m_flow_on",
            "family": "baseline",
            "is_baseline_twin": True,
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 15,
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.60,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
        {
            "label": "timeout_30m",
            "family": "timeout",
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 30,
            },
        },
        {
            "label": "timeout_45m",
            "family": "timeout",
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 45,
            },
        },
        {
            "label": "flow_off",
            "family": "flow",
            "overlays": {
                "sell_flow_arm": False,
                "sell_share_5m_min": 0.60,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
        {
            "label": "share=0.55_ratio=1.5",
            "family": "flow",
            "overlays": {
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.55,
                "sell_vol_ratio_min": 1.5,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
        {
            "label": "share=0.55_ratio=2",
            "family": "flow",
            "overlays": {
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.55,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
    ]


def _combo_specs() -> list[dict[str, Any]]:
    """Cheap best-single pairs (timeout 30m × top flow levers)."""
    return [
        {
            "label": "timeout_30m+flow_off",
            "family": "combo",
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 30,
                "sell_flow_arm": False,
                "sell_share_5m_min": 0.60,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
        {
            "label": "timeout_30m+share=0.55_ratio=1.5",
            "family": "combo",
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 30,
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.55,
                "sell_vol_ratio_min": 1.5,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
        {
            "label": "timeout_30m+share=0.55_ratio=2",
            "family": "combo",
            "overlays": {
                "exit_trail_activate_bps": 8.0,
                "exit_trail_bps": 4.0,
                "exit_horizon_m": 30,
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.55,
                "sell_vol_ratio_min": 2.0,
                "min_flow_vol_5m": 0.0,
                "sell_flow_deepest_only": False,
            },
        },
    ]


def _fmt_split(m: dict[str, Any]) -> str:
    return (
        f"{m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f} / "
        f"{m['sharpe_like']:.2f} / {m['fills']}"
    )


def _robust_across_p(by_p: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Gate must pass at prior p=0.7; also report whether all p ∈ {0.5,0.7,0.9} pass."""
    p07 = by_p.get("0.7") or {}
    gates = {p: bool((by_p.get(p) or {}).get("gate_pass")) for p in ("0.5", "0.7", "0.9")}
    return {
        "gate_at_0.7": bool(p07.get("gate_pass")),
        "gate_all_p": all(gates.values()),
        "gates": gates,
        "holdout_net_min_across_p": min(
            float(by_p[p]["holdout"]["net_pnl_usd"]) for p in by_p
        ),
        "holdout_maxdd_worst_across_p": min(
            float(by_p[p]["holdout"]["max_dd_usd"]) for p in by_p
        ),
    }


def write_md(payload: dict[str, Any]) -> None:
    data = payload.get("data_reality") or {}
    lines = [
        "# Futures timeout / flow follow-up (calibrated + sensitivity)",
        "",
        "**Scope:** offline re-score of promote-interest levers — timeout 30m/45m, "
        "`flow_off`, looser share 0.55 — under `fill_profile=calibrated` with "
        "`maker_touch_p ∈ {0.5, 0.7, 0.9}`. Live deploy untouched (no systemd).",
        "",
        f"**Train / holdout:** {TRAIN_START} → {TRAIN_END} / {TRAIN_END} → {HOLDOUT_END}",
        f"**Baseline gate:** calibrated holdout net ${BASELINE_HOLDOUT_NET:.2f} / "
        f"maxDD {BASELINE_HOLDOUT_MAXDD:.2f} (prior maker_touch_p=0.7)",
        "**Book:** full10, max_pos=1, shared depth 0.01/0.03, trail +8/−4",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        "",
        "## Data reality (live fills)",
        "",
        f"- `logs/futures_trades.jsonl`: **N={data.get('n_trades', 0)}** closed trades",
        f"- entry maker/taker: **{data.get('entry_maker', 0)}** / "
        f"**{data.get('entry_taker', 0)}**; exit all taker={data.get('exit_taker', 0)}",
        f"- `arm_ts` (and related arm telemetry) on jsonl rows: **{data.get('arm_ts_n', 0)}**",
        f"- closed trades after futures-live restart (~02:50 Aug 10): "
        f"**{data.get('post_restart_closed', 0)}**",
        f"- post-restart ENTRY placements logged with `mid_at_arm`: "
        f"**{data.get('post_restart_mid_at_arm', 0)}** (unfilled camps → journals only)",
        "",
        "**Have:** maker/taker labels on 6 historical closed trades (all backfill, "
        "pre-telemetry); live is arming and logging `mid_at_arm`/`depth` on ENTRY.",
        "",
        "**Don't have for calibrating flow or timeout:** post-restart closed fills "
        "with `arm_ts` / `time_to_fill_s` / `limit_px` / `depth_at_arm`; unfilled camp "
        "durations or flow-gate reject rates in jsonl (only cycle journals). "
        f"N≪{30} → calibrated fill prior still dominates.",
        "",
        "## Singles (train + holdout @ each maker_touch_p)",
        "",
        "Cells show `net / maxDD / sharpe / fills`. Gate = holdout net **and** maxDD "
        "beat baseline at that p (vs fixed $37.80 / −2.14).",
        "",
    ]

    # Singles table per p
    for p in SENSITIVITY_P:
        lines += [
            f"### maker_touch_p = {p:g}",
            "",
            "| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | "
            "Δholdout net | gate |",
            "|-------|--------------------------:|----------------------------:|"
            "-------------:|:----:|",
        ]
        for cell in payload["singles"]:
            by_p = cell["by_p"][f"{p:g}"]
            tr, ho, vs = by_p["train"], by_p["holdout"], by_p["vs_baseline"]
            gate = (
                "—"
                if cell.get("is_baseline_twin")
                else ("Y" if by_p["gate_pass"] else "N")
            )
            lines.append(
                f"| {cell['label']} | {_fmt_split(tr)} | {_fmt_split(ho)} | "
                f"{vs['holdout_net_delta']:+.2f} | {gate} |"
            )
        lines.append("")

    lines += [
        "## Combos (timeout 30m × flow levers)",
        "",
    ]
    for p in SENSITIVITY_P:
        lines += [
            f"### maker_touch_p = {p:g}",
            "",
            "| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | "
            "Δholdout net | gate |",
            "|-------|--------------------------:|----------------------------:|"
            "-------------:|:----:|",
        ]
        for cell in payload["combos"]:
            by_p = cell["by_p"][f"{p:g}"]
            tr, ho, vs = by_p["train"], by_p["holdout"], by_p["vs_baseline"]
            lines.append(
                f"| {cell['label']} | {_fmt_split(tr)} | {_fmt_split(ho)} | "
                f"{vs['holdout_net_delta']:+.2f} | "
                f"{'Y' if by_p['gate_pass'] else 'N'} |"
            )
        lines.append("")

    lines += [
        "## Robustness summary (across maker_touch_p)",
        "",
        "| label | gate@0.7 | gate all p | holdout net min | holdout maxDD worst |",
        "|-------|:--------:|:----------:|----------------:|--------------------:|",
    ]
    for cell in payload["singles"] + payload["combos"]:
        if cell.get("is_baseline_twin"):
            continue
        r = cell["robust"]
        lines.append(
            f"| {cell['label']} | {'Y' if r['gate_at_0.7'] else 'N'} | "
            f"{'Y' if r['gate_all_p'] else 'N'} | "
            f"{r['holdout_net_min_across_p']:.2f} | "
            f"{r['holdout_maxdd_worst_across_p']:.2f} |"
        )

    rec = payload.get("recommendation") or {}
    lines += [
        "",
        "## Recommendation",
        "",
        rec.get("summary", "No paper candidate."),
        "",
        f"- **Paper first (one change):** `{rec.get('paper_candidate', '—')}`",
        f"- **Why:** {rec.get('why', '—')}",
        f"- **Not yet:** {rec.get('not_yet', 'live systemd / restart')}",
        "",
        "Related: [`FUTURES_DEPTH_EXIT_FLOW.md`](FUTURES_DEPTH_EXIT_FLOW.md), "
        "[`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD}", flush=True)


def _live_data_reality() -> dict[str, Any]:
    import re
    from collections import Counter

    trades_path = RESEARCH.parent / "logs" / "futures_trades.jsonl"
    log_path = RESEARCH.parent / "logs" / "stink-futures-live.log"
    rows: list[dict[str, Any]] = []
    if trades_path.is_file():
        for line in trades_path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    entry = Counter(r.get("entry_fill_type") for r in rows)
    exit_ = Counter(r.get("exit_fill_type") for r in rows)
    arm_ts_n = sum(1 for r in rows if r.get("arm_ts") is not None)
    # 02:50:28 CEST = 00:50:28 UTC on 2026-08-10
    restart_ts = datetime(2026, 8, 10, 0, 50, 28, tzinfo=timezone.utc).timestamp()
    post_closed = sum(
        1
        for r in rows
        if float(r.get("exit_ts") or r.get("entry_ts") or 0) >= restart_ts
    )
    post_mid = 0
    if log_path.is_file():
        log = log_path.read_text(errors="replace")
        parts = log.split("02:50:28", 1)
        post = parts[1] if len(parts) == 2 else ""
        post_mid = len(re.findall(r"mid_at_arm", post))
    return {
        "n_trades": len(rows),
        "entry_maker": int(entry.get("maker", 0)),
        "entry_taker": int(entry.get("taker", 0)),
        "exit_taker": int(exit_.get("taker", 0)),
        "arm_ts_n": arm_ts_n,
        "post_restart_closed": post_closed,
        "post_restart_mid_at_arm": post_mid,
        "restart": "2026-08-10T02:50:28+02:00",
    }


def _pick_paper_candidate(
    singles: list[dict[str, Any]], combos: list[dict[str, Any]]
) -> dict[str, Any]:
    """One clear paper candidate: prefer executable single that is robust @0.7.

    Prefer timeout_30m over flow_off for first paper (smaller behavior change;
    keeps intentional flow arm). Prefer singles over combos.
    """
    ranked = []
    for cell in singles:
        if cell.get("is_baseline_twin"):
            continue
        p07 = cell["by_p"]["0.7"]
        if not p07.get("gate_pass"):
            continue
        # Prefer smaller behavioral change + robust DD
        priority = {
            "timeout_30m": 0,
            "share=0.55_ratio=1.5": 1,
            "share=0.55_ratio=2": 2,
            "timeout_45m": 3,
            "flow_off": 4,
        }.get(cell["label"], 9)
        ranked.append(
            (
                priority,
                -float(p07["holdout"]["net_pnl_usd"]),
                -float(p07["holdout"]["max_dd_usd"]),
                cell,
            )
        )
    if not ranked:
        return {
            "paper_candidate": "none",
            "summary": "No single lever cleared calibrated holdout gate at p=0.7.",
            "why": "See tables.",
            "not_yet": "Do not change live; wait for N≥30 fills.",
        }
    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    best = ranked[0][3]
    p07 = best["by_p"]["0.7"]
    robust = best["robust"]
    # Note combos only if they clearly beat the single on net without worse DD.
    combo_note = ""
    for c in combos:
        cp = c["by_p"]["0.7"]
        if (
            cp.get("gate_pass")
            and float(cp["holdout"]["net_pnl_usd"])
            > float(p07["holdout"]["net_pnl_usd"]) + 2.0
            and float(cp["holdout"]["max_dd_usd"])
            >= float(p07["holdout"]["max_dd_usd"]) - 0.2
        ):
            combo_note = (
                f" Combo `{c['label']}` is stronger on sim net "
                f"(${cp['holdout']['net_pnl_usd']:.2f}) but stack only after the "
                f"single papers."
            )
            break
    why = (
        f"At prior p=0.7 holdout ${_fmt_holdout(p07)}; "
        f"gate_all_p={'Y' if robust['gate_all_p'] else 'N'} "
        f"(net_min_across_p=${robust['holdout_net_min_across_p']:.2f}, "
        f"worstDD={robust['holdout_maxdd_worst_across_p']:.2f}). "
        f"Smallest meaningful exit change vs baseline 15m."
        + combo_note
    )
    if best["label"] == "flow_off":
        why = (
            f"Largest sim lift (${p07['holdout']['net_pnl_usd']:.2f}) but turns off "
            f"intentional live flow arm — prefer timeout_30m first if available."
        )
    summary = (
        f"Paper **`{best['label']}`** first when live N allows a paper/tiny soak; "
        f"do not edit systemd until N≥30 + paper sessions."
    )
    return {
        "paper_candidate": best["label"],
        "summary": summary,
        "why": why,
        "not_yet": "No live restart / systemd / pairs / depth / flow edits.",
        "holdout_p07": p07["holdout"],
        "robust": robust,
    }


def _fmt_holdout(by_p_cell: dict[str, Any]) -> str:
    ho = by_p_cell["holdout"]
    return (
        f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f} "
        f"(sharpe {ho['sharpe_like']:.2f}, fills {ho['fills']})"
    )


def run(*, append_ledger: bool = True) -> dict[str, Any]:
    t0 = time.time()
    data_reality = _live_data_reality()
    print("=== Data reality ===", json.dumps(data_reality), flush=True)

    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(f"=== Load book ({len(symbols)}) ===", flush=True)
    seed_states, load_notes = _load_states(
        symbols, start=TRAIN_START, end=HOLDOUT_END, params=params
    )
    loaded = [st.pair for st in seed_states]
    symbols = tuple(loaded)
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    cache = deflow.StateCache(params, btc_mid=btc_mid)
    for st in seed_states:
        cache._cache[(st.pair, 0.01, 0.03)] = st

    train_st, hold_st = cache.book(symbols, min_depth=0.01, max_depth=0.03)

    def score_spec(spec: dict[str, Any]) -> dict[str, Any]:
        print(f"\n=== {spec['label']} ===", flush=True)
        run_p = params.with_updates(**spec["overlays"])
        by_p: dict[str, Any] = {}
        for p in SENSITIVITY_P:
            by_p[f"{p:g}"] = _score(
                train_st,
                hold_st,
                run_p,
                maker_touch_p=p,
                is_baseline=bool(spec.get("is_baseline_twin")),
            )
        cell = {
            "label": spec["label"],
            "family": spec["family"],
            "overlays": spec["overlays"],
            "is_baseline_twin": bool(spec.get("is_baseline_twin")),
            "by_p": by_p,
            "robust": _robust_across_p(by_p),
        }
        return cell

    singles = [score_spec(s) for s in _candidate_specs()]
    combos = [score_spec(s) for s in _combo_specs()]
    recommendation = _pick_paper_candidate(singles, combos)

    # Ledger scores: paper candidate at p=0.7 calibrated (+ pending others)
    paper = recommendation.get("paper_candidate") or "timeout_30m"
    paper_cell = next(
        (c for c in singles + combos if c["label"] == paper),
        singles[1] if len(singles) > 1 else singles[0],
    )
    p07 = paper_cell["by_p"]["0.7"]
    scores = {
        "train": {
            "optimistic": {"status": "pending"},
            "live_like": {"status": "pending"},
            "calibrated": {**p07["train"], "status": "ok", "maker_touch_p": 0.7},
        },
        "holdout": {
            "optimistic": {"status": "pending"},
            "live_like": {"status": "pending"},
            "calibrated": {**p07["holdout"], "status": "ok", "maker_touch_p": 0.7},
        },
    }
    gate = {
        "promote": False,
        "fill_profile": "calibrated",
        "reason": (
            f"sim interest `{paper}` holdout "
            f"${p07['holdout']['net_pnl_usd']:.2f}/{p07['holdout']['max_dd_usd']:.2f}; "
            f"paper only — live N={data_reality['n_trades']}≪30, no systemd"
        ),
        "gate_pass_sim": bool(p07.get("gate_pass")),
    }

    payload = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "timeout_flow_followup",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": list(symbols),
        "baseline_calibrated_holdout": {
            "net_pnl_usd": BASELINE_HOLDOUT_NET,
            "max_dd_usd": BASELINE_HOLDOUT_MAXDD,
        },
        "sensitivity_maker_touch_p": list(SENSITIVITY_P),
        "data_reality": data_reality,
        "singles": singles,
        "combos": combos,
        "recommendation": recommendation,
        "scores": scores,
        "gate": gate,
        "load_notes": load_notes,
        "report_md": OUT_MD.name,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    write_md(payload)

    if append_ledger:
        note = (
            f"Paper candidate `{paper}` @p=0.7 holdout "
            f"${p07['holdout']['net_pnl_usd']:.2f}/{p07['holdout']['max_dd_usd']:.2f}; "
            f"sens p∈{{0.5,0.7,0.9}}; live N={data_reality['n_trades']} "
            f"arm_ts=0 post-restart closed=0. No systemd."
        )
        harness.append_ledger_row(
            exp="timeout_flow_followup",
            note=note.replace("|", "/"),
            scores=scores,
            gate=gate,
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
            date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args(argv)
    run(append_ledger=not args.no_ledger)


if __name__ == "__main__":
    main()
