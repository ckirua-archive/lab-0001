#!/usr/bin/env python3
"""Fit FillProfile.calibrated from live futures_trades.jsonl and rescore live config.

Offline only — does not touch live deploy / pairs / depth.
See FUTURES_RESEARCH_PROCESS.md and the futures research pipeline plan.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.sim import (
    CALIBRATED_FILL,
    CALIBRATED_MAKER_TOUCH_P_PRIOR,
    CALIBRATED_TAKER_CROSS_P_PRIOR,
    MIN_FILLS_FOR_FIT,
    FILL_PROFILES,
    resolve_fill_profile,
)
from stink_quoter.futures.experiments import slice_fut_pair

RESEARCH = Path(__file__).resolve().parent
REPO = RESEARCH.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except ImportError:
    pass

from futures_research_loop import (  # noqa: E402
    HOLDOUT_END,
    TRAIN_END,
    TRAIN_START,
    append_ledger_row,
    gate_fill_profile,
    live_baseline_params,
    load_live_book,
    score_splits,
)

DEFAULT_TRADES = REPO / "logs" / "futures_trades.jsonl"
OUT_JSON = RESEARCH / "out" / "futures_fill_calibration.json"
OUT_MD = RESEARCH / "FUTURES_FILL_CALIBRATION.md"
SENSITIVITY_P = (0.5, 0.7, 0.9)


def _load_trades(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _entry_fee_bps(row: dict[str, Any]) -> float | None:
    try:
        px = float(row["entry_px"])
        size = float(row["size"])
        fee = float(row["entry_fee"])
    except (KeyError, TypeError, ValueError):
        return None
    notional = abs(px * size)
    if notional <= 0:
        return None
    return fee / notional * 1e4


def estimate_from_trades(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Empirical maker%, fees, time_to_fill from live trade ledger."""
    n = len(rows)
    makers = 0
    takers = 0
    unknown = 0
    entry_bps: list[float] = []
    exit_bps: list[float] = []
    ttf: list[float] = []
    for r in rows:
        ft = str(r.get("entry_fill_type") or "").lower().strip()
        if ft == "maker":
            makers += 1
        elif ft == "taker":
            takers += 1
        else:
            unknown += 1
        eb = _entry_fee_bps(r)
        if eb is not None:
            entry_bps.append(eb)
        try:
            px = float(r["exit_px"])
            size = float(r["size"])
            fee = float(r["exit_fee"])
            notional = abs(px * size)
            if notional > 0:
                exit_bps.append(fee / notional * 1e4)
        except (KeyError, TypeError, ValueError):
            pass
        if "time_to_fill_s" in r and r["time_to_fill_s"] is not None:
            try:
                ttf.append(float(r["time_to_fill_s"]))
            except (TypeError, ValueError):
                pass
        elif r.get("arm_ts") is not None and r.get("entry_ts") is not None:
            try:
                ttf.append(float(r["entry_ts"]) - float(r["arm_ts"]))
            except (TypeError, ValueError):
                pass

    classified = makers + takers
    empiric_maker = (makers / classified) if classified else None
    return {
        "n_trades": n,
        "n_maker_entry": makers,
        "n_taker_entry": takers,
        "n_unknown_entry": unknown,
        "empiric_maker_share": empiric_maker,
        "median_entry_fee_bps": float(sorted(entry_bps)[len(entry_bps) // 2])
        if entry_bps
        else None,
        "mean_entry_fee_bps": float(sum(entry_bps) / len(entry_bps)) if entry_bps else None,
        "median_exit_fee_bps": float(sorted(exit_bps)[len(exit_bps) // 2])
        if exit_bps
        else None,
        "n_time_to_fill": len(ttf),
        "median_time_to_fill_s": float(sorted(ttf)[len(ttf) // 2]) if ttf else None,
        "mean_time_to_fill_s": float(sum(ttf) / len(ttf)) if ttf else None,
    }


def fit_calibrated_params(stats: dict[str, Any]) -> dict[str, Any]:
    """Map live stats → FillProfile knobs; use priors when N < MIN_FILLS_FOR_FIT."""
    n = int(stats.get("n_trades") or 0)
    used_prior = n < MIN_FILLS_FOR_FIT
    empiric = stats.get("empiric_maker_share")
    if used_prior or empiric is None:
        maker_touch_p = float(CALIBRATED_MAKER_TOUCH_P_PRIOR)
        maker_src = "prior"
    else:
        maker_touch_p = float(max(0.05, min(0.95, empiric)))
        maker_src = "empiric"

    taker_cross_p = float(CALIBRATED_TAKER_CROSS_P_PRIOR)
    # arm_delay from median place→fill lag when present; else prior 0 (mid vs live_like=1).
    arm_delay_bars = 0
    arm_src = "prior"
    med_ttf = stats.get("median_time_to_fill_s")
    if med_ttf is not None and not used_prior:
        arm_delay_bars = int(max(0, min(3, math.ceil(float(med_ttf) / 60.0))))
        arm_src = "empiric_ttf"

    fitted = resolve_fill_profile(
        "calibrated",
        arm_delay_bars=arm_delay_bars,
        post_only_reject=True,
        taker_cross_fill=False,
        maker_touch_p=maker_touch_p,
        taker_cross_p=taker_cross_p,
    )
    return {
        "used_prior": used_prior,
        "min_fills_for_fit": MIN_FILLS_FOR_FIT,
        "maker_touch_p_source": maker_src,
        "arm_delay_source": arm_src,
        "params": {
            "name": fitted.name,
            "arm_delay_bars": fitted.arm_delay_bars,
            "post_only_reject": fitted.post_only_reject,
            "taker_cross_fill": fitted.taker_cross_fill,
            "maker_touch_p": fitted.maker_touch_p,
            "taker_cross_p": fitted.taker_cross_p,
        },
        "sim_default": {
            "name": CALIBRATED_FILL.name,
            "arm_delay_bars": CALIBRATED_FILL.arm_delay_bars,
            "post_only_reject": CALIBRATED_FILL.post_only_reject,
            "taker_cross_fill": CALIBRATED_FILL.taker_cross_fill,
            "maker_touch_p": CALIBRATED_FILL.maker_touch_p,
            "taker_cross_p": CALIBRATED_FILL.taker_cross_p,
        },
        "note": (
            f"N={n} < {MIN_FILLS_FOR_FIT}: conservative priors "
            f"(maker_touch_p={CALIBRATED_MAKER_TOUCH_P_PRIOR}, taker_cross_p="
            f"{CALIBRATED_TAKER_CROSS_P_PRIOR}); do not claim precision"
            if used_prior
            else f"fitted from N={n} live fills"
        ),
    }


def _run_with_profile(states, params, *, fill_profile: str | Any, max_pos: int = 1):
    from stink_quoter.futures.sim import run_futures_backtest

    pp = params.with_updates(max_positions=int(max_pos))
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=int(max_pos),
        fill_profile=fill_profile,
    )


def _metrics(res) -> dict[str, Any]:
    from stink_quoter.futures.experiments import _row

    row = _row(res)
    return {
        "status": "ok",
        "fills": int(row["fills"]),
        "win_rate": float(row["win_rate"]),
        "net_pnl_usd": float(row["net_pnl_usd"]),
        "avg_pnl_bps": float(row["avg_pnl_bps"]),
        "sharpe_like": float(row["sharpe_like"]),
        "max_dd_usd": float(row["max_dd_usd"]),
        "fees_usd": float(row["fees_usd"]),
        "funding_usd": float(row["funding_usd"]),
        "long_fills": int(row["long_fills"]),
        "short_fills": int(row["short_fills"]),
        "avg_hold_m": float(row.get("avg_hold_m") or 0.0),
    }


def score_sensitivity(
    train_states,
    hold_states,
    params,
    *,
    base_params: dict[str, Any],
    ps: tuple[float, ...] = SENSITIVITY_P,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p_m in ps:
        fp = resolve_fill_profile(
            "calibrated",
            arm_delay_bars=int(base_params["arm_delay_bars"]),
            post_only_reject=bool(base_params["post_only_reject"]),
            taker_cross_fill=False,
            maker_touch_p=float(p_m),
            taker_cross_p=float(base_params["taker_cross_p"]),
        )
        key = f"maker_touch_p={p_m:g}"
        print(f"\n=== Sensitivity {key} ===", flush=True)
        split_scores: dict[str, Any] = {}
        for split_name, sts in (("train", train_states), ("holdout", hold_states)):
            res = _run_with_profile(sts, params, fill_profile=fp)
            m = _metrics(res)
            split_scores[split_name] = m
            print(
                f"  {split_name}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} fees={m['fees_usd']:.2f}",
                flush=True,
            )
        out[key] = split_scores
    return out


def write_markdown(payload: dict[str, Any]) -> None:
    stats = payload["live_stats"]
    fit = payload["fit"]
    params = fit["params"]
    scores = payload["scores"]
    sens = payload.get("sensitivity") or {}

    def cell(block: dict[str, Any] | None) -> str:
        if not block or block.get("status") != "ok":
            return "pending"
        return (
            f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f} "
            f"(fills={block['fills']}, fees={block['fees_usd']:.2f})"
        )

    lines = [
        "# Futures fill calibration",
        "",
        "**Scope:** fit `FillProfile.calibrated` from live trades; rescore current "
        "live config on train/holdout. Live deploy untouched.",
        "",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']}s)",
        "",
        "## Live sample",
        "",
        f"- Source: `{payload['trades_path']}`",
        f"- N trades: **{stats['n_trades']}** "
        f"(maker entry={stats['n_maker_entry']}, taker entry={stats['n_taker_entry']})",
        (
            "- Empiric maker share: n/a"
            if stats["empiric_maker_share"] is None
            else f"- Empiric maker share: {100.0 * stats['empiric_maker_share']:.1f}%"
        ),
        (
            "- Median entry fee: n/a"
            if stats["median_entry_fee_bps"] is None
            else f"- Median entry fee: {stats['median_entry_fee_bps']:.2f} bps"
        ),
        f"- time_to_fill samples: {stats['n_time_to_fill']}"
        + (
            f" (median {stats['median_time_to_fill_s']:.1f}s)"
            if stats.get("median_time_to_fill_s") is not None
            else " (field not yet in ledger — arm_ts telemetry pending)"
        ),
        "",
        f"**Fit note:** {fit['note']}",
        "",
        "## Calibrated params",
        "",
        "| knob | value | source |",
        "|------|------:|--------|",
        f"| arm_delay_bars | {params['arm_delay_bars']} | {fit['arm_delay_source']} |",
        f"| post_only_reject | {params['post_only_reject']} | fixed |",
        f"| taker_cross_fill | {params['taker_cross_fill']} | fixed (probabilistic path) |",
        f"| maker_touch_p | {params['maker_touch_p']} | {fit['maker_touch_p_source']} |",
        f"| taker_cross_p | {params['taker_cross_p']} | prior |",
        "",
        "Sim default `FILL_PROFILES[\"calibrated\"]` matches these priors when N is small.",
        "",
        "## Live config rescore (train / holdout)",
        "",
        "| split / profile | net / maxDD (fills, fees) |",
        "|-----------------|--------------------------:|",
    ]
    for split in ("train", "holdout"):
        for fp in ("optimistic", "live_like", "calibrated"):
            lines.append(f"| {split}/{fp} | {cell((scores.get(split) or {}).get(fp))} |")

    lines += [
        "",
        "## Sensitivity (`maker_touch_p` ∈ {0.5, 0.7, 0.9})",
        "",
        "| maker_touch_p | train net/maxDD | holdout net/maxDD |",
        "|--------------:|----------------:|------------------:|",
    ]
    for p_m in SENSITIVITY_P:
        key = f"maker_touch_p={p_m:g}"
        block = sens.get(key) or {}
        tr = block.get("train") or {}
        ho = block.get("holdout") or {}
        lines.append(
            f"| {p_m:g} | {cell(tr)} | {cell(ho)} |"
        )

    cal_tr = (scores.get("train") or {}).get("calibrated") or {}
    cal_ho = (scores.get("holdout") or {}).get("calibrated") or {}
    ll_tr = (scores.get("train") or {}).get("live_like") or {}
    ll_ho = (scores.get("holdout") or {}).get("live_like") or {}
    lines += [
        "",
        "## Top line vs `live_like`",
        "",
    ]
    if cal_tr.get("status") == "ok" and ll_tr.get("status") == "ok":
        lines.append(
            f"- **Train calibrated:** net ${cal_tr['net_pnl_usd']:.2f}, "
            f"maxDD ${cal_tr['max_dd_usd']:.2f}, fills={cal_tr['fills']} "
            f"(live_like net ${ll_tr['net_pnl_usd']:.2f})"
        )
    if cal_ho.get("status") == "ok" and ll_ho.get("status") == "ok":
        lines.append(
            f"- **Holdout calibrated:** net ${cal_ho['net_pnl_usd']:.2f}, "
            f"maxDD ${cal_ho['max_dd_usd']:.2f}, fills={cal_ho['fills']} "
            f"(live_like net ${ll_ho['net_pnl_usd']:.2f})"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Probabilistic path: on touch, fill as maker with `maker_touch_p`; "
        "if miss and bar trades through, fill as taker with `taker_cross_p` "
        "(not blunt `taker_cross_fill`).",
        "- Until N≥30 and arm_ts/time_to_fill telemetry accumulates, treat "
        "calibrated as a **prior + sensitivity** band, not a precise live forecast.",
        "- Gate profile is now `calibrated` when registered in sim "
        f"(gate_fill_profile → `{gate_fill_profile()}`).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def run(*, trades_path: Path, append_ledger: bool = True, skip_backtest: bool = False) -> dict[str, Any]:
    t0 = time.time()
    rows = _load_trades(trades_path)
    stats = estimate_from_trades(rows)
    fit = fit_calibrated_params(stats)
    print(
        f"Live N={stats['n_trades']} maker%="
        f"{'n/a' if stats['empiric_maker_share'] is None else f'{100*stats['empiric_maker_share']:.1f}%'} "
        f"→ maker_touch_p={fit['params']['maker_touch_p']} "
        f"({'prior' if fit['used_prior'] else 'fit'})",
        flush=True,
    )

    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    sensitivity: dict[str, Any] = {}
    loaded: list[str] = []
    load_notes: list[str] = []

    if not skip_backtest:
        params = live_baseline_params()
        states, load_notes, loaded = load_live_book(params)
        train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]

        # Ensure sim default calibrated is used for the side-by-side scorecard.
        assert "calibrated" in FILL_PROFILES
        print("\n=== Live config × fill profiles ===", flush=True)
        scores = score_splits(train_states, hold_states, params, max_pos=1)

        # Also score fitted override if it differs from sim default (e.g. empiric).
        fitted_fp = resolve_fill_profile(
            "calibrated",
            arm_delay_bars=int(fit["params"]["arm_delay_bars"]),
            post_only_reject=bool(fit["params"]["post_only_reject"]),
            taker_cross_fill=False,
            maker_touch_p=float(fit["params"]["maker_touch_p"]),
            taker_cross_p=float(fit["params"]["taker_cross_p"]),
        )
        if fitted_fp != CALIBRATED_FILL:
            print("\n=== Fitted override (differs from sim default) ===", flush=True)
            for split_name, sts in (("train", train_states), ("holdout", hold_states)):
                m = _metrics(_run_with_profile(sts, params, fill_profile=fitted_fp))
                scores[split_name]["calibrated_fitted"] = m
                print(
                    f"  {split_name}/calibrated_fitted: fills={m['fills']} "
                    f"net=${m['net_pnl_usd']:.2f}",
                    flush=True,
                )

        sensitivity = score_sensitivity(
            train_states,
            hold_states,
            params,
            base_params=fit["params"],
        )

    gate = {
        "promote": None,
        "fill_profile": gate_fill_profile(),
        "reason": "calibration scorecard (not a promotion candidate)",
    }
    out: dict[str, Any] = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "fill_calibration",
        "trades_path": str(trades_path.relative_to(REPO))
        if trades_path.is_relative_to(REPO)
        else str(trades_path),
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": loaded,
        "live_stats": stats,
        "fit": fit,
        "scores": scores,
        "sensitivity": sensitivity,
        "gate": gate,
        "load_notes": load_notes,
        "note": (
            f"calibrated fit ({fit['maker_touch_p_source']}); "
            f"maker_touch_p={fit['params']['maker_touch_p']}"
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {OUT_JSON} ({out['elapsed_s']}s)", flush=True)
    write_markdown(out)

    if append_ledger and not skip_backtest:
        append_ledger_row(
            exp="fill_calibration",
            note=str(out["note"]),
            scores=scores,
            gate=gate,
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
            date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--trades",
        type=Path,
        default=DEFAULT_TRADES,
        help=f"path to futures_trades.jsonl (default: {DEFAULT_TRADES})",
    )
    ap.add_argument(
        "--no-ledger",
        action="store_true",
        help="do not append FUTURES_RESEARCH_LEDGER.md row",
    )
    ap.add_argument(
        "--skip-backtest",
        action="store_true",
        help="fit + write params only (no train/holdout rescore)",
    )
    args = ap.parse_args(argv)
    run(
        trades_path=args.trades,
        append_ledger=not args.no_ledger,
        skip_backtest=args.skip_backtest,
    )


if __name__ == "__main__":
    main()
