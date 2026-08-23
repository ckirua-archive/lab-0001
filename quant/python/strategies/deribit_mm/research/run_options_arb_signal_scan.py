#!/usr/bin/env python3
"""Signal-only Deribit options arb battery (PCP / box / calendar / fly / IV-RV).

No LIVE. No options OE. Does not touch deribit-mm paper/LIVE units.

Reproduce:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/run_options_arb_signal_scan.py \\
      --windows 6 --interval-s 30 --use-existing-snaps

CH ``deribit_btc`` has futures/DVOL only — options pulled from public REST.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research"))

from options_arb.data import (  # noqa: E402
    DEFAULT_SNAP_DIR,
    fetch_instruments,
    fetch_live_snapshot,
    load_snapshots_dir,
    save_snapshot,
)
from options_arb.fees import FeeSchedule  # noqa: E402
from options_arb.scan import collect_windows, run_battery  # noqa: E402
from options_arb import scan as scan_mod  # noqa: E402


def write_markdown(summary: dict, path: Path) -> None:
    fees = summary.get("fees") or {}
    cov = summary.get("coverage") or {}
    lines = []
    lines.append("# Deribit options arb — signal scan\n")
    lines.append(
        "**Scope:** signal / research only. No LIVE. No options order entry. "
        "Futures MM paper/LIVE units untouched.\n"
    )
    lines.append("## Data coverage\n")
    lines.append(
        f"- ClickHouse `deribit_btc` options books: **{cov.get('options_books', 0)}** "
        f"(gap documented — public REST used for options).\n"
    )
    if cov.get("futures"):
        lines.append(f"- CH futures instruments with books: **{len(cov['futures'])}**.\n")
    if cov.get("dvol_rows"):
        lines.append(
            f"- CH DVOL rows: **{cov['dvol_rows']}** "
            f"({cov.get('dvol_start')} → {cov.get('dvol_end')}).\n"
        )
    lines.append(
        f"- Live / snapshot windows: **{summary.get('n_windows')}** "
        f"(splits={summary.get('splits')}).\n"
    )
    lines.append(
        f"- Option signals emitted: **{summary.get('signals_n')}**.\n"
    )
    tr = summary.get("trades_residual") or {}
    if tr:
        lines.append(
            f"- Public option trades pulled: **{tr.get('n_trades_pulled', 'n/a')}**; "
            f"paired C/P residuals n={tr.get('n')} "
            f"(span_days≈{tr.get('n_days_span')}).\n"
        )

    lines.append("\n## Fee assumptions (standard tier, Aug 2026)\n")
    lines.append(
        f"- Futures/perp: maker **{fees.get('fut_maker_bps')}** bps / "
        f"taker **{fees.get('fut_taker_bps')}** bps of underlying.\n"
    )
    lines.append(
        f"- Options: maker **{fees.get('opt_maker_bps')}** / "
        f"taker **{fees.get('opt_taker_bps')}** bps of underlying, "
        f"capped at **{100*float(fees.get('opt_premium_cap', 0.125)):.1f}%** of premium.\n"
    )
    lines.append(
        "- Economics: **mid** vs **touch (taker)** vs optimistic **maker join**; "
        "size capped by displayed L1 (or 0.1 BTC proxy on summaries).\n"
    )

    lines.append("\n## Per-structure verdicts (holdout when available)\n")
    lines.append(
        "| structure | verdict | n | surv taker | med after-taker bps | mean | capacity $ |\n"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|\n")
    for row in summary.get("ranked") or []:
        lines.append(
            f"| `{row['structure']}` | **{row['verdict']}** | {row.get('n')} | "
            f"{_pct(row.get('survival_taker'))} | "
            f"{_num(row.get('median_edge_after_taker_bps'))} | "
            f"{_num(row.get('mean_edge_after_taker_bps'))} | "
            f"{_num(row.get('median_capacity_usd'), 0)} |\n"
        )

    lines.append("\n## Ranked opportunities\n")
    for i, row in enumerate(summary.get("ranked") or [], 1):
        lines.append(
            f"{i}. `{row['structure']}` — {row['verdict']} "
            f"(med after-taker {_num(row.get('median_edge_after_taker_bps'))} bps, "
            f"surv {_pct(row.get('survival_taker'))})\n"
        )

    lines.append("\n## Fade proxy (multi-window)\n")
    fade = (summary.get("fade") or {}).get("fade") or {}
    if not fade:
        lines.append("- Insufficient windows for fade.\n")
    else:
        for h, block in fade.items():
            lines.append(
                f"- {h}: n={block.get('n')}, still_pos={block.get('still_pos')}, "
                f"fade_rate={_pct(block.get('fade_rate'))}, "
                f"mean_delta_bps={_num(block.get('mean_delta_bps'))}\n"
            )

    iv = summary.get("iv_rv") or {}
    lines.append("\n## IV vs RV (vol premium — NOT hard arb)\n")
    lines.append(
        f"- DVOL latest: **{_num(iv.get('dvol_latest_pct'))}%**; "
        f"RV24: **{_num(iv.get('rv_24h_pct'))}%**; "
        f"premium: **{_num(iv.get('premium_vs_rv24_pp'))}** pp; "
        f"verdict **{iv.get('verdict')}**.\n"
    )

    fut = summary.get("futures_term_ch") or {}
    lines.append("\n## CH futures calendar (no options)\n")
    lines.append(
        f"- n={fut.get('n')}, median adjacent calendar "
        f"{_num(fut.get('median_calendar_bps'))} bps "
        f"(std {_num(fut.get('std_calendar_bps'))}).\n"
    )

    lines.append("\n## Promote criteria (future paper scanner unit)\n")
    for c in (summary.get("promote_criteria") or {}).get("paper_scanner_unit_if") or []:
        lines.append(f"- {c}\n")
    best = (summary.get("promote_criteria") or {}).get("current_best") or []
    if best:
        lines.append("\n### Current CONDITIONAL/PASS\n")
        for b in best:
            lines.append(
                f"- `{b['structure']}`: {b['verdict']} "
                f"(holdout med={_num(b.get('holdout_med_bps'))}, "
                f"surv={_pct(b.get('holdout_surv'))})\n"
            )
    else:
        lines.append("\n**Nothing deserves a paper scanner unit yet.**\n")

    lines.append("\n## Paths\n")
    for k, v in (summary.get("paths") or {}).items():
        lines.append(f"- `{k}`: `{v}`\n")
    lines.append(
        f"- Markdown: `{path}`\n"
        f"- Notebook: `notebooks/options_arb_signal_scan.ipynb`\n"
    )
    lines.append(
        "\n## Ruthless read\n"
        "Kill weak ideas: if after-cost touch median is ≤0 or survival ≪ promote bar, "
        "structure is FAIL regardless of mid-only mirages. Mid edges without touch+fees "
        "are vanity. IV−RV is carry, not arb.\n"
    )
    path.write_text("".join(lines), encoding="utf-8")


def _num(x, nd=2):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _pct(x):
    if x is None:
        return "n/a"
    try:
        return f"{100*float(x):.1f}%"
    except (TypeError, ValueError):
        return str(x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=int, default=6, help="Live snapshot windows to collect")
    ap.add_argument("--interval-s", type=float, default=30.0, help="Seconds between live windows")
    ap.add_argument(
        "--use-existing-snaps",
        action="store_true",
        help="Load snapshots from snap-dir instead of / in addition to collecting",
    )
    ap.add_argument(
        "--snap-dir",
        type=Path,
        default=DEFAULT_SNAP_DIR,
        help="Directory for snap_*.json",
    )
    ap.add_argument("--book-top", type=int, default=50, help="Top-OI options to enrich with L1 sizes")
    ap.add_argument("--no-trades", action="store_true", help="Skip multi-day public trades pull")
    ap.add_argument(
        "--out-prefix",
        type=Path,
        default=REPO / "research" / "out" / "options_arb",
    )
    ap.add_argument(
        "--md-path",
        type=Path,
        default=REPO / "research" / "OPTIONS_ARB_SIGNAL_SCAN.md",
    )
    args = ap.parse_args()

    t0 = time.time()
    snaps = []
    if args.use_existing_snaps and args.snap_dir.exists():
        existing = load_snapshots_dir(args.snap_dir)
        print(f"[load] {len(existing)} existing snapshots from {args.snap_dir}", flush=True)
        snaps.extend(existing)

    need = max(0, args.windows - len(snaps))
    if need > 0 or not args.use_existing_snaps:
        n_collect = args.windows if not args.use_existing_snaps else need
        if n_collect > 0:
            print(f"[collect] fetching {n_collect} live windows…", flush=True)
            snaps.extend(
                collect_windows(
                    n_windows=n_collect,
                    interval_s=args.interval_s,
                    snap_dir=args.snap_dir,
                    book_top=args.book_top,
                )
            )

    if not snaps:
        # always at least one
        meta = fetch_instruments("BTC")
        snap = fetch_live_snapshot(meta=meta, include_order_book_top=args.book_top, window_i=0)
        save_snapshot(snap, args.snap_dir / f"snap_{snap.ts_ms}.json")
        snaps = [snap]

    # de-dup by ts
    uniq = {}
    for s in snaps:
        uniq[s.ts_ms] = s
    snaps = [uniq[k] for k in sorted(uniq)]
    print(f"[run] {len(snaps)} windows, scanning…", flush=True)

    summary = run_battery(
        snaps=snaps,
        fees=FeeSchedule(),
        out_prefix=args.out_prefix,
        collect_trades=not args.no_trades,
    )
    write_markdown(summary, args.md_path)
    summary["elapsed_s"] = time.time() - t0
    # refresh json with elapsed
    Path(str(args.out_prefix) + "_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({"ranked": summary["ranked"], "paths": summary.get("paths"), "md": str(args.md_path)}, indent=2))
    print(f"[done] elapsed={summary['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
