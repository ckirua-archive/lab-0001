#!/usr/bin/env python3
"""Primary hold_carry economic bakeoff (research only)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parents[1]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.carry_book.funding import PF_SYMBOLS, load_funding_for_window  # noqa: E402
from kraken_mm.research.carry_book.hold_replay import (  # noqa: E402
    ARM_NAMES,
    HoldReplayParams,
    hold_replay,
    slices,
)
from kraken_mm.research.carry_book.tape import OUT_DIR, build_carry_book_tape, tape_to_grid  # noqa: E402

OUT = OUT_DIR
JSON_OUT = OUT / "hold_carry_bakeoff_summary.json"
MD_OUT = OUT / "hold_carry_bakeoff.md"
PNG_WATERFALL = OUT / "pnl_waterfall.png"
PNG_BASIS_FUND = OUT / "basis_vs_funding.png"


def verdict(holdout: dict[str, dict], data_gate: str) -> tuple[str, str]:
    primary = holdout["hold_carry"]
    wf = primary["waterfall"]
    if data_gate != "PASS":
        return "FAIL", "data gate FAIL — economic verdict blocked"
    if primary["net_pnl_usd"] > 0 and wf["funding_pnl"] + wf["basis_mtm_pnl"] > abs(wf["execution_pnl"]):
        return "PASS", "hold_carry net positive; funding+basis exceed execution on holdout"
    if primary["net_pnl_usd"] > 0:
        return "CONDITIONAL", "hold_carry net positive but execution dominates decomposition"
  # random control should fail
    if holdout["random_entry_control"]["net_pnl_usd"] >= primary["net_pnl_usd"]:
        return "CONDITIONAL", "random control competitive — signal weak"
    return "FAIL", "hold_carry net negative after funding on holdout"


def write_plots(holdout: dict[str, dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arms = list(ARM_NAMES)
    wf = [holdout[a]["waterfall"] for a in arms]
    labels = ["funding", "basis MTM", "execution", "net"]
    x = np.arange(len(arms))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, key in enumerate(["funding_pnl", "basis_mtm_pnl", "execution_pnl", "net_pnl"]):
        vals = [row[key] for row in wf]
        ax.bar(x + (j - 1.5) * w, vals, width=w, label=labels[j])
    ax.set_xticks(x, arms, rotation=15)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("USD")
    ax.set_title("Holdout PnL waterfall")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PNG_WATERFALL, dpi=150)
    plt.close(fig)

    primary = holdout["hold_carry"]["waterfall"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["funding", "basis MTM"], [primary["funding_pnl"], primary["basis_mtm_pnl"]], color=["steelblue", "seagreen"])
    ax.set_title("hold_carry: funding vs basis (holdout)")
    ax.set_ylabel("USD")
    fig.tight_layout()
    fig.savefig(PNG_BASIS_FUND, dpi=150)
    plt.close(fig)


def write_md(payload: dict) -> None:
    v = payload["verdict"]
    hc = payload["holdout"]["hold_carry"]
    wf = hc["waterfall"]
    lines = [
        "# Hold carry economic bakeoff",
        "",
        f"Run: `{payload['run_utc']}`. Verdict: **{v}**.",
        "",
        payload["verdict_reason"],
        "",
        "## hold_carry holdout waterfall",
        "",
        f"- Net PnL: **{hc['net_pnl_usd']:.2f} USD**",
        f"- Funding: {wf['funding_pnl']:.2f}",
        f"- Basis MTM: {wf['basis_mtm_pnl']:.2f}",
        f"- Execution: {wf['execution_pnl']:.2f}",
        f"- Round trips: {hc['round_trips']}",
        "",
        "## All arms (holdout)",
        "",
        "| Arm | Net | Funding | Basis | Execution | RTs |",
        "|-----|----:|--------:|------:|----------:|----:|",
    ]
    for arm in ARM_NAMES:
        r = payload["holdout"][arm]
        w = r["waterfall"]
        lines.append(
            f"| {arm} | {r['net_pnl_usd']:.2f} | {w['funding_pnl']:.2f} | {w['basis_mtm_pnl']:.2f} | {w['execution_pnl']:.2f} | {r['round_trips']} |"
        )
    lines.extend(["", f"Data gate: `{payload['data_gate']}`", "", "**No LIVE** — research only."])
    MD_OUT.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=800)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    pages = 40 if args.smoke else args.pages

    tape = build_carry_book_tape(pages=pages, refresh=args.refresh)
    grid = tape_to_grid(tape)["grid"]
    t0_ms, t1_ms = int(tape.ts_ms[0]), int(tape.ts_ms[-1])
    funding = load_funding_for_window(PF_SYMBOLS, t0_ms, t1_ms, refresh=args.refresh)

    data_gate = "PASS"
    if tape.overlap_h < 24.0 or tape.synthetic_ff_frac > 0.20:
        data_gate = "FAIL"

    split = slices(grid)
    params = HoldReplayParams()
    results: dict[str, dict] = {}
    for split_name, g in split.items():
        if args.smoke:
            g = g.iloc[: min(500, len(g))].reset_index(drop=True)
        results[split_name] = {arm: hold_replay(arm, g, funding, params) for arm in ARM_NAMES}

    v, reason = verdict(results["holdout"], data_gate)
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "data_gate": data_gate,
        "data": {
            "overlap_h": tape.overlap_h,
            "synthetic_ff_frac": tape.synthetic_ff_frac,
            "real_ff_frac": tape.real_ff_frac,
            "gaps": list(tape.gaps),
        },
        "holdout": results["holdout"],
        "train": {a: results["train"][a]["net_pnl_usd"] for a in ARM_NAMES},
        "validation": {a: results["validation"][a]["net_pnl_usd"] for a in ARM_NAMES},
        "verdict": v,
        "verdict_reason": reason,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    write_plots(results["holdout"])
    write_md(payload)
    hc = results["holdout"]["hold_carry"]
    print(json.dumps({"verdict": v, "net_pnl": hc["net_pnl_usd"], "waterfall": hc["waterfall"], "json": str(JSON_OUT)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
