"""Spot multipair: more symbols + trail 8/4 vs 12/6 with fees.

Uses local 2026Q1 trade zips. Fees via ``fee_bps`` charged both sides
(``fee_bps=2`` ≈ 4 bps round-trip notional haircut — same convention as RESULTS.md).

Offline only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from stink_quoter.live.engine import vol5_lb48_lvn_params
from stink_quoter.strategy.multipair import DEFAULT_PAIRS, run_multipair_backtest
from stink_quoter.strategy.profile_multipair_deep import (
    _build_pair_bundle,
    _metrics,
    _try_load,
)

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "spot_expand_trail_out.json"
OUT_MD = RESEARCH / "SPOT_EXPAND_TRAIL.md"

# Spot research baseline = live-like majors (HYPE excluded — held outside the bot).
PRIOR6 = tuple(p for p in DEFAULT_PAIRS if not p.upper().startswith("HYPE"))

# Extra names with 2026Q1 USD tape (aligned with PF_ graduation candidates).
# Never include HYPEUSD here.
EXTRA = (
    "ZECUSD",
    "TAOUSD",
    "SUIUSD",
    "XDGUSD",  # DOGE
    "BCHUSD",
    "UNIUSD",
    "AVAXUSD",
    "NEARUSD",
    "ENAUSD",
    "ONDOUSD",
)

TRAIL_GRID = (
    (8.0, 4.0),
    (12.0, 6.0),
    (12.0, 4.0),
    (16.0, 8.0),
)

FEE_BPS = (0.0, 2.0)  # 2 = research haircut; maker live may be lower


def _run_book(
    pairs: list[str],
    loaded: dict[str, Any],
    *,
    act: float,
    trail: float,
    fee_bps: float,
    btc_mid: float,
):
    base = vol5_lb48_lvn_params(equity_usd=100.0).with_updates(
        exit_trail_activate_bps=act,
        exit_trail_bps=trail,
        fee_bps=fee_bps,
        max_base_qty=None,
    )
    states = []
    for pair in pairs:
        b = _build_pair_bundle(
            pair,
            loaded,
            base,
            mode="lvn",
            kind="volume",
            tick_n=200,
            base_volume_v=5.0,
            lookback=48,
            bin_scale=1.0,
            btc_mid=btc_mid,
            fee_bps=fee_bps,
        )
        states.append(b["state"])
    res = run_multipair_backtest(
        states,
        base.with_updates(
            exit_trail_activate_bps=act,
            exit_trail_bps=trail,
            fee_bps=fee_bps,
        ),
    )
    return res


def run(
    *,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
) -> dict[str, Any]:
    from stink_quoter.strategy import build_dense_bars

    t0 = time.time()
    want = [p for p in dict.fromkeys([*PRIOR6, *EXTRA]) if not p.upper().startswith("HYPE")]
    print(f"=== Spot expand + trail stress {start}→{end} (no HYPE) ===", flush=True)
    print(f"candidates={want}", flush=True)

    loaded: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for pair in want:
        t1 = time.perf_counter()
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair}: {err}", flush=True)
            continue
        bars = build_dense_bars(tr, interval=1)
        mid = float(bars.close[len(bars) // 2])
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}
        print(
            f"  OK {resolved}: trades={len(tr):,} bars={len(bars):,} mid≈{mid:.4g} "
            f"({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    if "XBTUSD" not in loaded:
        raise RuntimeError("XBTUSD required")

    prior = [p for p in PRIOR6 if p in loaded]
    expanded = [p for p in want if p in loaded]
    assert not any(p.upper().startswith("HYPE") for p in expanded)
    btc_mid = float(loaded["XBTUSD"]["mid"])

    results: dict[str, Any] = {}
    for book_name, pairs in (("prior6", prior), ("expanded", expanded)):
        print(f"\n=== Book {book_name} n={len(pairs)} ===", flush=True)
        print(f"  {pairs}", flush=True)
        book_out: dict[str, Any] = {}
        for fee in FEE_BPS:
            fee_key = f"fee{fee:g}"
            fee_rows: dict[str, Any] = {}
            print(f"\n-- {book_name} {fee_key} (fee_bps={fee} each side) --", flush=True)
            for act, trail in TRAIL_GRID:
                key = f"trail_{act:g}_{trail:g}"
                t1 = time.perf_counter()
                res = _run_book(
                    pairs, loaded, act=act, trail=trail, fee_bps=fee, btc_mid=btc_mid
                )
                m = _metrics(res)
                per = {
                    p: {
                        "fills": int(res.per_pair.get(p, {}).get("fills", 0)),
                        "net_pnl_usd": float(res.per_pair.get(p, {}).get("net_pnl_usd", 0)),
                    }
                    for p in pairs
                }
                ranked = sorted(
                    ((p, per[p]["net_pnl_usd"], per[p]["fills"]) for p in pairs),
                    key=lambda x: x[1],
                    reverse=True,
                )
                fee_rows[key] = {"metrics": m, "per_pair": per, "ranked": ranked}
                print(
                    f"  {key}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                    f"bps={m['avg_pnl_bps']:.1f} maxDD={m['max_dd_usd']:.2f} "
                    f"({time.perf_counter()-t1:.1f}s)",
                    flush=True,
                )
            book_out[fee_key] = fee_rows
        results[book_name] = {"pairs": pairs, "by_fee": book_out}

    # Recommendation on expanded @ fee2 (haircut)
    exp_f2 = results["expanded"]["by_fee"]["fee2"]
    best_key = max(exp_f2, key=lambda k: exp_f2[k]["metrics"]["net_pnl_usd"])
    prior_f2_12 = results["prior6"]["by_fee"]["fee2"]["trail_12_6"]["metrics"]
    exp_f2_12 = exp_f2["trail_12_6"]["metrics"]
    exp_f2_8 = exp_f2["trail_8_4"]["metrics"]
    promote_expand = exp_f2_12["net_pnl_usd"] > prior_f2_12["net_pnl_usd"]
    promote_8_4 = exp_f2_8["net_pnl_usd"] >= exp_f2_12["net_pnl_usd"]

    # Live spot: never HYPE; suggest USDC-mapped add-ons that help under fee2
    ranked = exp_f2["trail_8_4" if promote_8_4 else "trail_12_6"]["ranked"]
    add_candidates = [
        p for p, net, _ in ranked if p not in PRIOR6 and not p.upper().startswith("HYPE") and net > 0.5
    ]

    recommendation = {
        "expand_spot_research_helps_fee2": promote_expand,
        "prefer_trail_8_4_on_expanded_fee2": promote_8_4,
        "best_trail_expanded_fee2": best_key,
        "hype_excluded": True,
        "live_spot_add_candidates_usdc_map": [
            ("XDGUSDC" if p == "XDGUSD" else p.replace("USD", "USDC"))
            for p in add_candidates[:6]
        ],
        "note": (
            "HYPE ignored for all spot research/live. fee_bps on entry+exit notional "
            "(2 ≈ 4bps RT). Check AssetPairs before widening USDC books."
        ),
    }

    out = {
        "start": start,
        "end": end,
        "skipped": skipped,
        "fee_convention": "fee_bps on entry notional + exit notional (2 ≈ 4bps RT)",
        "results": results,
        "recommendation": recommendation,
        "elapsed_s": time.time() - t0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print("\n=== Recommendation ===", flush=True)
    print(json.dumps(recommendation, indent=2), flush=True)
    print(f"wrote {OUT_JSON} {OUT_MD}", flush=True)
    return out


def _write_md(out: dict[str, Any]) -> None:
    rec = out["recommendation"]
    lines = [
        "# Spot expand + trail stress (with fees)",
        "",
        f"**Window:** {out['start']} → {out['end']}  ",
        f"**Fees:** `{out['fee_convention']}`  ",
        f"**Best expanded@fee2:** `{rec['best_trail_expanded_fee2']}`  ",
        f"**Prefer 8/4 @fee2:** {rec['prefer_trail_8_4_on_expanded_fee2']}  ",
        f"**Expanded beats prior6 @fee2 (12/6):** {rec['expand_spot_research_helps_fee2']}  ",
        f"**HYPE:** excluded from all spot books  ",
        "",
    ]
    for book in ("prior6", "expanded"):
        br = out["results"][book]
        lines += [
            f"## {book} ({len(br['pairs'])} pairs)",
            "",
            f"Pairs: {', '.join(br['pairs'])}",
            "",
        ]
        for fee_key, trails in br["by_fee"].items():
            lines += [
                f"### {fee_key}",
                "",
                "| trail | fills | win% | net_usd | avg_bps | sharpe | maxDD |",
                "|-------|------:|-----:|--------:|--------:|-------:|------:|",
            ]
            for k, row in trails.items():
                m = row["metrics"]
                lines.append(
                    f"| {k} | {m['fills']} | {100*m['win_rate']:.1f} | {m['net_pnl_usd']:.2f} | "
                    f"{m['avg_pnl_bps']:.1f} | {m['sharpe_like']:.2f} | {m['max_dd_usd']:.2f} |"
                )
            lines.append("")
        # attribution for preferred trail @ fee2
        pref = "trail_8_4" if rec["prefer_trail_8_4_on_expanded_fee2"] else "trail_12_6"
        if book == "expanded" and pref in br["by_fee"]["fee2"]:
            lines += [f"### Attribution {pref} fee2", "", "| pair | fills | net_usd |", "|------|------:|--------:|"]
            for p, net, fills in br["by_fee"]["fee2"][pref]["ranked"]:
                lines.append(f"| {p} | {fills} | {net:.2f} |")
            lines.append("")
    lines += [
        "## Live notes",
        "",
        "- **HYPE excluded** from spot research and live (held outside bot).",
        "- Do not auto-widen spot USDC until AssetPairs confirms USDC books for add-ons.",
        f"- Suggested research add-ons (USD tape → USDC map): {rec.get('live_spot_add_candidates_usdc_map')}",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
