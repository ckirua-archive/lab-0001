#!/usr/bin/env python3
"""HYPE slow HMA grid + inventory bakeoff. Research / sims only (no LIVE)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from hype_mm.research.harvest import fetch_public_candles
from hype_mm.research.slow_grid_inventory import (
    DEFAULT_N,
    DEFAULT_STEP_S,
    QMAX_COIN,
    SOFT_FRAC,
    STEP_SWEEP,
    named_grid_arms,
    pick_best_grid,
    promote_grid_arm,
    robustness_arms,
    run_grid_sim,
)

OUT = Path(__file__).resolve().parent / "out" / "slow_grid_inventory"
MD_OUT = Path(__file__).resolve().parent / "SLOW_GRID_INVENTORY.md"
JSON_OUT = OUT / "slow_grid_inventory.json"
PNG_OUT = OUT / "slow_grid_inventory_equity.png"
PRIOR_CANDLES = Path(__file__).resolve().parent / "out" / "slow_trend_atr" / "candles_1m.parquet"
CANDLES_OUT = OUT / "candles_1m.parquet"

# Same HL 1m window as SLOW_TREND_ATR.md
TAPE_START_MS = 1_787_041_620_000  # 2026-08-18 08:27 UTC
TAPE_END_MS = 1_787_347_800_000  # 2026-08-21 21:30 UTC


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def fetch_candles_paged(
    coin: str = "HYPE",
    *,
    interval: str = "1m",
    lookback_days: int = 14,
    max_pages: int = 6,
) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - int(lookback_days * 86_400_000)
    chunks: list[pd.DataFrame] = []
    cursor = end_ms
    for _ in range(max_pages):
        if cursor <= start_ms:
            break
        try:
            df = fetch_public_candles(coin, interval=interval, start_ms=start_ms, end_ms=cursor)
        except KeyError:
            df = pd.DataFrame()
        if df.empty or "ts_ms" not in df.columns:
            break
        chunks.append(df)
        lo = int(df["ts_ms"].min())
        if lo <= start_ms or lo >= cursor:
            break
        cursor = lo - 1
        if len(df) < 100:
            break
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    out = out.drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    return out[(out["ts_ms"] >= start_ms) & (out["ts_ms"] <= end_ms)].reset_index(drop=True)


def _load_tape() -> tuple[pd.DataFrame, str]:
    cached = None
    for path in (PRIOR_CANDLES, CANDLES_OUT):
        if path.is_file():
            try:
                cached = pd.read_parquet(path)
            except Exception:
                cached = None
            if cached is not None and not cached.empty:
                break
    if cached is not None and not cached.empty:
        sl = cached[(cached["ts_ms"] >= TAPE_START_MS) & (cached["ts_ms"] <= TAPE_END_MS)]
        sl = sl.drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
        if len(sl) >= 400:
            return sl, "cached_parquet"

    fetched = fetch_candles_paged("HYPE", interval="1m", lookback_days=14)
    if fetched.empty:
        raise SystemExit("no public HYPE 1m candles (and no usable cache)")
    sl = fetched[(fetched["ts_ms"] >= TAPE_START_MS) & (fetched["ts_ms"] <= TAPE_END_MS)]
    sl = sl.drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    if sl.empty:
        sl = fetched.sort_values("ts_ms").reset_index(drop=True)
    return sl, "hl_candleSnapshot"


def _fmt(x: Any, nd: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if v != v:
        return "n/a"
    return f"{v:.{nd}f}"


def _write_md(payload: dict[str, Any]) -> None:
    tape = payload["tape"]
    arms = payload["arms"]
    best = payload["best"]
    join = payload["join_1"]
    hma = payload["hma_k15"]
    inv = payload.get("inventory_note") or {}
    rob = payload.get("robustness") or []
    lines = [
        "# HYPE slow grid + inventory (research)",
        "",
        "Bar-based multi-level grid around a slow HMA fair -- not a live/paper flip.",
        "",
        "## Tape",
        "",
        f"- Source: `{tape['source']}` coin `{tape['coin']}`",
        f"- Window: `{tape['start_iso']}` -> `{tape['end_iso']}` "
        f"({tape['n_bars']} x {tape['interval']} bars, {tape['hours']:.1f} h)",
        f"- Close: `{_fmt(tape.get('close_start'))}` -> `{_fmt(tape.get('close_end'))}`",
        "",
        "## Design",
        "",
        "Fair mid = **HMA(21)** (winner family from `SLOW_TREND_ATR.md`). "
        "Causal: quotes on bar i use indicators from completed bars `0..i-1`.",
        "",
        "```",
        "step = max( s * ATR_14 , fee_floor )",
        "bids = fair - i * step     i = 1..N",
        "asks = fair + i * step",
        "```",
        "",
        f"Default N=**{DEFAULT_N}**, s=**{DEFAULT_STEP_S}**. "
        f"s sweep: {', '.join(str(s) for s in STEP_SWEEP)}. "
        "Fee floor is the same maker+taker+buffer / join_as half used by the single-band sim "
        "(L1 is never inside maker cost).",
        "",
        "Size: default **equal clip** per level (0.5 coin, same clip as the single-band study). "
        "Ablation `invdist`: size ∝ level index (deeper slightly larger), same total `N * clip`.",
        "",
        f"**Qmax = {QMAX_COIN:.0f} coin** — same HYPE research / paper inventory cap "
        f"(`SlowParams.max_position_coin`, live `inventory.py`). Soft = {SOFT_FRAC:.0%} × Qmax "
        f"= {SOFT_FRAC * QMAX_COIN:.0f} coin.",
        "",
        "Inventory model (on for all grid arms except `grid_n3_s1_noinv`):",
        "",
        "1. Hard band: never add past ±Qmax (flatten-only at the rail).",
        "2. Soft fade: add-side clip × `(1 − |q|/soft)`; blank add-side at/above soft.",
        "3. Reduce-only / close-first when |q| > soft (flatten side only; no reverse through 0).",
        "4. No-chase: after an add fill at level i, skip closer same-side add levels until flatten.",
        "",
        "Fill model: bar high/low touch at the resting quote, HYPE maker 1.5 bp. "
        "A wide bar can fill several levels (closest first). Flatten-first if two-sided. "
        "Fee-on = cash + pos × close.",
        "",
        "## Arms",
        "",
        "| arm | fee-on $ | fees $ | inv MTM $ | leftover | fills | max |Δ| | max DD $ | t@hard |",
        "|-----|----------|--------|-----------|----------|-------|---------|----------|--------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['name']}` | {_fmt(a['fee_on_equity_usd'])} | {_fmt(a['fees_usd'])} | "
            f"{_fmt(a['inventory_mtm_usd'])} | {_fmt(a['leftover_pos'], 3)} | {a['n_fills']} | "
            f"{_fmt(a['max_abs_pos'], 3)} | {_fmt(a['max_drawdown_usd'])} | "
            f"{_fmt(100.0 * float(a.get('time_at_hard_frac') or 0.0), 1)}% |"
        )
    gates = {g["name"]: g["gates"] for g in payload.get("arm_gates") or []}
    lines.extend(
        [
            "",
            "## Promote vs `join_1` and `hma_k15`",
            "",
            f"- `join_1` fee-on `{_fmt(join['fee_on_equity_usd'])}`, "
            f"DD `{_fmt(join['max_drawdown_usd'])}`, leftover `{_fmt(join['leftover_pos'], 3)}`, "
            f"t@hard `{_fmt(100.0 * float(join.get('time_at_hard_frac') or 0), 1)}%`",
            f"- `hma_k15` fee-on `{_fmt(hma['fee_on_equity_usd'])}`, "
            f"leftover `{_fmt(hma['leftover_pos'], 3)}`, "
            f"t@hard `{_fmt(100.0 * float(hma.get('time_at_hard_frac') or 0), 1)}%`",
            f"- Best grid: `{best.get('name')}` -- **{'PASS' if best.get('pass') else 'FAIL'}**",
            f"- Reason: {best.get('reason')}",
            "",
            "| arm | vs join $ | vs hma $ | DD ok | hard-pinned | PASS |",
            "|-----|-----------|----------|-------|-------------|------|",
        ]
    )
    for a in arms:
        if a["name"] in ("join_1", "hma_k15"):
            continue
        g = gates.get(a["name"]) or {}
        lines.append(
            f"| `{a['name']}` | {'Y' if g.get('equity_beats_join') else 'n'} | "
            f"{'Y' if g.get('equity_beats_hma') else 'n'} | "
            f"{'Y' if g.get('dd_ok') else 'n'} | "
            f"{'Y' if g.get('hard_pinned') else 'n'} | "
            f"{'PASS' if g.get('pass') else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Did the inventory model stop the −20 pin?",
            "",
            f"- `{inv.get('with_inv', 'grid_n3_s1')}` leftover `{_fmt(inv.get('with_leftover'), 3)}`, "
            f"max |Δ| `{_fmt(inv.get('with_max_abs'), 3)}`, "
            f"t@hard `{_fmt(inv.get('with_t_hard'), 1)}%`",
            f"- `{inv.get('no_inv', 'grid_n3_s1_noinv')}` leftover `{_fmt(inv.get('no_leftover'), 3)}`, "
            f"max |Δ| `{_fmt(inv.get('no_max_abs'), 3)}`, "
            f"t@hard `{_fmt(inv.get('no_t_hard'), 1)}%`",
            f"- `{inv.get('hma', 'hma_k15')}` leftover `{_fmt(inv.get('hma_leftover'), 3)}`, "
            f"t@hard `{_fmt(inv.get('hma_t_hard'), 1)}%`",
            f"- Verdict: {inv.get('verdict')}",
            "",
        ]
    )
    if rob:
        lines.extend(
            [
                "## Robustness (blend fair, not a promote arm)",
                "",
            ]
        )
        for a in rob:
            lines.append(
                f"- `{a['name']}` fee-on `{_fmt(a['fee_on_equity_usd'])}`, "
                f"leftover `{_fmt(a['leftover_pos'], 3)}`, "
                f"t@hard `{_fmt(100.0 * float(a.get('time_at_hard_frac') or 0), 1)}%`"
            )
        lines.append("")
    lines.extend(
        [
            "## Caveats",
            "",
            "This tape is a large HYPE up-move (~+$17). PASS arms are still "
            "negative fee-on (less-bad, not an edge). Default `grid_n3_s1` beats "
            "join but not `hma_k15`. Tight step (s=0.5) harvests more adverse fills. "
            "Inventory arms never approached the soft band (max |q| ~2 vs soft=10) "
            "because fade + no-chase + rally flatten-side fills kept the book small. "
            "`hma_k15` leftover is -20 but time-at-rail is only a few bars (dumped "
            "late); the no-inv grid sat on Qmax longer. "
            "Bar high/low touch is optimistic vs queue.",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT}`",
            f"- `{PNG_OUT}`",
            "",
            "No LIVE / paper systemd changes. No commits from this runner.",
            "",
        ]
    )
    MD_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="HYPE slow HMA grid + inventory research sim")
    ap.add_argument("--smoke", action="store_true", help="last 400 1m bars only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    candles, source = _load_tape()
    if args.smoke and len(candles) > 400:
        candles = candles.iloc[-400:].reset_index(drop=True)
    if not args.smoke:
        candles.to_parquet(CANDLES_OUT, index=False)

    lo, hi = int(candles["ts_ms"].min()), int(candles["ts_ms"].max())
    hours = max(1e-9, (hi - lo) / 3_600_000.0)
    tape = {
        "source": source,
        "coin": "HYPE",
        "interval": "1m",
        "n_bars": int(len(candles)),
        "start_ms": lo,
        "end_ms": hi,
        "start_iso": _iso(lo),
        "end_iso": _iso(hi),
        "hours": float(hours),
        "close_start": float(candles["close"].iloc[0]),
        "close_end": float(candles["close"].iloc[-1]),
        "mid_start": float(0.5 * (candles["high"].iloc[0] + candles["low"].iloc[0])),
        "mid_end": float(0.5 * (candles["high"].iloc[-1] + candles["low"].iloc[-1])),
    }

    results = [run_grid_sim(candles, params=p) for p in named_grid_arms()]
    rob = [run_grid_sim(candles, params=p) for p in robustness_arms()]
    join = next(r for r in results if r.name == "join_1")
    hma = next(r for r in results if r.name == "hma_k15")
    best = pick_best_grid(results, join, hma)
    arm_gates = [
        {"name": r.name, "gates": promote_grid_arm(r, join, hma)}
        for r in results
        if r.name not in ("join_1", "hma_k15")
    ]

    g_inv = next(r for r in results if r.name == "grid_n3_s1")
    g_no = next(r for r in results if r.name == "grid_n3_s1_noinv")
    stopped = abs(g_inv.leftover_pos) < QMAX_COIN - 1e-6 and g_inv.time_at_hard_frac < 0.25
    dumped = abs(g_no.leftover_pos) >= QMAX_COIN - 1e-6
    if stopped and dumped:
        verdict = (
            "YES — fade+RO+no-chase kept leftover off Qmax; the no-inventory grid pinned the rail."
        )
    elif stopped:
        verdict = "PARTIAL — inventory arm left Qmax, but the no-inv control did not pin either."
    elif dumped and abs(g_inv.leftover_pos) < abs(g_no.leftover_pos) - 1e-9:
        verdict = (
            "PARTIAL — inventory reduced the dump vs no-inv but still carried a large leftover."
        )
    else:
        verdict = "NO — inventory model did not stop the hard-band pin on this rally tape."

    inventory_note = {
        "with_inv": g_inv.name,
        "with_leftover": g_inv.leftover_pos,
        "with_max_abs": g_inv.max_abs_pos,
        "with_t_hard": 100.0 * g_inv.time_at_hard_frac,
        "no_inv": g_no.name,
        "no_leftover": g_no.leftover_pos,
        "no_max_abs": g_no.max_abs_pos,
        "no_t_hard": 100.0 * g_no.time_at_hard_frac,
        "hma": hma.name,
        "hma_leftover": hma.leftover_pos,
        "hma_t_hard": 100.0 * hma.time_at_hard_frac,
        "verdict": verdict,
        "stopped_pin": bool(stopped),
    }

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=False)
    for r in results:
        if r.equity:
            ax0.plot(r.equity, lw=1.1, label=f"{r.name} ({r.fee_on_equity_usd:+.1f})")
    ax0.axhline(0.0, color="k", lw=0.6)
    ax0.set_title(
        f"HYPE slow grid -- 1m fee-on  {tape['start_iso'][:10]}->{tape['end_iso'][:10]}"
    )
    ax0.set_ylabel("fee-on equity (USD)")
    ax0.legend(loc="best", fontsize=7)
    key = {r.name: r for r in results}
    for name in ("join_1", "hma_k15", "grid_n3_s1", "grid_n3_s1_noinv"):
        r = key.get(name)
        if r is None or not r.position:
            continue
        ax1.plot(r.position, lw=1.1, label=f"{name} (q={r.leftover_pos:+.2f})")
    ax1.axhline(0.0, color="k", lw=0.6)
    ax1.axhline(QMAX_COIN, color="r", lw=0.6, ls="--")
    ax1.axhline(-QMAX_COIN, color="r", lw=0.6, ls="--")
    ax1.axhline(SOFT_FRAC * QMAX_COIN, color="0.5", lw=0.5, ls=":")
    ax1.axhline(-SOFT_FRAC * QMAX_COIN, color="0.5", lw=0.5, ls=":")
    ax1.set_ylabel("inventory (coin)")
    ax1.set_xlabel("bar (post-warmup)")
    ax1.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    payload = {
        "tape": tape,
        "defaults": {
            "fair": "hma",
            "n_levels": DEFAULT_N,
            "step_atr": DEFAULT_STEP_S,
            "step_sweep": list(STEP_SWEEP),
            "qmax_coin": QMAX_COIN,
            "soft_frac": SOFT_FRAC,
            "clip_coin": 0.5,
            "size_default": "equal",
            "qmax_reason": (
                "Reuse the HYPE research / paper inventory cap of 20 coin "
                "(slow_trend_atr.SlowParams, quote_inventory_sim.SimParams, inventory.py)."
            ),
        },
        "arms": [r.to_dict() for r in results],
        "arm_gates": arm_gates,
        "join_1": join.to_dict(),
        "hma_k15": hma.to_dict(),
        "best": best,
        "inventory_note": inventory_note,
        "robustness": [r.to_dict() for r in rob],
        "artifacts": {"json": str(JSON_OUT), "png": str(PNG_OUT), "md": str(MD_OUT)},
        "promote_research": bool(best.get("pass")),
        "caveat": (
            "Bar high/low fill model is optimistic vs queue. "
            "This tape is a one-way HYPE rally; a grid can add more adverse fills."
        ),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_md(payload)

    summary = {
        "ok": True,
        "tape": f"{tape['start_iso']} -> {tape['end_iso']} n={tape['n_bars']}",
        "best": best.get("name"),
        "pass": best.get("pass"),
        "join_fee_on": join.fee_on_equity_usd,
        "hma_fee_on": hma.fee_on_equity_usd,
        "grid_n3_s1_fee_on": g_inv.fee_on_equity_usd,
        "stopped_pin": bool(stopped),
        "md": str(MD_OUT),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
