#!/usr/bin/env python3
"""HYPE slow HMA/EWMA + ATR band bakeoff. Research / sims only (no LIVE)."""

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
from hype_mm.research.slow_trend_atr import (
    ATR_PERIOD,
    BLEND_HMA_W,
    DEFAULT_K,
    DEFAULT_LAMBDA,
    EWMA_HALFLIFE_BARS,
    HMA_PERIOD,
    K_GRID,
    SlowParams,
    k_sweep_params,
    named_arms,
    pick_best,
    resample_ohlc,
    run_bar_sim,
)

OUT = Path(__file__).resolve().parent / "out" / "slow_trend_atr"
MD_OUT = Path(__file__).resolve().parent / "SLOW_TREND_ATR.md"
JSON_OUT = OUT / "slow_trend_atr.json"
PNG_OUT = OUT / "slow_trend_atr_equity.png"
CANDLES_OUT = OUT / "candles_1m.parquet"
SOBER_JSON = Path(__file__).resolve().parent / "out" / "hype_sober_stack_diag.json"


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def fetch_candles_paged(
    coin: str = "HYPE",
    *,
    interval: str = "1m",
    lookback_days: int = 14,
    max_pages: int = 6,
) -> pd.DataFrame:
    """Page HL candleSnapshot (about 5k rows per call) to cover lookback_days."""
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


def _sober_offtape() -> dict[str, Any] | None:
    if not SOBER_JSON.is_file():
        return None
    try:
        raw = json.loads(SOBER_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    sim = (raw.get("diags") or {}).get("sober_fair_tox_inv", {}).get("sim") or {}
    if not sim:
        return None
    return {
        "name": "sober_fair_tox_inv",
        "tape": "CH tick Aug 6-13 2026 (mid ~55; not this candle window)",
        "fee_on_equity_usd": sim.get("fee_on_equity_usd"),
        "fees_usd": sim.get("fees_usd"),
        "n_fills": sim.get("n_fills"),
        "max_abs_pos": sim.get("max_abs_pos"),
        "max_drawdown_usd": sim.get("max_drawdown_usd"),
        "hours": sim.get("hours"),
        "note": "Off-tape HFT reference only; not the promote baseline.",
    }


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
    sweep = payload["sweep"]
    best = payload["best"]
    sober = payload.get("hft_sober_offtape")
    tf5 = payload.get("tf5m")
    lines = [
        "# HYPE slow trend + ATR bands (research)",
        "",
        "Bar-based quote model -- not a live/paper flip. Isolated from Deribit trend_fair.",
        "",
        "## Tape",
        "",
        f"- Source: `{tape['source']}` coin `{tape['coin']}`",
        f"- Window: `{tape['start_iso']}` -> `{tape['end_iso']}` "
        f"({tape['n_bars']} x {tape['interval']} bars, {tape['hours']:.1f} h)",
        f"- Close: `{_fmt(tape.get('close_start'))}` -> `{_fmt(tape.get('close_end'))}`",
        "",
        "## Formulas (causal, bar i uses indicators from i-1)",
        "",
        "Bar mid:",
        "",
        "```",
        "mid_i = 0.5 * (high_i + low_i)",
        "```",
        "",
        "EWMA (slow), half-life H bars (default **45**):",
        "",
        "```",
        "alpha = 1 - exp(-ln 2 / H)",
        "ewma_i = (1-alpha) * ewma_{i-1} + alpha * mid_i     (seed ewma_0 = mid_0)",
        "```",
        "",
        f"Hull MA (fast), period n (default **{HMA_PERIOD}**):",
        "",
        "```",
        "WMA(x, p) = sum_{j=1..p} j * x_{end-p+j}  /  (p(p+1)/2)",
        "HMA(n) = WMA( 2*WMA(n/2) - WMA(n) , round(sqrt(n)) )",
        "```",
        "",
        f"Blend fair (default **{BLEND_HMA_W:.2f} HMA / {1.0 - BLEND_HMA_W:.2f} EWMA**):",
        "",
        "```",
        "fair = w * HMA + (1-w) * EWMA     (falls back to the one that exists)",
        "```",
        "",
        f"Wilder ATR, period p (default **{ATR_PERIOD}**), price units:",
        "",
        "```",
        "TR_i = max(H-L, |H-C_{i-1}|, |L-C_{i-1}|)",
        "ATR_p = SMA(TR, p)                 then  ATR_i = (ATR_{i-1}*(p-1) + TR_i) / p",
        "half  = max( k * ATR , fee_floor )",
        "fee_floor = max( mid*(maker+taker+buffer)*1e-4 / 2 , mid*(maker+buffer)*1e-4 )",
        "```",
        "",
        "Defaults: maker **1.5 bp**, taker **3.5 bp**, buffer **0.5 bp** "
        "(HL perp + existing join_as floor).",
        "",
        "Inventory skew (optional, lambda default **0.5**):",
        "",
        "```",
        "q_norm = clip( pos / (soft_frac * max_pos) , -1, +1 )",
        "center = fair - lambda * q_norm * ATR     # long -> lower quotes (flatten)",
        "bid, ask = center - half, center + half",
        "```",
        "",
        "Execution: maker fill at the resting quote when the bar low/high crosses. "
        "Both sides may fill in one bar (flatten-first). Soft band halves clip; "
        "hard band is flatten-only. Mark leftover inventory to bar close. "
        "Fee-on = cash + pos*close.",
        "",
        f"Lookbacks: HMA n={HMA_PERIOD}, EWMA hl={EWMA_HALFLIFE_BARS} bars, "
        f"ATR p={ATR_PERIOD}. k grid: {', '.join(str(k) for k in K_GRID)}. "
        f"Default k={DEFAULT_K}, lambda={DEFAULT_LAMBDA}.",
        "",
        "## Named arms (default k=0.5)",
        "",
        "| arm | fee-on $ | fees $ | inv MTM $ | leftover | fills | max abs pos | max DD $ |",
        "|-----|----------|--------|-----------|----------|-------|-------------|----------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['name']}` | {_fmt(a['fee_on_equity_usd'])} | {_fmt(a['fees_usd'])} | "
            f"{_fmt(a['inventory_mtm_usd'])} | {_fmt(a['leftover_pos'], 3)} | {a['n_fills']} | "
            f"{_fmt(a['max_abs_pos'], 3)} | {_fmt(a['max_drawdown_usd'])} |"
        )
    lines.extend(
        [
            "",
            "## k-sweep (fee-on $)",
            "",
            "| k | ewma | hma | blend | blend+invskew |",
            "|---|------|-----|-------|---------------|",
        ]
    )
    by_name = {r["name"]: r for r in sweep}
    for k in K_GRID:
        cells = [f"{k:g}"]
        for prefix in ("ewma_mid_atr", "hma_mid_atr", "blend_mid_atr", "blend_mid_atr_invskew"):
            row = by_name.get(f"{prefix}_k{k:g}")
            cells.append(_fmt(row["fee_on_equity_usd"]) if row else "n/a")
        lines.append("| " + " | ".join(cells) + " |")

    verdict = "PASS" if best.get("pass") else "FAIL"
    nb = payload.get("named_best") or {}
    lines.extend(
        [
            "",
            "## Promote (research)",
            "",
            "- Same-tape baseline: `hft_baseline` (mid-join / fee-floor half-spread on these 1m bars).",
            f"- Best sweep combo: `{best.get('name')}` -- **{verdict}** vs mid-join",
            f"- Reason: {best.get('reason')}",
            f"- Default-k named arms vs mid-join: `{nb.get('name')}` -- "
            f"{'PASS' if nb.get('pass') else 'FAIL'} ({nb.get('reason')})",
            "",
            "Caveats: this tape is a large HYPE up-move. Wide HMA bands can beat a tight "
            "join by filling less, but the winner still pins the hard inventory band. "
            "Do not read a thin fee-on win as an edge. 5m check and default k=0.5 arms "
            "are the honesty test.",
            "",
        ]
    )
    if sober:
        lines.extend(
            [
                "## Off-tape HFT reference (do not compare $1:1)",
                "",
                f"- `{sober['name']}` on {sober['tape']}",
                f"- fee-on `{_fmt(sober.get('fee_on_equity_usd'))}`, fills `{sober.get('n_fills')}`, "
                f"max |pos| `{_fmt(sober.get('max_abs_pos'))}`, max DD `{_fmt(sober.get('max_drawdown_usd'))}`, "
                f"hours `{_fmt(sober.get('hours'))}`",
                f"- {sober.get('note')}",
                "",
            ]
        )
    if tf5:
        lines.extend(
            [
                "## 5m robustness (same formulas, resampled 1m->5m)",
                "",
                f"- Bars: {tf5.get('n_bars')}, hours {tf5.get('hours')}",
                f"- Baseline fee-on `{_fmt(tf5.get('baseline_fee_on'))}` vs best `{tf5.get('best_name')}` "
                f"`{_fmt(tf5.get('best_fee_on'))}` -- {'PASS' if tf5.get('pass') else 'FAIL'}",
                "",
            ]
        )
    lines.extend(
        [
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
    ap = argparse.ArgumentParser(description="HYPE slow HMA/EWMA + ATR research sim")
    ap.add_argument("--smoke", action="store_true", help="last 400 1m bars only")
    ap.add_argument("--lookback-days", type=int, default=14)
    ap.add_argument("--skip-5m", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cached = None
    if CANDLES_OUT.is_file() and not args.smoke:
        try:
            cached = pd.read_parquet(CANDLES_OUT)
        except Exception:
            cached = None

    candles = fetch_candles_paged("HYPE", interval="1m", lookback_days=int(args.lookback_days))
    if candles.empty and cached is not None and not cached.empty:
        candles = cached
        source = "cached_parquet"
    elif candles.empty:
        raise SystemExit("no public HYPE 1m candles (and no cache)")
    else:
        source = "hl_candleSnapshot"
        if not args.smoke:
            candles.to_parquet(CANDLES_OUT, index=False)

    if args.smoke and len(candles) > 400:
        candles = candles.iloc[-400:].reset_index(drop=True)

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

    sweep_results = [run_bar_sim(candles, params=p) for p in k_sweep_params()]
    arm_results = [run_bar_sim(candles, params=p) for p in named_arms()]
    baseline = next(r for r in arm_results if r.name == "hft_baseline")
    best = pick_best(sweep_results, baseline)
    named_best = pick_best(arm_results, baseline)

    tf5: dict[str, Any] | None = None
    if not args.skip_5m:
        bars5 = resample_ohlc(candles, "5min")
        if len(bars5) >= 80:
            r5 = [run_bar_sim(bars5, params=p) for p in named_arms()]
            b5 = next(r for r in r5 if r.name == "hft_baseline")
            best5 = pick_best(r5, b5)
            tf5 = {
                "n_bars": int(len(bars5)),
                "hours": float(
                    max(
                        1e-9,
                        (int(bars5["ts_ms"].max()) - int(bars5["ts_ms"].min())) / 3_600_000.0,
                    )
                ),
                "arms": [r.to_dict() for r in r5],
                "baseline_fee_on": b5.fee_on_equity_usd,
                "best_name": best5.get("name"),
                "best_fee_on": (best5.get("result") or {}).get("fee_on_equity_usd"),
                "pass": best5.get("pass"),
                "reason": best5.get("reason"),
            }

    fig, ax = plt.subplots(figsize=(11, 5))
    for r in arm_results:
        if not r.equity:
            continue
        ax.plot(r.equity, lw=1.1, label=f"{r.name} ({r.fee_on_equity_usd:+.1f})")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_title(
        f"HYPE slow ATR -- 1m fee-on equity  {tape['start_iso'][:10]}->{tape['end_iso'][:10]}"
    )
    ax.set_ylabel("fee-on equity (USD)")
    ax.set_xlabel("bar (post-warmup)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=120)
    plt.close(fig)

    payload = {
        "tape": tape,
        "defaults": {
            "hma_period": HMA_PERIOD,
            "ewma_halflife_bars": EWMA_HALFLIFE_BARS,
            "atr_period": ATR_PERIOD,
            "blend_hma_w": BLEND_HMA_W,
            "k_default": DEFAULT_K,
            "k_grid": list(K_GRID),
            "inv_lambda": DEFAULT_LAMBDA,
            "maker_fee_bps": SlowParams(name="_").maker_fee_bps,
            "taker_fee_bps": SlowParams(name="_").taker_fee_bps,
        },
        "arms": [r.to_dict() for r in arm_results],
        "sweep": [r.to_dict() for r in sweep_results],
        "best": best,
        "named_best": named_best,
        "hft_sober_offtape": _sober_offtape(),
        "tf5m": tf5,
        "artifacts": {"json": str(JSON_OUT), "png": str(PNG_OUT), "md": str(MD_OUT)},
        "promote_research": bool(best.get("pass")),
        "caveat": (
            "Bar high/low fill model is optimistic vs queue. "
            "Same-tape baseline is mid-join / fee-floor, not the tick sober stack. "
            "Sober HFT numbers are off-tape (CH Aug 6-13)."
        ),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_md(payload)

    summary = {
        "ok": True,
        "tape": f"{tape['start_iso']} -> {tape['end_iso']} n={tape['n_bars']}",
        "best": best.get("name"),
        "pass": best.get("pass"),
        "baseline_fee_on": baseline.fee_on_equity_usd,
        "md": str(MD_OUT),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
