#!/usr/bin/env python3
"""HYPE ATR / z empirical EV levels. Research only (no LIVE / paper)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from hype_mm.research.atr_ev_levels import (
    HORIZONS_MIN,
    PRIOR_END_ISO,
    PRIOR_START_ISO,
    load_hype_1m,
    plot_ev_vs_tau,
    render_markdown,
    run_ev_map,
)

OUT = Path(__file__).resolve().parent / "out" / "atr_ev_levels"
MD_OUT = Path(__file__).resolve().parent / "ATR_EV_LEVELS.md"
JSON_OUT = OUT / "atr_ev_levels.json"
PNG_OUT = OUT / "atr_ev_levels.png"
CACHE_OUT = OUT / "candles_1m.parquet"
SLOW_CACHE = Path(__file__).resolve().parent / "out" / "slow_trend_atr" / "candles_1m.parquet"


def main() -> int:
    ap = argparse.ArgumentParser(description="HYPE ATR z EV map (research)")
    ap.add_argument("--start", default=PRIOR_START_ISO)
    ap.add_argument("--end", default="", help="ISO end; default = now (cheap extend)")
    ap.add_argument("--no-extend", action="store_true", help="Stop at prior window end")
    ap.add_argument("--candles", default="", help="Optional parquet to read (not written over siblings)")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "atr_ev_levels.json" if out_dir != OUT else JSON_OUT
    png_out = out_dir / "atr_ev_levels.png" if out_dir != OUT else PNG_OUT
    cache_out = out_dir / "candles_1m.parquet" if out_dir != OUT else CACHE_OUT
    md_out = MD_OUT if out_dir == OUT else out_dir / "ATR_EV_LEVELS.md"

    extra = []
    if args.candles:
        extra.append(Path(args.candles))
    extra.append(SLOW_CACHE)

    end_iso = args.end or (PRIOR_END_ISO if args.no_extend else None)
    bars = load_hype_1m(
        start_iso=args.start,
        end_iso=end_iso,
        cache_path=cache_out if cache_out.is_file() else None,
        extra_read_only=extra,
        extend_to_now=not args.no_extend and not args.end,
    )
    if bars.empty:
        raise SystemExit("no HYPE 1m bars")
    bars.to_parquet(cache_out, index=False)

    payload = run_ev_map(bars)
    payload["artifacts"] = {
        "json": str(json_out),
        "png": str(png_out),
        "md": str(md_out),
        "candles": str(cache_out),
    }
    json_out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    plot_ev_vs_tau(payload, png_out)
    md_out.write_text(render_markdown(payload), encoding="utf-8")

    chosen = payload.get("chosen")
    summary = {
        "ok": True,
        "tape": f"{payload['tape']['start_iso']} -> {payload['tape']['end_iso']} "
        f"n={payload['tape']['n_bars_raw']} ready={payload['tape']['n_ready']}",
        "n_survivors": len(payload.get("survivors") or []),
        "n_survivors_taker": len(payload.get("survivors_taker") or []),
        "n_survivors_maker": len(payload.get("survivors_maker") or []),
        "chosen": chosen,
        "verdict": payload.get("verdict"),
        "grid_implication": payload.get("grid_implication"),
        "horizons": list(HORIZONS_MIN),
        "json": str(json_out),
        "png": str(png_out),
        "md": str(md_out),
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
