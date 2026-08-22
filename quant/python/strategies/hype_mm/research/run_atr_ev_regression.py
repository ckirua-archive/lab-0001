#!/usr/bin/env python3
"""HYPE ATR / z OLS regressions. Research only (no LIVE / paper)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from hype_mm.research.atr_ev_levels import (
    PRIOR_END_ISO,
    PRIOR_START_ISO,
    load_hype_1m,
)
from hype_mm.research.atr_ev_regression import (
    REG_HORIZONS,
    json_ready,
    render_levels_section,
    render_markdown,
    run_regressions,
    upsert_levels_section,
)

OUT = Path(__file__).resolve().parent / "out" / "atr_ev_levels"
MD_OUT = Path(__file__).resolve().parent / "ATR_EV_REGRESSION.md"
LEVELS_MD = Path(__file__).resolve().parent / "ATR_EV_LEVELS.md"
JSON_OUT = OUT / "regression.json"
CACHE_OUT = OUT / "candles_1m.parquet"
SLOW_CACHE = Path(__file__).resolve().parent / "out" / "slow_trend_atr" / "candles_1m.parquet"


def main() -> int:
    ap = argparse.ArgumentParser(description="HYPE ATR z OLS / HAC (research)")
    ap.add_argument("--start", default=PRIOR_START_ISO)
    ap.add_argument("--end", default="", help="ISO end; default = now (cheap extend)")
    ap.add_argument("--no-extend", action="store_true", help="Stop at prior window end")
    ap.add_argument("--candles", default="", help="Optional parquet to read (not written over siblings)")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "regression.json" if out_dir != OUT else JSON_OUT
    cache_out = out_dir / "candles_1m.parquet" if out_dir != OUT else CACHE_OUT
    md_out = MD_OUT if out_dir == OUT else out_dir / "ATR_EV_REGRESSION.md"
    levels_md = LEVELS_MD if out_dir == OUT else out_dir / "ATR_EV_LEVELS.md"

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
    if not cache_out.is_file():
        bars.to_parquet(cache_out, index=False)
    else:
        # Refresh cache only inside this EV directory, never sibling inventories.
        bars.to_parquet(cache_out, index=False)

    payload = run_regressions(bars)
    payload["artifacts"] = {
        "json": str(json_out),
        "md": str(md_out),
        "levels_md": str(levels_md),
        "candles": str(cache_out),
    }
    json_out.write_text(
        json.dumps(json_ready(payload), indent=2),
        encoding="utf-8",
    )
    md_out.write_text(render_markdown(payload), encoding="utf-8")
    upsert_levels_section(levels_md, render_levels_section(payload))

    z_models = [m for m in payload.get("models") or [] if m["spec"] == "z"]
    summary = {
        "ok": True,
        "tape": f"{payload['tape']['start_iso']} -> {payload['tape']['end_iso']} "
        f"n={payload['tape']['n_bars_raw']} ready={payload['tape']['n_ready']}",
        "horizons": list(REG_HORIZONS),
        "z": [
            {
                "h": m["horizon"],
                "train_beta": m["train"]["beta"].get("z"),
                "train_t_hac": m["train"]["t_hac"].get("z"),
                "train_r2": m["train"]["r2"],
                "holdout_beta": m["holdout_refit"]["beta"].get("z"),
                "holdout_t_hac": m["holdout_refit"]["t_hac"].get("z"),
                "oos_r2": m["oos"]["r2"],
                "sign_match": (m["oos"].get("sign_beta_match") or {}).get("z"),
            }
            for m in z_models
        ],
        "oos_linear_ev": payload.get("oos_linear_ev"),
        "verdict": payload.get("verdict"),
        "grid_implication": payload.get("grid_implication"),
        "json": str(json_out),
        "md": str(md_out),
    }
    print(json.dumps(json_ready(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
