#!/usr/bin/env python3
"""Compare current fixed-gross and fee-aware exits on the live10 harness."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
sys.path[:0] = [str(ROOT), str(RESEARCH)]

from stink_quoter.futures.data import load_pf_dense_bars  # noqa: E402
from stink_quoter.futures.exit_profit import ExitProfitPolicy  # noqa: E402
from stink_quoter.futures.fees import default_cost_model  # noqa: E402
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF  # noqa: E402
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy  # noqa: E402
from stink_quoter.futures.sim import run_futures_backtest  # noqa: E402
from stink_quoter.futures.stop_loss import TrailPolicy  # noqa: E402

import exit_retune_sim as base  # noqa: E402

OUT_JSON = RESEARCH / "out" / "fee_aware_exit_sim.json"
OUT_MD = RESEARCH / "FEE_AWARE_EXIT_SIM.md"
PROFILES = ("calibrated", "live_like")
TRAIL = TrailPolicy(
    mode="vol",
    base_activate_bps=12.0,
    base_trail_bps=6.0,
    activate_floor=12.0,
    activate_cap=80.0,
    trail_floor=6.0,
    trail_cap=40.0,
)
FEE_POLICY = ExitProfitPolicy(
    min_net_bps=8.0,
    maker_fee_bps=2.0,
    taker_fee_bps=5.0,
    unknown_entry_fee_bps=5.0,
    exit_fallback_buffer_bps=3.0,
    timeout_max_defer_s=1800.0,
)


def _metrics(res) -> dict[str, Any]:
    return base._metrics_rich(res)


def _run(states, params, profile: str, policy: ExitProfitPolicy | None):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=profile,
        trail_policy=TRAIL,
        exit_profit_policy=policy,
    )


def _cell(cache, symbols, *, label: str, params, policy):
    train, holdout = cache.book(symbols, params)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split, states in (("train", train), ("holdout", holdout)):
        for profile in PROFILES:
            m = _metrics(_run(states, params, profile, policy))
            scores[split][profile] = m
            print(
                f"{label} {split}/{profile}: net={m['net_pnl_usd']:.2f} "
                f"fills={m['fills']} win={100*m['win_rate']:.1f}% "
                f"hold={m['avg_hold_m']:.1f} fees={m['fees_usd']:.2f} "
                f"mix={m['exit_reason_mix']}",
                flush=True,
            )
    return {
        "label": label,
        "scores": scores,
        "exit_min_gross_bps": float(params.exit_min_gross_bps or 0.0),
        "exit_profit_policy": None
        if policy is None
        else {
            "min_net_bps": policy.min_net_bps,
            "maker_fee_bps": policy.maker_fee_bps,
            "taker_fee_bps": policy.taker_fee_bps,
            "unknown_entry_fee_bps": policy.unknown_entry_fee_bps,
            "exit_fallback_buffer_bps": policy.exit_fallback_buffer_bps,
            "timeout_max_defer_s": policy.timeout_max_defer_s,
        },
    }


def _write_md(payload: dict[str, Any]) -> None:
    lines = [
        "# Fee-aware futures exit simulation",
        "",
        f"Generated: {payload['generated_at']} ({payload['elapsed_s']:.1f}s)",
        "",
        "A isolates the current fixed 15 gross-bps hurdle. B disables that gross "
        "gate and requires `gross - actual/simulated entry fee - expected exit fee >= 8 bps`.",
        "Expected exit fee is 2 bps maker + 3 bps fallback buffer (5 bps total). "
        "Timeout can defer at most 30 minutes; SL and the hard timeout bypass.",
        "",
        f"Deployment verdict: **{payload['verdict']['decision']}** "
        f"(holdout live_like Δnet {payload['verdict']['holdout_live_like_delta_net']:+.2f}).",
        "",
        "| split | profile | config | net | fills | win% | avg hold m | fees | exit mix |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for split in ("train", "holdout"):
        for profile in PROFILES:
            for key in ("fixed_gross", "fee_aware"):
                m = payload["configs"][key]["scores"][split][profile]
                lines.append(
                    f"| {split} | {profile} | {key} | {m['net_pnl_usd']:.2f} | "
                    f"{m['fills']} | {100*m['win_rate']:.1f} | {m['avg_hold_m']:.1f} | "
                    f"{m['fees_usd']:.2f} | `{m['exit_reason_mix']}` |"
                )
    lines += [
        "",
        "All other knobs are identical: live10, LVN, vol trail base +12/-6, "
        "30-minute horizon, flow off, min depth 0.012, same cost model and fill profile.",
        "",
        f"JSON: `{OUT_JSON.relative_to(ROOT)}`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> int:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    symbols = tuple(DEFAULT_LIVE_PF)
    for symbol in symbols:
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy
    btc_mid = 1.0
    bars, _ = load_pf_dense_bars(
        "PF_XBTUSD", start=base.TRAIN_START, end=base.HOLDOUT_END
    )
    if len(bars):
        btc_mid = float(np.nanmedian(bars.close))
    cache = base.StateCache(btc_mid=btc_mid)

    common = base.prev_live_params(
        placement_mode="lvn",
        exit_trail_activate_bps=12.0,
        exit_trail_bps=6.0,
        exit_horizon_m=30,
        stop_loss=None,
    )
    fixed = _cell(
        cache,
        symbols,
        label="fixed_gross",
        params=common.with_updates(exit_min_gross_bps=15.0),
        policy=None,
    )
    aware = _cell(
        cache,
        symbols,
        label="fee_aware",
        params=common.with_updates(exit_min_gross_bps=0.0),
        policy=FEE_POLICY,
    )
    old = float(fixed["scores"]["holdout"]["live_like"]["net_pnl_usd"])
    new = float(aware["scores"]["holdout"]["live_like"]["net_pnl_usd"])
    deploy = new >= old - 1e-12
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "train": f"{base.TRAIN_START}→{base.TRAIN_END}",
        "holdout": f"{base.TRAIN_END}→{base.HOLDOUT_END}",
        "symbols": list(symbols),
        "fill_profiles": list(PROFILES),
        "configs": {"fixed_gross": fixed, "fee_aware": aware},
        "verdict": {
            "holdout_live_like_fixed_net": old,
            "holdout_live_like_fee_aware_net": new,
            "holdout_live_like_delta_net": new - old,
            "not_worse": deploy,
            "decision": "DEPLOY" if deploy else "DO_NOT_DEPLOY",
        },
    }
    payload["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    _write_md(payload)
    print(json.dumps(payload["verdict"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
