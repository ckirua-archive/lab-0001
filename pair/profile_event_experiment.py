"""Test 300-tick HYPE volume-profile HVN/LVN filters on raw pair-trade execution."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from trade_event_research import EventConfig, simulate, summarize
from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import atr_bin_size, profile_from_info_bars


def profile_permissions(hype, *, tick_n: int = 300, profile_bars: int = 48, band_bps: float = 30.0):
    """Causally map completed 300-tick-bar HVN/LVN proximity to raw HYPE events."""
    info = build_tick_bars(hype, tick_n)
    near_hvn = np.zeros(len(hype), dtype=bool)
    near_lvn = np.zeros(len(hype), dtype=bool)
    for end in range(profile_bars, len(info)):
        profile = profile_from_info_bars(
            info, end, lookback_bars=profile_bars,
            bin_size=atr_bin_size(info, end, mult=0.25), top_hvn=3,
        )
        start_ts = info.end_ts[end - 1]
        stop_ts = info.end_ts[end]
        start = int(np.searchsorted(hype.ts, start_ts, side="right"))
        stop = int(np.searchsorted(hype.ts, stop_ts, side="right"))
        if start >= stop:
            continue
        price = hype.price[start:stop]
        for levels, target in ((profile.hvn_idx, near_hvn), (profile.lvn_idx, near_lvn)):
            if not len(levels):
                continue
            nodes = profile.bin_centers[levels]
            target[start:stop] = np.any(np.abs(price[:, None] / nodes - 1.0) <= band_bps * 1e-4, axis=1)
    return near_hvn, near_lvn


def main() -> None:
    btc, hype = load_trades("BTC", source="local", limit=None), load_trades("HYPE", source="local", limit=None)
    config = EventConfig()
    near_hvn, near_lvn = profile_permissions(hype)
    baseline = simulate(btc, hype, config)
    # Reversal hypothesis: buy residual cheapness only near an LVN; short richness only near an HVN.
    reversal = simulate(btc, hype, config, long_allowed=near_lvn, short_allowed=near_hvn)
    output = {
        "config": asdict(config),
        "profile": {"tick_n": 300, "profile_bars": 48, "band_bps": 30.0},
        "profile_coverage": {"near_hvn": float(near_hvn.mean()), "near_lvn": float(near_lvn.mean())},
        "baseline": summarize(baseline),
        "reversal_filter": summarize(reversal),
    }
    Path("btc_hype_300tick_profile.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
