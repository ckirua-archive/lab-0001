"""Raw-trade fill viability for 300-tick HYPE HVN/LVN resting bid quotes."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from trade_event_research import _STINK_QUOTER  # sets the sibling package path
from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import atr_bin_size, pick_stink_limit, profile_from_info_bars


def band(value: float, edges: tuple[float, ...]) -> str:
    for edge in edges:
        if value < edge:
            return f"<{edge:g}"
    return f">={edges[-1]:g}"


def quote_rows(hype, *, tick_n: int = 300, profile_bars: int = 48, horizon_bars: int = 300):
    """Place causal post-only bids, then confirm fills with future sell prints only."""
    info = build_tick_bars(hype, tick_n)
    sell_ts, sell_px = hype.ts[hype.side == "s"], hype.price[hype.side == "s"]
    rows: list[dict[str, object]] = []
    for end in range(profile_bars, len(info) - horizon_bars):
        close = float(info.close[end - 1])
        atr = float(np.mean(info.high[end - profile_bars : end] - info.low[end - profile_bars : end]))
        if not np.isfinite(atr) or atr <= 0.0:
            continue
        prices = info.typical[end - profile_bars : end]
        volumes = info.volume[end - profile_bars : end]
        vwap = float(np.average(prices, weights=volumes)) if volumes.sum() > 0.0 else float(np.mean(prices))
        profile = profile_from_info_bars(
            info, end, lookback_bars=profile_bars,
            bin_size=atr_bin_size(info, end, mult=0.25), top_hvn=3,
        )
        decision_ts = float(info.end_ts[end - 1])
        expiry_ts = float(info.end_ts[end + horizon_bars - 1])
        start = int(np.searchsorted(sell_ts, decision_ts, side="right"))
        stop = int(np.searchsorted(sell_ts, expiry_ts, side="right"))
        future_sells = sell_px[start:stop]
        for mode in ("lvn", "below_hvn"):
            quote = pick_stink_limit(
                profile, close=close, mode=mode, min_px=close - 3.0 * atr, max_px=close
            )
            if not np.isfinite(quote):
                continue
            hit = bool(np.any(future_sells <= quote))
            distance_atr = (close - quote) / atr
            vwap_atr = (close - vwap) / atr
            rows.append({
                "mode": mode,
                "decision_ts": decision_ts,
                "expiry_ts": expiry_ts,
                "quote": float(quote),
                "close": close,
                "atr": atr,
                "vwap": vwap,
                "distance_atr": distance_atr,
                "vwap_atr": vwap_atr,
                "distance_band": band(distance_atr, (0.5, 1.0, 2.0)),
                "vwap_band": band(vwap_atr, (-1.0, 1.0)),
                "hit": hit,
            })
    return rows


def grouped_hit_rate(rows: list[dict[str, object]], key: str) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(bool(row["hit"]))
    return {name: {"quotes": len(hits), "hits": sum(hits), "hit_rate": sum(hits) / len(hits)} for name, hits in sorted(groups.items())}


def main() -> None:
    hype = load_trades("HYPE", source="local", limit=None)
    rows = quote_rows(hype)
    output = {
        "protocol": {
            "instrument": "HYPEUSD", "tick_n": 300, "profile_bars": 48,
            "horizon_bars": 300, "quote_range_atr": 3.0,
            "fill_definition": "a later seller-initiated HYPE trade at or below the resting bid before expiry",
        },
        "by_mode": {mode: grouped_hit_rate([row for row in rows if row["mode"] == mode], "distance_band") for mode in ("lvn", "below_hvn")},
        "by_vwap_regime": {mode: grouped_hit_rate([row for row in rows if row["mode"] == mode], "vwap_band") for mode in ("lvn", "below_hvn")},
        "rows": rows,
    }
    Path("hype_300tick_quote_viability.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in ("protocol", "by_mode", "by_vwap_regime")}, indent=2))


if __name__ == "__main__":
    main()
