#!/usr/bin/env python3
"""Test delayed Binance Vision volume-profile features against Deribit BTC_USDC.

Binance Vision is a delayed trade archive.  It supplies only completed-session
reference levels; every target remains a later completed executable Deribit
BTC_USDC quote.  This is an offline feature ablation, never a Binance order,
hedge, BBO, or PnL simulation.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

MIN_INDEPENDENT_PROFILES = 30
DERIBIT_SPOT = "spot:BTC_USDC"
BUCKET_MS = 60_000
HORIZON_MS = 300_000
PRICE_BIN_USD = 10.0
VALUE_AREA_FRACTION = 0.70
TRAIN_FRACTION = 0.70
MIN_EXTREME_ROWS = 30
# Explicit research convention, not a reconstruction of any charting platform.
SESSIONS_UTC = (("asia", 0, 8), ("london", 8, 13), ("cme", 13, 21))
OUT = Path("basis/out/binance_profile_reference_study.json")


def _load_shared() -> Any:
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("profile_reference_shared", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared helper at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shared = _load_shared()


def _session_start_ms(timestamp_ms: pd.Series) -> pd.Series:
    """Assign complete, fixed UTC Asia/London/CME-like research sessions."""
    utc = pd.to_datetime(timestamp_ms, unit="ms", utc=True)
    day = utc.dt.floor("D")
    hour = utc.dt.hour
    result = pd.Series(pd.NaT, index=timestamp_ms.index, dtype="datetime64[ns, UTC]")
    for _, start, end in SESSIONS_UTC:
        result.loc[hour.between(start, end - 1)] = day.loc[hour.between(start, end - 1)] + pd.Timedelta(hours=start)
    return result


def _session_name(timestamp_ms: pd.Series) -> pd.Series:
    hours = pd.to_datetime(timestamp_ms, unit="ms", utc=True).dt.hour
    result = pd.Series(pd.NA, index=timestamp_ms.index, dtype="string")
    for name, start, end in SESSIONS_UTC:
        result.loc[hours.between(start, end - 1)] = name
    return result


def _value_area(levels: pd.DataFrame, fraction: float = VALUE_AREA_FRACTION) -> tuple[float, float, float]:
    """POC, VAL, VAH using deterministic adjacent expansion from highest volume."""
    if levels.empty or not 0 < fraction <= 1:
        raise ValueError("levels must be non-empty and fraction must be in (0, 1]")
    grouped = levels.groupby("price_bin", sort=True, as_index=False)["quantity"].sum()
    prices = grouped["price_bin"].to_numpy(dtype=float)
    volumes = grouped["quantity"].to_numpy(dtype=float)
    poc_index = int(np.argmax(volumes))
    chosen = {poc_index}
    accumulated = float(volumes[poc_index])
    target = float(volumes.sum()) * fraction
    lower, upper = poc_index - 1, poc_index + 1
    while accumulated < target and (lower >= 0 or upper < len(prices)):
        left = volumes[lower] if lower >= 0 else -1.0
        right = volumes[upper] if upper < len(prices) else -1.0
        # Equal-volume ties choose the lower price; output is deterministic.
        if left >= right:
            chosen.add(lower)
            accumulated += float(left)
            lower -= 1
        else:
            chosen.add(upper)
            accumulated += float(right)
            upper += 1
    selected = prices[sorted(chosen)]
    return float(prices[poc_index]), float(selected.min()), float(selected.max())


def completed_session_profiles(trades: pd.DataFrame, *, price_bin_usd: float = PRICE_BIN_USD) -> pd.DataFrame:
    """Produce profile/VWAP levels only after each fixed UTC session has ended."""
    required = {"price", "quantity", "quote_quantity", "time_us"}
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"trades missing required columns: {sorted(missing)}")
    if price_bin_usd <= 0:
        raise ValueError("price_bin_usd must be positive")
    frame = trades.copy()
    frame["ts_ms"] = (pd.to_numeric(frame["time_us"], errors="raise") // 1_000).astype("int64")
    frame["session_start"] = _session_start_ms(frame["ts_ms"])
    frame["session"] = _session_name(frame["ts_ms"])
    frame = frame.dropna(subset=["session_start", "session"])
    frame["price"] = pd.to_numeric(frame["price"], errors="raise")
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="raise")
    frame["quote_quantity"] = pd.to_numeric(frame["quote_quantity"], errors="raise")
    frame = frame[(frame["price"] > 0) & (frame["quantity"] > 0) & (frame["quote_quantity"] > 0)]
    frame["price_bin"] = np.floor(frame["price"] / price_bin_usd) * price_bin_usd
    rows: list[dict[str, Any]] = []
    for (session_start, session), group in frame.groupby(["session_start", "session"], sort=True):
        poc, val, vah = _value_area(group[["price_bin", "quantity"]])
        session_end = session_start + pd.Timedelta(hours=next(end - start for name, start, end in SESSIONS_UTC if name == session))
        total_qty = float(group["quantity"].sum())
        rows.append({
            "session": str(session),
            "session_start_ms": int(session_start.timestamp() * 1_000),
            "session_end_ms": int(session_end.timestamp() * 1_000),
            "profile_available_ms": int(session_end.timestamp() * 1_000),
            "poc": poc, "val": val, "vah": vah,
            "vwap": float(group["quote_quantity"].sum() / total_qty),
            "trade_count": int(len(group)), "base_volume": total_qty,
        })
    return pd.DataFrame(rows).sort_values("profile_available_ms", kind="stable").reset_index(drop=True)


def deribit_spot_frame(quotes: pd.DataFrame) -> pd.DataFrame:
    required = {"ts_ms", "instrument_key", "bid", "ask"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes missing required columns: {sorted(missing)}")
    spot = quotes.loc[quotes["instrument_key"].eq(DERIBIT_SPOT), ["ts_ms", "bid", "ask"]].copy()
    spot["ts_ms"] = pd.to_numeric(spot["ts_ms"], errors="raise").astype("int64") + BUCKET_MS
    spot["bid"] = pd.to_numeric(spot["bid"], errors="raise")
    spot["ask"] = pd.to_numeric(spot["ask"], errors="raise")
    spot = spot[(spot["bid"] > 0) & (spot["ask"] >= spot["bid"])]
    spot = spot.sort_values("ts_ms", kind="stable").drop_duplicates("ts_ms", keep="last")
    spot["mid"] = (spot["bid"] + spot["ask"]) / 2.0
    target = spot[["ts_ms", "mid"]].rename(columns={"ts_ms": "target_ms", "mid": "target_mid"})
    spot["target_ms"] = spot["ts_ms"] + HORIZON_MS
    spot = spot.merge(target, on="target_ms", how="left", validate="one_to_one")
    spot["forward_mid_return_bps"] = (spot["target_mid"] / spot["mid"] - 1.0) * 10_000.0
    return spot


def attach_completed_profiles(spot: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Backward join profile levels; a session never informs itself before close."""
    if profiles.empty:
        return spot.assign(profile_available_ms=np.nan, poc=np.nan, val=np.nan, vah=np.nan, vwap=np.nan)
    profile = profiles.sort_values("profile_available_ms", kind="stable")
    joined = pd.merge_asof(spot.sort_values("ts_ms", kind="stable"), profile,
                           left_on="ts_ms", right_on="profile_available_ms", direction="backward")
    joined["profile_age_ms"] = joined["ts_ms"] - joined["profile_available_ms"]
    joined["distance_to_poc_bps"] = (joined["mid"] / joined["poc"] - 1.0) * 10_000.0
    joined["distance_to_vwap_bps"] = (joined["mid"] / joined["vwap"] - 1.0) * 10_000.0
    joined["outside_value_area"] = np.where(joined["mid"] > joined["vah"], 1.0,
                                             np.where(joined["mid"] < joined["val"], -1.0, 0.0))
    return joined


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    ordered = frame.sort_values("ts_ms", kind="stable")
    times = ordered["ts_ms"].drop_duplicates().to_numpy()
    if len(times) < 2:
        return ordered.iloc[0:0], ordered.iloc[0:0], None
    cut = int(times[min(len(times) - 2, max(0, math.floor(len(times) * TRAIN_FRACTION) - 1))])
    return ordered[ordered.ts_ms <= cut], ordered[ordered.ts_ms > cut], cut


def _thresholds(train: pd.Series) -> tuple[float, float] | None:
    values = train.dropna().to_numpy(dtype=float)
    if not len(values):
        return None
    return float(np.quantile(values, 0.2)), float(np.quantile(values, 0.8))


def _extreme_summary(rows: pd.DataFrame, feature: str, thresholds: tuple[float, float] | None) -> dict[str, Any]:
    if thresholds is None:
        return {"low_count": 0, "high_count": 0, "low_mean_bps": None, "high_mean_bps": None, "reversion_supported": False}
    low, high = thresholds
    valid = rows[[feature, "forward_mid_return_bps"]].dropna()
    low_values = valid.loc[valid[feature] <= low, "forward_mid_return_bps"]
    high_values = valid.loc[valid[feature] >= high, "forward_mid_return_bps"]
    low_mean = float(low_values.mean()) if len(low_values) else None
    high_mean = float(high_values.mean()) if len(high_values) else None
    # A mean-reversion reference must have price rise below the profile and fall above it.
    supports = bool(len(low_values) >= MIN_EXTREME_ROWS and len(high_values) >= MIN_EXTREME_ROWS
                    and low_mean is not None and high_mean is not None and low_mean > 0 and high_mean < 0)
    return {"low_count": int(len(low_values)), "high_count": int(len(high_values)),
            "low_mean_bps": low_mean, "high_mean_bps": high_mean, "reversion_supported": supports}


def make_report(quotes: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    profiles = completed_session_profiles(trades)
    frame = attach_completed_profiles(deribit_spot_frame(quotes), profiles)
    observed = frame.dropna(subset=["poc", "vwap", "forward_mid_return_bps"]).copy()
    train, holdout, cutoff = _split(observed)
    features = {}
    for feature in ("distance_to_poc_bps", "distance_to_vwap_bps"):
        cutpoints = _thresholds(train[feature]) if not train.empty else None
        features[feature] = {"train_thresholds_bps": cutpoints, "holdout": _extreme_summary(holdout, feature, cutpoints)}
    directional_support = all(result["holdout"]["reversion_supported"] for result in features.values())
    enough_profiles = len(profiles) >= MIN_INDEPENDENT_PROFILES
    decision = (
        "research_candidate" if directional_support and enough_profiles
        else "insufficient_independent_sessions" if directional_support
        else "remove"
    )
    return {
        "method": {
            "venue": "Deribit BTC_USDC targets only. Binance Vision BTCUSDC is delayed completed-session profile input only; no Binance BBO, order, hedge, or PnL leg is modeled.",
            "session_convention": "Fixed UTC sessions: Asia 00:00-08:00, London 08:00-13:00, CME 13:00-21:00. This is an explicit research convention, not a claim about chart-platform settings.",
            "profile": f"{PRICE_BIN_USD:g} USD price bins; POC is max base-volume bin; VAL/VAH expand adjacent bins from POC to {VALUE_AREA_FRACTION:.0%} of base volume.",
            "availability": "A session profile is available only after its fixed session end and is backward-joined to later completed Deribit minute buckets.",
            "target": "Exact later completed Deribit BTC_USDC mid at +5 minutes; missing targets are unavailable, never substituted.",
            "split": "Chronological 70/30 split. Extreme cutpoints are fit on train only and frozen for holdout.",
        },
        "coverage": {"binance_trade_rows": int(len(trades)), "completed_profiles": int(len(profiles)), "deribit_observations": int(len(observed)), "train_cutoff_ms": cutoff},
        "results": {"profile_sample": profiles.head(50).to_dict("records"), "features": features},
        "summary": {
            "profile_mean_reversion_signal_supported": directional_support,
            "decision": decision,
            "decision_rule": "Retain only if both train-frozen POC and VWAP distance extremes have >=30 holdout rows, show signed 5-minute mean reversion, and survive at least 30 independent completed profiles.",
            "independent_profile_requirement": MIN_INDEPENDENT_PROFILES,
        },
        "limitations": ["Vision trade volume is not Binance order-book volume, so its profile is a delayed reference, not executable liquidity.", "Completed-session profiles cannot represent intrasecond footprint, queue, delta, or current-session value-area updates.", "Repeated minute observations under one profile are not independent; the decision requires at least 30 completed profiles.", "Deribit mid returns are signal diagnostics, not fills, fees, inventory, or PnL."],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report = make_report(shared.fetch_quotes(bucket_ms=BUCKET_MS), shared.load_binance_vision_btcusdc_trades(args.days))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
