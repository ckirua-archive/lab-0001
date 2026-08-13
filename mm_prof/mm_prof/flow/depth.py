"""Derived bookDepth features (relative % band imbalance). NumPy only."""

from __future__ import annotations

from typing import Any

import numpy as np

from mm_prof.core.arrays import as_utc_us, ensure_float64


def build_depth_features(
    book_depth: dict[str, np.ndarray],
    *,
    symbol: str | None = None,
    near_band_pct: float = 1.0,
) -> dict[str, np.ndarray]:
    """Collapse raw bookDepth snapshots into per-timestamp depth features.

    Vision ``bookDepth`` rows are relative percentage bands around mid
    (negative = bid side, positive = ask side) with ``depth`` / ``notional``.

    Derived per unique ``ts``:

    - ``bid_near`` / ``ask_near``: sum of notional in |percentage| ≤ near_band_pct
    - ``bid_far`` / ``ask_far``: sum of notional in |percentage| > near_band_pct
    - ``imbalance_near``: (bid_near − ask_near) / (bid_near + ask_near)
    - ``imbalance_all``: (bid_all − ask_all) / (bid_all + ask_all)
    - ``near_share``: (bid_near + ask_near) / (bid_all + ask_all)
    """
    if not book_depth or next(iter(book_depth.values())).shape[0] == 0:
        return _empty()

    ts = as_utc_us(book_depth["ts"])
    pct = ensure_float64(book_depth["percentage"])
    notional = ensure_float64(book_depth.get("notional", book_depth["depth"]))
    symbols = np.asarray(book_depth["symbol"]) if "symbol" in book_depth else None

    if symbol is not None and symbols is not None:
        mask = symbols == symbol
        ts, pct, notional = ts[mask], pct[mask], notional[mask]
        if symbols is not None:
            symbols = symbols[mask]

    if ts.size == 0:
        return _empty()

    order = np.argsort(ts, kind="mergesort")
    ts, pct, notional = ts[order], pct[order], notional[order]
    if symbols is not None:
        symbols = symbols[order]

    # Group contiguous equal timestamps
    uniq_ts: list[int] = []
    bid_near: list[float] = []
    ask_near: list[float] = []
    bid_far: list[float] = []
    ask_far: list[float] = []
    bid_all: list[float] = []
    ask_all: list[float] = []
    sym_out: list[Any] = []

    i = 0
    n = ts.shape[0]
    while i < n:
        j = i + 1
        while j < n and ts[j] == ts[i]:
            j += 1
        bn = an = bf = af = ba = aa = 0.0
        for k in range(i, j):
            p = pct[k]
            v = notional[k]
            if not np.isfinite(v):
                continue
            if p < 0:
                ba += v
                if abs(p) <= near_band_pct:
                    bn += v
                else:
                    bf += v
            elif p > 0:
                aa += v
                if abs(p) <= near_band_pct:
                    an += v
                else:
                    af += v
            # p == 0: ignore mid band or split — skip
        uniq_ts.append(int(ts[i]))
        bid_near.append(bn)
        ask_near.append(an)
        bid_far.append(bf)
        ask_far.append(af)
        bid_all.append(ba)
        ask_all.append(aa)
        if symbols is not None:
            sym_out.append(symbols[i])
        else:
            sym_out.append(symbol or "")
        i = j

    bn_a = np.asarray(bid_near, dtype=np.float64)
    an_a = np.asarray(ask_near, dtype=np.float64)
    ba_a = np.asarray(bid_all, dtype=np.float64)
    aa_a = np.asarray(ask_all, dtype=np.float64)
    near_den = bn_a + an_a
    all_den = ba_a + aa_a
    imb_near = np.where(near_den > 0, (bn_a - an_a) / near_den, np.nan)
    imb_all = np.where(all_den > 0, (ba_a - aa_a) / all_den, np.nan)
    near_share = np.where(all_den > 0, near_den / all_den, np.nan)

    return {
        "symbol": np.asarray(sym_out, dtype=object),
        "ts": np.asarray(uniq_ts, dtype=np.int64),
        "near_band_pct": np.full(len(uniq_ts), near_band_pct, dtype=np.float64),
        "bid_near": bn_a,
        "ask_near": an_a,
        "bid_far": np.asarray(bid_far, dtype=np.float64),
        "ask_far": np.asarray(ask_far, dtype=np.float64),
        "bid_all": ba_a,
        "ask_all": aa_a,
        "imbalance_near": imb_near.astype(np.float64),
        "imbalance_all": imb_all.astype(np.float64),
        "near_share": near_share.astype(np.float64),
    }


def asof_depth_imbalance(
    depth_features: dict[str, np.ndarray],
    event_ts: np.ndarray,
    *,
    field: str = "imbalance_near",
) -> np.ndarray:
    """As-of join: last depth feature at or before each event timestamp."""
    if not depth_features or depth_features["ts"].shape[0] == 0:
        return np.full(np.asarray(event_ts).shape, np.nan)
    dts = np.asarray(depth_features["ts"], dtype=np.int64)
    vals = np.asarray(depth_features[field], dtype=np.float64)
    event_ts = np.asarray(event_ts, dtype=np.int64)
    idx = np.searchsorted(dts, event_ts, side="right") - 1
    out = np.full(event_ts.shape, np.nan, dtype=np.float64)
    ok = idx >= 0
    out[ok] = vals[idx[ok]]
    return out


def _empty() -> dict[str, np.ndarray]:
    return {
        "symbol": np.empty(0, dtype=object),
        "ts": np.empty(0, dtype=np.int64),
        "near_band_pct": np.empty(0, dtype=np.float64),
        "bid_near": np.empty(0, dtype=np.float64),
        "ask_near": np.empty(0, dtype=np.float64),
        "bid_far": np.empty(0, dtype=np.float64),
        "ask_far": np.empty(0, dtype=np.float64),
        "bid_all": np.empty(0, dtype=np.float64),
        "ask_all": np.empty(0, dtype=np.float64),
        "imbalance_near": np.empty(0, dtype=np.float64),
        "imbalance_all": np.empty(0, dtype=np.float64),
        "near_share": np.empty(0, dtype=np.float64),
    }


__all__ = ["asof_depth_imbalance", "build_depth_features"]
