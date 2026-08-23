"""Session and rolling VWAP (NumPy/Numba)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from mm_prof.core.kernels import rolling_vwap_numba, session_vwap_stats


def session_vwap(classified: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """VWAP per ``session_id`` (requires session_id column on trades)."""
    for name in ("symbol", "session_id", "price", "quantity"):
        if name not in classified:
            raise ValueError(f"missing required column: {name}")

    symbols = np.asarray(classified["symbol"])
    sessions = np.asarray(classified["session_id"])
    prices = np.asarray(classified["price"], dtype=np.float64)
    qty = np.asarray(classified["quantity"], dtype=np.float64)

    keys = np.array([f"{s}|{sid}" for s, sid in zip(symbols, sessions)], dtype=object)
    unique, inverse = np.unique(keys, return_inverse=True)

    out_symbol = np.empty(unique.shape[0], dtype=object)
    out_session = np.empty(unique.shape[0], dtype=object)
    out_vwap = np.empty(unique.shape[0], dtype=np.float64)
    out_vol = np.empty(unique.shape[0], dtype=np.float64)

    for i, key in enumerate(unique):
        mask = inverse == i
        vwap, _, _, _ = session_vwap_stats(prices[mask], qty[mask])
        out_vwap[i] = vwap
        out_vol[i] = float(qty[mask].sum())
        sym, sid = str(key).split("|", 1)
        out_symbol[i] = sym
        out_session[i] = sid

    return {
        "symbol": out_symbol,
        "session_id": out_session,
        "vwap": out_vwap,
        "volume": out_vol,
    }


def rolling_vwap(
    classified: dict[str, np.ndarray],
    *,
    window: timedelta,
) -> dict[str, np.ndarray]:
    """Trailing volume-weighted VWAP ending at each trade timestamp."""
    if not isinstance(window, timedelta) or window <= timedelta(0):
        raise ValueError("window must be a positive timedelta")
    for name in ("ts", "price", "quantity"):
        if name not in classified:
            raise ValueError(f"missing required column: {name}")

    ts = np.asarray(classified["ts"], dtype=np.int64)
    price = np.asarray(classified["price"], dtype=np.float64)
    qty = np.asarray(classified["quantity"], dtype=np.float64)
    order = np.argsort(ts, kind="mergesort")
    ts_s = ts[order]
    price_s = price[order]
    qty_s = qty[order]
    window_us = np.int64(window.total_seconds() * 1_000_000)
    vwap = rolling_vwap_numba(ts_s, price_s, qty_s, window_us)

    out = {
        "ts": ts_s,
        "price": price_s,
        "rolling_vwap": vwap,
        "window_volume": np.empty(ts_s.shape[0], dtype=np.float64),
    }
    if "symbol" in classified:
        out["symbol"] = np.asarray(classified["symbol"])[order]
    return out


__all__ = ["rolling_vwap", "session_vwap"]
