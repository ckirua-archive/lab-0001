"""Untested-zone tracker: nPOC / gaps / tails (NumPy + Numba fills)."""

from __future__ import annotations

import numpy as np

from mm_prof.core.kernels import mark_zone_fills


def track_untested_zones(
    session_metrics: dict[str, np.ndarray],
    trades: dict[str, np.ndarray],
    *,
    profile_histograms: dict[str, np.ndarray] | None = None,
    tail_volume_quantile: float = 0.05,
) -> dict[str, np.ndarray]:
    """Build untested zones and mark fills from subsequent trade prices."""
    for name in (
        "symbol",
        "session_id",
        "session_name",
        "session_start",
        "session_end",
        "poc",
        "vah",
        "val",
    ):
        if name not in session_metrics:
            raise ValueError(f"session_metrics missing: {name}")
    for name in ("symbol", "ts", "price"):
        if name not in trades:
            raise ValueError(f"trades missing column: {name}")

    n_sess = session_metrics["session_id"].shape[0]
    zones_symbol: list[str] = []
    zones_type: list[str] = []
    zones_id: list[str] = []
    zones_origin: list[str] = []
    zones_origin_name: list[str] = []
    zones_create: list[int] = []
    zones_lo: list[float] = []
    zones_hi: list[float] = []

    # Sort sessions by start
    order = np.argsort(session_metrics["session_start"])
    for idx in order:
        poc = session_metrics["poc"][idx]
        if poc is None or (isinstance(poc, float) and np.isnan(poc)):
            continue
        poc_f = float(poc)
        sid = str(session_metrics["session_id"][idx])
        sname = str(session_metrics["session_name"][idx])
        sym = str(session_metrics["symbol"][idx])
        create = int(session_metrics["session_end"][idx])
        zid = f"npoc:{sid}:{poc_f:.8g}-{poc_f:.8g}"
        zones_symbol.append(sym)
        zones_type.append("npoc")
        zones_id.append(zid)
        zones_origin.append(sid)
        zones_origin_name.append(sname)
        zones_create.append(create)
        zones_lo.append(poc_f)
        zones_hi.append(poc_f)

    # Gaps between consecutive sessions per symbol
    by_symbol: dict[str, list[int]] = {}
    for idx in order:
        sym = str(session_metrics["symbol"][idx])
        by_symbol.setdefault(sym, []).append(int(idx))

    for sym, idxs in by_symbol.items():
        for a, b in zip(idxs, idxs[1:]):
            prev_high = session_metrics["vah"][a]
            prev_low = session_metrics["val"][a]
            curr_high = session_metrics["vah"][b]
            curr_low = session_metrics["val"][b]
            if any(
                v is None or (isinstance(v, float) and np.isnan(v))
                for v in (prev_high, prev_low, curr_high, curr_low)
            ):
                continue
            prev_high_f, prev_low_f = float(prev_high), float(prev_low)
            curr_high_f, curr_low_f = float(curr_high), float(curr_low)
            if curr_low_f > prev_high_f:
                lo, hi = prev_high_f, curr_low_f
            elif curr_high_f < prev_low_f:
                lo, hi = curr_high_f, prev_low_f
            else:
                continue
            sid = str(session_metrics["session_id"][b])
            zones_symbol.append(sym)
            zones_type.append("gap")
            zones_id.append(f"gap:{sid}:{lo:.8g}-{hi:.8g}")
            zones_origin.append(sid)
            zones_origin_name.append(str(session_metrics["session_name"][b]))
            zones_create.append(int(session_metrics["session_start"][b]))
            zones_lo.append(lo)
            zones_hi.append(hi)

    # Tails from histograms — single-pass groupby on profile_id.
    if profile_histograms is not None and profile_histograms["price"].shape[0] > 0:
        profile_ids = np.asarray(profile_histograms["profile_id"]).astype(str)
        hist_price = np.asarray(profile_histograms["price"], dtype=np.float64)
        hist_vol = np.asarray(profile_histograms["volume"], dtype=np.float64)
        meta_by_sid = {
            str(session_metrics["session_id"][i]): int(i) for i in range(n_sess)
        }
        order_h = np.argsort(profile_ids, kind="mergesort")
        pids_sorted = profile_ids[order_h]
        cuts = np.flatnonzero(pids_sorted[1:] != pids_sorted[:-1]) + 1
        starts_h = np.concatenate(([0], cuts))
        ends_h = np.concatenate((cuts, [pids_sorted.shape[0]]))
        for a, b in zip(starts_h.tolist(), ends_h.tolist()):
            pid = str(pids_sorted[a])
            meta_idx = meta_by_sid.get(pid)
            if meta_idx is None:
                continue
            rows = order_h[a:b]
            prices = hist_price[rows]
            volumes = hist_vol[rows]
            if prices.shape[0] < 3:
                continue
            order_p = np.argsort(prices)
            prices = prices[order_p]
            volumes = volumes[order_p]
            total = float(volumes.sum())
            if total <= 0:
                continue
            threshold = total * tail_volume_quantile
            sym = str(session_metrics["symbol"][meta_idx])
            sid = str(session_metrics["session_id"][meta_idx])
            sname = str(session_metrics["session_name"][meta_idx])
            create = int(session_metrics["session_end"][meta_idx])

            acc = 0.0
            low_end = prices[0]
            for p, v in zip(prices, volumes):
                acc += v
                if acc > threshold:
                    break
                low_end = p
            if low_end > prices[0]:
                zones_symbol.append(sym)
                zones_type.append("tail")
                zones_id.append(f"tail:{sid}:{prices[0]:.8g}-{low_end:.8g}")
                zones_origin.append(sid)
                zones_origin_name.append(sname)
                zones_create.append(create)
                zones_lo.append(float(prices[0]))
                zones_hi.append(float(low_end))

            acc = 0.0
            high_start = prices[-1]
            for p, v in zip(reversed(prices), reversed(volumes)):
                acc += v
                if acc > threshold:
                    break
                high_start = p
            if high_start < prices[-1]:
                zones_symbol.append(sym)
                zones_type.append("tail")
                zones_id.append(f"tail:{sid}:{high_start:.8g}-{prices[-1]:.8g}")
                zones_origin.append(sid)
                zones_origin_name.append(sname)
                zones_create.append(create)
                zones_lo.append(float(high_start))
                zones_hi.append(float(prices[-1]))

    n = len(zones_id)
    if n == 0:
        return _empty_zones()

    create_us = np.asarray(zones_create, dtype=np.int64)
    price_low = np.asarray(zones_lo, dtype=np.float64)
    price_high = np.asarray(zones_hi, dtype=np.float64)

    trade_ts = np.asarray(trades["ts"], dtype=np.int64)
    trade_px = np.asarray(trades["price"], dtype=np.float64)
    order_t = np.argsort(trade_ts, kind="mergesort")
    trade_ts = trade_ts[order_t]
    trade_px = trade_px[order_t]
    trade_symbols = np.asarray(trades["symbol"])[order_t].astype(str)

    # Cache per-symbol trade slices once (avoid rescanning 1e8+ rows per zone).
    trades_by_sym: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sym in sorted(set(zones_symbol)):
        mask = trade_symbols == sym
        trades_by_sym[sym] = (trade_ts[mask], trade_px[mask])

    fill_ts = np.full(n, -1, dtype=np.int64)
    status = np.zeros(n, dtype=np.int8)
    frac = np.zeros(n, dtype=np.float64)

    for z in range(n):
        sym = zones_symbol[z]
        t_ts, t_px = trades_by_sym[sym]
        f_ts, f_st, f_fr = mark_zone_fills(
            create_us[z : z + 1],
            price_low[z : z + 1],
            price_high[z : z + 1],
            t_ts,
            t_px,
        )
        fill_ts[z] = f_ts[0]
        status[z] = f_st[0]
        frac[z] = f_fr[0]

    status_str = np.empty(n, dtype=object)
    fill_ts_out = np.empty(n, dtype=np.int64)
    for i in range(n):
        if status[i] == 0:
            status_str[i] = "untested"
            fill_ts_out[i] = -1
        elif status[i] == 1:
            status_str[i] = "partial"
            fill_ts_out[i] = fill_ts[i]
        else:
            status_str[i] = "full"
            fill_ts_out[i] = fill_ts[i]

    return {
        "symbol": np.asarray(zones_symbol, dtype=object),
        "zone_type": np.asarray(zones_type, dtype=object),
        "zone_id": np.asarray(zones_id, dtype=object),
        "origin_session_id": np.asarray(zones_origin, dtype=object),
        "origin_session_name": np.asarray(zones_origin_name, dtype=object),
        "create_ts": create_us,
        "price_low": price_low,
        "price_high": price_high,
        "fill_ts": fill_ts_out,
        "fill_status": status_str,
        "fill_fraction": frac,
    }


def _empty_zones() -> dict[str, np.ndarray]:
    return {
        "symbol": np.empty(0, dtype=object),
        "zone_type": np.empty(0, dtype=object),
        "zone_id": np.empty(0, dtype=object),
        "origin_session_id": np.empty(0, dtype=object),
        "origin_session_name": np.empty(0, dtype=object),
        "create_ts": np.empty(0, dtype=np.int64),
        "price_low": np.empty(0, dtype=np.float64),
        "price_high": np.empty(0, dtype=np.float64),
        "fill_ts": np.empty(0, dtype=np.int64),
        "fill_status": np.empty(0, dtype=object),
        "fill_fraction": np.empty(0, dtype=np.float64),
    }


__all__ = ["track_untested_zones"]
