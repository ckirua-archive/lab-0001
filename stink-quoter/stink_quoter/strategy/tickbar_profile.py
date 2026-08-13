"""Tick-bar builder + salad/footprint-style volume profile (numba/numpy).

Builds N-aggTrade tick bars from Binance Vision tape, then session/macro
POC/VAH/VAL, LVN/HVN, session VWAP, and delta features. Features are mapped
onto a Kraken PF_ 1m decision clock with **strict causality**: only completed
tick bars with ``end_ts <= decision_ts`` are visible.

This supersedes 1m timed-bar LVN proxies for footprint-style research.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from stink_quoter.data.binance_vision import AggTrades
from stink_quoter.strategy.market_profile import (
    VALUE_AREA_FRAC,
    MarketProfileSeries,
    _va_position,
    session_id_from_ts,
    session_key,
)
DEFAULT_TICK_N = 300


@dataclass(frozen=True, slots=True)
class TickBars:
    """Completed N-trade (aggTrade) bars with aggressor flow."""

    symbol: str
    tick_n: int
    start_ts: np.ndarray  # float64 unix seconds
    end_ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    buy_vol: np.ndarray
    sell_vol: np.ndarray
    delta: np.ndarray
    cum_delta: np.ndarray
    n_trades: np.ndarray  # int64 (== tick_n for complete bars)
    vwap: np.ndarray

    def __len__(self) -> int:
        return int(self.end_ts.shape[0])

    @property
    def typical(self) -> np.ndarray:
        return (self.high + self.low + self.close) / 3.0


@njit(cache=True)
def _build_tick_bars_numba(
    price: np.ndarray,
    qty: np.ndarray,
    ts_ms: np.ndarray,
    is_buyer_maker: np.ndarray,
    n_ticks: int,
) -> tuple:
    """Pack complete N-trade bars. Returns empty arrays when insufficient trades."""
    m = price.shape[0]
    n_bars = m // n_ticks
    start_ts = np.empty(n_bars, dtype=np.float64)
    end_ts = np.empty(n_bars, dtype=np.float64)
    open_ = np.empty(n_bars, dtype=np.float64)
    high = np.empty(n_bars, dtype=np.float64)
    low = np.empty(n_bars, dtype=np.float64)
    close = np.empty(n_bars, dtype=np.float64)
    volume = np.empty(n_bars, dtype=np.float64)
    buy_vol = np.empty(n_bars, dtype=np.float64)
    sell_vol = np.empty(n_bars, dtype=np.float64)
    delta = np.empty(n_bars, dtype=np.float64)
    vwap = np.empty(n_bars, dtype=np.float64)
    n_tr = np.empty(n_bars, dtype=np.int64)

    for b in range(n_bars):
        i0 = b * n_ticks
        i1 = i0 + n_ticks
        o = price[i0]
        h = o
        l = o
        c = price[i1 - 1]
        vol = 0.0
        buy = 0.0
        sell = 0.0
        pv = 0.0
        for i in range(i0, i1):
            p = price[i]
            q = qty[i]
            if p > h:
                h = p
            if p < l:
                l = p
            vol += q
            pv += p * q
            # is_buyer_maker True → seller-initiated
            if is_buyer_maker[i]:
                sell += q
            else:
                buy += q
        start_ts[b] = ts_ms[i0] * 1e-3
        end_ts[b] = ts_ms[i1 - 1] * 1e-3
        open_[b] = o
        high[b] = h
        low[b] = l
        close[b] = c
        volume[b] = vol
        buy_vol[b] = buy
        sell_vol[b] = sell
        delta[b] = buy - sell
        vwap[b] = pv / vol if vol > 0.0 else c
        n_tr[b] = n_ticks

    cum_delta = np.empty(n_bars, dtype=np.float64)
    run = 0.0
    for b in range(n_bars):
        run += delta[b]
        cum_delta[b] = run

    return (
        start_ts,
        end_ts,
        open_,
        high,
        low,
        close,
        volume,
        buy_vol,
        sell_vol,
        delta,
        cum_delta,
        n_tr,
        vwap,
    )


def build_tick_bars(
    trades: AggTrades,
    n_ticks: int = DEFAULT_TICK_N,
) -> TickBars:
    """Build completed ``n_ticks``-aggTrade bars (drop incomplete trailing group)."""
    n = int(n_ticks)
    if n < 1:
        raise ValueError("n_ticks must be >= 1")
    (
        start_ts,
        end_ts,
        open_,
        high,
        low,
        close,
        volume,
        buy_vol,
        sell_vol,
        delta,
        cum_delta,
        n_tr,
        vwap,
    ) = _build_tick_bars_numba(
        np.asarray(trades.price, dtype=np.float64),
        np.asarray(trades.quantity, dtype=np.float64),
        np.asarray(trades.transact_time_ms, dtype=np.int64),
        np.asarray(trades.is_buyer_maker, dtype=np.bool_),
        n,
    )
    return TickBars(
        symbol=trades.symbol,
        tick_n=n,
        start_ts=start_ts,
        end_ts=end_ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        buy_vol=buy_vol,
        sell_vol=sell_vol,
        delta=delta,
        cum_delta=cum_delta,
        n_trades=n_tr,
        vwap=vwap,
    )


@njit(cache=True)
def _value_area_from_hist(
    centers: np.ndarray, vols: np.ndarray, va_frac: float
) -> tuple:
    """POC / VAH / VAL from a dense histogram (centers ascending)."""
    n = vols.shape[0]
    if n == 0:
        return np.nan, np.nan, np.nan
    total = 0.0
    poc_i = 0
    best = -1.0
    for i in range(n):
        v = vols[i]
        total += v
        if v > best:
            best = v
            poc_i = i
    if total <= 0.0:
        return np.nan, np.nan, np.nan
    target = va_frac * total
    covered = vols[poc_i]
    lo = poc_i
    hi = poc_i
    while covered < target and (lo > 0 or hi < n - 1):
        left = vols[lo - 1] if lo > 0 else -1.0
        right = vols[hi + 1] if hi < n - 1 else -1.0
        if right >= left:
            hi += 1
            covered += vols[hi]
        else:
            lo -= 1
            covered += vols[lo]
    vah = centers[hi]
    val = centers[lo]
    if vah < val:
        vah, val = val, vah
    return centers[poc_i], vah, val


@njit(cache=True)
def _hist_va(
    prices: np.ndarray,
    volumes: np.ndarray,
    bin_size: float,
    va_frac: float,
) -> tuple:
    n = prices.shape[0]
    if n == 0 or bin_size <= 0.0:
        return np.nan, np.nan, np.nan
    p0 = prices[0]
    p1 = prices[0]
    for i in range(1, n):
        p = prices[i]
        if p < p0:
            p0 = p
        if p > p1:
            p1 = p
    if not (p1 >= p0):
        return np.nan, np.nan, np.nan
    lo = np.floor(p0 / bin_size) * bin_size - bin_size
    hi = np.ceil(p1 / bin_size) * bin_size + bin_size
    nb = int(np.floor((hi - lo) / bin_size + 0.5)) + 1
    if nb < 2:
        nb = 2
    vols = np.zeros(nb, dtype=np.float64)
    centers = np.empty(nb, dtype=np.float64)
    for i in range(nb):
        centers[i] = lo + (i + 0.5) * bin_size
    for i in range(n):
        idx = int(np.floor((prices[i] - lo) / bin_size))
        if idx < 0:
            idx = 0
        elif idx >= nb:
            idx = nb - 1
        vols[idx] += volumes[i]
    return _value_area_from_hist(centers, vols, va_frac)


@njit(cache=True)
def _adaptive_bin(prices: np.ndarray, floor: float) -> float:
    n = prices.shape[0]
    if n < 8:
        return max(floor, 50.0)
    # Approximate 5/95 percentiles via sort copy (n is lookback-sized).
    tmp = prices.copy()
    tmp.sort()
    i5 = int(0.05 * (n - 1))
    i95 = int(0.95 * (n - 1))
    rng = tmp[i95] - tmp[i5]
    return max(floor, rng / 40.0)


def _session_vwap_from_tickbars(tb: TickBars) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(tb)
    vwap = np.full(n, np.nan, dtype=np.float64)
    std = np.full(n, np.nan, dtype=np.float64)
    z = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return vwap, std, z
    typ = tb.typical
    vol = np.asarray(tb.volume, dtype=np.float64)
    keys = session_key(tb.end_ts.astype(np.int64))
    starts = np.empty(n, dtype=bool)
    starts[0] = True
    starts[1:] = keys[1:] != keys[:-1]
    pv = typ * vol
    c_pv = np.cumsum(pv)
    c_v = np.cumsum(vol)
    c_pv2 = np.cumsum(pv * typ)
    base_pv = np.zeros(n, dtype=np.float64)
    base_v = np.zeros(n, dtype=np.float64)
    base_pv2 = np.zeros(n, dtype=np.float64)
    last_pv = last_v = last_pv2 = 0.0
    for i in range(n):
        if starts[i]:
            last_pv = c_pv[i - 1] if i > 0 else 0.0
            last_v = c_v[i - 1] if i > 0 else 0.0
            last_pv2 = c_pv2[i - 1] if i > 0 else 0.0
        base_pv[i] = last_pv
        base_v[i] = last_v
        base_pv2[i] = last_pv2
    sum_pv = c_pv - base_pv
    sum_v = c_v - base_v
    sum_pv2 = c_pv2 - base_pv2
    good = sum_v > 0
    vwap[good] = sum_pv[good] / sum_v[good]
    mean_sq = np.zeros(n, dtype=np.float64)
    mean_sq[good] = sum_pv2[good] / sum_v[good]
    var = np.maximum(mean_sq - vwap * vwap, 0.0)
    std[good] = np.sqrt(var[good])
    mid = np.asarray(tb.close, dtype=np.float64)
    floor = np.where(np.isfinite(vwap) & (vwap > 0), vwap * 5e-5, 1.0)
    std_f = np.where(np.isfinite(std) & (std > floor), std, floor)
    ok = np.isfinite(mid) & np.isfinite(vwap) & (std_f > 0)
    z[ok] = (mid[ok] - vwap[ok]) / std_f[ok]
    return vwap, std_f, z


def _prior_session_va_tick(tb: TickBars, *, va_frac: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(tb)
    poc = np.full(n, np.nan, dtype=np.float64)
    vah = np.full(n, np.nan, dtype=np.float64)
    val = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return poc, vah, val
    typ = tb.typical
    vol = np.asarray(tb.volume, dtype=np.float64)
    keys = session_key(tb.end_ts.astype(np.int64))
    boundaries = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    prev_p = prev_h = prev_l = float("nan")
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        poc[s:e] = prev_p
        vah[s:e] = prev_h
        val[s:e] = prev_l
        bs = _adaptive_bin(typ[s:e], 1.0)
        prev_p, prev_h, prev_l = _hist_va(typ[s:e], vol[s:e], float(bs), float(va_frac))
    return poc, vah, val


@njit(cache=True)
def _rolling_time_va_lvn(
    end_ts: np.ndarray,
    typ: np.ndarray,
    vol: np.ndarray,
    close: np.ndarray,
    macro_lookback_s: float,
    macro_refresh_s: float,
    lvn_lookback_s: float,
    lvn_refresh_s: float,
    va_frac: float,
) -> tuple:
    """Causal time-window macro VA + nearest LVN above/below close."""
    n = end_ts.shape[0]
    mpoc = np.full(n, np.nan)
    mvah = np.full(n, np.nan)
    mval = np.full(n, np.nan)
    lvn_b = np.full(n, np.nan)
    lvn_a = np.full(n, np.nan)

    cur_p = cur_h = cur_l = np.nan
    cur_lb = cur_la = np.nan
    last_macro_t = -1e300
    last_lvn_t = -1e300
    # Sliding left pointers for O(n) window starts.
    i_macro = 0
    i_lvn = 0

    for i in range(n):
        t = end_ts[i]
        # Advance exclusive windows to bars with end_ts in (t - lookback, t]
        # Causal: use bars strictly before current bar close for refresh sample,
        # then hold levels through bar i (visible at end of bar i).
        while i_macro < i and end_ts[i_macro] <= t - macro_lookback_s:
            i_macro += 1
        while i_lvn < i and end_ts[i_lvn] <= t - lvn_lookback_s:
            i_lvn += 1

        if i > 0 and (t - last_macro_t) >= macro_refresh_s:
            a = i_macro
            b = i  # exclusive of current
            if b - a >= 8:
                bs = _adaptive_bin(typ[a:b], 1.0)
                cur_p, cur_h, cur_l = _hist_va(typ[a:b], vol[a:b], bs, va_frac)
                last_macro_t = t

        if i > 0 and (t - last_lvn_t) >= lvn_refresh_s:
            a = i_lvn
            b = i
            cur_lb = np.nan
            cur_la = np.nan
            if b - a >= 8:
                bs = _adaptive_bin(typ[a:b], 1.0)
                # Inline thin LVN search: build hist, find local minima vs close[i-1]
                p0 = typ[a]
                p1 = typ[a]
                for k in range(a, b):
                    p = typ[k]
                    if p < p0:
                        p0 = p
                    if p > p1:
                        p1 = p
                lo = np.floor(p0 / bs) * bs - bs
                hi = np.ceil(p1 / bs) * bs + bs
                nb = int(np.floor((hi - lo) / bs + 0.5)) + 1
                if nb < 3:
                    nb = 3
                hist = np.zeros(nb, dtype=np.float64)
                centers = np.empty(nb, dtype=np.float64)
                for j in range(nb):
                    centers[j] = lo + (j + 0.5) * bs
                for k in range(a, b):
                    idx = int(np.floor((typ[k] - lo) / bs))
                    if idx < 0:
                        idx = 0
                    elif idx >= nb:
                        idx = nb - 1
                    hist[idx] += vol[k]
                c_ref = close[i - 1]
                # Local minima
                for j in range(1, nb - 1):
                    if hist[j] < hist[j - 1] and hist[j] <= hist[j + 1]:
                        cj = centers[j]
                        if cj < c_ref:
                            if np.isnan(cur_lb) or cj > cur_lb:
                                cur_lb = cj
                        elif cj > c_ref:
                            if np.isnan(cur_la) or cj < cur_la:
                                cur_la = cj
                last_lvn_t = t

        mpoc[i] = cur_p
        mvah[i] = cur_h
        mval[i] = cur_l
        lvn_b[i] = cur_lb
        lvn_a[i] = cur_la

    return mpoc, mvah, mval, lvn_b, lvn_a


def compute_tickbar_market_profile(
    tb: TickBars,
    *,
    macro_lookback_s: float = 86400.0,
    macro_refresh_s: float = 3600.0,
    lvn_lookback_s: float = 14400.0,
    lvn_refresh_s: float = 1800.0,
    va_frac: float = VALUE_AREA_FRAC,
) -> MarketProfileSeries:
    """Market-profile features on the tick-bar clock (causal within that clock)."""
    n = len(tb)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int8)
        return MarketProfileSeries(zi, z, z, z, z, z, z, z, z, z, z, z, zi, zi)

    sid = session_id_from_ts(tb.end_ts.astype(np.int64))
    vwap, std, z = _session_vwap_from_tickbars(tb)
    poc, vah, val = _prior_session_va_tick(tb, va_frac=va_frac)
    mp, mh, ml, lvn_b, lvn_a = _rolling_time_va_lvn(
        np.asarray(tb.end_ts, dtype=np.float64),
        np.asarray(tb.typical, dtype=np.float64),
        np.asarray(tb.volume, dtype=np.float64),
        np.asarray(tb.close, dtype=np.float64),
        float(macro_lookback_s),
        float(macro_refresh_s),
        float(lvn_lookback_s),
        float(lvn_refresh_s),
        float(va_frac),
    )
    close = np.asarray(tb.close, dtype=np.float64)
    return MarketProfileSeries(
        session_id=sid,
        session_vwap=vwap,
        session_std=std,
        z_vwap=z,
        poc=poc,
        vah=vah,
        val=val,
        macro_poc=mp,
        macro_vah=mh,
        macro_val=ml,
        lvn_below=lvn_b,
        lvn_above=lvn_a,
        va_pos=_va_position(close, vah, val),
        macro_va_pos=_va_position(close, mh, ml),
    )


def _asof_f64(src_ts: np.ndarray, src: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    """Last src value with src_ts <= dst_ts[i]; NaN if none."""
    out = np.full(dst_ts.shape[0], np.nan, dtype=np.float64)
    if src_ts.size == 0 or dst_ts.size == 0:
        return out
    idx = np.searchsorted(src_ts, dst_ts, side="right") - 1
    ok = idx >= 0
    out[ok] = src[idx[ok]]
    return out


def _asof_i8(src_ts: np.ndarray, src: np.ndarray, dst_ts: np.ndarray) -> np.ndarray:
    out = np.zeros(dst_ts.shape[0], dtype=np.int8)
    if src_ts.size == 0 or dst_ts.size == 0:
        return out
    idx = np.searchsorted(src_ts, dst_ts, side="right") - 1
    ok = idx >= 0
    out[ok] = src[idx[ok]]
    return out


def map_profile_asof(
    mp: MarketProfileSeries,
    tick_end_ts: np.ndarray,
    decision_ts: np.ndarray,
) -> MarketProfileSeries:
    """Map tick-bar profile onto PF decision timestamps (causal asof).

    At decision bar ``i`` (unix seconds), only tick bars with
    ``end_ts <= decision_ts[i]`` are visible. No same-bar lookahead into
    incomplete tick groups.
    """
    src_ts = np.asarray(tick_end_ts, dtype=np.float64)
    dst_ts = np.asarray(decision_ts, dtype=np.float64)
    return MarketProfileSeries(
        session_id=_asof_i8(src_ts, mp.session_id, dst_ts),
        session_vwap=_asof_f64(src_ts, mp.session_vwap, dst_ts),
        session_std=_asof_f64(src_ts, mp.session_std, dst_ts),
        z_vwap=_asof_f64(src_ts, mp.z_vwap, dst_ts),
        poc=_asof_f64(src_ts, mp.poc, dst_ts),
        vah=_asof_f64(src_ts, mp.vah, dst_ts),
        val=_asof_f64(src_ts, mp.val, dst_ts),
        macro_poc=_asof_f64(src_ts, mp.macro_poc, dst_ts),
        macro_vah=_asof_f64(src_ts, mp.macro_vah, dst_ts),
        macro_val=_asof_f64(src_ts, mp.macro_val, dst_ts),
        lvn_below=_asof_f64(src_ts, mp.lvn_below, dst_ts),
        lvn_above=_asof_f64(src_ts, mp.lvn_above, dst_ts),
        va_pos=_asof_i8(src_ts, mp.va_pos, dst_ts),
        macro_va_pos=_asof_i8(src_ts, mp.macro_va_pos, dst_ts),
    )


def footprint_bar_poc_vah_val(
    tb: TickBars,
    *,
    bin_size: float | None = None,
    va_frac: float = VALUE_AREA_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-tick-bar footprint-style POC/VAH/VAL from that bar's OHLC range.

    Uses bar typical ± half-range as a single-sample proxy when only bar
    aggregates are kept (true intra-bar tick hist requires raw trades).
    Prefer ``compute_tickbar_market_profile`` for rolling salad LVN.
    """
    n = len(tb)
    poc = np.full(n, np.nan, dtype=np.float64)
    vah = np.full(n, np.nan, dtype=np.float64)
    val = np.full(n, np.nan, dtype=np.float64)
    typ = tb.typical
    vol = np.asarray(tb.volume, dtype=np.float64)
    for i in range(n):
        # Approximate bar profile with three nodes: low/typ/high weighted.
        px = np.array([tb.low[i], typ[i], tb.high[i]], dtype=np.float64)
        w = np.array([0.25 * vol[i], 0.50 * vol[i], 0.25 * vol[i]], dtype=np.float64)
        bs = float(bin_size) if bin_size is not None else max(1.0, (tb.high[i] - tb.low[i]) / 8.0)
        poc[i], vah[i], val[i] = _hist_va(px, w, bs, float(va_frac))
    return poc, vah, val


def build_profile_for_pf(
    trades: AggTrades,
    decision_ts: np.ndarray,
    *,
    tick_n: int = DEFAULT_TICK_N,
) -> tuple[TickBars, MarketProfileSeries, MarketProfileSeries]:
    """End-to-end: trades → tick bars → tick MP → PF-clock MP."""
    tb = build_tick_bars(trades, tick_n)
    mp_tick = compute_tickbar_market_profile(tb)
    mp_pf = map_profile_asof(mp_tick, tb.end_ts, decision_ts)
    return tb, mp_tick, mp_pf
