"""Numba hot-path kernels for Phase 0 transforms."""

from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True)
def classify_aggressor_flags(is_buyer_maker: np.ndarray) -> np.ndarray:
    """Return side codes: 1=buy, -1=sell. Trust is_buyer_maker (buy when False)."""
    n = is_buyer_maker.shape[0]
    out = np.empty(n, dtype=np.int8)
    for i in range(n):
        if is_buyer_maker[i]:
            out[i] = -1
        else:
            out[i] = 1
    return out


@nb.njit(cache=True)
def assign_activity_bars(weights: np.ndarray, size: float) -> np.ndarray:
    """Assign bar_index from cumulative activity weights (tick/volume/dollar)."""
    n = weights.shape[0]
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out
    cum = 0.0
    for i in range(n):
        cum += weights[i]
        idx = int((cum - 1e-12) / size)
        if idx < 0:
            idx = 0
        out[i] = idx
    return out


@nb.njit(cache=True)
def assign_time_bars(ts_us: np.ndarray, period_us: np.int64) -> np.ndarray:
    """Epoch-aligned time bars: bar_index from truncated timestamps."""
    n = ts_us.shape[0]
    out = np.empty(n, dtype=np.int64)
    if n == 0 or period_us <= 0:
        return out
    # Map unique truncated starts to dense indices in order of appearance.
    # First pass: truncate
    starts = np.empty(n, dtype=np.int64)
    for i in range(n):
        starts[i] = (ts_us[i] // period_us) * period_us
    # Second: dense rank by first occurrence order (assumes ts sorted).
    # Build mapping via scan.
    out[0] = 0
    current = starts[0]
    idx = 0
    for i in range(1, n):
        if starts[i] != current:
            idx += 1
            current = starts[i]
        out[i] = idx
    return out


@nb.njit(cache=True)
def aggregate_footprint(
    bar_index: np.ndarray,
    prices: np.ndarray,
    qty: np.ndarray,
    side: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate to unique (bar_index, price) levels.

    Returns bar_idx, price, buy_vol, sell_vol, sorted by (bar, price).
    Input must be sorted by (bar_index, price) for a single linear pass merge,
    but we re-sort via a simple insertion into dynamic unique keys.
    """
    n = bar_index.shape[0]
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f

    # Upper bound: n unique levels
    out_bar = np.empty(n, dtype=np.int64)
    out_price = np.empty(n, dtype=np.float64)
    out_buy = np.zeros(n, dtype=np.float64)
    out_sell = np.zeros(n, dtype=np.float64)

    # Caller must pre-sort by (bar_index, price).
    count = 0
    first = True
    cur_bar = np.int64(0)
    cur_price = 0.0
    buy = 0.0
    sell = 0.0

    for i in range(n):
        b = bar_index[i]
        p = prices[i]
        q = qty[i]
        s = side[i]
        if first:
            cur_bar = b
            cur_price = p
            buy = 0.0
            sell = 0.0
            first = False
        elif b != cur_bar or p != cur_price:
            out_bar[count] = cur_bar
            out_price[count] = cur_price
            out_buy[count] = buy
            out_sell[count] = sell
            count += 1
            cur_bar = b
            cur_price = p
            buy = 0.0
            sell = 0.0
        if s > 0:
            buy += q
        else:
            sell += q

    out_bar[count] = cur_bar
    out_price[count] = cur_price
    out_buy[count] = buy
    out_sell[count] = sell
    count += 1

    total = out_buy[:count] + out_sell[:count]
    return (
        out_bar[:count].copy(),
        out_price[:count].copy(),
        out_buy[:count].copy(),
        out_sell[:count].copy(),
        total,
    )


@nb.njit(cache=True)
def value_area_expand(
    prices: np.ndarray,
    volumes: np.ndarray,
    value_area_fraction: float,
) -> tuple[float, float, float, float]:
    """POC-anchored contiguous VA expand.

    prices must be sorted ascending; volumes aligned.
    Tie-break: lowest-price POC; expand prefers higher adjacent volume,
    then lower-price side on equal volume.
    Returns poc, vah, val, total_volume. If empty, returns (nan, nan, nan, 0).
    """
    n = prices.shape[0]
    if n == 0:
        return np.nan, np.nan, np.nan, 0.0

    total = 0.0
    for i in range(n):
        total += volumes[i]
    if total <= 0.0:
        return np.nan, np.nan, np.nan, 0.0

    # Lowest-price POC among equal max volumes (scan ascending).
    poc_index = 0
    max_vol = volumes[0]
    for i in range(1, n):
        if volumes[i] > max_vol:
            max_vol = volumes[i]
            poc_index = i

    left = poc_index
    right = poc_index
    included = volumes[poc_index]
    target = total * value_area_fraction

    while included < target and (left > 0 or right < n - 1):
        left_idx = left - 1 if left > 0 else -1
        right_idx = right + 1 if right < n - 1 else -1
        take_left = False
        if right_idx < 0:
            take_left = True
        elif left_idx >= 0 and volumes[left_idx] >= volumes[right_idx]:
            take_left = True
        if take_left:
            left = left_idx
            included += volumes[left]
        else:
            right = right_idx
            included += volumes[right]

    return prices[poc_index], prices[right], prices[left], total


@nb.njit(cache=True)
def session_vwap_stats(
    prices: np.ndarray,
    volumes: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return vwap, vwap_std, upper_1, lower_1 (nan if empty)."""
    n = prices.shape[0]
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    sum_q = 0.0
    sum_pq = 0.0
    for i in range(n):
        sum_q += volumes[i]
        sum_pq += prices[i] * volumes[i]
    if sum_q <= 0.0:
        return np.nan, np.nan, np.nan, np.nan
    vwap = sum_pq / sum_q
    var_acc = 0.0
    for i in range(n):
        d = prices[i] - vwap
        var_acc += d * d * volumes[i]
    std = np.sqrt(var_acc / sum_q)
    return vwap, std, vwap + std, vwap - std


@nb.njit(cache=True)
def signed_delta(qty: np.ndarray, side: np.ndarray) -> float:
    total = 0.0
    for i in range(qty.shape[0]):
        total += qty[i] * float(side[i])
    return total


@nb.njit(cache=True)
def bar_delta_and_cum(
    bar_index: np.ndarray,
    buy: np.ndarray,
    sell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse level rows to per-bar delta + cumulative delta.

    Input must be sorted by bar_index. Returns unique bars, buy, sell, bar_delta, cum_delta.
    """
    n = bar_index.shape[0]
    if n == 0:
        e_i = np.empty(0, dtype=np.int64)
        e_f = np.empty(0, dtype=np.float64)
        return e_i, e_f, e_f, e_f, e_f

    out_bar = np.empty(n, dtype=np.int64)
    out_buy = np.empty(n, dtype=np.float64)
    out_sell = np.empty(n, dtype=np.float64)
    count = 0
    cur = bar_index[0]
    bsum = 0.0
    ssum = 0.0
    for i in range(n):
        if bar_index[i] != cur:
            out_bar[count] = cur
            out_buy[count] = bsum
            out_sell[count] = ssum
            count += 1
            cur = bar_index[i]
            bsum = 0.0
            ssum = 0.0
        bsum += buy[i]
        ssum += sell[i]
    out_bar[count] = cur
    out_buy[count] = bsum
    out_sell[count] = ssum
    count += 1

    bars = out_bar[:count].copy()
    buys = out_buy[:count].copy()
    sells = out_sell[:count].copy()
    deltas = buys - sells
    cum = np.empty(count, dtype=np.float64)
    running = 0.0
    for i in range(count):
        running += deltas[i]
        cum[i] = running
    return bars, buys, sells, deltas, cum


@nb.njit(cache=True)
def detect_imbalance_stacks(
    bar_index: np.ndarray,
    prices: np.ndarray,
    buy: np.ndarray,
    sell: np.ndarray,
    ratio_threshold: float,
    min_stack_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-level imbalance flags and stack lengths.

    Input sorted by (bar_index, price).
    Returns:
      imbalance_ratio,
      direction (1=buy, -1=sell, 0=none),
      stack_length (0 if below min),
      stack_direction (same coding),
      stack_run_id (per bar; -1 if no stack)
    """
    n = bar_index.shape[0]
    ratio = np.zeros(n, dtype=np.float64)
    direction = np.zeros(n, dtype=np.int8)
    stack_len = np.zeros(n, dtype=np.int32)
    stack_dir = np.zeros(n, dtype=np.int8)
    stack_id = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return ratio, direction, stack_len, stack_dir, stack_id

    eps = 1e-12
    for i in range(n):
        br = buy[i] / (sell[i] if sell[i] > eps else eps)
        sr = sell[i] / (buy[i] if buy[i] > eps else eps)
        if br >= ratio_threshold:
            direction[i] = 1
            ratio[i] = br
        elif sr >= ratio_threshold:
            direction[i] = -1
            ratio[i] = sr
        else:
            ratio[i] = br if br >= sr else sr

    # Contiguous runs within each bar
    i = 0
    run_counter = 0
    while i < n:
        if direction[i] == 0:
            i += 1
            continue
        j = i + 1
        while (
            j < n
            and bar_index[j] == bar_index[i]
            and direction[j] == direction[i]
        ):
            j += 1
        length = j - i
        if length >= min_stack_length:
            for k in range(i, j):
                stack_len[k] = length
                stack_dir[k] = direction[i]
                stack_id[k] = run_counter
            run_counter += 1
        i = j

    return ratio, direction, stack_len, stack_dir, stack_id


@nb.njit(cache=True)
def assign_sessions_numba(
    ts_us: np.ndarray,
    session_starts: np.ndarray,
    session_ends: np.ndarray,
    session_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match timestamps to half-open UTC session intervals.

    session_* arrays list candidate intervals (may overlap).
    Returns (row_index, session_code_index) pairs — one row per match.
    """
    n = ts_us.shape[0]
    m = session_starts.shape[0]
    # worst case n * m
    max_out = n * m if m > 0 else 0
    rows = np.empty(max_out, dtype=np.int64)
    codes = np.empty(max_out, dtype=np.int64)
    count = 0
    for i in range(n):
        t = ts_us[i]
        for j in range(m):
            if session_starts[j] <= t < session_ends[j]:
                rows[count] = i
                codes[count] = session_codes[j]
                count += 1
    return rows[:count].copy(), codes[:count].copy()


@nb.njit(cache=True)
def mark_zone_fills(
    create_us: np.ndarray,
    price_low: np.ndarray,
    price_high: np.ndarray,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each zone, find first subsequent trade touching [low, high].

    Returns fill_ts (-1 if none), fill_status (0=untested, 1=partial, 2=full),
    fill_fraction.
    Trades must be sorted by ts.
    """
    n = create_us.shape[0]
    fill_ts = np.full(n, -1, dtype=np.int64)
    status = np.zeros(n, dtype=np.int8)
    frac = np.zeros(n, dtype=np.float64)
    nt = trade_ts.shape[0]
    for z in range(n):
        lo = price_low[z]
        hi = price_high[z]
        span = hi - lo
        first = np.int64(-1)
        hit_low = False
        hit_high = False
        touched = False
        min_touch = 0.0
        max_touch = 0.0
        for i in range(nt):
            if trade_ts[i] <= create_us[z]:
                continue
            p = trade_px[i]
            if p < lo or p > hi:
                # Track extremes for full-range gaps
                if p <= lo:
                    hit_low = True
                if p >= hi:
                    hit_high = True
                continue
            touched = True
            if first < 0:
                first = trade_ts[i]
                min_touch = p
                max_touch = p
            else:
                if p < min_touch:
                    min_touch = p
                if p > max_touch:
                    max_touch = p
            if p <= lo:
                hit_low = True
            if p >= hi:
                hit_high = True
        if not touched:
            # Point zones: equality already covered; gap full needs both sides
            continue
        fill_ts[z] = first
        if span <= 0.0:
            status[z] = 2
            frac[z] = 1.0
        elif hit_low and hit_high:
            status[z] = 2
            frac[z] = 1.0
        else:
            status[z] = 1
            covered = max_touch - min_touch
            f = covered / span if span > 0 else 1.0
            if f < 0.5:
                f = 0.5
            if f > 1.0:
                f = 1.0
            frac[z] = f
    return fill_ts, status, frac


@nb.njit(cache=True)
def histogram_from_trades(
    prices: np.ndarray,
    volumes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate unsorted trades into sorted price→volume histogram."""
    n = prices.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    order = np.argsort(prices)
    out_p = np.empty(n, dtype=np.float64)
    out_v = np.empty(n, dtype=np.float64)
    count = 0
    cur_p = prices[order[0]]
    cur_v = 0.0
    for k in range(n):
        i = order[k]
        p = prices[i]
        if p != cur_p:
            out_p[count] = cur_p
            out_v[count] = cur_v
            count += 1
            cur_p = p
            cur_v = 0.0
        cur_v += volumes[i]
    out_p[count] = cur_p
    out_v[count] = cur_v
    count += 1
    return out_p[:count].copy(), out_v[:count].copy()


@nb.njit(cache=True)
def bar_time_bounds(
    bar_index: np.ndarray,
    ts_us: np.ndarray,
    n_bars: np.int64,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar first/last trade timestamps. bar_index values in [0, n_bars)."""
    starts = np.empty(n_bars, dtype=np.int64)
    ends = np.empty(n_bars, dtype=np.int64)
    for b in range(n_bars):
        starts[b] = np.iinfo(np.int64).max
        ends[b] = np.iinfo(np.int64).min
    for i in range(bar_index.shape[0]):
        b = bar_index[i]
        t = ts_us[i]
        if t < starts[b]:
            starts[b] = t
        if t > ends[b]:
            ends[b] = t
    return starts, ends


@nb.njit(cache=True)
def rolling_vwap_numba(
    ts_us: np.ndarray,
    prices: np.ndarray,
    volumes: np.ndarray,
    window_us: np.int64,
) -> np.ndarray:
    """Trailing time-window VWAP; input sorted by ts ascending."""
    n = ts_us.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    left = 0
    sum_pq = 0.0
    sum_q = 0.0
    for i in range(n):
        sum_pq += prices[i] * volumes[i]
        sum_q += volumes[i]
        cutoff = ts_us[i] - window_us
        while left <= i and ts_us[left] < cutoff:
            sum_pq -= prices[left] * volumes[left]
            sum_q -= volumes[left]
            left += 1
        out[i] = sum_pq / sum_q if sum_q > 0 else np.nan
    return out
