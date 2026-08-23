"""1m-bar stink-quote backtester (NumPy-first).

Fill model (optimistic — document in notebooks)
-----------------------------------------------
A resting buy limit at ``L`` fills when the bar's **low ≤ L**, filled at ``L``.
There is **no L2 / queue**: this overstates fill probability (and may fill
through thin prints that would not have reached your size). Prefer treating
PnL as an upper-bound research signal, not executable expectancy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from stink_quoter.data import Ohlcvt, Trades, ohlcvt_from_trades

from .exit_logic import ExitBook, evaluate_exit_with_fill, init_exit_book, needs_hvn_levels
from .sizing import compute_size, open_book_risk_usd
from .stink import StinkParams


@dataclass(frozen=True, slots=True)
class DenseBars:
    """Dense bar grid with OHLCV + aggressor flow.

    ``bar_minutes`` is the grid step (1 = baseline research cadence).
    """

    pair: str
    ts: np.ndarray  # int64 unix seconds, every ``bar_minutes * 60``
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    sell_vol: np.ndarray
    buy_vol: np.ndarray
    bar_minutes: int = 1

    def __len__(self) -> int:
        return int(self.ts.shape[0])


@dataclass(slots=True)
class Position:
    fill_i: int
    fill_px: float
    size: float
    depth: float
    exit_i: int
    exit_px: float = np.nan
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_bps: float = 0.0
    exit_book: ExitBook | None = None
    orig_size: float = 0.0


@dataclass(slots=True)
class BacktestResult:
    params: StinkParams
    pair: str
    n_bars: int
    fills: int
    wins: int
    losses: int
    win_rate: float
    net_pnl_usd: float
    net_pnl_bps: float  # sum of per-trade bps (size-weighted later via avg)
    avg_pnl_bps: float
    sharpe_like: float  # mean/std of trade bps * sqrt(n_trades) if std>0
    max_dd_usd: float
    avg_hold_m: float
    time_in_market: float  # fraction of bars with open inventory
    fill_depths: np.ndarray
    trade_pnl_bps: np.ndarray
    trade_pnl_usd: np.ndarray
    equity_usd: np.ndarray  # mark-to-market equity per bar
    equity_ts: np.ndarray
    positions: list[Position] = field(default_factory=list)
    score: float = 0.0  # objective used by tuner
    avg_risk_usd: float = 0.0  # mean per-fill risk (size * px * stop_frac)
    avg_size: float = 0.0  # mean base qty per fill
    avg_notional: float = 0.0  # mean size * fill_px per fill

    def summary(self) -> dict[str, float | int | str]:
        return {
            "pair": self.pair,
            "fills": self.fills,
            "win_rate": self.win_rate,
            "net_pnl_usd": self.net_pnl_usd,
            "avg_pnl_bps": self.avg_pnl_bps,
            "sharpe_like": self.sharpe_like,
            "max_dd_usd": self.max_dd_usd,
            "avg_hold_m": self.avg_hold_m,
            "time_in_market": self.time_in_market,
            "score": self.score,
            "avg_risk_usd": self.avg_risk_usd,
            "avg_size": self.avg_size,
            "avg_notional": self.avg_notional,
        }


def build_dense_bars(
    trades: Trades,
    *,
    interval: int = 1,
) -> DenseBars:
    """Aggregate trades to sparse OHLCVT, then densify a contiguous grid with flow."""
    iv = int(interval)
    if iv < 1:
        raise ValueError("interval must be >= 1 minute")
    bars = ohlcvt_from_trades(trades, interval=iv)
    return densify_ohlcvt(bars, trades=trades, bar_minutes=iv)


def densify_ohlcvt(
    bars: Ohlcvt,
    trades: Trades | None = None,
    *,
    bar_minutes: int | None = None,
) -> DenseBars:
    """Forward-fill sparse OHLCV onto a contiguous grid; optional sell/buy vol."""
    bm = int(bar_minutes if bar_minutes is not None else getattr(bars, "interval", 1) or 1)
    if bm < 1:
        raise ValueError("bar_minutes must be >= 1")
    step = bm * 60

    ts = bars.ts.astype(np.int64)
    if len(ts) == 0:
        z = np.empty(0, dtype=np.float64)
        return DenseBars(
            pair=bars.pair,
            ts=np.empty(0, dtype=np.int64),
            open=z,
            high=z,
            low=z,
            close=z,
            volume=z,
            sell_vol=z,
            buy_vol=z,
            bar_minutes=bm,
        )

    t0 = int(ts[0]) - int(ts[0]) % step
    t1 = int(ts[-1])
    grid = np.arange(t0, t1 + step, step, dtype=np.int64)
    n = len(grid)

    pos = np.full(n, -1, dtype=np.int64)
    bix = ((ts - t0) // step).astype(np.int64)
    ok = (bix >= 0) & (bix < n)
    pos[bix[ok]] = np.arange(len(ts), dtype=np.int64)[ok]

    hi = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    op = np.full(n, np.nan)
    cl = np.full(n, np.nan)
    vol = np.zeros(n, dtype=np.float64)
    m = pos >= 0
    hi[m] = bars.high[pos[m]]
    lo[m] = bars.low[pos[m]]
    op[m] = bars.open[pos[m]]
    cl[m] = bars.close[pos[m]]
    vol[m] = bars.volume[pos[m]]

    # Forward-fill close; empty OHLC falls back to ffilled close.
    ff = cl.copy()
    good = ~np.isnan(ff)
    idxf = np.where(good, np.arange(n), 0)
    np.maximum.accumulate(idxf, out=idxf)
    ff = np.where(good[idxf], ff[idxf], np.nan)
    # Back-fill leading NaNs with first valid close.
    if np.isnan(ff).any():
        first = int(np.flatnonzero(~np.isnan(ff))[0])
        ff[:first] = ff[first]
    cl2 = ff
    hi2 = np.where(np.isnan(hi), cl2, hi)
    lo2 = np.where(np.isnan(lo), cl2, lo)
    op2 = np.where(np.isnan(op), cl2, op)

    sell_vol = np.zeros(n, dtype=np.float64)
    buy_vol = np.zeros(n, dtype=np.float64)
    if trades is not None and len(trades) > 0:
        tb = (
            np.floor(np.asarray(trades.ts, dtype=np.float64) / float(step)).astype(np.int64)
        ) * step
        gi = ((tb - t0) // step).astype(np.int64)
        gok = (gi >= 0) & (gi < n)
        side = trades.side
        is_s = side == "s"
        is_b = side == "b"
        np.add.at(sell_vol, gi[gok & is_s], trades.volume[gok & is_s])
        np.add.at(buy_vol, gi[gok & is_b], trades.volume[gok & is_b])

    return DenseBars(
        pair=bars.pair,
        ts=grid,
        open=op2.astype(np.float64),
        high=hi2.astype(np.float64),
        low=lo2.astype(np.float64),
        close=cl2.astype(np.float64),
        volume=vol,
        sell_vol=sell_vol,
        buy_vol=buy_vol,
        bar_minutes=bm,
    )


def _minutes_to_bars(minutes: int, bar_minutes: int) -> int:
    """Convert wall-clock minutes to whole bars (at least 1)."""
    return max(1, int(minutes) // int(bar_minutes))


def _rolling_max(a: np.ndarray, w: int) -> np.ndarray:
    """O(n) rolling max via deque indices (w >= 1)."""
    from collections import deque

    out = np.full(len(a), np.nan, dtype=np.float64)
    dq: deque[int] = deque()
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        while dq[0] <= i - w:
            dq.popleft()
        if i >= w - 1:
            out[i] = a[dq[0]]
    return out


def _roll_sum(a: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(a.astype(np.float64), 0, 0.0))
    out = np.full(len(a), np.nan, dtype=np.float64)
    out[w - 1 :] = c[w:] - c[:-w]
    return out


def _rv60(close: np.ndarray, w: int) -> np.ndarray:
    n = len(close)
    r1 = np.zeros(n, dtype=np.float64)
    r1[1:] = np.diff(close) / np.maximum(close[:-1], 1e-12)
    c1 = np.cumsum(r1)
    c2 = np.cumsum(r1 * r1)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= w:
        return out
    s1 = c1[w:] - c1[:-w]
    s2 = c2[w:] - c2[:-w]
    out[w:] = np.sqrt(np.maximum(s2 / w - (s1 / w) ** 2, 0.0))
    return out


@dataclass(slots=True)
class _Features:
    ref_high: np.ndarray
    rv: np.ndarray
    rv_thr: float
    sell_share5: np.ndarray
    sell_ratio: np.ndarray
    hours: np.ndarray
    flow_vol5: np.ndarray  # sell+buy aggressor vol over ~5m


def _compute_features(bars: DenseBars, p: StinkParams) -> _Features:
    n = len(bars)
    bm = max(1, int(bars.bar_minutes))
    lookback = _minutes_to_bars(p.lookback_w, bm)
    rv_w = _minutes_to_bars(p.rv_window, bm)
    # Wall-clock sell-flow windows: ~5m share, ~60m baseline (scaled to bars).
    sell_w = _minutes_to_bars(5, bm)
    base_w = _minutes_to_bars(60, bm)

    ref = _rolling_max(bars.high, lookback)
    rv = _rv60(bars.close, rv_w)
    finite = rv[np.isfinite(rv)]
    rv_thr = float(np.quantile(finite, p.rv_quantile)) if finite.size else np.inf

    sell5 = _roll_sum(bars.sell_vol, sell_w)
    tot5 = _roll_sum(bars.sell_vol + bars.buy_vol, sell_w)
    sell_share5 = np.divide(sell5, tot5, out=np.zeros(n), where=(tot5 > 0) & np.isfinite(tot5))

    base60 = _roll_sum(bars.sell_vol, base_w) / float(base_w) * float(sell_w)
    sell_ratio = np.divide(sell5, base60, out=np.zeros(n), where=(base60 > 0) & np.isfinite(base60))

    hours = ((bars.ts % 86400) // 3600).astype(np.int64)
    return _Features(
        ref_high=ref,
        rv=rv,
        rv_thr=rv_thr,
        sell_share5=sell_share5,
        sell_ratio=sell_ratio,
        hours=hours,
        flow_vol5=np.nan_to_num(tot5, nan=0.0),
    )


def session_mult(hour: int, p: StinkParams) -> float:
    if not p.session_gate:
        return 1.0
    lo, hi = p.us_hours
    if lo <= hour < hi:
        return p.us_size_mult
    return 1.0


def vol_ok(i: int, feat: _Features, p: StinkParams) -> bool:
    if not p.vol_gate:
        return True
    v = feat.rv[i]
    return bool(np.isfinite(v) and v >= feat.rv_thr)


def flow_alive_ok(i: int, feat: object, p: StinkParams) -> bool:
    """True unless ``min_flow_vol_5m`` is set and recent aggressor vol is dead."""
    thr = float(p.min_flow_vol_5m)
    if thr <= 0.0:
        return True
    flow = getattr(feat, "flow_vol5", None)
    if flow is None:
        return True
    v = float(flow[i])
    return bool(np.isfinite(v) and v >= thr)


def sell_flow_ok(i: int, feat: _Features, p: StinkParams) -> bool:
    if not flow_alive_ok(i, feat, p):
        return False
    if not p.sell_flow_arm:
        return True
    return bool(
        feat.sell_share5[i] >= p.sell_share_5m_min
        or feat.sell_ratio[i] >= p.sell_vol_ratio_min
    )


def dd_ok(i: int, close: float, feat: _Features, p: StinkParams) -> bool:
    if p.min_dd_to_arm <= 0:
        return True
    ref = feat.ref_high[i]
    if not np.isfinite(ref) or ref <= 0:
        return False
    return bool((ref - close) / ref >= p.min_dd_to_arm)


def rung_armed(
    i: int,
    rung: int,
    n_rungs: int,
    feat: _Features,
    p: StinkParams,
    *,
    close: float,
) -> bool:
    """Whether rung ``rung`` (0=shallowest) may rest at bar i."""
    if not vol_ok(i, feat, p):
        return False
    if not dd_ok(i, close, feat, p):
        return False
    # Dead-LVN filter applies even when directional sell_flow_arm is off.
    if not flow_alive_ok(i, feat, p):
        return False
    if p.asia_deeper_only:
        alo, ahi = p.asia_hours
        ulo, uhi = p.us_hours
        h = int(feat.hours[i])
        in_us = ulo <= h < uhi
        in_asia = alo <= h < ahi
        if in_asia and not in_us and rung == 0 and n_rungs > 1:
            return False
    deepest = rung == n_rungs - 1
    if p.sell_flow_arm and (deepest or not p.sell_flow_deepest_only):
        if not sell_flow_ok(i, feat, p):
            return False
    return True


# Back-compat private aliases (tests / older call sites).
_session_mult = session_mult
_vol_ok = vol_ok
_sell_flow_ok = sell_flow_ok
_dd_ok = dd_ok
_rung_armed = rung_armed


def score_result(res: BacktestResult, *, shallow_depth: float = 0.0075) -> float:
    """Objective: Sharpe-like trade quality + PnL, penalize shallow −EV fills."""
    if res.fills == 0:
        return -1e9
    pnl = res.net_pnl_usd
    sh = res.sharpe_like
    # Penalize fraction of fills at very shallow depths if they lose money.
    shallow = res.fill_depths < shallow_depth
    if shallow.any():
        shallow_pnl = float(res.trade_pnl_usd[shallow].sum())
        penalty = min(0.0, shallow_pnl) * 1.5
    else:
        penalty = 0.0
    # Mild penalty for churning too many fills with tiny avg edge.
    churn = 0.0
    if res.fills > 80 and res.avg_pnl_bps < 0:
        churn = -0.5 * (res.fills - 80)
    return float(pnl + 25.0 * sh + penalty + churn)


def _placement_is_profile(p: StinkParams) -> bool:
    return p.placement_mode.lower().strip() not in ("fixed_depth", "fixed")


FILL_MODES = ("bar_low", "close_le_limit", "sell_aggression")


def fill_touches(
    bars: DenseBars,
    i: int,
    limit: float,
    *,
    fill_mode: str = "bar_low",
) -> bool:
    """Whether bar ``i`` fills a resting buy at ``limit``.

    - ``bar_low`` — optimistic: low ≤ limit (default research model).
    - ``close_le_limit`` — stricter: close also ≤ limit (ended through).
    - ``sell_aggression`` — bar_low touch **and** sell_vol > buy_vol.
    """
    mode = fill_mode.lower().strip()
    if mode not in FILL_MODES:
        raise ValueError(f"unknown fill_mode: {fill_mode!r}; expected one of {FILL_MODES}")
    if not (np.isfinite(limit) and float(bars.low[i]) <= float(limit)):
        return False
    if mode == "bar_low":
        return True
    if mode == "close_le_limit":
        return float(bars.close[i]) <= float(limit)
    # sell_aggression
    return float(bars.sell_vol[i]) > float(bars.buy_vol[i])


def _realize_slice(
    pos: Position,
    *,
    i: int,
    px: float,
    size: float,
    reason: str,
    fee: float,
) -> Position:
    """Build a closed lot for ``size`` units exited at ``px``."""
    notional_in = pos.fill_px * size
    notional_out = px * size
    pnl = (px - pos.fill_px) * size - fee * (notional_in + notional_out)
    closed = Position(
        fill_i=pos.fill_i,
        fill_px=pos.fill_px,
        size=float(size),
        depth=pos.depth,
        exit_i=i,
        exit_px=float(px),
        exit_reason=reason,
        pnl_usd=float(pnl),
        pnl_bps=float(pnl / max(notional_in, 1e-12) * 1e4),
        orig_size=pos.orig_size or pos.size,
    )
    return closed


def run_backtest(
    bars: DenseBars,
    params: StinkParams | None = None,
    *,
    profile_limits: np.ndarray | None = None,
    hvn_levels: np.ndarray | None = None,
    fill_mode: str = "bar_low",
) -> BacktestResult:
    """Walk dense bars; rest buy limits when armed; exit after horizon / TP / SL.

    When ``params.placement_mode`` is ``lvn`` / ``below_hvn``, pass a
    ``profile_limits`` vector (one price per bar, NaN = no quote) from
    ``profile.compute_profile_limits``. Gates (vol / sell-flow / dd) still apply.

    For HVN-based exits (``exit_mode`` in hvn_tp/soft_hvn/scale_hvn), pass
    ``hvn_levels`` from ``profile.compute_hvn_levels`` (shape ``n × top_hvn``).

    ``fill_mode`` defaults to optimistic bar-low touch; see ``fill_touches``.
    """
    p = params or StinkParams()
    p.validate()
    fill_mode = fill_mode.lower().strip()
    if fill_mode not in FILL_MODES:
        raise ValueError(f"unknown fill_mode: {fill_mode!r}")
    n = len(bars)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BacktestResult(
            params=p,
            pair=bars.pair,
            n_bars=0,
            fills=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            net_pnl_usd=0.0,
            net_pnl_bps=0.0,
            avg_pnl_bps=0.0,
            sharpe_like=0.0,
            max_dd_usd=0.0,
            avg_hold_m=0.0,
            time_in_market=0.0,
            fill_depths=empty,
            trade_pnl_bps=empty,
            trade_pnl_usd=empty,
            equity_usd=empty,
            equity_ts=empty,
            score=-1e9,
        )

    feat = _compute_features(bars, p)
    bm = max(1, int(bars.bar_minutes))
    warmup_bars = _minutes_to_bars(p.warmup_m, bm)
    exit_bars = _minutes_to_bars(p.exit_horizon_m, bm)
    depths = np.asarray(p.depths, dtype=np.float64)
    size_frac = np.asarray(p.size_fractions, dtype=np.float64)
    n_rungs = len(depths)
    fee = p.fee_bps * 1e-4
    use_profile = _placement_is_profile(p)
    use_hvn_exit = needs_hvn_levels(p)
    if use_profile:
        if profile_limits is None:
            raise ValueError("profile_limits required when placement_mode is lvn/below_hvn")
        if int(profile_limits.shape[0]) != n:
            raise ValueError("profile_limits length must match bars")
    if use_hvn_exit:
        if hvn_levels is None:
            raise ValueError("hvn_levels required for hvn/scale/soft exit modes")
        if int(hvn_levels.shape[0]) != n:
            raise ValueError("hvn_levels length must match bars")

    open_pos: list[Position] = []
    closed: list[Position] = []
    equity = np.zeros(n, dtype=np.float64)
    realized = 0.0
    in_mkt = 0

    for i in range(n):
        # --- exits first (same bar can exit before new fills) ---
        still_open: list[Position] = []
        for pos in open_pos:
            book = pos.exit_book or ExitBook(peak_px=pos.fill_px)
            slices = evaluate_exit_with_fill(
                p,
                book,
                fill_px=pos.fill_px,
                high=float(bars.high[i]),
                low=float(bars.low[i]),
                close=float(bars.close[i]),
                timed_out=(i >= pos.exit_i),
            )
            pos.exit_book = book
            remaining = float(pos.size)
            for slc in slices:
                qty = remaining * float(slc.size_frac)
                if qty <= 0:
                    continue
                lot = _realize_slice(pos, i=i, px=float(slc.px), size=qty, reason=slc.reason, fee=fee)
                realized += lot.pnl_usd
                closed.append(lot)
                remaining -= qty
            pos.size = remaining
            if remaining > 1e-16:
                still_open.append(pos)
        open_pos = still_open

        # --- fills: only when capacity remains ---
        if i >= warmup_bars and len(open_pos) < p.max_positions:
            ref = feat.ref_high[i]
            if np.isfinite(ref) and ref > 0:
                mid = float(bars.close[i])
                open_risk = open_book_risk_usd([(pos.size, pos.fill_px) for pos in open_pos], p)
                rv_i = float(feat.rv[i]) if np.isfinite(feat.rv[i]) else float("nan")
                hvn_row = hvn_levels[i] if use_hvn_exit else None

                def _open_lot(limit: float, depth: float, sf: float) -> None:
                    dec = compute_size(
                        p,
                        limit_px=limit,
                        mid_px=mid,
                        depth=depth,
                        size_fraction=sf,
                        hour=int(feat.hours[i]),
                        rv=rv_i,
                        rv_thr=float(feat.rv_thr),
                        n_open=len(open_pos),
                        open_risk_usd=open_book_risk_usd(
                            [(pos.size, pos.fill_px) for pos in open_pos], p
                        ),
                    )
                    if dec.size <= 0:
                        return
                    book = init_exit_book(
                        p,
                        fill_px=float(limit),
                        ref_high=float(ref),
                        hvn_levels_row=hvn_row,
                    )
                    open_pos.append(
                        Position(
                            fill_i=i,
                            fill_px=float(limit),
                            size=dec.size,
                            depth=depth,
                            exit_i=min(i + exit_bars, n - 1),
                            exit_book=book,
                            orig_size=dec.size,
                        )
                    )

                if use_profile:
                    if _rung_armed(i, 0, 1, feat, p, close=mid):
                        limit = float(profile_limits[i])
                        if fill_touches(bars, i, limit, fill_mode=fill_mode):
                            depth = float((ref - limit) / ref)
                            _open_lot(limit, depth, float(size_frac[0]))
                else:
                    order = np.argsort(depths)
                    for rung in order:
                        if len(open_pos) >= p.max_positions:
                            break
                        if not _rung_armed(i, int(rung), n_rungs, feat, p, close=mid):
                            continue
                        depth = float(depths[rung])
                        limit = float(ref * (1.0 - depth))
                        if fill_touches(bars, i, limit, fill_mode=fill_mode):
                            _open_lot(limit, depth, float(size_frac[rung]))

        # --- MTM equity ---
        mtm = realized
        for pos in open_pos:
            mtm += (bars.close[i] - pos.fill_px) * pos.size
        equity[i] = mtm
        if open_pos:
            in_mkt += 1

    # Force-close leftover at last close.
    if open_pos:
        i = n - 1
        for pos in open_pos:
            lot = _realize_slice(
                pos, i=i, px=float(bars.close[i]), size=float(pos.size), reason="eod", fee=fee
            )
            realized += lot.pnl_usd
            closed.append(lot)
        open_pos = []
        equity[-1] = realized

    # Aggregate scale-out slices back to one trade per entry (fill_i).
    from collections import defaultdict

    from .sizing import position_risk_usd

    groups: dict[int, list[Position]] = defaultdict(list)
    for c in closed:
        groups[int(c.fill_i)].append(c)
    trade_usd: list[float] = []
    trade_bps: list[float] = []
    trade_hold: list[float] = []
    trade_depth: list[float] = []
    trade_size: list[float] = []
    trade_notional: list[float] = []
    trade_risk: list[float] = []
    for fill_i in sorted(groups):
        lots = groups[fill_i]
        usd = float(sum(c.pnl_usd for c in lots))
        sz = float(sum(c.size for c in lots))
        fill_px = float(lots[0].fill_px)
        notional_in = fill_px * sz
        bps = usd / max(notional_in, 1e-12) * 1e4
        exit_i = max(int(c.exit_i) for c in lots)
        trade_usd.append(usd)
        trade_bps.append(bps)
        trade_hold.append(max(0, exit_i - fill_i) * bm)
        trade_depth.append(float(lots[0].depth))
        trade_size.append(sz)
        trade_notional.append(notional_in)
        trade_risk.append(position_risk_usd(sz, fill_px, p))

    pnl_usd = np.asarray(trade_usd, dtype=np.float64)
    pnl_bps = np.asarray(trade_bps, dtype=np.float64)
    depths_f = np.asarray(trade_depth, dtype=np.float64)
    holds = np.asarray(trade_hold, dtype=np.float64)
    sizes = np.asarray(trade_size, dtype=np.float64)
    notionals = np.asarray(trade_notional, dtype=np.float64)
    risks = np.asarray(trade_risk, dtype=np.float64)

    fills = int(pnl_usd.shape[0])
    wins = int(np.sum(pnl_usd > 0)) if fills else 0
    losses = int(np.sum(pnl_usd <= 0)) if fills else 0
    win_rate = wins / fills if fills else 0.0
    avg_bps = float(np.mean(pnl_bps)) if fills else 0.0
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else (avg_bps * 0.0)
    # Max drawdown on equity curve
    peak = np.maximum.accumulate(equity) if n else equity
    dd = equity - peak
    max_dd = float(dd.min()) if n else 0.0
    res = BacktestResult(
        params=p,
        pair=bars.pair,
        n_bars=n,
        fills=fills,
        wins=wins,
        losses=losses,
        win_rate=float(win_rate),
        net_pnl_usd=float(pnl_usd.sum()) if fills else 0.0,
        net_pnl_bps=float(pnl_bps.sum()) if fills else 0.0,
        avg_pnl_bps=avg_bps,
        sharpe_like=float(sharpe),
        max_dd_usd=max_dd,
        avg_hold_m=float(np.mean(holds)) if fills else 0.0,
        time_in_market=float(in_mkt / n) if n else 0.0,
        fill_depths=depths_f,
        trade_pnl_bps=pnl_bps,
        trade_pnl_usd=pnl_usd,
        equity_usd=equity,
        equity_ts=bars.ts,
        positions=closed,
        avg_risk_usd=float(np.mean(risks)) if fills else 0.0,
        avg_size=float(np.mean(sizes)) if fills else 0.0,
        avg_notional=float(np.mean(notionals)) if fills else 0.0,
    )
    res.score = score_result(res)
    return res


def metrics_table(results: Sequence[BacktestResult], *, labels: Sequence[str] | None = None) -> str:
    """Plain-text metrics table for notebooks / smoke logs."""
    labs = list(labels) if labels is not None else [f"run{i}" for i in range(len(results))]
    headers = (
        "label",
        "fills",
        "win%",
        "net_usd",
        "avg_bps",
        "sharpe",
        "maxDD",
        "hold_m",
        "TiM%",
        "score",
    )
    rows = [headers]
    for lab, r in zip(labs, results):
        rows.append(
            (
                lab[:18],
                str(r.fills),
                f"{r.win_rate * 100:.1f}",
                f"{r.net_pnl_usd:.2f}",
                f"{r.avg_pnl_bps:.1f}",
                f"{r.sharpe_like:.2f}",
                f"{r.max_dd_usd:.2f}",
                f"{r.avg_hold_m:.1f}",
                f"{r.time_in_market * 100:.1f}",
                f"{r.score:.1f}",
            )
        )
    widths = [max(len(rows[i][j]) for i in range(len(rows))) for j in range(len(headers))]
    lines = []
    for i, row in enumerate(rows):
        line = "  ".join(str(cell).rjust(widths[j]) for j, cell in enumerate(row))
        lines.append(line)
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
