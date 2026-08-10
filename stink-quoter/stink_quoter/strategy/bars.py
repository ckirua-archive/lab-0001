"""Tick-bar and volume-bar construction from Kraken trades (NumPy-first).

Tick bars: a new bar every ``N`` trades.
Volume bars: a new bar every ``V`` contracts of base volume (BTC for XBTUSD).

Each bar keeps OHLC, volume, trade count, and start/end timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stink_quoter.data import Trades


@dataclass(frozen=True, slots=True)
class InfoBars:
    """Information-driven OHLC bars (tick or volume)."""

    pair: str
    kind: str  # "tick" | "volume"
    threshold: float  # N trades or V volume
    start_ts: np.ndarray  # float64 unix seconds
    end_ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    n_trades: np.ndarray  # int64
    sell_vol: np.ndarray
    buy_vol: np.ndarray

    def __len__(self) -> int:
        return int(self.end_ts.shape[0])

    @property
    def typical(self) -> np.ndarray:
        """(H + L + C) / 3."""
        return (self.high + self.low + self.close) / 3.0


def _aggregate_slices(
    trades: Trades,
    ends: np.ndarray,
) -> InfoBars:
    """Aggregate trades into bars whose last trade index is ``ends[k]`` (exclusive)."""
    n_bars = int(ends.shape[0])
    if n_bars == 0:
        z = np.empty(0, dtype=np.float64)
        zi = np.empty(0, dtype=np.int64)
        return InfoBars(
            pair=trades.pair,
            kind="",
            threshold=0.0,
            start_ts=z,
            end_ts=z,
            open=z,
            high=z,
            low=z,
            close=z,
            volume=z,
            n_trades=zi,
            sell_vol=z,
            buy_vol=z,
        )

    px = np.asarray(trades.price, dtype=np.float64)
    vol = np.asarray(trades.volume, dtype=np.float64)
    ts = np.asarray(trades.ts, dtype=np.float64)
    side = trades.side
    is_s = side == "s"
    is_b = side == "b"

    starts = np.empty(n_bars, dtype=np.int64)
    starts[0] = 0
    starts[1:] = ends[:-1]

    open_ = px[starts]
    close = px[ends - 1]
    start_ts = ts[starts]
    end_ts = ts[ends - 1]
    n_trades = (ends - starts).astype(np.int64)

    # Contiguous partition trades[0:ends[-1]] → bar ids; aggregate with ufuncs.
    bar_id = np.repeat(np.arange(n_bars, dtype=np.int64), n_trades)
    high = np.full(n_bars, -np.inf, dtype=np.float64)
    low = np.full(n_bars, np.inf, dtype=np.float64)
    np.maximum.at(high, bar_id, px[: int(ends[-1])])
    np.minimum.at(low, bar_id, px[: int(ends[-1])])
    volume = np.bincount(bar_id, weights=vol[: int(ends[-1])], minlength=n_bars).astype(
        np.float64
    )
    sell_w = np.where(is_s[: int(ends[-1])], vol[: int(ends[-1])], 0.0)
    buy_w = np.where(is_b[: int(ends[-1])], vol[: int(ends[-1])], 0.0)
    sell_vol = np.bincount(bar_id, weights=sell_w, minlength=n_bars).astype(np.float64)
    buy_vol = np.bincount(bar_id, weights=buy_w, minlength=n_bars).astype(np.float64)

    return InfoBars(
        pair=trades.pair,
        kind="",
        threshold=0.0,
        start_ts=start_ts,
        end_ts=end_ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        n_trades=n_trades,
        sell_vol=sell_vol,
        buy_vol=buy_vol,
    )


def build_tick_bars(trades: Trades, n_trades: int) -> InfoBars:
    """New bar every ``n_trades`` prints (drop incomplete trailing bar)."""
    n = int(n_trades)
    if n < 1:
        raise ValueError("n_trades must be >= 1")
    m = len(trades)
    if m < n:
        out = _aggregate_slices(trades, np.empty(0, dtype=np.int64))
        return InfoBars(
            pair=out.pair,
            kind="tick",
            threshold=float(n),
            start_ts=out.start_ts,
            end_ts=out.end_ts,
            open=out.open,
            high=out.high,
            low=out.low,
            close=out.close,
            volume=out.volume,
            n_trades=out.n_trades,
            sell_vol=out.sell_vol,
            buy_vol=out.buy_vol,
        )
    n_bars = m // n
    ends = (np.arange(1, n_bars + 1, dtype=np.int64) * n)
    out = _aggregate_slices(trades, ends)
    return InfoBars(
        pair=out.pair,
        kind="tick",
        threshold=float(n),
        start_ts=out.start_ts,
        end_ts=out.end_ts,
        open=out.open,
        high=out.high,
        low=out.low,
        close=out.close,
        volume=out.volume,
        n_trades=out.n_trades,
        sell_vol=out.sell_vol,
        buy_vol=out.buy_vol,
    )


def build_volume_bars(trades: Trades, volume_threshold: float) -> InfoBars:
    """New bar every ``volume_threshold`` base-asset volume (drop incomplete tail)."""
    v_thr = float(volume_threshold)
    if v_thr <= 0:
        raise ValueError("volume_threshold must be > 0")
    m = len(trades)
    if m == 0:
        out = _aggregate_slices(trades, np.empty(0, dtype=np.int64))
        return InfoBars(
            pair=out.pair,
            kind="volume",
            threshold=v_thr,
            start_ts=out.start_ts,
            end_ts=out.end_ts,
            open=out.open,
            high=out.high,
            low=out.low,
            close=out.close,
            volume=out.volume,
            n_trades=out.n_trades,
            sell_vol=out.sell_vol,
            buy_vol=out.buy_vol,
        )

    vol = np.asarray(trades.volume, dtype=np.float64)
    csum = np.cumsum(vol)
    # Bar k closes at the first trade where cumulative vol crosses k * V.
    # Find all crossing indices via searchsorted on csum.
    total = float(csum[-1])
    n_bars = int(total // v_thr)
    if n_bars < 1:
        out = _aggregate_slices(trades, np.empty(0, dtype=np.int64))
        return InfoBars(
            pair=out.pair,
            kind="volume",
            threshold=v_thr,
            start_ts=out.start_ts,
            end_ts=out.end_ts,
            open=out.open,
            high=out.high,
            low=out.low,
            close=out.close,
            volume=out.volume,
            n_trades=out.n_trades,
            sell_vol=out.sell_vol,
            buy_vol=out.buy_vol,
        )

    targets = np.arange(1, n_bars + 1, dtype=np.float64) * v_thr
    # searchsorted returns first index where csum >= target → exclusive end = idx+1
    ends = np.searchsorted(csum, targets, side="left").astype(np.int64) + 1
    # Clamp (numerical edge when target == total exactly).
    ends = np.clip(ends, 1, m)
    # Deduplicate if a single large trade crosses multiple thresholds.
    uniq_ends = np.unique(ends)
    out = _aggregate_slices(trades, uniq_ends)
    return InfoBars(
        pair=out.pair,
        kind="volume",
        threshold=v_thr,
        start_ts=out.start_ts,
        end_ts=out.end_ts,
        open=out.open,
        high=out.high,
        low=out.low,
        close=out.close,
        volume=out.volume,
        n_trades=out.n_trades,
        sell_vol=out.sell_vol,
        buy_vol=out.buy_vol,
    )


def build_info_bars(
    trades: Trades,
    *,
    kind: str,
    tick_n: int = 100,
    volume_v: float = 10.0,
) -> InfoBars:
    """Dispatch helper for tick / volume bars."""
    k = kind.lower().strip()
    if k == "tick":
        return build_tick_bars(trades, tick_n)
    if k in ("volume", "vol", "salad"):
        return build_volume_bars(trades, volume_v)
    raise ValueError(f"unknown info-bar kind: {kind!r}")
