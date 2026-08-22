"""Aligned Kraken PF trade tape for pair replay."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from kraken_mm.research.run_liq_reversal_tick_equity import (
    TradePrint,
    build_second_bars,
    load_or_fetch_trades,
)

RESEARCH = Path(__file__).resolve().parents[1]
TICK_DIR = RESEARCH / "out" / "tick_cache"
BTC_SYMBOL = "PF_XBTUSD"
ETH_SYMBOL = "PF_ETHUSD"


@dataclass(frozen=True)
class AlignedTape:
    t0: float
    t1: float
    step_s: float
    ts: np.ndarray  # decision timestamps
    btc_mid: np.ndarray
    eth_mid: np.ndarray
    btc_bid: np.ndarray
    btc_ask: np.ndarray
    eth_bid: np.ndarray
    eth_ask: np.ndarray
    btc_trades: tuple[TradePrint, ...]
    eth_trades: tuple[TradePrint, ...]
    overlap_h: float
    n_steps: int
    source: str
    gaps: tuple[str, ...]


def _mid_from_trades(trades: Sequence[TradePrint], ts: float) -> float | None:
    """Last trade price at or before ``ts``."""
    lo, hi = 0, len(trades) - 1
    if hi < 0:
        return None
    if trades[0].ts > ts:
        return None
    best = None
    while lo <= hi:
        mid_i = (lo + hi) // 2
        if trades[mid_i].ts <= ts:
            best = trades[mid_i].price
            lo = mid_i + 1
        else:
            hi = mid_i - 1
    return best


def _synthetic_bbo(mid: float, *, half_bps: float = 2.0) -> tuple[float, float]:
    """PF tape has no book snapshots — use mid ± half_bps (eth_hygiene pattern)."""
    if mid <= 0:
        return 0.0, 0.0
    half = mid * half_bps * 1e-4
    return mid - half, mid + half


def load_pf_tapes(
    *,
    pages: int = 800,
    refresh: bool = False,
) -> tuple[list[TradePrint], list[TradePrint], str]:
    btc, src_b = load_or_fetch_trades(BTC_SYMBOL, max_pages=pages, refresh=refresh)
    eth, src_e = load_or_fetch_trades(ETH_SYMBOL, max_pages=pages, refresh=refresh)
    return btc, eth, f"{src_b};{src_e}"


def align_pf_tapes(
    btc: Sequence[TradePrint],
    eth: Sequence[TradePrint],
    *,
    step_s: float = 1.0,
    half_bps: float = 2.0,
    warmup_s: float = 120.0,
    source: str = "cache",
) -> AlignedTape:
    if not btc or not eth:
        raise RuntimeError("empty PF tape")
    t0 = max(btc[0].ts, eth[0].ts) + warmup_s
    t1 = min(btc[-1].ts, eth[-1].ts) - 30.0
    if t1 <= t0 + 60:
        raise RuntimeError(f"insufficient overlap: t0={t0} t1={t1}")

    ts_list: list[float] = []
    btc_m, eth_m = [], []
    btc_bid, btc_ask = [], []
    eth_bid, eth_ask = [], []
    t = t0
    while t <= t1:
        mb = _mid_from_trades(btc, t)
        me = _mid_from_trades(eth, t)
        if mb and me and mb > 0 and me > 0:
            bb, ba = _synthetic_bbo(mb, half_bps=half_bps)
            eb, ea = _synthetic_bbo(me, half_bps=half_bps)
            ts_list.append(t)
            btc_m.append(mb)
            eth_m.append(me)
            btc_bid.append(bb)
            btc_ask.append(ba)
            eth_bid.append(eb)
            eth_ask.append(ea)
        t += step_s

    if len(ts_list) < 120:
        raise RuntimeError(f"too few aligned steps: {len(ts_list)}")

    gaps: list[str] = []
    span_h = (t1 - t0) / 3600.0
    if span_h < 24:
        gaps.append(
            f"aligned PF overlap {span_h:.2f}h < 24h target — extend tick_cache pages or journal"
        )
    btc_only = (btc[-1].ts - btc[0].ts) / 3600.0
    eth_only = (eth[-1].ts - eth[0].ts) / 3600.0
    if abs(btc_only - eth_only) > 2.0:
        gaps.append(
            f"BTC tape {btc_only:.1f}h vs ETH {eth_only:.1f}h — alignment truncates to overlap"
        )

    return AlignedTape(
        t0=t0,
        t1=t1,
        step_s=step_s,
        ts=np.asarray(ts_list, dtype=float),
        btc_mid=np.asarray(btc_m, dtype=float),
        eth_mid=np.asarray(eth_m, dtype=float),
        btc_bid=np.asarray(btc_bid, dtype=float),
        btc_ask=np.asarray(btc_ask, dtype=float),
        eth_bid=np.asarray(eth_bid, dtype=float),
        eth_ask=np.asarray(eth_ask, dtype=float),
        btc_trades=tuple(btc),
        eth_trades=tuple(eth),
        overlap_h=span_h,
        n_steps=len(ts_list),
        source=source,
        gaps=tuple(gaps),
    )


def trades_in_window(
    trades: Sequence[TradePrint], t_start: float, t_end: float
) -> list[TradePrint]:
    return [t for t in trades if t_start <= t.ts < t_end]


def tape_summary(path: Path | None = None) -> dict:
    """Quick JSON-serializable span stats for one symbol file."""
    out: dict = {}
    for sym in (BTC_SYMBOL, ETH_SYMBOL):
        for pages in (40, 800):
            p = TICK_DIR / f"{sym}_trades_p{pages}.jsonl"
            if not p.is_file():
                continue
            t0 = t1 = None
            n = 0
            with p.open() as fh:
                for line in fh:
                    d = json.loads(line)
                    ts = float(d["ts"])
                    if ts > 1e12:
                        ts /= 1000.0
                    t0 = ts if t0 is None else min(t0, ts)
                    t1 = ts if t1 is None else max(t1, ts)
                    n += 1
            out[f"{sym}_p{pages}"] = {
                "n_trades": n,
                "t0_unix": t0,
                "t1_unix": t1,
                "span_h": (t1 - t0) / 3600.0 if t0 and t1 else 0.0,
                "path": str(p),
            }
    return out
