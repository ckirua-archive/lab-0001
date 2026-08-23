#!/usr/bin/env python3
"""Replay **Kraken LIVE** join_as policy on Deribit CH tape (research only).

Ports LIVE behavior from ``kraken_mm`` onto Deribit BTC futures/perp holdout:
L0 join external BBO (peel own size; fee floor steps *outside*), wide-book
join, reduce-only closes, antifarm multi-fill memory (≥6 bps), wick L1 from
1m candles, portfolio skew, mid-freshness skip.

Does **not** start Deribit LIVE or change Kraken LIVE.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_kraken_style_deribit_sim.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

# Wick defaults match LIVE drop-in before importing wick helpers.
os.environ.setdefault("KRAKEN_MM_WICK_STINK", "1")
os.environ.setdefault("KRAKEN_MM_WICK_INTERVAL", "1m")
os.environ.setdefault("KRAKEN_MM_WICK_LOOKBACK", "3")
os.environ.setdefault("KRAKEN_MM_WICK_MIN_BPS", "8")
os.environ.setdefault("KRAKEN_MM_WICK_MAX_BPS", "80")

from deribit_mm.strategy.sim_fills import aggressor_hits_quote  # noqa: E402
from kraken_mm.strategy import (  # noqa: E402
    AntifarmConfig,
    LastFill,
    unsafe_reverse,
)
from kraken_mm.strategy.engine import (  # noqa: E402
    BP,
    EngineConfig,
    MarketMakerEngine,
    QuoteIntent,
    QuoteLayer,
    tick_ceil,
    tick_floor,
)
from kraken_mm.strategy.instruments import InstrumentSpec  # noqa: E402
from kraken_mm.strategy.wick_quote import (  # noqa: E402
    Candle,
    attach_stink_prices,
    compute_wick_levels,
    wick_enabled,
)

import run_layer_step_binance_mid as _LS  # noqa: E402

# ---------------------------------------------------------------------------
# Freeze = Kraken LIVE drop-in (deploy/live-orders.drop-in.conf) + Deribit map
# ---------------------------------------------------------------------------
INSTRUMENTS = [
    ("future:BTC-PERPETUAL", "BTC-PERPETUAL"),
    ("future:BTC-25SEP26", "BTC-25SEP26"),
    ("future:BTC-25DEC26", "BTC-25DEC26"),
]
# Kraken PF → Deribit perp; dated FFs → dated futures (book-width caps).
MAX_BOOK_BY_SYM = {
    "BTC-PERPETUAL": 55.0,
    "BTC-25DEC26": 200.0,
    "BTC-25SEP26": 600.0,
}
VOL_SPOT_NAME = "BTC-PERPETUAL"
TICK_SIZE = 0.5
WINDOW_HOURS = 4.0
HOLDOUT_FRAC = 0.5
BOOK_STRIDE_MS = 200
REQUOTE_MS = 400
BOOK_MAX_AGE_MS = 2000  # mid-freshness analog
EQUITY_STRIDE_MS = 2_000
QUOTE_TRACE_STRIDE_MS = 1_000
QUOTE_TRACE_MAX = 2_500
MARKOUT_S = (1.0, 5.0)
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 2.0
JOIN_BUFFER_BPS = 1.5
CLIP_COIN = 0.0001
MAX_POS = 0.001
MAX_NET = 0.001
EQUITY_USD = 100.0
MAX_LAYERS = 2
WIDE_BOOK_BPS = 55.0

PATH_OUT = REPO / "research" / "kraken_style_deribit_sim_summary.json"
PNG_EQ = REPO / "research" / "kraken_style_deribit_sim_equity.png"
PNG_QF = REPO / "research" / "kraken_style_deribit_sim_quotes.png"
MD_OUT = REPO / "research" / "KRAKEN_STYLE_DERIBIT_SIM.md"
ENV_PATH = Path.home() / ".env"


def load_dotenv(path: Path = ENV_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def parse_bbo_sz(bids_json: str, asks_json: str) -> tuple[float, float, float, float] | None:
    try:
        bids = json.loads(bids_json)
        asks = json.loads(asks_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not bids or not asks:
        return None
    bid = float(bids[0]["price"])
    ask = float(asks[0]["price"])
    bid_sz = float(bids[0].get("size", 0.0) or 0.0)
    ask_sz = float(asks[0].get("size", 0.0) or 0.0)
    return bid, ask, bid_sz, ask_sz


def deribit_specs() -> dict[str, InstrumentSpec]:
    """Map Deribit names → Kraken InstrumentSpec (linear coin, tick 0.5)."""
    sep = datetime(2026, 9, 25, 8, 0, tzinfo=timezone.utc)
    dec = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
    return {
        "BTC-PERPETUAL": InstrumentSpec(
            "BTC-PERPETUAL", "XBT", "perp", tick_size=TICK_SIZE, size_decimals=4
        ),
        "BTC-25SEP26": InstrumentSpec(
            "BTC-25SEP26",
            "XBT",
            "dated",
            tick_size=TICK_SIZE,
            size_decimals=4,
            expiration=sep,
        ),
        "BTC-25DEC26": InstrumentSpec(
            "BTC-25DEC26",
            "XBT",
            "dated",
            tick_size=TICK_SIZE,
            size_decimals=4,
            expiration=dec,
        ),
    }


def load_deribit_holdout(
    window_hours: float = WINDOW_HOURS,
    *,
    database: str | None = None,
    instruments: list[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Native clickhouse-driver via ~/.env — no ClickHouse MCP.

    Defaults to ``deribit_btc``. Pass ``database='deribit_eth'`` / ETH
    ``instruments``, or set ``DERIBIT_SIM_DATABASE`` / call
    ``run_layer_step_binance_mid.configure_sim_currency('ETH')`` first.
    """
    from clickhouse_driver import Client

    env = load_dotenv()
    db = (
        database
        or os.environ.get("DERIBIT_SIM_DATABASE")
        or "deribit_btc"
    ).strip()
    instr = list(instruments) if instruments is not None else list(INSTRUMENTS)
    # Prefer shared loader instrument list when currency was configured on _LS.
    if instruments is None and getattr(_LS, "SIM_CURRENCY", "BTC") == "ETH":
        instr = list(_LS.INSTRUMENTS)
        db = database or getattr(_LS, "SIM_DATABASE", None) or db
    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database=db,
        connect_timeout=5,
        settings={"receive_timeout": 600},
    )
    keys = [k for k, _ in instr]
    key_to_name = dict(instr)
    mx = client.execute(
        "SELECT max(received_at_ms) FROM book_snapshots "
        f"WHERE instrument_key IN {tuple(keys)}"
    )[0][0]
    if mx is None or int(mx) <= 0:
        raise RuntimeError(f"no book_snapshots for instruments in {db}")
    t0 = int(mx) - int(window_hours * 3600 * 1000)
    in_list = ", ".join(f"'{k}'" for k in keys)
    t_load = time.time()
    book_rows = client.execute(
        f"""
        SELECT
            instrument_key,
            intDiv(coalesce(exchange_ts_ms, received_at_ms), {BOOK_STRIDE_MS})
                * {BOOK_STRIDE_MS} AS ts,
            argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)) AS bids_json,
            argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms)) AS asks_json
        FROM book_snapshots
        WHERE instrument_key IN ({in_list})
          AND received_at_ms > {t0}
          AND received_at_ms <= {int(mx)}
        GROUP BY instrument_key, ts
        ORDER BY ts
        """
    )
    trade_rows = client.execute(
        f"""
        SELECT instrument_key,
               coalesce(exchange_ts_ms, received_at_ms) AS ts,
               toFloat64(price) AS price,
               toFloat64(size) AS size,
               side
        FROM trades
        WHERE instrument_key IN ({in_list})
          AND received_at_ms > {t0}
          AND received_at_ms <= {int(mx)}
        ORDER BY ts
        """
    )
    books: list[dict] = []
    n_sz = 0
    for ikey, ts, bj, aj in book_rows:
        name = key_to_name.get(str(ikey))
        if not name:
            continue
        parsed = parse_bbo_sz(bj, aj)
        if parsed is None:
            continue
        bid, ask, bid_sz, ask_sz = parsed
        if bid_sz > 0 or ask_sz > 0:
            n_sz += 1
        books.append(
            {
                "ts_ms": int(ts),
                "instrument": name,
                "bid": bid,
                "ask": ask,
                "bid_sz": bid_sz,
                "ask_sz": ask_sz,
                "mid": 0.5 * (bid + ask),
            }
        )
    trades = [
        {
            "ts_ms": int(ts),
            "instrument": key_to_name.get(str(ikey), str(ikey)),
            "price": float(px),
            "size": float(sz),
            "side": str(side).lower(),
        }
        for ikey, ts, px, sz, side in trade_rows
        if str(ikey) in key_to_name
    ]
    meta = {
        "t0_ms": t0,
        "t1_ms": int(mx),
        "window_hours": window_hours,
        "load_s": round(time.time() - t_load, 2),
        "database": db,
        "source": (
            f"ClickHouse {db} native HTTP/driver (~/.env); "
            f"BBO stride={BOOK_STRIDE_MS}ms + trades; L1 sizes when present"
        ),
        "books_with_size": n_sz,
        "books_total": len(books),
        "size_coverage": (n_sz / len(books)) if books else 0.0,
        "n_trades": len(trades),
        "granularity": (
            f"book BBO @ {BOOK_STRIDE_MS}ms argMax (not full depth); "
            "trades tick-level; peel-own uses L1 size or 1-tick step-out"
        ),
    }
    return pd.DataFrame(books), pd.DataFrame(trades), meta


def candles_from_trades(trades: pd.DataFrame, symbol: str) -> list[Candle]:
    """Build completed 1m OHLC from Deribit trades (wick substitute for Kraken charts)."""
    g = trades.loc[trades["instrument"] == symbol].sort_values("ts_ms")
    if g.empty:
        return []
    rows: list[Candle] = []
    bucket: dict[str, Any] | None = None
    for r in g.itertuples(index=False):
        minute = int(r.ts_ms) // 60_000
        px = float(r.price)
        sz = float(r.size)
        if bucket is None or bucket["minute"] != minute:
            if bucket is not None:
                rows.append(
                    Candle(
                        ts_ms=bucket["minute"] * 60_000,
                        open=bucket["open"],
                        high=bucket["high"],
                        low=bucket["low"],
                        close=bucket["close"],
                        volume=bucket["vol"],
                    )
                )
            bucket = {
                "minute": minute,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "vol": sz,
            }
        else:
            bucket["high"] = max(bucket["high"], px)
            bucket["low"] = min(bucket["low"], px)
            bucket["close"] = px
            bucket["vol"] += sz
    # Drop in-progress last bar (LIVE wick_quote.completed_candles).
    return rows


def peel_external_bbo(
    *,
    bid: float,
    ask: float,
    bid_sz: float,
    ask_sz: float,
    our_bids: list[tuple[float, float]],
    our_asks: list[tuple[float, float]],
    tick: float,
) -> tuple[float, float, str]:
    """Peel own resting from L1; if we own the touch, step one tick outside."""
    tick = float(tick) if tick > 0 else TICK_SIZE
    ext_bid, ext_ask = float(bid), float(ask)
    tag = "ticker"

    def own_at(px: float, levels: list[tuple[float, float]]) -> float:
        tot = 0.0
        for p, q in levels:
            if abs(float(p) - float(px)) <= 0.5 * tick + 1e-12:
                tot += float(q)
        return tot

    ob = own_at(bid, our_bids)
    oa = own_at(ask, our_asks)
    if ob > 1e-15:
        rem = float(bid_sz) - ob if bid_sz > 0 else 0.0
        if rem <= 1e-12:
            ext_bid = tick_floor(float(bid) - tick, tick)
            tag = "peeled_bid"
    if oa > 1e-15:
        rem = float(ask_sz) - oa if ask_sz > 0 else 0.0
        if rem <= 1e-12:
            ext_ask = tick_ceil(float(ask) + tick, tick)
            tag = "peeled_ask" if tag == "ticker" else "peeled_both"
    if ext_ask <= ext_bid:
        return float(bid), float(ask), "ticker_crossed_peel"
    return ext_bid, ext_ask, tag


def apply_antifarm_step(
    intent: QuoteIntent,
    fills: list[LastFill],
    *,
    now_mono: float,
    tick: float,
    cfg: AntifarmConfig,
    bid: float | None,
    ask: float | None,
) -> QuoteIntent:
    """Multi-fill memory: step unsafe layers to strictest bound (LIVE runner shape)."""
    if not cfg.enabled or not fills:
        return intent
    out = deepcopy(intent)

    def strictest(side: str, price: float) -> float | None:
        best: float | None = None
        for fill in fills:
            unsafe, _edge, bound = unsafe_reverse(
                fill,
                side=side,
                price=price,
                now_mono=now_mono,
                tick=tick,
                cfg=cfg,
            )
            if not unsafe or not bound:
                continue
            if best is None:
                best = float(bound)
            elif side in ("sell", "ask"):
                best = max(best, float(bound))
            else:
                best = min(best, float(bound))
        return best

    new_bids: list[QuoteLayer] = []
    for ly in out.bids:
        bound = strictest("buy", float(ly.price))
        if bound is None:
            new_bids.append(ly)
            continue
        safe_px = tick_floor(float(bound), tick)
        if bid is not None and float(bid) > 0:
            touch = tick_floor(float(bid), tick)
            if touch < safe_px:
                safe_px = touch
        if safe_px - 1e-12 <= float(bound) and safe_px > 0:
            if any(abs(x.price - safe_px) <= tick for x in new_bids):
                continue
            new_bids.append(
                QuoteLayer(ly.side, safe_px, ly.size, ly.layer, reduce_only=ly.reduce_only)
            )
            out.reason = f"{out.reason}+antifarm" if out.reason else "antifarm"
    new_asks: list[QuoteLayer] = []
    for ly in out.asks:
        bound = strictest("sell", float(ly.price))
        if bound is None:
            new_asks.append(ly)
            continue
        safe_px = tick_ceil(float(bound), tick)
        if ask is not None and float(ask) > 0:
            touch = tick_ceil(float(ask), tick)
            if touch > safe_px:
                safe_px = touch
        if safe_px + 1e-12 >= float(bound) and safe_px > 0:
            if any(abs(x.price - safe_px) <= tick for x in new_asks):
                continue
            new_asks.append(
                QuoteLayer(ly.side, safe_px, ly.size, ly.layer, reduce_only=ly.reduce_only)
            )
            out.reason = f"{out.reason}+antifarm" if out.reason else "antifarm"
    out.bids = new_bids
    out.asks = new_asks
    return out


@dataclass
class ArmConfig:
    name: str
    mode: str  # kraken_style | mid_pm_half | join_touch
    antifarm: bool = True
    wick: bool = True
    peel: bool = True
    portfolio_skew: bool = True
    mid_fresh: bool = True
    # 0 = strict post-only cross; >0 ≈ queue participation at fee-floor depth
    fill_slack_ticks: float = 0.0


def live_engine_cfg(*, portfolio_skew: bool) -> EngineConfig:
    return EngineConfig(
        max_layers=MAX_LAYERS,
        quote_bps=3.0,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=CLIP_COIN,
        max_position_coin=MAX_POS,
        max_net_delta_coin=MAX_NET,
        soft_net_delta_frac=0.6,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0 if portfolio_skew else 0.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        max_book_spread_bps_by_symbol=dict(MAX_BOOK_BY_SYM),
        wide_book_opportunistic_bps=WIDE_BOOK_BPS,
        book_join_buffer_bps=JOIN_BUFFER_BPS,
        quote_model="join_as",
        as_gamma=0.1,
        as_kappa=50.0,
        as_horizon_s=3600.0,
        as_sigma=0.4,
        as_max_shift_bps=25.0,
        as_use_vol_term=True,
        layer_offset_bps=(),
    )


def mid_pm_half_intent(
    name: str,
    *,
    mid: float,
    bid: float,
    ask: float,
    pos: float,
    tick: float,
    fee_floor_bps: float,
) -> QuoteIntent:
    """Naive mid±fee_floor half; still RO + never cut inside book."""
    intent = QuoteIntent(symbol=name, quote_model="mid_pm_half", mid=mid)
    half = float(fee_floor_bps)
    bpx = tick_floor(mid * (1.0 - half * BP), tick)
    apx = tick_ceil(mid * (1.0 + half * BP), tick)
    if bid > 0:
        bpx = min(bpx, tick_floor(bid, tick))
    if ask > 0:
        apx = max(apx, tick_ceil(ask, tick))
    if apx <= bpx:
        intent.no_trade = True
        intent.reason = "crossed"
        return intent
    sz = CLIP_COIN
    bid_ro = pos < -1e-15
    ask_ro = pos > 1e-15
    at_max = abs(pos) >= MAX_POS - 1e-15
    if pos > 1e-15 and at_max:
        intent.asks = [QuoteLayer("sell", apx, min(sz, abs(pos)), 0, reduce_only=True)]
        intent.reason = "max_position_ro"
        return intent
    if pos < -1e-15 and at_max:
        intent.bids = [QuoteLayer("buy", bpx, min(sz, abs(pos)), 0, reduce_only=True)]
        intent.reason = "max_position_ro"
        return intent
    if not at_max or pos <= 1e-15:
        bsz = min(sz, abs(pos)) if bid_ro else sz
        if bsz > 0 and (not at_max or pos < 0):
            intent.bids = [QuoteLayer("buy", bpx, bsz, 0, reduce_only=bid_ro)]
    if not at_max or pos >= -1e-15:
        asz = min(sz, abs(pos)) if ask_ro else sz
        if asz > 0 and (not at_max or pos > 0):
            intent.asks = [QuoteLayer("sell", apx, asz, 0, reduce_only=ask_ro)]
    intent.half_bps = half
    intent.reason = "mid_pm_half"
    intent.fee_floor_bps = half
    return intent


def run_arm(
    arm: ArmConfig,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    candles_perp: list[Candle],
    equity_coin: float,
) -> dict:
    specs = deribit_specs()
    names = list(specs.keys())
    eng = MarketMakerEngine(live_engine_cfg(portfolio_skew=arm.portfolio_skew))
    fee_floor = eng.config.fee_floor_bps
    antifarm_cfg = AntifarmConfig(
        enabled=arm.antifarm,
        cooldown_s=60.0,
        min_edge_bps=6.0,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        ban_ticks=2,
        memory_ttl_s=900.0,
        memory_max_fills=64,
    )
    maker_fee = MAKER_FEE_BPS * BP

    events: list[tuple] = []
    for r in books.itertuples(index=False):
        events.append(
            (
                int(r.ts_ms),
                0,
                str(r.instrument),
                float(r.bid),
                float(r.ask),
                float(r.mid),
                float(getattr(r, "bid_sz", 0.0) or 0.0),
                float(getattr(r, "ask_sz", 0.0) or 0.0),
            )
        )
    for r in trades.itertuples(index=False):
        events.append(
            (
                int(r.ts_ms),
                1,
                str(r.instrument),
                float(r.price),
                float(r.size),
                str(r.side),
                0.0,
                0.0,
            )
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    last_book_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list[QuoteLayer]] = {n: [] for n in names}
    q_asks: dict[str, list[QuoteLayer]] = {n: [] for n in names}
    last_mid = {
        n: float(books.loc[books["instrument"] == n, "mid"].iloc[0])
        for n in names
        if (books["instrument"] == n).any()
    }
    last_bbo = {n: (0.0, 0.0, 0.0, 0.0) for n in names}
    fill_mem: dict[str, list[LastFill]] = {n: [] for n in names}
    fills: list[dict] = []
    path: list[dict] = []
    quote_trace: list[dict] = []
    n_quote = 0
    n_stale_skip = 0
    n_hard = 0
    n_antifarm = 0
    n_wick = 0
    n_ro_fills = 0
    n_wide = 0
    cum_fills = 0
    last_eq_emit = -(10**18)
    last_trace = -(10**18)
    t0_ms = int(events[0][0]) if events else 0

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid.get(n, 0.0) for n in names)

    def prune_memory(sym: str, now_s: float) -> None:
        ttl = antifarm_cfg.memory_ttl_s
        mem = [f for f in fill_mem[sym] if now_s - f.mono <= ttl]
        fill_mem[sym] = mem[-antifarm_cfg.memory_max_fills :]

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in specs:
            continue
        now_s = ts / 1000.0

        if kind == 0:
            bid, ask, mid, bid_sz, ask_sz = ev[3], ev[4], ev[5], ev[6], ev[7]
            last_mid[name] = mid
            last_bbo[name] = (bid, ask, bid_sz, ask_sz)
            last_book_ts[name] = ts

            if ts - last_quote_ts[name] >= REQUOTE_MS:
                n_quote += 1
                join_bid, join_ask = bid, ask
                peel_tag = "ticker"
                intent: QuoteIntent | None = None
                if arm.peel and arm.mode != "mid_pm_half":
                    join_bid, join_ask, peel_tag = peel_external_bbo(
                        bid=bid,
                        ask=ask,
                        bid_sz=bid_sz,
                        ask_sz=ask_sz,
                        our_bids=[(x.price, x.size) for x in q_bids[name]],
                        our_asks=[(x.price, x.size) for x in q_asks[name]],
                        tick=TICK_SIZE,
                    )
                stink_b = stink_a = None
                if arm.wick and wick_enabled() and arm.mode == "kraken_style":
                    wick = compute_wick_levels(
                        VOL_SPOT_NAME if name != VOL_SPOT_NAME else name,
                        mid=mid,
                        candles=candles_perp,
                    )
                    if name != VOL_SPOT_NAME and wick is not None:
                        # Scale PF wick bps onto dated mid (LIVE runner pattern).
                        ref = max(float(wick.upper_bps), float(wick.lower_bps))
                        wick = compute_wick_levels(
                            name, mid=mid, candles=[], ref_bps_mid=ref
                        )
                    if wick is not None:
                        stink_b, stink_a = attach_stink_prices(
                            mid=mid,
                            l0_bid=join_bid,
                            l0_ask=join_ask,
                            wick=wick,
                            tick=TICK_SIZE,
                        )
                        if stink_b or stink_a:
                            n_wick += 1

                if arm.mode == "mid_pm_half":
                    intent = mid_pm_half_intent(
                        name,
                        mid=mid,
                        bid=bid,
                        ask=ask,
                        pos=pos[name],
                        tick=TICK_SIZE,
                        fee_floor_bps=fee_floor,
                    )
                else:
                    cfg = eng.config
                    if arm.mode == "join_touch":
                        cfg = replace(
                            cfg,
                            max_layers=1,
                            inventory_skew_bps=0.0,
                            portfolio_skew_bps=0.0,
                            as_use_vol_term=False,
                        )
                        local_eng = MarketMakerEngine(cfg)
                    else:
                        local_eng = eng
                    intent = local_eng.compute_quotes(
                        specs[name],
                        bid=join_bid,
                        ask=join_ask,
                        spot=mid,
                        position_size=pos[name],
                        n_instruments=len(names),
                        portfolio_net_delta=net_delta(),
                        equity_coin=equity_coin,
                        stink_bid_px=stink_b if arm.mode == "kraken_style" else None,
                        stink_ask_px=stink_a if arm.mode == "kraken_style" else None,
                    )
                if intent.reason == "wide_book_join":
                    n_wide += 1
                if intent.flatten_required or intent.reason == "max_net_delta":
                    n_hard += 1
                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                else:
                    if arm.antifarm and arm.mode == "kraken_style":
                        prune_memory(name, now_s)
                        before_b, before_a = len(intent.bids), len(intent.asks)
                        intent = apply_antifarm_step(
                            intent,
                            fill_mem[name],
                            now_mono=now_s,
                            tick=TICK_SIZE,
                            cfg=antifarm_cfg,
                            bid=join_bid,
                            ask=join_ask,
                        )
                        if len(intent.bids) != before_b or len(intent.asks) != before_a:
                            n_antifarm += 1
                        if "antifarm" in (intent.reason or ""):
                            n_antifarm += 1
                    q_bids[name] = list(intent.bids)
                    q_asks[name] = list(intent.asks)
                last_quote_ts[name] = ts

                if (
                    name == VOL_SPOT_NAME
                    and ts - last_trace >= QUOTE_TRACE_STRIDE_MS
                    and len(quote_trace) < QUOTE_TRACE_MAX
                ):
                    last_trace = ts
                    qb = q_bids[name][0].price if q_bids[name] else None
                    qa = q_asks[name][0].price if q_asks[name] else None
                    quote_trace.append(
                        {
                            "ts_ms": ts,
                            "mid": mid,
                            "bid": bid,
                            "ask": ask,
                            "our_bid": qb,
                            "our_ask": qa,
                            "peel": peel_tag,
                            "reason": intent.reason,
                            "hours": (ts - t0_ms) / 3_600_000.0,
                        }
                    )

            if ts - last_eq_emit >= EQUITY_STRIDE_MS or not path:
                last_eq_emit = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": mark_equity(),
                        "portfolio_net_delta": net_delta(),
                        "n_fills": cum_fills,
                        "hours": (ts - t0_ms) / 3_600_000.0,
                    }
                )
        else:
            # Mid-freshness: cancel resting quotes when book is older than max age.
            if (
                arm.mid_fresh
                and BOOK_MAX_AGE_MS > 0
                and last_book_ts[name] > 0
                and (ts - last_book_ts[name]) > BOOK_MAX_AGE_MS
            ):
                if q_bids[name] or q_asks[name]:
                    n_stale_skip += 1
                q_bids[name] = []
                q_asks[name] = []

            # Trade / aggressor — conservative post-only: slack=0 (must cross join px).
            px, sz_usd, side = float(ev[3]), float(ev[4]), str(ev[5])
            trade_btc = sz_usd / px if px > 0 else 0.0
            rem = trade_btc
            if side == "buy" and q_asks[name]:
                new_asks: list[QuoteLayer] = []
                for ly in sorted(q_asks[name], key=lambda x: x.price):
                    if rem <= 1e-15:
                        new_asks.append(ly)
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=ly.price,
                        tick=TICK_SIZE,
                        slack_ticks=float(arm.fill_slack_ticks),
                    ):
                        new_asks.append(ly)
                        continue
                    fill_btc = min(rem, float(ly.size))
                    if fill_btc <= 0:
                        new_asks.append(ly)
                        continue
                    notional = fill_btc * float(ly.price)
                    pos[name] -= fill_btc
                    cash += notional
                    cash -= notional * maker_fee
                    rem -= fill_btc
                    cum_fills += 1
                    if ly.reduce_only:
                        n_ro_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "sell",
                            "price": float(ly.price),
                            "size_btc": fill_btc,
                            "size_usd": notional,
                            "layer": int(ly.layer),
                            "reduce_only": bool(ly.reduce_only),
                            "mid": last_mid.get(name, px),
                            "hours": (ts - t0_ms) / 3_600_000.0,
                        }
                    )
                    if arm.antifarm and arm.mode == "kraken_style":
                        fill_mem[name].append(
                            LastFill(name, "sell", float(ly.price), mono=now_s, ts=now_s)
                        )
                        prune_memory(name, now_s)
                    left = float(ly.size) - fill_btc
                    if left > 1e-15:
                        new_asks.append(
                            QuoteLayer(ly.side, ly.price, left, ly.layer, ly.reduce_only)
                        )
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                new_bids: list[QuoteLayer] = []
                for ly in sorted(q_bids[name], key=lambda x: -x.price):
                    if rem <= 1e-15:
                        new_bids.append(ly)
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=ly.price,
                        tick=TICK_SIZE,
                        slack_ticks=float(arm.fill_slack_ticks),
                    ):
                        new_bids.append(ly)
                        continue
                    fill_btc = min(rem, float(ly.size))
                    if fill_btc <= 0:
                        new_bids.append(ly)
                        continue
                    notional = fill_btc * float(ly.price)
                    pos[name] += fill_btc
                    cash -= notional
                    cash -= notional * maker_fee
                    rem -= fill_btc
                    cum_fills += 1
                    if ly.reduce_only:
                        n_ro_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "buy",
                            "price": float(ly.price),
                            "size_btc": fill_btc,
                            "size_usd": notional,
                            "layer": int(ly.layer),
                            "reduce_only": bool(ly.reduce_only),
                            "mid": last_mid.get(name, px),
                            "hours": (ts - t0_ms) / 3_600_000.0,
                        }
                    )
                    if arm.antifarm and arm.mode == "kraken_style":
                        fill_mem[name].append(
                            LastFill(name, "buy", float(ly.price), mono=now_s, ts=now_s)
                        )
                        prune_memory(name, now_s)
                    left = float(ly.size) - fill_btc
                    if left > 1e-15:
                        new_bids.append(
                            QuoteLayer(ly.side, ly.price, left, ly.layer, ly.reduce_only)
                        )
                q_bids[name] = new_bids

    if path:
        path.append(
            {
                "ts_ms": int(events[-1][0]),
                "equity_usd": mark_equity(),
                "portfolio_net_delta": net_delta(),
                "n_fills": cum_fills,
                "hours": (int(events[-1][0]) - t0_ms) / 3_600_000.0,
            }
        )

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills)
    summary = {
        "status": "ok",
        "arm": arm.name,
        "mode": arm.mode,
        "n_fills": int(len(fills)),
        "n_ro_fills": n_ro_fills,
        "final_pnl_usd": mark_equity(),
        "final_net_delta": net_delta(),
        "n_quote_attempts": n_quote,
        "n_hard_fuse": n_hard,
        "n_stale_skip": n_stale_skip,
        "n_antifarm_events": n_antifarm,
        "n_wick_quotes": n_wick,
        "n_wide_book_join": n_wide,
        "fee_floor_bps": fee_floor,
        "maker_fee_bps": MAKER_FEE_BPS,
        "fill_slack_ticks": float(arm.fill_slack_ticks),
        "equity_coin": equity_coin,
        "positions": {k: float(v) for k, v in pos.items()},
    }
    met = _LS.compute_grid_metrics(path_df, fill_df, books, summary, horizons_s=MARKOUT_S)
    eq = (
        path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(path_df)
        else np.array([])
    )
    met["final_equity_usd"] = float(eq[-1]) if len(eq) else 0.0
    met["max_drawdown_usd"] = _LS.max_drawdown(eq) if hasattr(_LS, "max_drawdown") else _max_dd(eq)
    met["equity_curve"] = _downsample(path_df)
    met["quote_trace"] = quote_trace
    met["fills_sample"] = fills[:80]
    return met


def _max_dd(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def _downsample(path_df: pd.DataFrame, max_points: int = 800) -> list[dict]:
    if path_df is None or path_df.empty:
        return []
    df = path_df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
    if len(df) > max_points:
        idx = np.linspace(0, len(df) - 1, max_points).astype(int)
        df = df.iloc[idx]
    return [
        {
            "ts_ms": int(r.ts_ms),
            "equity_usd": float(r.equity_usd),
            "net_delta": float(r.portfolio_net_delta),
            "n_fills": int(r.n_fills),
            "hours": float(getattr(r, "hours", 0.0) or 0.0),
        }
        for r in df.itertuples(index=False)
    ]


# bind max_drawdown if missing on _LS
if not hasattr(_LS, "max_drawdown"):
    _LS.max_drawdown = _max_dd  # type: ignore[attr-defined]


def gate_verdict(kraken: dict, baseline: dict) -> dict:
    """Honest PASS/FAIL/CONDITIONAL vs mid±half baseline."""
    adj_k = float(kraken.get("markout_adj_pnl_usd", float("-inf")))
    adj_b = float(baseline.get("markout_adj_pnl_usd", float("-inf")))
    fills_k = int(kraken.get("n_fills", 0))
    fills_b = int(baseline.get("n_fills", 0))
    fill_ok = fills_k >= max(1, int(0.5 * fills_b)) if fills_b else fills_k >= 0
    pnl_ok = adj_k >= adj_b - 1e-9
    reasons = []
    if pnl_ok and fill_ok and fills_k >= 3:
        verdict = "PASS"
        reasons.append("markout-adj ≥ mid±half and fills ≥50% of baseline with ≥3 fills")
    elif fills_k < 3:
        verdict = "CONDITIONAL"
        reasons.append(f"too few fills ({fills_k}) under strict post-only slack=0 for a hard PASS")
        if pnl_ok:
            reasons.append("adj directionally ≥ baseline")
    elif pnl_ok and not fill_ok:
        verdict = "CONDITIONAL"
        reasons.append("adj ≥ baseline but fill participation crushed")
    else:
        verdict = "FAIL"
        reasons.append(
            f"adj {adj_k:.4f} < baseline {adj_b:.4f} or fill gate failed "
            f"(fills {fills_k} vs {fills_b})"
        )
    return {
        "verdict": verdict,
        "reasons": reasons,
        "kraken_adj": adj_k,
        "baseline_adj": adj_b,
        "kraken_fills": fills_k,
        "baseline_fills": fills_b,
    }


def plot_equity(arms: list[dict], meta: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), constrained_layout=True)
    ax0, ax1 = axes
    colors = {
        "kraken_style": "#1f4e79",
        "join_touch": "#3d7ab5",
        "mid_pm_half": "#c45c26",
        "kraken_style_qslack": "#6aa84f",
        "mid_pm_half_qslack": "#e69138",
    }
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        xs = [c["hours"] for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax0.plot(
            xs,
            ys,
            label=f"{a['arm']} adj={a.get('markout_adj_pnl_usd', float('nan')):.3f}",
            color=colors.get(a["arm"], None),
            lw=1.6,
        )
    ax0.axhline(0.0, color="#888", lw=0.6)
    ax0.set_ylabel("equity USD (cash+MTM)")
    ax0.set_title(
        f"Kraken-style on Deribit | {meta.get('window', '')} | LIVE untouched"
    )
    ax0.legend(loc="best", fontsize=8)
    ax0.grid(True, alpha=0.25)

    names = [a["arm"] for a in arms]
    x = np.arange(len(names))
    eq = [float(a.get("final_equity_usd", 0.0)) for a in arms]
    adj = [float(a.get("markout_adj_pnl_usd", 0.0)) for a in arms]
    w = 0.35
    ax1.bar(x - w / 2, eq, width=w, color="#1f4e79", label="final equity")
    ax1.bar(x + w / 2, adj, width=w, color="#8fb4d9", label="markout-adj")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15)
    ax1.legend(fontsize=8)
    ax1.set_ylabel("USD")
    ax1.grid(True, axis="y", alpha=0.25)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_quotes_fills(kraken: dict, out: Path, meta: dict) -> None:
    trace = kraken.get("quote_trace") or []
    fills = [
        f
        for f in (kraken.get("fills_sample") or [])
        if f.get("instrument") == VOL_SPOT_NAME
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    if trace:
        xs = [t["hours"] for t in trace]
        ax.plot(xs, [t["mid"] for t in trace], color="#333", lw=1.0, label="mid")
        ax.plot(xs, [t["bid"] for t in trace], color="#6aa84f", lw=0.7, alpha=0.7, label="BBO bid")
        ax.plot(xs, [t["ask"] for t in trace], color="#cc4125", lw=0.7, alpha=0.7, label="BBO ask")
        ob = [t["our_bid"] for t in trace]
        oa = [t["our_ask"] for t in trace]
        ax.plot(xs, ob, color="#274e13", lw=1.1, ls="--", label="our bid")
        ax.plot(xs, oa, color="#990000", lw=1.1, ls="--", label="our ask")
    buys = [f for f in fills if f.get("side") == "buy"]
    sells = [f for f in fills if f.get("side") == "sell"]
    if buys:
        ax.scatter(
            [f["hours"] for f in buys],
            [f["price"] for f in buys],
            c="#1a73e8",
            s=18,
            marker="^",
            zorder=5,
            label="buy fill",
        )
        ro = [f for f in buys if f.get("reduce_only")]
        if ro:
            ax.scatter(
                [f["hours"] for f in ro],
                [f["price"] for f in ro],
                facecolors="none",
                edgecolors="#1a73e8",
                s=40,
                marker="o",
                zorder=6,
                label="RO buy",
            )
    if sells:
        ax.scatter(
            [f["hours"] for f in sells],
            [f["price"] for f in sells],
            c="#d93025",
            s=18,
            marker="v",
            zorder=5,
            label="sell fill",
        )
        ro = [f for f in sells if f.get("reduce_only")]
        if ro:
            ax.scatter(
                [f["hours"] for f in ro],
                [f["price"] for f in ro],
                facecolors="none",
                edgecolors="#d93025",
                s=40,
                marker="o",
                zorder=6,
                label="RO sell",
            )
    ax.set_xlabel("hours from holdout start")
    ax.set_ylabel("price")
    ax.set_title(f"{VOL_SPOT_NAME} BBO + our join + fills | slack=0 post-only")
    ax.legend(loc="best", fontsize=7, ncol=3)
    ax.grid(True, alpha=0.25)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def write_md(payload: dict, out: Path) -> None:
    meta = payload["meta"]
    arms = payload["arms"]
    gate = meta.get("gate") or {}
    by = {a["arm"]: a for a in arms}
    lines = [
        "# Kraken-style Deribit sim",
        "",
        "Research/sim only — **does not** start Deribit LIVE or change Kraken LIVE.",
        "",
        "## Method",
        "",
        "Port of Kraken LIVE `join_as` (`kraken_mm` + `deploy/live-orders.drop-in.conf`) onto",
        "Deribit BTC-PERPETUAL + dated futures using ClickHouse `deribit_btc` via native",
        "`clickhouse-driver` + `~/.env` (no ClickHouse MCP).",
        "",
        "### Behavior ported",
        "",
        "1. **L0 join external BBO** — peel own size at touch; never cut inside; fee floor",
        "   only steps *outside* on tight books (`_join_bbo_bid/ask`).",
        "2. **Ultra-wide books still quoted** — per-name caps (perp 55 / Dec 200 / Sep 600 bps);",
        "   reason `wide_book_join` above 55 bps opportunistic tag.",
        "3. **Reduce-only** closing side when positioned; suppress add at `max_pos`;",
        "   RO size ≤ `|pos|`.",
        "4. **Antifarm** — multi-fill memory TTL 900s, `required_edge ≥ 6 bps`",
        "   (`min_edge=6` and `2·maker+buffer`), step-to-bound / drop unsafe reverse.",
        "5. **Wick L1** — last N completed 1m candles from Deribit trades (perp), tens of bps",
        "   from real wicks (min 8 / max 80); dated names scale PF wick bps.",
        "6. **Portfolio / inventory skew** across perp + dated (PF→BTC-PERPETUAL,",
        "   FF dated→Deribit dated).",
        "7. **Mid-freshness analog** — skip quote if book age > 2s.",
        "",
        "### Fill model",
        "",
        "- **Conservative post-only (primary)**: fill iff aggressor crosses resting",
        "  join/fee-floor price (`slack_ticks=0`). Tight Deribit books → fee floor",
        "  steps outside → often **0 fills** (honest).",
        "- Sensitivity `*_qslack`: fee-floor queue slack (other Deribit sims); not LIVE.",
        "- No mid fills.",
        f"- Maker fee charged: {MAKER_FEE_BPS} bps per fill notional.",
        f"- Fee floor half: maker+buffer = {MAKER_FEE_BPS + FEE_BUFFER_BPS} bps.",
        "",
        "### Data granularity (honest)",
        "",
        f"- {meta.get('granularity')}",
        f"- size coverage: {meta.get('size_coverage', 0):.1%} of BBO rows have L1 size",
        f"- peel-own: if we own displayed touch and size ≥ L1 (or size unknown→own),",
        "  step one tick outside (no L2+ depth in dump).",
        "",
        f"- Window: `{meta.get('window')}` ({meta.get('window_hours')}h), holdout frac={HOLDOUT_FRAC}",
        f"- Holdout books={meta.get('holdout_books'):,} trades={meta.get('holdout_trades'):,}",
        f"- Source: {meta.get('source')}",
        "",
        "## Arms (holdout)",
        "",
        "| arm | final equity | markout-adj | fills | RO fills | maxDD | inv_TW |",
        "|-----|-------------:|------------:|------:|---------:|------:|-------:|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | {a.get('final_equity_usd', float('nan')):.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
            f"{a.get('n_fills', 0)} | {a.get('n_ro_fills', 0)} | "
            f"{a.get('max_drawdown_usd', float('nan')):.4f} | "
            f"{a.get('inventory_tw_abs', float('nan')):.6f} |"
        )
    lines += [
        "",
        "## Verdict",
        "",
        f"**Primary (slack=0):** **{gate.get('verdict', 'n/a')}** vs `mid_pm_half`.",
        "",
    ]
    for r in gate.get("reasons") or []:
        lines.append(f"- {r}")
    qg = gate.get("queue_slack_sensitivity") or {}
    if qg:
        lines += [
            "",
            f"**Sensitivity (fee-floor queue slack):** **{qg.get('verdict', 'n/a')}** "
            f"vs `mid_pm_half_qslack` "
            f"(kraken_adj={qg.get('kraken_adj')}, base_adj={qg.get('baseline_adj')}, "
            f"fills {qg.get('kraken_fills')} vs {qg.get('baseline_fills')}).",
            "",
        ]
        for r in qg.get("reasons") or []:
            lines.append(f"- {r}")
    k = by.get("kraken_style", {})
    j = by.get("join_touch", {})
    if j:
        lines += [
            "",
            f"Vs thin `join_touch` (L0 join, no antifarm/wick/skew): "
            f"kraken adj={k.get('markout_adj_pnl_usd', float('nan')):.4f} vs "
            f"join_touch adj={j.get('markout_adj_pnl_usd', float('nan')):.4f}.",
        ]
    lines += [
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.name}`",
        f"- Equity PNG: `{PNG_EQ.name}`",
        f"- Quotes/fills PNG: `{PNG_QF.name}`",
        f"- Notebook: `notebooks/kraken_style_deribit_sim.ipynb`",
        "",
        "## Assumptions",
        "",
        "- Linear coin inventory (Kraken shape) on Deribit tape; inverse contract",
        "  mechanics not modeled — sizes converted USD→BTC via trade price.",
        "- LIVE units untouched; sim equity_usd≈100 → equity_coin = USD/mid₀.",
        "",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("=== Kraken-style Deribit sim (LIVE untouched) ===")
    books, trades, load_meta = load_deribit_holdout(WINDOW_HOURS)
    print(
        f"loaded books={len(books):,} trades={len(trades):,} "
        f"size_cov={load_meta.get('size_coverage', 0):.1%} in {load_meta['load_s']}s"
    )
    b_train, t_train, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    del b_train, t_train
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    t0 = int(b_hold["ts_ms"].min())
    t1 = int(max(b_hold["ts_ms"].max(), t_hold["ts_ms"].max()))
    window_str = (
        f"{datetime.fromtimestamp(t0 / 1000, tz=timezone.utc)} → "
        f"{datetime.fromtimestamp(t1 / 1000, tz=timezone.utc)}"
    )
    mid0 = float(b_hold.loc[b_hold["instrument"] == VOL_SPOT_NAME, "mid"].iloc[0])
    equity_coin = EQUITY_USD / mid0 if mid0 > 0 else 0.001
    candles = candles_from_trades(t_hold, VOL_SPOT_NAME)
    print(f"perp 1m candles (completed)={len(candles)} equity_coin≈{equity_coin:.6f}")

    # Fee-floor depth in ticks @ mid0 (queue participation sensitivity).
    from deribit_mm.strategy.sim_fills import default_fee_floor_slack_ticks

    ff_slack = default_fee_floor_slack_ticks(
        mid0, TICK_SIZE, half_spread_bps=MAKER_FEE_BPS + FEE_BUFFER_BPS, pad_ticks=5.0
    )
    print(f"fee_floor_slack_ticks≈{ff_slack:.1f} (sensitivity only; primary slack=0)")

    arms_cfg = [
        ArmConfig("kraken_style", "kraken_style", antifarm=True, wick=True, peel=True),
        ArmConfig(
            "join_touch",
            "join_touch",
            antifarm=False,
            wick=False,
            peel=True,
            portfolio_skew=False,
        ),
        ArmConfig(
            "mid_pm_half",
            "mid_pm_half",
            antifarm=False,
            wick=False,
            peel=False,
            portfolio_skew=False,
            mid_fresh=True,
        ),
        # Sensitivity: same Kraken policy with fee-floor queue slack (other Deribit sims).
        ArmConfig(
            "kraken_style_qslack",
            "kraken_style",
            antifarm=True,
            wick=True,
            peel=True,
            fill_slack_ticks=ff_slack,
        ),
        ArmConfig(
            "mid_pm_half_qslack",
            "mid_pm_half",
            antifarm=False,
            wick=False,
            peel=False,
            portfolio_skew=False,
            mid_fresh=True,
            fill_slack_ticks=ff_slack,
        ),
    ]
    results: list[dict] = []
    for ac in arms_cfg:
        t_arm = time.time()
        met = run_arm(ac, b_hold, t_hold, candles_perp=candles, equity_coin=equity_coin)
        met["runtime_s"] = round(time.time() - t_arm, 2)
        print(
            f"  [{met['runtime_s']:.1f}s] {met['arm']}: "
            f"eq={met.get('final_equity_usd', float('nan')):.4f} "
            f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
            f"fills={met.get('n_fills')} RO={met.get('n_ro_fills')} "
            f"stale_skip={met.get('n_stale_skip')}"
        )
        results.append(met)

    by = {r["arm"]: r for r in results}
    gate = gate_verdict(by["kraken_style"], by["mid_pm_half"])
    gate_q = gate_verdict(by["kraken_style_qslack"], by["mid_pm_half_qslack"])
    gate["queue_slack_sensitivity"] = gate_q
    print(f"VERDICT vs mid_pm_half (slack=0): {gate['verdict']} — {'; '.join(gate['reasons'])}")
    print(
        f"SENSITIVITY vs mid_pm_half (fee-floor queue slack): {gate_q['verdict']} — "
        f"{'; '.join(gate_q['reasons'])}"
    )

    meta = {
        **load_meta,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "window": window_str,
        "window_hours": round((t1 - t0) / 3_600_000.0, 3),
        "holdout_frac": HOLDOUT_FRAC,
        "holdout_books": len(b_hold),
        "holdout_trades": len(t_hold),
        "equity_usd": EQUITY_USD,
        "equity_coin": equity_coin,
        "mid0": mid0,
        "instruments": [n for _, n in INSTRUMENTS],
        "kraken_live_map": {
            "PF_XBTUSD": "BTC-PERPETUAL",
            "FF_XBTUSD_260925": "BTC-25SEP26",
            "FF_XBTUSD_261225": "BTC-25DEC26",
        },
        "fill_model": "post_only_cross_join_slack0",
        "gate": gate,
        "n_candles_1m": len(candles),
    }
    # Slim JSON: drop bulky traces from non-primary arms
    arms_out = []
    for r in results:
        slim = {k: v for k, v in r.items() if k not in ("quote_trace", "fills_sample")}
        if r["arm"] in ("kraken_style", "kraken_style_qslack"):
            slim["quote_trace"] = r.get("quote_trace") or []
            slim["fills_sample"] = r.get("fills_sample") or []
        arms_out.append(slim)

    payload = {"meta": meta, "arms": arms_out}
    PATH_OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    plot_equity(results, meta, PNG_EQ)
    qf_src = by["kraken_style"]
    if int(qf_src.get("n_fills", 0)) == 0 and int(by["kraken_style_qslack"].get("n_fills", 0)) > 0:
        qf_src = by["kraken_style_qslack"]
        meta["quotes_png_arm"] = "kraken_style_qslack"
    else:
        meta["quotes_png_arm"] = "kraken_style"
    plot_quotes_fills(qf_src, PNG_QF, meta)
    write_md(payload, MD_OUT)
    print(f"wrote {PATH_OUT}")
    print(f"wrote {PNG_EQ}")
    print(f"wrote {PNG_QF}")
    print(f"wrote {MD_OUT}")


if __name__ == "__main__":
    main()
