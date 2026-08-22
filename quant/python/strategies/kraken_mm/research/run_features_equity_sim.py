#!/usr/bin/env python3
"""Kraken MM feature arms equity sim (research only — LIVE untouched).

Mirrors Deribit run_as_features_equity_sim ranking on the fee-floor Kraken
engine: baseline (live quote knobs) vs tighter fee-floor / half-spread, Cartea
alpha (Deribit mo_alpha), toxicity, RV widen, Binance fair blend, discrete soft.

Underlying (default XBT for BTC regression):
  UNDERLYING=ETH or --underlying ETH → PF_ETHUSD + FF_ETHUSD_260925,
  Binance ETHUSDT basis, USD equity freeze → coin clip/pos/hard via mid,
  artifacts under research/out/eth_*.

Data (no ClickHouse MCP):
  1. Public Kraken Futures REST tape — primary
  2. Optional /tmp/kraken_mm_tape_dump.json from a prior poll (XBT only)
  3. Binance mids from CH binance.book_snapshots via ~/.env
     (native clickhouse_driver) for the basis arm

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_features_equity_sim.py
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_features_equity_sim.py --underlying ETH --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from deribit_mm.strategy.mo_alpha import (  # noqa: E402
    MoAlphaConfig,
    MoAlphaTracker,
)
from deribit_mm.strategy.sim_fair_mid import asof_mid, blend_fair_mid  # noqa: E402
from deribit_mm.strategy.toxicity import ToxicityConfig, ToxicityTracker  # noqa: E402
from deribit_mm.strategy.vol_widen import RvWidenConfig, RvWidenTracker  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    BP,
    EngineConfig,
    MarketMakerEngine,
    tick_ceil,
    tick_floor,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402

# Live tiny-live drop-in knobs (research freeze — do not mutate systemd).
# BTC path keeps literal coin sizes for regression reproducibility.
LIVE_QUOTE_BPS = 10.0
LIVE_MAKER_FEE_BPS = 2.0
LIVE_FEE_BUFFER_BPS = 1.0
LIVE_MAX_BOOK_BPS = 25.0
LIVE_JOIN_BUFFER_BPS = 1.0
LIVE_CLIP = 0.0001
LIVE_MAX_POS = 0.0005
LIVE_HARD = 0.0004
LIVE_SOFT_FRAC = 0.6
LIVE_EQUITY_USD = 100.0

# USD notionals implied by BTC freeze at a reference mid (clip≈$10 @ $100k).
BTC_REF_MID_USD = 100_000.0
CLIP_USD = LIVE_CLIP * BTC_REF_MID_USD
MAX_POS_USD = LIVE_MAX_POS * BTC_REF_MID_USD
HARD_USD = LIVE_HARD * BTC_REF_MID_USD

REQUOTE_MS = 750
EQUITY_STRIDE_MS = 1_000
MARKOUT_S = 5.0
HOLDOUT_FRAC = 0.5
MAKER_FEE_RATE = LIVE_MAKER_FEE_BPS * 1e-4

DUMP_PATH = Path("/tmp/kraken_mm_tape_dump.json")

UNDERLYING_PROFILES: dict[str, dict] = {
    "XBT": {
        "symbols": ("PF_XBTUSD", "FF_XBTUSD_260925"),
        "binance_symbol": "BTCUSDT",
        "legacy_out": True,
    },
    "ETH": {
        "symbols": ("PF_ETHUSD", "FF_ETHUSD_260925"),
        "binance_symbol": "ETHUSDT",
        "legacy_out": False,
    },
}


@dataclass(frozen=True)
class SimParams:
    underlying: str
    symbols: tuple[str, ...]
    binance_symbol: str
    clip_coin: float
    max_pos_coin: float
    hard_coin: float
    tick: float
    size_decimals: int
    equity_usd: float
    json_out: Path
    png_out: Path
    md_out: Path
    spot_mid: float


def normalize_underlying(raw: str) -> str:
    u = str(raw or "XBT").strip().upper()
    if u in ("BTC", "XBTUSD", "BITCOIN"):
        return "XBT"
    if u in ("ETHUSD", "ETHER", "ETHEREUM"):
        return "ETH"
    if u not in UNDERLYING_PROFILES:
        raise ValueError(f"unsupported underlying {raw!r}; expected XBT|ETH")
    return u


def usd_freeze_to_coin(mid: float) -> tuple[float, float, float]:
    """Map research USD freeze notionals → coin clip / max_pos / hard."""
    m = float(mid)
    if m <= 0:
        raise ValueError(f"mid must be > 0 to scale USD freeze, got {mid!r}")
    return CLIP_USD / m, MAX_POS_USD / m, HARD_USD / m


def resolve_sim_params(underlying: str, *, spot_mid: float | None = None) -> SimParams:
    und = normalize_underlying(underlying)
    profile = UNDERLYING_PROFILES[und]
    symbols: tuple[str, ...] = tuple(profile["symbols"])
    specs = catalog_from_symbols(list(symbols))
    if not specs:
        raise RuntimeError(f"empty catalog for {symbols}")
    tick = float(specs[0].tick_size)
    size_decimals = int(specs[0].size_decimals)
    for s in specs[1:]:
        # Prefer perp tick/decimals when present.
        if s.symbol.startswith("PF_"):
            tick = float(s.tick_size)
            size_decimals = int(s.size_decimals)
            break

    if und == "XBT":
        clip, max_pos, hard = LIVE_CLIP, LIVE_MAX_POS, LIVE_HARD
        mid = float(spot_mid) if spot_mid and spot_mid > 0 else BTC_REF_MID_USD
        json_out = RESEARCH / "kraken_features_equity_summary.json"
        png_out = RESEARCH / "kraken_features_equity_summary.png"
        md_out = RESEARCH / "KRAKEN_FEATURES_EQUITY_SIM.md"
    else:
        mid = float(spot_mid) if spot_mid and spot_mid > 0 else 0.0
        if mid <= 0:
            raise ValueError("ETH sim requires spot_mid > 0 to scale USD→coin freeze")
        clip, max_pos, hard = usd_freeze_to_coin(mid)
        out_dir = RESEARCH / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_out = out_dir / "eth_features_equity_summary.json"
        png_out = out_dir / "eth_features_equity_summary.png"
        md_out = out_dir / "eth_features_equity_summary.md"

    return SimParams(
        underlying=und,
        symbols=symbols,
        binance_symbol=str(profile["binance_symbol"]),
        clip_coin=float(clip),
        max_pos_coin=float(max_pos),
        hard_coin=float(hard),
        tick=tick,
        size_decimals=size_decimals,
        equity_usd=LIVE_EQUITY_USD,
        json_out=json_out,
        png_out=png_out,
        md_out=md_out,
        spot_mid=mid,
    )


def _env_from_dotenv() -> dict[str, str]:
    env: dict[str, str] = {}
    p = Path.home() / ".env"
    if not p.is_file():
        return env
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k] = v.strip().strip('"').strip("'")
    return env


def _http_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _parse_iso_ms(t: str) -> int:
    dt = datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    return int(dt.timestamp() * 1000)


def fetch_public_trades(symbol: str, *, max_pages: int = 60) -> pd.DataFrame:
    """Page Kraken futures public history; dedupe by uid."""
    seen: dict[str, dict] = {}
    last: str | None = None
    stall = 0
    for _ in range(max_pages):
        url = f"https://futures.kraken.com/derivatives/api/v3/history?symbol={symbol}"
        if last:
            url += f"&lastTime={urllib.parse.quote(last)}"
        hist = (_http_json(url).get("history") or [])
        if not hist:
            break
        new = 0
        for h in hist:
            tid = str(
                h.get("uid")
                or h.get("trade_id")
                or f"{h.get('time')}-{h.get('price')}-{h.get('size')}-{h.get('side')}"
            )
            if tid not in seen:
                seen[tid] = h
                new += 1
        last = hist[-1]["time"]
        stall = stall + 1 if new == 0 else 0
        if stall >= 3:
            break
        time.sleep(0.08)
    rows = []
    for h in seen.values():
        try:
            rows.append(
                {
                    "ts_ms": _parse_iso_ms(h["time"]),
                    "instrument": symbol,
                    "price": float(h["price"]),
                    "size": float(h["size"]),
                    "side": str(h.get("side") or "").lower(),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("ts_ms").drop_duplicates(["ts_ms", "price", "size", "side"]).reset_index(drop=True)


def fetch_ticker_snaps(symbols: tuple[str, ...], *, seconds: float = 45.0, dt: float = 0.5) -> pd.DataFrame:
    rows: list[dict] = []
    t_end = time.time() + max(5.0, seconds)
    while time.time() < t_end:
        d = _http_json("https://futures.kraken.com/derivatives/api/v3/tickers")
        ts = int(time.time() * 1000)
        for t in d.get("tickers") or []:
            sym = t.get("symbol")
            if sym not in symbols:
                continue
            bid, ask = t.get("bid"), t.get("ask")
            if bid is None or ask is None:
                continue
            bid_f, ask_f = float(bid), float(ask)
            if ask_f <= bid_f or bid_f <= 0:
                continue
            rows.append(
                {
                    "ts_ms": ts,
                    "instrument": sym,
                    "bid": bid_f,
                    "ask": ask_f,
                    "mid": 0.5 * (bid_f + ask_f),
                }
            )
        time.sleep(dt)
    return pd.DataFrame(rows)


def fetch_spot_mid(symbol: str) -> float | None:
    """One-shot public ticker mid for USD→coin freeze scaling."""
    try:
        d = _http_json("https://futures.kraken.com/derivatives/api/v3/tickers")
    except Exception:  # noqa: BLE001
        return None
    for t in d.get("tickers") or []:
        if t.get("symbol") != symbol:
            continue
        bid, ask = t.get("bid"), t.get("ask")
        if bid is None or ask is None:
            continue
        bid_f, ask_f = float(bid), float(ask)
        if ask_f > bid_f > 0:
            return 0.5 * (bid_f + ask_f)
    return None


def load_dump_trades_books(symbols: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optional local dump — only merge rows whose instrument is in ``symbols``."""
    if not DUMP_PATH.is_file():
        return pd.DataFrame(), pd.DataFrame()
    raw = json.loads(DUMP_PATH.read_text())
    books = pd.DataFrame(raw.get("books") or [])
    if not books.empty and "symbol" in books.columns and "instrument" not in books.columns:
        books = books.rename(columns={"symbol": "instrument"})
    if not books.empty and "instrument" in books.columns:
        books = books[books["instrument"].isin(symbols)].copy()
    # Legacy dump keys are XBT-only; map only when those symbols are requested.
    trades_rows = []
    dump_map = (
        ("trades_pf", "PF_XBTUSD"),
        ("trades_ff925_recent", "FF_XBTUSD_260925"),
    )
    for key, default_sym in dump_map:
        if default_sym not in symbols:
            continue
        for h in raw.get(key) or []:
            try:
                trades_rows.append(
                    {
                        "ts_ms": _parse_iso_ms(h["time"]),
                        "instrument": default_sym,
                        "price": float(h["price"]),
                        "size": float(h["size"]),
                        "side": str(h.get("side") or "").lower(),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    trades = pd.DataFrame(trades_rows)
    return books, trades


def synthesize_books_from_trades(
    trades: pd.DataFrame,
    live_books: pd.DataFrame,
    *,
    tick: float = 1.0,
    tick_by_symbol: dict[str, float] | None = None,
    stride_ms: int = 250,
) -> pd.DataFrame:
    """Dense BBO tape: prefer live polls; else last-trade mid +/- 0.5 tick."""
    rows: list[dict] = []
    if live_books is not None and not live_books.empty:
        for r in live_books.itertuples(index=False):
            rows.append(
                {
                    "ts_ms": int(r.ts_ms),
                    "instrument": str(r.instrument),
                    "bid": float(r.bid),
                    "ask": float(r.ask),
                    "mid": float(r.mid),
                    "source": "poll",
                }
            )
    if trades is None or trades.empty:
        return pd.DataFrame(rows)

    for sym, g in trades.groupby("instrument"):
        g = g.sort_values("ts_ms")
        t0, t1 = int(g["ts_ms"].iloc[0]), int(g["ts_ms"].iloc[-1])
        t1 = t1 + int(MARKOUT_S * 1000) + 1000
        ts_grid = np.arange(t0, t1 + 1, stride_ms, dtype=np.int64)
        px = g["price"].to_numpy(dtype=float)
        tms = g["ts_ms"].to_numpy(dtype=np.int64)
        idxs = np.searchsorted(tms, ts_grid, side="right") - 1
        sym_tick = float((tick_by_symbol or {}).get(str(sym), tick))
        half = 0.5 * sym_tick
        for i, ts in enumerate(ts_grid):
            j = int(idxs[i])
            if j < 0:
                continue
            mid = float(px[j])
            rows.append(
                {
                    "ts_ms": int(ts),
                    "instrument": str(sym),
                    "bid": mid - half,
                    "ask": mid + half,
                    "mid": mid,
                    "source": "trade_synth",
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["instrument", "ts_ms"]).reset_index(drop=True)


def load_binance_mids(
    t0_ms: int, t1_ms: int, *, symbol: str = "BTCUSDT"
) -> tuple[np.ndarray, np.ndarray, dict]:
    env = _env_from_dotenv()
    try:
        from clickhouse_driver import Client
    except Exception as exc:  # noqa: BLE001
        return np.array([]), np.array([]), {"status": "blocked", "blocker": str(exc)}
    host = env.get("CLICKHOUSE_HOST")
    if not host:
        return np.array([]), np.array([]), {"status": "blocked", "blocker": "no CLICKHOUSE_HOST"}
    t_load = time.time()
    try:
        client = Client(
            host=host,
            port=9000,
            user=env.get("CLICKHOUSE_USER", "default"),
            password=env.get("CLICKHOUSE_PASSWORD", ""),
        )
        stride = 500
        rows = client.execute(
            f"""
            SELECT
                intDiv(coalesce(exchange_ts_ms, received_at_ms), {stride}) * {stride} AS ts,
                avg(
                    (
                        JSONExtractFloat(bids_json, 1, 'price')
                        + JSONExtractFloat(asks_json, 1, 'price')
                    ) / 2
                ) AS mid
            FROM binance.book_snapshots
            WHERE symbol = '{symbol}'
              AND received_at_ms > {int(t0_ms)}
              AND received_at_ms <= {int(t1_ms)}
            GROUP BY ts
            HAVING mid > 0
            ORDER BY ts
            """
        )
    except Exception as exc:  # noqa: BLE001
        return np.array([]), np.array([]), {
            "status": "blocked",
            "blocker": f"{type(exc).__name__}: {exc}",
            "load_s": time.time() - t_load,
            "symbol": symbol,
        }
    if not rows:
        return np.array([]), np.array([]), {
            "status": "blocked",
            "blocker": "empty binance window",
            "load_s": time.time() - t_load,
            "symbol": symbol,
        }
    ts = np.array([int(r[0]) for r in rows], dtype=np.int64)
    mid = np.array([float(r[1]) for r in rows], dtype=float)
    return ts, mid, {
        "status": "ok",
        "n": len(ts),
        "load_s": time.time() - t_load,
        "source": f"ClickHouse binance.book_snapshots ({symbol} mid)",
        "symbol": symbol,
    }


def _mid_at(books_by: dict[str, pd.DataFrame], name: str, ts_ms: int) -> float | None:
    g = books_by.get(name)
    if g is None or g.empty:
        return None
    tms = g["ts_ms"].to_numpy(dtype=np.int64)
    mids = g["mid"].to_numpy(dtype=float)
    j = int(np.searchsorted(tms, ts_ms, side="right") - 1)
    if j < 0:
        return None
    m = float(mids[j])
    return m if m > 0 else None


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def base_engine_cfg(params: SimParams, **overrides) -> EngineConfig:
    cfg = EngineConfig(
        max_layers=1,
        quote_bps=LIVE_QUOTE_BPS,
        maker_fee_bps=LIVE_MAKER_FEE_BPS,
        fee_buffer_bps=LIVE_FEE_BUFFER_BPS,
        clip_coin=params.clip_coin,
        max_position_coin=params.max_pos_coin,
        max_net_delta_coin=params.hard_coin,
        soft_net_delta_coin=params.hard_coin * LIVE_SOFT_FRAC,
        soft_net_delta_frac=LIVE_SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        max_book_spread_bps=LIVE_MAX_BOOK_BPS,
        book_join_buffer_bps=LIVE_JOIN_BUFFER_BPS,
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def run_arm(
    arm: str,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    params: SimParams,
    *,
    quote_bps: float | None = None,
    soft_frac: float | None = None,
    binance_alpha: float = 0.0,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    use_toxicity: bool = False,
    use_rv_widen: bool = False,
    use_mo_alpha: bool = False,
) -> dict:
    t_run = time.time()
    symbols = params.symbols
    specs = {s.symbol: s for s in catalog_from_symbols(list(symbols))}
    names = [s for s in symbols if s in set(books["instrument"]) | set(trades["instrument"])]
    if not names:
        return {"arm": arm, "status": "blocked", "blocker": "no overlapping symbols"}

    soft_f = LIVE_SOFT_FRAC if soft_frac is None else float(soft_frac)
    q_bps = LIVE_QUOTE_BPS if quote_bps is None else float(quote_bps)
    cfg = base_engine_cfg(
        params,
        quote_bps=q_bps,
        soft_net_delta_frac=soft_f,
        soft_net_delta_coin=params.hard_coin * soft_f,
    )
    eng = MarketMakerEngine(cfg)

    tox_cfg = replace(ToxicityConfig.from_env(), enabled=True) if use_toxicity else None
    tox_tr = {n: ToxicityTracker(tox_cfg) for n in names} if tox_cfg else {}
    rv_cfg = replace(RvWidenConfig.from_env(), enabled=True) if use_rv_widen else None
    rv_tr = {n: RvWidenTracker(rv_cfg) for n in names} if rv_cfg else {}
    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if use_mo_alpha
        else None
    )

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_mid = {
        n: float(books.loc[books["instrument"] == n, "mid"].iloc[0])
        for n in names
        if (books["instrument"] == n).any()
    }
    for n in names:
        last_mid.setdefault(n, 0.0)
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    q_asks: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}

    events: list[tuple] = []
    for r in books.itertuples(index=False):
        if r.instrument not in last_mid:
            continue
        events.append((int(r.ts_ms), 0, str(r.instrument), float(r.bid), float(r.ask), float(r.mid)))
    for r in trades.itertuples(index=False):
        if r.instrument not in last_mid:
            continue
        side = str(r.side).lower()
        if side not in ("buy", "sell"):
            continue
        events.append((int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), side))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    fills: list[dict] = []
    path: list[dict] = []
    n_quote = 0
    n_hard = 0
    n_book_wide = 0
    n_mo_skew = 0
    n_mo_pause = 0
    n_tox_w = 0
    n_tox_p = 0
    n_rv = 0
    n_bn = 0
    half_bps_samples: list[float] = []
    quote_spread_samples: list[float] = []
    last_eq_emit = -(10**18)
    last_feat = {"widen_bps": 0.0, "mo_alpha": 0.0}
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0 and binance_alpha > 0

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        meta = specs[name]
        ts_s = ts / 1000.0

        if kind == 0:
            _, _, _, bid, ask, mid = ev
            last_mid[name] = mid
            if name in tox_tr:
                tox_tr[name].push_mid(ts_s, mid)
            if name in rv_tr:
                rv_tr[name].push_mid(ts_s, mid)

            if ts - last_quote_ts[name] < REQUOTE_MS:
                if ts - last_eq_emit >= EQUITY_STRIDE_MS or not path:
                    last_eq_emit = ts
                    path.append(
                        {
                            "ts_ms": ts,
                            "equity_usd": mark_equity(),
                            "portfolio_net_delta": net_delta(),
                            "n_fills": len(fills),
                            "widen_bps": last_feat["widen_bps"],
                            "mo_alpha": last_feat["mo_alpha"],
                        }
                    )
                continue

            n_quote += 1
            last_quote_ts[name] = ts
            net = net_delta()
            spot = mid
            fair_mid = mid
            if has_bn:
                bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                if bn is not None:
                    n_bn += 1
                    fair_mid = blend_fair_mid(mid, bn, alpha=float(binance_alpha))

            mid_for_engine = float(fair_mid)
            half_book = 0.5 * (ask - bid)
            eng_bid = mid_for_engine - half_book
            eng_ask = mid_for_engine + half_book

            equity_coin = (params.equity_usd / spot) if spot > 0 else None
            intent = eng.compute_quotes(
                meta,
                bid=eng_bid,
                ask=eng_ask,
                spot=spot,
                position_size=pos[name],
                n_instruments=len(names),
                portfolio_net_delta=net,
                equity_coin=equity_coin,
            )
            if intent.reason == "book_too_wide":
                n_book_wide += 1
            if intent.flatten_required or intent.reason == "max_net_delta":
                n_hard += 1

            no_bid = False
            no_ask = False
            half_widen = 0.0
            feat_a = 0.0

            if name in rv_tr:
                rd = rv_tr[name].evaluate(now=ts_s)
                half_widen += float(rd.widen_half_spread_bps)
                if rd.widen_half_spread_bps > 0 or rd.size_mult < 1.0 - 1e-9:
                    n_rv += 1
            if name in tox_tr:
                td = tox_tr[name].evaluate(now=ts_s)
                tw = float(getattr(td, "widen_half_spread_bps", 0.0) or 0.0)
                half_widen += tw
                if tw > 0:
                    n_tox_w += 1
                if td.no_trade_bid:
                    no_bid = True
                    n_tox_p += 1
                if td.no_trade_ask:
                    no_ask = True
                    n_tox_p += 1

            mo_skew = 0.0
            if mo_tr is not None:
                md = mo_tr.evaluate(now=ts_s)
                feat_a = float(md.alpha)
                mo_skew = float(md.skew_bps)
                if abs(mo_skew) > 1e-12:
                    n_mo_skew += 1
                if md.no_trade_bid:
                    no_bid = True
                    n_mo_pause += 1
                if md.no_trade_ask:
                    no_ask = True
                    n_mo_pause += 1

            last_feat = {"widen_bps": half_widen, "mo_alpha": feat_a}

            if intent.no_trade or intent.cancel_all or intent.flatten_required:
                q_bids[name], q_asks[name] = [], []
            else:
                qb: list[tuple[int, float, float]] = []
                qa: list[tuple[int, float, float]] = []
                tick = float(meta.tick_size)
                for ly in intent.bids:
                    px = float(ly.price)
                    if mo_skew:
                        px = tick_floor(px * (1.0 + mo_skew * BP), tick)
                    if half_widen > 0:
                        px = tick_floor(px * (1.0 - half_widen * BP), tick)
                    if px >= ask:
                        px = tick_floor(ask - tick, tick)
                    if px > 0 and not no_bid:
                        qb.append((int(ly.layer), px, float(ly.size)))
                for ly in intent.asks:
                    px = float(ly.price)
                    if mo_skew:
                        px = tick_ceil(px * (1.0 + mo_skew * BP), tick)
                    if half_widen > 0:
                        px = tick_ceil(px * (1.0 + half_widen * BP), tick)
                    if px <= bid:
                        px = tick_ceil(bid + tick, tick)
                    if px > 0 and not no_ask:
                        qa.append((int(ly.layer), px, float(ly.size)))
                q_bids[name], q_asks[name] = qb, qa
                if qb and qa:
                    best_bid = max(x[1] for x in qb)
                    best_ask = min(x[1] for x in qa)
                    if best_ask > best_bid > 0:
                        qspr = (best_ask - best_bid) / mid * 1e4
                        quote_spread_samples.append(float(qspr))
                        half_bps_samples.append(0.5 * float(qspr))

            if ts - last_eq_emit >= EQUITY_STRIDE_MS or not path:
                last_eq_emit = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": mark_equity(),
                        "portfolio_net_delta": net_delta(),
                        "n_fills": len(fills),
                        "widen_bps": last_feat["widen_bps"],
                        "mo_alpha": last_feat["mo_alpha"],
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            if name in tox_tr:
                tox_tr[name].push_trade(ts_s, px, float(sz), side)
            if name in rv_tr:
                rv_tr[name].push_print(ts_s, px)
            if mo_tr is not None:
                mo_tr.push_aggressor(ts_s, side=side)

            rem = float(sz)
            if side == "buy" and q_asks[name]:
                new_asks: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-15:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    if px + 1e-12 < qpx:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    fill_sz = min(rem, qamt)
                    fee = fill_sz * qpx * MAKER_FEE_RATE
                    pos[name] -= fill_sz
                    cash += fill_sz * qpx - fee
                    rem -= fill_sz
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "sell",
                            "price": qpx,
                            "size_coin": fill_sz,
                            "layer": layer_i,
                            "mid": last_mid[name],
                            "fee_usd": fee,
                        }
                    )
                    left = qamt - fill_sz
                    if left > 1e-15:
                        new_asks.append((layer_i, qpx, left))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                new_bids: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-15:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    if px - 1e-12 > qpx:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    fill_sz = min(rem, qamt)
                    fee = fill_sz * qpx * MAKER_FEE_RATE
                    pos[name] += fill_sz
                    cash -= fill_sz * qpx + fee
                    rem -= fill_sz
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "buy",
                            "price": qpx,
                            "size_coin": fill_sz,
                            "layer": layer_i,
                            "mid": last_mid[name],
                            "fee_usd": fee,
                        }
                    )
                    left = qamt - fill_sz
                    if left > 1e-15:
                        new_bids.append((layer_i, qpx, left))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills)
    books_by = {n: g.sort_values("ts_ms") for n, g in books.groupby("instrument")}

    maker_pnl = float(mark_equity())
    markouts: list[float] = []
    if not fill_df.empty:
        for r in fill_df.itertuples(index=False):
            mid_h = _mid_at(books_by, str(r.instrument), int(r.ts_ms + MARKOUT_S * 1000))
            if mid_h is None:
                continue
            szc = float(r.size_coin)
            if r.side == "buy":
                markouts.append((mid_h - float(r.price)) * szc)
            else:
                markouts.append((float(r.price) - mid_h) * szc)
    markout_sum = float(np.sum(markouts)) if markouts else 0.0
    markout_adj = maker_pnl - markout_sum

    eq = (
        path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if not path_df.empty
        else np.array([])
    )
    net = (
        path_df.sort_values("ts_ms")["portfolio_net_delta"].to_numpy(dtype=float)
        if not path_df.empty
        else np.array([])
    )
    if len(path_df) >= 2:
        ts_a = path_df.sort_values("ts_ms")["ts_ms"].to_numpy(dtype=float)
        dt = np.clip(np.diff(ts_a), 0.0, None)
        inv_tw = float(np.sum(np.abs(net[:-1]) * dt) / max(dt.sum(), 1.0)) if len(dt) else 0.0
    else:
        inv_tw = float(abs(net[0])) if len(net) else 0.0

    def _curve(df: pd.DataFrame, max_points: int = 600) -> list[dict]:
        if df is None or df.empty:
            return []
        d = df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
        if len(d) > max_points:
            idx = np.linspace(0, len(d) - 1, max_points).astype(int)
            d = d.iloc[idx]
        return [
            {
                "ts_ms": int(r.ts_ms),
                "equity_usd": float(r.equity_usd),
                "net_delta": float(r.portfolio_net_delta),
                "n_fills": int(r.n_fills),
                "widen_bps": float(getattr(r, "widen_bps", 0.0) or 0.0),
                "mo_alpha": float(getattr(r, "mo_alpha", 0.0) or 0.0),
            }
            for r in d.itertuples(index=False)
        ]

    out = {
        "arm": arm,
        "status": "ok",
        "quote_bps": q_bps,
        "fee_floor_bps": LIVE_MAKER_FEE_BPS + LIVE_FEE_BUFFER_BPS,
        "half_spread_floor_bps": max(q_bps, LIVE_MAKER_FEE_BPS + LIVE_FEE_BUFFER_BPS),
        "soft_frac": soft_f,
        "binance_alpha": float(binance_alpha),
        "use_toxicity": use_toxicity,
        "use_rv_widen": use_rv_widen,
        "use_mo_alpha": use_mo_alpha,
        "final_equity_usd": float(eq[-1]) if len(eq) else maker_pnl,
        "max_drawdown_usd": max_drawdown(eq),
        "maker_pnl_usd": maker_pnl,
        "markout_5s_usd": float(np.mean(markouts)) if markouts else float("nan"),
        "markout_adj_pnl_usd": markout_adj,
        "n_fills": int(len(fill_df)),
        "inventory_tw_abs": inv_tw,
        "max_abs_net_delta": float(np.max(np.abs(net))) if len(net) else 0.0,
        "n_quote_attempts": n_quote,
        "n_hard_fuse": n_hard,
        "hard_fuse_rate": (n_hard / n_quote) if n_quote else 0.0,
        "n_book_too_wide": n_book_wide,
        "n_mo_skew": n_mo_skew,
        "n_mo_pause": n_mo_pause,
        "n_tox_widen": n_tox_w,
        "n_tox_pause": n_tox_p,
        "n_rv_active": n_rv,
        "n_bn_used": n_bn,
        "mean_quote_half_bps": float(np.mean(half_bps_samples)) if half_bps_samples else float("nan"),
        "mean_quote_spread_bps": float(np.mean(quote_spread_samples)) if quote_spread_samples else float("nan"),
        "p50_quote_spread_bps": float(np.median(quote_spread_samples)) if quote_spread_samples else float("nan"),
        "equity_curve": _curve(path_df),
        "runtime_s": round(time.time() - t_run, 2),
        "notes": "",
    }
    bits = []
    if use_mo_alpha:
        bits.append(f"mo_s={n_mo_skew}/p={n_mo_pause}")
    if use_toxicity:
        bits.append(f"tox_w={n_tox_w}/p={n_tox_p}")
    if use_rv_widen:
        bits.append(f"rv={n_rv}")
    if binance_alpha > 0:
        bits.append(f"bn={n_bn}")
    if math.isfinite(out["mean_quote_spread_bps"]):
        bits.append(f"qspr~{out['mean_quote_spread_bps']:.1f}bps")
    out["notes"] = ", ".join(bits) if bits else "-"
    print(
        f"  [{out['runtime_s']:.1f}s] {arm}: equity={out['final_equity_usd']:.4f} "
        f"adj={out['markout_adj_pnl_usd']:.4f} fills={out['n_fills']} "
        f"qspr={out['mean_quote_spread_bps']}"
    )
    return out


def plot_summary(arms: list[dict], meta: dict, out_png: Path) -> None:
    colors = {
        "baseline": "#1f4e79",
        "tighter_fee_floor": "#2e7d32",
        "tighter_quote_5": "#43a047",
        "cartea_alpha": "#8e44ad",
        "toxicity": "#c45c26",
        "rv_widen": "#6aa84f",
        "basis_binance_0.5": "#3d7ab5",
        "discrete_soft_0.4": "#5d4037",
    }
    fig = plt.figure(figsize=(12.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.0, 1.0])
    ax0 = fig.add_subplot(gs[0, :])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 60_000 for p in curve]
        ys = [p["equity_usd"] for p in curve]
        ax0.plot(xs, ys, lw=1.8, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax0.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax0.set_title("Equity / mark-to-mid PnL (holdout)")
    ax0.set_xlabel("minutes from holdout start")
    ax0.set_ylabel("USD")
    ax0.legend(loc="best", fontsize=8, ncol=3)
    ax0.grid(True, alpha=0.25)

    ax1 = fig.add_subplot(gs[1, 0])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 60_000 for p in curve]
        ax1.plot(xs, [p["n_fills"] for p in curve], lw=1.4, color=colors.get(a["arm"], "#333"))
    ax1.set_title("Cumulative fills")
    ax1.set_xlabel("minutes")
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 60_000 for p in curve]
        ax2.plot(xs, [p["net_delta"] for p in curve], lw=1.2, color=colors.get(a["arm"], "#333"))
    ax2.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax2.set_title("Net portfolio delta (coin)")
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 0])
    labels = [a["arm"] for a in arms]
    spreads = [float(a.get("mean_quote_spread_bps") or 0.0) for a in arms]
    ax3.bar(np.arange(len(labels)), spreads, color="#1f4e79")
    ax3.axhline(0.14, color="#c62828", ls="--", lw=1.0, label="live PF book ~0.14bps")
    ax3.set_xticks(np.arange(len(labels)))
    ax3.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax3.set_ylabel("bps")
    ax3.set_title("Mean resting quote spread")
    ax3.legend(fontsize=7)
    ax3.grid(True, axis="y", alpha=0.25)

    ax4 = fig.add_subplot(gs[2, 1])
    finals = [float(a.get("final_equity_usd", 0.0)) for a in arms]
    adjs = [float(a.get("markout_adj_pnl_usd", 0.0)) for a in arms]
    x = np.arange(len(labels))
    w = 0.38
    ax4.bar(x - w / 2, finals, width=w, color="#1f4e79", label="final equity")
    ax4.bar(x + w / 2, adjs, width=w, color="#8fb4d9", label="markout-adj")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax4.set_title("Final equity vs markout-adj")
    ax4.legend(fontsize=7)
    ax4.grid(True, axis="y", alpha=0.25)

    und = meta.get("underlying", "XBT")
    fig.suptitle(
        f"Kraken MM feature arms ({und}) | {meta.get('window', '')} | LIVE untouched",
        fontsize=11,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(arms: list[dict], meta: dict, params: SimParams, out_md: Path) -> None:
    best = max(arms, key=lambda r: float(r.get("markout_adj_pnl_usd", float("-inf"))))
    base = next((a for a in arms if a["arm"] == "baseline"), None)
    tight = next((a for a in arms if a["arm"] == "tighter_fee_floor"), None)
    cartea = next((a for a in arms if a["arm"] == "cartea_alpha"), None)

    verdict_bits = []
    if base and tight and math.isfinite(base.get("markout_adj_pnl_usd", float("nan"))):
        if float(tight["markout_adj_pnl_usd"]) > float(base["markout_adj_pnl_usd"]) and int(
            tight["n_fills"]
        ) >= int(base["n_fills"]):
            verdict_bits.append(
                "**Yes — current quoting looks too wide on this PF tape:** "
                f"`tighter_fee_floor` (quote_bps={tight['quote_bps']}) beats baseline "
                f"on markout-adj ({tight['markout_adj_pnl_usd']:.4f} vs "
                f"{base['markout_adj_pnl_usd']:.4f}) with fills {tight['n_fills']} vs "
                f"{base['n_fills']}. Live half-spread floor is "
                f"{base.get('half_spread_floor_bps')} bps vs live PF book ~0.14 bps."
            )
        else:
            verdict_bits.append(
                "**Width:** live `QUOTE_BPS=10` rests ~"
                f"{base.get('mean_quote_spread_bps'):.1f} bps vs fee-floor ~"
                f"{tight.get('mean_quote_spread_bps'):.1f} bps; PF book is ~0.14 bps — "
                "quotes sit far outside touch. Markout-adj ranking decides economics "
                f"(baseline adj={base['markout_adj_pnl_usd']:.4f}, tighter adj="
                f"{tight['markout_adj_pnl_usd']:.4f})."
            )
    if cartea and base:
        if float(cartea["markout_adj_pnl_usd"]) > float(base["markout_adj_pnl_usd"]):
            verdict_bits.append(
                f"**Cartea helps on this window** (adj {cartea['markout_adj_pnl_usd']:.4f} > "
                f"baseline {base['markout_adj_pnl_usd']:.4f}; fills {cartea['n_fills']}/"
                f"{base['n_fills']})."
            )
        else:
            verdict_bits.append(
                f"**Cartea does not beat baseline here** (adj {cartea['markout_adj_pnl_usd']:.4f} vs "
                f"{base['markout_adj_pnl_usd']:.4f})."
            )

    title = (
        "# Kraken MM features — ETH equity / markout sim"
        if params.underlying == "ETH"
        else "# Kraken MM features — equity / markout sim"
    )
    lines = [
        title,
        "",
        f"**Run:** {meta.get('run_utc')} (script `research/run_features_equity_sim.py`).",
        f"**Underlying:** `{params.underlying}`",
        "",
        "**LIVE unchanged** — no systemd / drop-in / order changes. No ClickHouse MCP.",
        "",
        "## Data",
        "",
        f"- {meta.get('data_note', '')}",
        f"- Window: `{meta.get('t0')}` → `{meta.get('t1')}` ({meta.get('window')})",
        f"- Holdout frac={HOLDOUT_FRAC}; holdout books={meta.get('n_books_holdout')} "
        f"trades={meta.get('n_trades_holdout')}",
        f"- Binance: {meta.get('binance')}",
        f"- Live book snapshot (poll): {meta.get('live_spreads')}",
        "",
        "## Freeze (match tiny-live drop-in USD equity)",
        "",
        f"- fee-floor half-spread, layers=1, equity=${params.equity_usd}, "
        f"clip={params.clip_coin:.6g}, hard={params.hard_coin:.6g}, "
        f"max_pos={params.max_pos_coin:.6g}, quote_bps={LIVE_QUOTE_BPS}, "
        f"maker+buffer={LIVE_MAKER_FEE_BPS}+{LIVE_FEE_BUFFER_BPS}, "
        f"max_book={LIVE_MAX_BOOK_BPS}bps, tick={params.tick}, "
        f"size_decimals={params.size_decimals}, spot_mid≈{params.spot_mid:.4g}",
        f"- Symbols: {', '.join(params.symbols)}",
        "",
        "## Arms (holdout)",
        "",
        "| arm | final equity | max DD | markout-adj | fills | mean q-spread bps | inv_TW | max\\|net\\| | notes |",
        "|-----|--------------|--------|-------------|-------|-------------------|--------|-----------|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | {a.get('final_equity_usd', float('nan')):.4f} | "
            f"{a.get('max_drawdown_usd', float('nan')):.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
            f"{a.get('n_fills')} | "
            f"{a.get('mean_quote_spread_bps', float('nan')):.2f} | "
            f"{a.get('inventory_tw_abs', float('nan')):.6g} | "
            f"{a.get('max_abs_net_delta', float('nan')):.6g} | "
            f"{a.get('notes', '-')} |"
        )
    lines += [
        "",
        f"**Best markout-adj on this window:** `{best['arm']}` "
        f"({best.get('markout_adj_pnl_usd'):.4f}).",
        "",
        "## Verdict",
        "",
    ]
    lines.extend(verdict_bits or ["Insufficient separation — see table."])
    lines += [
        "",
        "### Blocked / caveats",
        "",
        "- `kraken_eu` CH has **no PF_** books/trades and futures snapshots look stale "
        "(~Aug 13) / often qty=0; primary tape is **public REST** + optional poll dump.",
        "- Cartea/toxicity/RV are **sim-only overlays** imported from `deribit_mm` "
        "(not wired into live `kraken_mm` runner).",
        "- Discrete hedge bands already exist in the Kraken engine; this arm only "
        "tightens `soft_frac` (0.4 vs 0.6).",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{params.json_out}`",
        f"- PNG: `{params.png_out}`",
        "",
    ]
    out_md.write_text("\n".join(lines) + "\n")


def _split_holdout(
    books: pd.DataFrame, trades: pd.DataFrame, frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    t_min = int(min(books["ts_ms"].min(), trades["ts_ms"].min()))
    t_max = int(max(books["ts_ms"].max(), trades["ts_ms"].max()))
    cut = t_min + int((t_max - t_min) * frac)
    return (
        books[books["ts_ms"] >= cut].copy(),
        trades[trades["ts_ms"] >= cut].copy(),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kraken MM features equity sim (XBT default / ETH port)")
    p.add_argument(
        "--underlying",
        default=os.environ.get("UNDERLYING", "XBT"),
        help="XBT (default BTC regression) or ETH",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Short poll + fewer trade pages + baseline/tighter arms only",
    )
    p.add_argument("--poll-seconds", type=float, default=None, help="Ticker poll duration")
    p.add_argument("--pf-pages", type=int, default=None, help="PF history pages")
    p.add_argument("--ff-pages", type=int, default=None, help="FF history pages")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    und = normalize_underlying(args.underlying)

    smoke = bool(args.smoke)
    poll_s = float(args.poll_seconds) if args.poll_seconds is not None else (8.0 if smoke else 40.0)
    pf_pages = int(args.pf_pages) if args.pf_pages is not None else (12 if smoke else 50)
    ff_pages = int(args.ff_pages) if args.ff_pages is not None else (8 if smoke else 30)

    # Spot mid for ETH USD→coin freeze (XBT keeps literal coins).
    spot_hint: float | None = None
    if und == "ETH":
        spot_hint = fetch_spot_mid("PF_ETHUSD")
        if spot_hint is None or spot_hint <= 0:
            print("blocked: could not fetch PF_ETHUSD mid for clip scale")
            return 2
    params = resolve_sim_params(und, spot_mid=spot_hint)
    print(
        f"underlying={params.underlying} symbols={params.symbols} "
        f"binance={params.binance_symbol} tick={params.tick} "
        f"size_dp={params.size_decimals} clip={params.clip_coin:.6g} "
        f"hard={params.hard_coin:.6g} mid≈{params.spot_mid:.4g}"
    )

    print("loading public Kraken tape…")
    dump_books, dump_trades = load_dump_trades_books(params.symbols)
    trades_pf = fetch_public_trades(params.symbols[0], max_pages=pf_pages)
    trades_ff = fetch_public_trades(params.symbols[1], max_pages=ff_pages)
    trades = pd.concat([trades_pf, trades_ff, dump_trades], ignore_index=True)
    if not trades.empty:
        trades = (
            trades.sort_values("ts_ms")
            .drop_duplicates(["ts_ms", "instrument", "price", "size", "side"])
            .reset_index(drop=True)
        )
    print(f"  trades={len(trades)} pf={len(trades_pf)} ff={len(trades_ff)}")

    # If ETH mid was missing earlier we already failed; refine from tape if available.
    if und == "ETH" and not trades_pf.empty:
        tape_mid = float(trades_pf["price"].iloc[-1])
        if tape_mid > 0 and abs(tape_mid - params.spot_mid) / params.spot_mid > 0.05:
            params = resolve_sim_params(und, spot_mid=tape_mid)
            print(f"  refined ETH freeze mid→{params.spot_mid:.4g} clip={params.clip_coin:.6g}")

    print(f"polling tickers ~{poll_s:.0f}s for live BBO…")
    poll = fetch_ticker_snaps(params.symbols, seconds=poll_s, dt=0.5)
    live_books = pd.concat([dump_books, poll], ignore_index=True) if not dump_books.empty else poll
    if not live_books.empty and "instrument" not in live_books.columns and "symbol" in live_books.columns:
        live_books = live_books.rename(columns={"symbol": "instrument"})

    tick_by = {s.symbol: float(s.tick_size) for s in catalog_from_symbols(list(params.symbols))}
    books = synthesize_books_from_trades(
        trades, live_books, tick=params.tick, tick_by_symbol=tick_by
    )
    if books.empty or trades.empty:
        print("blocked: empty books/trades")
        return 2

    live_spreads = {}
    if not poll.empty:
        for sym, g in poll.groupby("instrument"):
            spr = (g["ask"] - g["bid"]) / g["mid"] * 1e4
            live_spreads[sym] = {
                "mean_bps": float(spr.mean()),
                "p50_bps": float(spr.median()),
                "n": int(len(g)),
            }

    t0 = int(min(books["ts_ms"].min(), trades["ts_ms"].min()))
    t1 = int(max(books["ts_ms"].max(), trades["ts_ms"].max()))
    books_h, trades_h = _split_holdout(books, trades, HOLDOUT_FRAC)
    print(
        f"window {(t1-t0)/60000:.1f}m holdout books={len(books_h)} trades={len(trades_h)}"
    )

    bn_ts, bn_mid, bn_meta = load_binance_mids(t0, t1, symbol=params.binance_symbol)
    print("binance:", bn_meta)

    arms_spec = [
        ("baseline", {}),
        ("tighter_fee_floor", {"quote_bps": LIVE_MAKER_FEE_BPS + LIVE_FEE_BUFFER_BPS}),
        ("tighter_quote_5", {"quote_bps": 5.0}),
        ("cartea_alpha", {"use_mo_alpha": True}),
        ("toxicity", {"use_toxicity": True}),
        ("rv_widen", {"use_rv_widen": True}),
        (
            "basis_binance_0.5",
            {
                "binance_alpha": 0.5,
                "bn_ts": bn_ts if bn_meta.get("status") == "ok" else None,
                "bn_mid": bn_mid if bn_meta.get("status") == "ok" else None,
            },
        ),
        ("discrete_soft_0.4", {"soft_frac": 0.4}),
    ]
    if smoke:
        arms_spec = [a for a in arms_spec if a[0] in ("baseline", "tighter_fee_floor")]

    results: list[dict] = []
    for name, kw in arms_spec:
        results.append(run_arm(name, books_h, trades_h, params, **kw))

    meta = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "underlying": params.underlying,
        "symbols": list(params.symbols),
        "binance_symbol": params.binance_symbol,
        "smoke": smoke,
        "window": f"{(t1 - t0) / 60000:.1f}m public tape",
        "t0": datetime.fromtimestamp(t0 / 1000, tz=timezone.utc).isoformat(),
        "t1": datetime.fromtimestamp(t1 / 1000, tz=timezone.utc).isoformat(),
        "n_books_holdout": int(len(books_h)),
        "n_trades_holdout": int(len(trades_h)),
        "binance": bn_meta,
        "live_spreads": live_spreads,
        "data_note": (
            "Public Kraken Futures REST history + ticker poll; dense BBO synth from "
            "last-trade mid +/-0.5 tick when polls sparse. CH kraken_eu unused for PF "
            "(no PF_ / stale)."
        ),
        "live_freeze": {
            "quote_bps": LIVE_QUOTE_BPS,
            "maker_fee_bps": LIVE_MAKER_FEE_BPS,
            "fee_buffer_bps": LIVE_FEE_BUFFER_BPS,
            "max_book_spread_bps": LIVE_MAX_BOOK_BPS,
            "equity_usd": params.equity_usd,
            "clip_coin": params.clip_coin,
            "max_pos_coin": params.max_pos_coin,
            "hard_coin": params.hard_coin,
            "tick": params.tick,
            "size_decimals": params.size_decimals,
            "spot_mid": params.spot_mid,
        },
    }

    payload = {"meta": meta, "arms": results}
    params.json_out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"wrote {params.json_out}")
    plot_summary(results, meta, params.png_out)
    print(f"wrote {params.png_out}")
    write_md(results, meta, params, params.md_out)
    print(f"wrote {params.md_out}")

    print("\n=== SUMMARY ===")
    print(f"{'arm':22s} {'equity':>9s} {'adj':>9s} {'fills':>6s} {'qspr':>8s}")
    for a in results:
        print(
            f"{a['arm']:22s} {a['final_equity_usd']:9.4f} {a['markout_adj_pnl_usd']:9.4f} "
            f"{a['n_fills']:6d} {a.get('mean_quote_spread_bps', float('nan')):8.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
