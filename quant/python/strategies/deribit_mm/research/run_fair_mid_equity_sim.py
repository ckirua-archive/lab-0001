#!/usr/bin/env python3
"""Fair-mid ("green line") equity sim — trade-aware arms, join_as width.

Arms compare exchange mid vs microprice / Cartea μ̂ / Binance blend / full fair.
Quotes use fee-floor join_as half (not γ base width). Equity = cash + inv MTM.

Does **not** touch LIVE / paper soak. No ClickHouse MCP — native ``~/.env``.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_fair_mid_equity_sim.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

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

from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy import inventory as AS_INVENTORY  # noqa: E402
from deribit_mm.strategy import ladder as AS_LADDER  # noqa: E402
from deribit_mm.strategy.fair_mid import FairMidConfig, FairMidState  # noqa: E402
from deribit_mm.strategy.mo_alpha import MoAlphaConfig  # noqa: E402
from deribit_mm.strategy.sim_fair_mid import asof_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

import run_layer_step_binance_mid as _LS  # noqa: E402

WINDOW_HOURS = 4.0
HOLDOUT_FRAC = 0.5
AS_LAYERS = _LS.AS_LAYERS
AS_EQUITY = _LS.AS_EQUITY
AS_GAMMA = 0.1  # join_as LIVE-style; skew only, not width
AS_KAPPA = _LS.AS_KAPPA
AS_HORIZON_S = _LS.AS_HORIZON_S
AS_SIZE_GROWTH = _LS.AS_SIZE_GROWTH
LAYER_STEP_BPS = 1.0
TICK_SIZE = _LS.TICK_SIZE
CONTRACT_SIZE = _LS.CONTRACT_SIZE
REQUOTE_MS = _LS.REQUOTE_MS
FILL_SLACK_MODE = _LS.FILL_SLACK_MODE
FILL_SLACK_BPS = _LS.FILL_SLACK_BPS
FILL_SLACK_PAD_TICKS = _LS.FILL_SLACK_PAD_TICKS
VOL_SPOT_NAME = _LS.VOL_SPOT_NAME
EQUITY_STRIDE_MS = 2_000
JOIN_BUFFER_BPS = 1.0
BN_ALPHA = 0.5
ETA_BPS = 0.5
EMA_HALFLIFE_S = 2.0
QUOTE_TRACE_STRIDE_MS = 1_000
QUOTE_TRACE_MAX = 2_500
FAIR_LEAD_HORIZONS_S = (1.0, 5.0)

PATH_OUT = REPO / "research" / "fair_mid_equity_summary.json"
PNG_OUT = REPO / "research" / "fair_mid_equity_summary.png"
PNG_QUOTES = REPO / "research" / "fair_mid_quotes_fills.png"
MD_OUT = REPO / "research" / "FAIR_MID_TRADE_MODEL.md"


def parse_bbo_sz(bids_json: str, asks_json: str) -> tuple[float, float, float, float] | None:
    """Return bid, ask, bid_sz, ask_sz from CH BBO JSON."""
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


def load_deribit_with_sizes(
    window_hours: float,
    *,
    database: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Like ``_LS.load_deribit`` but keeps BBO sizes for microprice."""
    db = (
        database
        or getattr(_LS, "SIM_DATABASE", None)
        or os.environ.get("DERIBIT_SIM_DATABASE")
        or "deribit_btc"
    ).strip()
    client = _LS._ch_client(db)
    keys = [k for k, _ in _LS.INSTRUMENTS]
    key_to_name = dict(_LS.INSTRUMENTS)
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
            intDiv(coalesce(exchange_ts_ms, received_at_ms), {_LS.BOOK_STRIDE_MS})
                * {_LS.BOOK_STRIDE_MS} AS ts,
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
    books = []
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
            "side": str(side),
        }
        for ikey, ts, px, sz, side in trade_rows
        if str(ikey) in key_to_name
    ]
    meta = {
        "t0_ms": t0,
        "t1_ms": int(mx),
        "window_hours": window_hours,
        "load_s": time.time() - t_load,
        "database": db,
        "currency": getattr(_LS, "SIM_CURRENCY", "BTC"),
        "source": (
            f"ClickHouse {db} ({len(_LS.INSTRUMENTS)} names, last {window_hours:g}h)"
        ),
        "books_with_size": n_sz,
        "books_total": len(books),
        "size_coverage": (n_sz / len(books)) if books else 0.0,
    }
    books_df = pd.DataFrame(books)
    trades_df = pd.DataFrame(trades)
    if books_df.empty:
        books_df = pd.DataFrame(
            columns=["ts_ms", "instrument", "bid", "ask", "bid_sz", "ask_sz", "mid"]
        )
    if trades_df.empty:
        trades_df = pd.DataFrame(
            columns=["ts_ms", "instrument", "price", "size", "side"]
        )
    if books_df.empty:
        raise RuntimeError(
            f"no parseable book rows in {db} for window ending at {int(mx)}"
        )
    return books_df, trades_df, meta


def _join_as_quote_layers(
    *,
    mid: float,
    fair_mid: float,
    bid: float,
    ask: float,
    tick: float,
    local_btc: float,
    net_delta: float,
    equity_btc: float,
    soft_btc: float,
    lim_long: float,
    lim_short: float,
    n_layers: int,
    sigma: float,
    fee_floor_bps: float,
    layer_step_bps: float,
    join_buffer_bps: float = JOIN_BUFFER_BPS,
    size_mult: float = 1.0,
    no_trade_bid: bool = False,
    no_trade_ask: bool = False,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]], float, float]:
    """join_as width + AS reservation on ``fair_mid``; returns bids, asks, half_bps, r."""
    params = AS_INVENTORY.ReservationParams(
        gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    book_spread_bps = 0.0
    if mid > 0 and ask >= bid:
        book_spread_bps = (ask - bid) / mid / 1e-4
    half_bps = float(
        AS_INVENTORY.join_half_spread_bps(fee_floor_bps, book_spread_bps, join_buffer_bps)
    )
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
    bid_half, ask_half = AS_INVENTORY.as_halves_fee_floor_clamp(
        mid, r, half_abs, fee_floor_bps
    )
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=layer_step_bps,
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8) * max(0.0, float(size_mult))
    bids_raw = (
        []
        if no_trade_bid
        else AS_LADDER.build_ladder("buy", r, bid_half, tick, qty0, n_layers, lim_long, cfg)
    )
    asks_raw = (
        []
        if no_trade_ask
        else AS_LADDER.build_ladder("sell", r, ask_half, tick, qty0, n_layers, lim_short, cfg)
    )

    def _norm(layers, side: str) -> list[tuple[int, float, float]]:
        out: list[tuple[int, float, float]] = []
        for i, ly in enumerate(layers or []):
            px = float(ly.price)
            amt = float(getattr(ly, "amount", 10.0))
            layer_i = int(getattr(ly, "layer", i))
            if px <= 0 or amt <= 0:
                continue
            if side == "buy" and px > bid + 1e-9:
                px = min(px, bid)
            if side == "sell" and px < ask - 1e-9:
                px = max(px, ask)
            out.append((layer_i, px, amt))
        return out

    return _norm(bids_raw, "buy"), _norm(asks_raw, "sell"), half_bps, float(r)


def _arm_fair_cfg(arm: str) -> FairMidConfig:
    """Map arm name → FairMidConfig (enabled always in sim)."""
    base = dict(
        enabled=True,
        bn_alpha=BN_ALPHA,
        eta_bps=ETA_BPS,
        inv_gamma=AS_GAMMA,
        inv_horizon_s=AS_HORIZON_S,
        ema_halflife_s=0.0,
    )
    if arm == "mid_raw":
        return FairMidConfig(
            **{
                **base,
                "use_micro": False,
                "use_binance": False,
                "use_cartea_mu": False,
                "use_inv_skew": False,
                "bn_alpha": 0.0,
                "eta_bps": 0.0,
            }
        )
    if arm == "microprice":
        return FairMidConfig(
            **{
                **base,
                "use_micro": True,
                "use_binance": False,
                "use_cartea_mu": False,
                "use_inv_skew": False,
                "bn_alpha": 0.0,
                "eta_bps": 0.0,
            }
        )
    if arm == "cartea_mu":
        return FairMidConfig(
            **{
                **base,
                "use_micro": False,
                "use_binance": False,
                "use_cartea_mu": True,
                "use_inv_skew": False,
                "bn_alpha": 0.0,
            }
        )
    if arm == "binance_blend":
        return FairMidConfig(
            **{
                **base,
                "use_micro": False,
                "use_binance": True,
                "use_cartea_mu": False,
                "use_inv_skew": False,
                "eta_bps": 0.0,
            }
        )
    if arm == "fair_full":
        return FairMidConfig(**base)
    if arm == "fair_full_ema":
        return FairMidConfig(**{**base, "ema_halflife_s": EMA_HALFLIFE_S})
    raise ValueError(f"unknown arm {arm}")


def run_mm_sim_fair(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    arm: str,
    equity_btc: float = AS_EQUITY,
    layer_step_bps: float = LAYER_STEP_BPS,
    requote_ms: int = REQUOTE_MS,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    record_quotes: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[dict]]:
    def _slack(mid: float) -> float:
        if FILL_SLACK_MODE == "off":
            return 0.0
        return default_fee_floor_slack_ticks(
            mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD_TICKS
        )

    soft, hard = _LS._scaled_bands(equity_btc)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))

    fees = FeeSchedule()
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=AS_LAYERS,
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
        quote_model="join_as",
        book_join_buffer_bps=JOIN_BUFFER_BPS,
    )
    eng = MarketMakerEngine(cfg)
    metas = {
        n: InstrumentMeta(instrument_name=n, tick_size=TICK_SIZE, contract_size=CONTRACT_SIZE)
        for n in names
    }
    eng.ensure_symbols(names)
    for n in names:
        seed = float(books.loc[books["instrument"] == n, "mid"].iloc[0])
        for _ in range(cfg.bb_window + 5):
            eng._bb[n].update(seed)

    has_sz = "bid_sz" in books.columns and "ask_sz" in books.columns
    events: list[tuple] = []
    for r in books.itertuples(index=False):
        bid_sz = float(getattr(r, "bid_sz", 0.0) or 0.0) if has_sz else 0.0
        ask_sz = float(getattr(r, "ask_sz", 0.0) or 0.0) if has_sz else 0.0
        events.append(
            (
                int(r.ts_ms),
                0,
                str(r.instrument),
                float(r.bid),
                float(r.ask),
                float(r.mid),
                bid_sz,
                ask_sz,
            )
        )
    for r in trades.itertuples(index=False):
        events.append(
            (int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), str(r.side))
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    q_asks: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    last_mid = {n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names}
    last_reason = {n: "" for n in names}
    last_mode = "ok"
    fills: list[dict] = []
    path: list[dict] = []
    quote_trace: list[dict] = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_bn_used = 0
    cum_fills = 0
    last_equity_emit = -(10**18)
    last_quote_trace = -(10**18)
    last_fair = {n: last_mid[n] for n in names}
    last_half_bps = 0.0
    fair_samples: list[dict] = []

    fair_cfg = _arm_fair_cfg(arm)
    need_bn = fair_cfg.use_binance and fair_cfg.bn_alpha > 0
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0
    fair_states = {
        n: FairMidState(
            fair_cfg,
            mo_config=MoAlphaConfig(enabled=True, kappa=1.0, eta_pos=1.0, eta_neg=1.0),
        )
        for n in names
    }

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0
        fst = fair_states[name]

        if kind == 0:
            _, _, _, bid, ask, mid, bid_sz, ask_sz = ev
            last_mid[name] = mid
            if ts - last_quote_ts[name] >= requote_ms:
                n_quote_attempts += 1
                now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                mids = {n: last_mid[n] for n in names}
                vol_spot = float(last_mid.get(VOL_SPOT_NAME, mid))
                eng.update_vol_from_mids(spot=vol_spot, mids=mids, now=now)
                net = net_delta()
                intent = eng.compute_quotes(
                    metas[name],
                    bid=bid,
                    ask=ask,
                    spot=mid,
                    equity_btc=equity_btc,
                    position_size=pos[name],
                    n_instruments=n_inst,
                    portfolio_net_delta_btc=net,
                    now=now,
                )
                last_quote_ts[name] = ts
                last_reason[name] = intent.reason
                last_mode = intent.reason
                if intent.reason in ("max_net_delta",) or intent.flatten_required:
                    n_hard_fuse += 1

                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                else:
                    sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                    lim_l = max(0.0, equity_btc / n_inst - max(0.0, pos[name]))
                    lim_s = max(0.0, equity_btc / n_inst + min(0.0, pos[name]))
                    bn = None
                    if need_bn and has_bn:
                        bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                        if bn is not None:
                            n_bn_used += 1
                    q_inv = AS_INVENTORY.combined_inventory_q(
                        pos[name], net, equity_btc, soft
                    )
                    fair = fst.update(
                        mid=mid,
                        bid=bid,
                        ask=ask,
                        bid_sz=bid_sz,
                        ask_sz=ask_sz,
                        bn_mid=bn,
                        inv_q=q_inv,
                        sigma=sigma,
                        ts_ms=ts,
                        now_s=ts_s,
                    )
                    # mid_raw arm: force exact exchange mid (compose may still = mid)
                    if arm == "mid_raw":
                        fair = mid
                    last_fair[name] = fair
                    fair_samples.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "mid": mid,
                            "fair": fair,
                            "mu_hat": float(fst.mo.alpha),
                        }
                    )

                    no_bid = False
                    no_ask = False
                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            no_bid = True
                        if not intent.asks:
                            no_ask = True

                    qb, qa, half_bps, _r = _join_as_quote_layers(
                        mid=mid,
                        fair_mid=fair,
                        bid=bid,
                        ask=ask,
                        tick=TICK_SIZE,
                        local_btc=pos[name],
                        net_delta=net,
                        equity_btc=equity_btc,
                        soft_btc=soft,
                        lim_long=lim_l,
                        lim_short=lim_s,
                        n_layers=cfg.max_layers,
                        sigma=sigma,
                        fee_floor_bps=fee_floor_bps,
                        layer_step_bps=layer_step_bps,
                        no_trade_bid=no_bid,
                        no_trade_ask=no_ask,
                    )
                    q_bids[name], q_asks[name] = qb, qa
                    last_half_bps = half_bps

                    if record_quotes and name == VOL_SPOT_NAME:
                        if ts - last_quote_trace >= QUOTE_TRACE_STRIDE_MS and len(quote_trace) < QUOTE_TRACE_MAX:
                            last_quote_trace = ts
                            best_bid = max((p for _, p, _ in qb), default=float("nan"))
                            best_ask = min((p for _, p, _ in qa), default=float("nan"))
                            quote_trace.append(
                                {
                                    "ts_ms": ts,
                                    "mid": mid,
                                    "fair": fair,
                                    "bid": best_bid,
                                    "ask": best_ask,
                                    "half_bps": half_bps,
                                }
                            )

            net = net_delta()
            eq = mark_equity()
            if ts - last_equity_emit >= EQUITY_STRIDE_MS or not path:
                last_equity_emit = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": eq,
                        "cash_usd": float(cash),
                        "inventory_mtm_usd": float(eq - cash),
                        "portfolio_net_delta": net,
                        "n_fills": cum_fills,
                        "fair": float(last_fair.get(name, mid)),
                        "mid": float(last_mid.get(name, mid)),
                        "half_bps": float(last_half_bps),
                        "mode": last_mode,
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            fst.push_trade(ts_s, side=side)
            net_before = net_delta()
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] -= btc
                    cash += fill_usd
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "sell",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "layer": layer_i,
                            "position_btc": pos[name],
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                            "fair": last_fair.get(name, last_mid[name]),
                            "hedge": net_before > 0,
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_asks.append((layer_i, qpx, left))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                rem = float(sz)
                new_bids: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] += btc
                    cash -= fill_usd
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "buy",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "layer": layer_i,
                            "position_btc": pos[name],
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                            "fair": last_fair.get(name, last_mid[name]),
                            "hedge": net_before < 0,
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left))
                q_bids[name] = new_bids

    if path:
        path.append(
            {
                "ts_ms": int(events[-1][0]) if events else path[-1]["ts_ms"],
                "equity_usd": mark_equity(),
                "cash_usd": float(cash),
                "inventory_mtm_usd": float(mark_equity() - cash),
                "portfolio_net_delta": net_delta(),
                "n_fills": cum_fills,
                "fair": float(last_fair.get(VOL_SPOT_NAME, 0.0)),
                "mid": float(last_mid.get(VOL_SPOT_NAME, 0.0)),
                "half_bps": float(last_half_bps),
                "mode": last_mode,
            }
        )

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills)
    lead = fair_lead_stats(fair_samples, books)
    summary = {
        "status": "ok",
        "arm": arm,
        "quote_model": "join_as",
        "max_layers": AS_LAYERS,
        "equity_btc": float(equity_btc),
        "layer_step_bps": float(layer_step_bps),
        "as_gamma": AS_GAMMA,
        "join_buffer_bps": JOIN_BUFFER_BPS,
        "fee_floor_bps": fee_floor_bps,
        "n_bn_fair_lookups": n_bn_used,
        "soft_band": soft,
        "hard_band": hard,
        "n_names": n_inst,
        "n_fills": len(fills),
        "final_net_delta": net_delta(),
        "final_pnl_usd": mark_equity(),
        "final_cash_usd": float(cash),
        "n_quote_attempts": n_quote_attempts,
        "n_hard_fuse": n_hard_fuse,
        "hard_fuse_rate": (n_hard_fuse / n_quote_attempts) if n_quote_attempts else 0.0,
        "fair_lead": lead,
        "n_fair_samples": len(fair_samples),
    }
    return path_df, fill_df, summary, quote_trace


def fair_lead_stats(samples: list[dict], books: pd.DataFrame) -> dict:
    """Does (fair−mid) predict subsequent mid move? Signed markout of edge."""
    if not samples:
        return {"status": "empty"}
    by_name = {n: g.sort_values("ts_ms") for n, g in books.groupby("instrument")}
    out: dict = {"status": "ok", "n": len(samples)}
    for h in FAIR_LEAD_HORIZONS_S:
        pairs_edge: list[float] = []
        pairs_move: list[float] = []
        for s in samples:
            name = s["instrument"]
            g = by_name.get(name)
            if g is None or g.empty:
                continue
            mid0 = float(s["mid"])
            fair = float(s["fair"])
            edge = fair - mid0
            if abs(edge) < 1e-12 or mid0 <= 0:
                continue
            target_ts = int(s["ts_ms"] + h * 1000)
            idx = g["ts_ms"].searchsorted(target_ts, side="left")
            if idx >= len(g):
                continue
            mid_h = float(g.iloc[idx]["mid"])
            pairs_edge.append(edge)
            pairs_move.append(mid_h - mid0)
        key = f"{int(h)}s"
        if pairs_edge:
            pe = np.asarray(pairs_edge, dtype=float)
            pm = np.asarray(pairs_move, dtype=float)
            hit_rate = float(np.mean((pe * pm) > 0))
            lead_pnl = float(np.mean(np.sign(pe) * pm))
            corr = float(np.corrcoef(pe, pm)[0, 1]) if len(pe) > 2 else float("nan")
            out[key] = {
                "n": int(len(pe)),
                "hit_rate": hit_rate,
                "mean_signed_mid_move": lead_pnl,
                "corr_edge_move": corr,
                "mean_abs_edge": float(np.mean(np.abs(pe))),
            }
        else:
            out[key] = {"n": 0}
    return out


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    return float(np.max(dd)) if len(dd) else 0.0


def downsample_curve(path_df: pd.DataFrame, max_points: int = 800) -> list[dict]:
    if path_df is None or path_df.empty:
        return []
    df = path_df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
    if len(df) > max_points:
        idx = np.linspace(0, len(df) - 1, max_points).astype(int)
        df = df.iloc[idx]
    out = []
    for r in df.itertuples(index=False):
        out.append(
            {
                "ts_ms": int(r.ts_ms),
                "equity_usd": float(r.equity_usd),
                "cash_usd": float(getattr(r, "cash_usd", r.equity_usd) or 0.0),
                "inventory_mtm_usd": float(getattr(r, "inventory_mtm_usd", 0.0) or 0.0),
                "net_delta": float(r.portfolio_net_delta),
                "n_fills": int(r.n_fills),
                "fair": float(getattr(r, "fair", 0.0) or 0.0),
                "mid": float(getattr(r, "mid", 0.0) or 0.0),
                "half_bps": float(getattr(r, "half_bps", 0.0) or 0.0),
            }
        )
    return out


def gate_vs_baseline(arm: dict, baseline: dict) -> dict:
    """PASS if adj≥base, fills≥0.7×, inv_TW≤1.2×, fuse not worse by >2pp."""
    adj_a = float(arm.get("markout_adj_pnl_usd", float("-inf")))
    adj_b = float(baseline.get("markout_adj_pnl_usd", float("-inf")))
    fills_a = float(arm.get("n_fills", 0))
    fills_b = float(baseline.get("n_fills", 0))
    inv_a = float(arm.get("inventory_tw_abs", 0.0))
    inv_b = float(baseline.get("inventory_tw_abs", 0.0))
    fuse_a = float(arm.get("hard_fuse_rate", 0.0))
    fuse_b = float(baseline.get("hard_fuse_rate", 0.0))

    pnl_ok = adj_a >= adj_b
    fills_ok = fills_a >= 0.7 * fills_b if fills_b > 0 else fills_a >= 0
    inv_ok = inv_a <= 1.2 * inv_b if inv_b > 0 else True
    fuse_ok = fuse_a <= fuse_b + 0.02

    if pnl_ok and fills_ok and inv_ok and fuse_ok:
        verdict = "PASS"
    elif pnl_ok and not fills_ok:
        verdict = "CONDITIONAL"
    elif pnl_ok and (not inv_ok or not fuse_ok):
        verdict = "CONDITIONAL"
    else:
        verdict = "FAIL"

    reason = (
        f"adj {adj_a:.4f} {'≥' if pnl_ok else '<'} base {adj_b:.4f}; "
        f"fills {fills_a:.0f} {'≥' if fills_ok else '<'} 0.7×{fills_b:.0f}; "
        f"inv_TW {inv_a:.6g} {'≤' if inv_ok else '>'} 1.2×{inv_b:.6g}; "
        f"fuse {fuse_a:.4f} vs {fuse_b:.4f}"
    )
    return {"verdict": verdict, "reason": reason, "pnl_ok": pnl_ok, "fills_ok": fills_ok, "inv_ok": inv_ok, "fuse_ok": fuse_ok}


def run_arm(
    name: str,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    bn_ts=None,
    bn_mid=None,
    record_quotes: bool = False,
) -> dict:
    t0 = time.time()
    path, fills, summ, qtrace = run_mm_sim_fair(
        books,
        trades,
        arm=name,
        equity_btc=AS_EQUITY,
        layer_step_bps=LAYER_STEP_BPS,
        bn_ts=bn_ts,
        bn_mid=bn_mid,
        record_quotes=record_quotes,
    )
    if "pnl_usd" not in path.columns and "equity_usd" in path.columns:
        path = path.assign(pnl_usd=path["equity_usd"])
    met = _LS.compute_grid_metrics(path, fills, books, summ)
    eq = (
        path.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(path)
        else np.array([])
    )
    met["arm"] = name
    met["final_equity_usd"] = float(eq[-1]) if len(eq) else float(summ.get("final_pnl_usd", 0.0))
    met["max_drawdown_usd"] = max_drawdown(eq)
    met["equity_curve"] = downsample_curve(path)
    met["runtime_s"] = round(time.time() - t0, 2)
    met["fair_lead"] = summ.get("fair_lead")
    if record_quotes:
        met["quote_trace"] = qtrace
        # keep a compact fill sample for chart (perp only preferred)
        if fills is not None and len(fills):
            f2 = fills.copy()
            if "instrument" in f2.columns:
                pref = f2[f2["instrument"] == VOL_SPOT_NAME]
                if len(pref):
                    f2 = pref
            if len(f2) > 800:
                f2 = f2.iloc[:: max(1, len(f2) // 800)]
            met["fill_trace"] = [
                {
                    "ts_ms": int(r.ts_ms),
                    "side": str(r.side),
                    "price": float(r.price),
                    "size_btc": float(r.size_btc),
                }
                for r in f2.itertuples(index=False)
            ]
    print(
        f"  [{met['runtime_s']:.1f}s] {name}: equity={met['final_equity_usd']:.4f} "
        f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={met.get('n_fills')} maxDD={met['max_drawdown_usd']:.4f} "
        f"half≈{path['half_bps'].iloc[-1] if len(path) else float('nan'):.2f}"
    )
    return met


def plot_equity(arms: list[dict], out_png: Path, meta: dict) -> None:
    colors = {
        "mid_raw": "#1f4e79",
        "microprice": "#3d7ab5",
        "cartea_mu": "#8e44ad",
        "binance_blend": "#c45c26",
        "fair_full": "#6aa84f",
        "fair_full_ema": "#38761d",
    }
    fig = plt.figure(figsize=(12.5, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["equity_usd"] for p in curve]
        ax0.plot(xs, ys, lw=1.8, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax0.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax0.set_title("Panel A — Equity (cash + inventory MTM)")
    ax0.set_xlabel("hours from holdout start")
    ax0.set_ylabel("USD")
    ax0.legend(loc="best", fontsize=8, ncol=3)
    ax0.grid(True, alpha=0.25)

    ax1 = fig.add_subplot(gs[1, 0])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["n_fills"] for p in curve]
        ax1.plot(xs, ys, lw=1.3, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax1.set_title("Cumulative fills")
    ax1.set_xlabel("hours")
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    labels = [a["arm"] for a in arms]
    finals = [float(a.get("final_equity_usd", 0.0)) for a in arms]
    adjs = [float(a.get("markout_adj_pnl_usd", 0.0)) for a in arms]
    x = np.arange(len(labels))
    w = 0.38
    ax2.bar(x - w / 2, finals, width=w, color="#1f4e79", label="final equity")
    ax2.bar(x + w / 2, adjs, width=w, color="#8fb4d9", label="markout-adj")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax2.set_title("Final equity vs markout-adj")
    ax2.legend(fontsize=7)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"Fair-mid arms | join_as width | {meta.get('window', '')} | LIVE untouched",
        fontsize=11,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_quotes_fills(best: dict, out_png: Path, meta: dict) -> None:
    trace = best.get("quote_trace") or []
    fills = best.get("fill_trace") or []
    if not trace:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "no quote trace", ha="center", va="center")
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
        return

    t0 = trace[0]["ts_ms"]
    xs = [(p["ts_ms"] - t0) / 3600_000 for p in trace]
    mid = [p["mid"] for p in trace]
    fair = [p["fair"] for p in trace]
    bid = [p["bid"] for p in trace]
    ask = [p["ask"] for p in trace]

    fig, ax = plt.subplots(figsize=(12.5, 5.2), constrained_layout=True)
    ax.plot(xs, mid, color="#555", lw=1.0, label="mid", alpha=0.9)
    ax.plot(xs, fair, color="#2e7d32", lw=1.6, label="fair (green line)")
    ax.plot(xs, bid, color="#1565c0", lw=0.9, ls="--", label="our bid L0", alpha=0.85)
    ax.plot(xs, ask, color="#c62828", lw=0.9, ls="--", label="our ask L0", alpha=0.85)

    if fills:
        buy = [f for f in fills if f["side"] == "buy"]
        sell = [f for f in fills if f["side"] == "sell"]
        if buy:
            ax.scatter(
                [(f["ts_ms"] - t0) / 3600_000 for f in buy],
                [f["price"] for f in buy],
                s=18,
                c="#1565c0",
                marker="^",
                zorder=5,
                label=f"buy fills ({len(buy)})",
            )
        if sell:
            ax.scatter(
                [(f["ts_ms"] - t0) / 3600_000 for f in sell],
                [f["price"] for f in sell],
                s=18,
                c="#c62828",
                marker="v",
                zorder=5,
                label=f"sell fills ({len(sell)})",
            )

    ax.set_title(
        f"Panel B — {best.get('arm')} quotes + fills on {VOL_SPOT_NAME} | "
        f"join_as half≈fee-floor"
    )
    ax.set_xlabel("hours from holdout start")
    ax.set_ylabel("USD")
    ax.legend(loc="best", fontsize=8, ncol=3)
    ax.grid(True, alpha=0.25)
    fig.suptitle(f"Fair mid quotes/fills | {meta.get('window', '')}", fontsize=10)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(arms: list[dict], meta: dict, gates: dict, best_arm: str) -> None:
    lines = [
        "# Fair mid (trade-aware green line) — research note",
        "",
        f"**Run:** {meta.get('run_utc')} (`research/run_fair_mid_equity_sim.py`).",
        "",
        "**LIVE / paper soaks unchanged.** No ClickHouse MCP (native `~/.env`).",
        "",
        "## Model",
        "",
        "$$",
        r"f_t = (1-\alpha)\, m^{\mathrm{micro}}_t + \alpha\, m^{\mathrm{BN}}_t "
        r"+ \eta\cdot\widehat{\mu}_t - \gamma\sigma^2 T q_t",
        "$$",
        "",
        "| Term | Source | Notes |",
        "|------|--------|-------|",
        "| $m^{micro}$ | Deribit BBO sizes | classic size-weighted microprice |",
        "| $m^{BN}$ | Binance USDM mid (CH / tape bus) | B1-style $\\alpha$ blend |",
        "| $\\widehat{\\mu}$ | Cartea MO-$\\alpha$ on **trades** | aggressor prints → latent drift |",
        "| $\\eta\\widehat{\\mu}$ | `eta_bps · μ̂ · mid · BP` | same units as MO reservation skew |",
        "| $-\\gamma\\sigma^2 T q$ | light inventory in fair | relative-vol AS form; **not** width |",
        "",
        "**Width** stays `join_as` / fee-floor (`join_half_spread_bps`); γ does not set base half.",
        "",
        "### Why trade-based",
        "",
        "- Microprice alone is book-state; prints carry short-horizon adverse-selection / momentum.",
        "- Cartea $\\widehat{\\mu}$ is defined on MO arrivals — books alone cannot rebuild it.",
        "- Prior equity sim already showed fixed Cartea α as best feature arm; this folds it into fair.",
        "",
        "## Experiment design",
        "",
        f"- Window: `{meta.get('window')}` ({meta.get('window_hours')}h), holdout frac={HOLDOUT_FRAC}",
        f"- Data: {meta.get('source')}; size coverage={meta.get('size_coverage')}",
        f"- Binance: {meta.get('binance')}",
        f"- Freeze: `QUOTE_MODEL=join_as`, layers={AS_LAYERS}, γ={AS_GAMMA}, κ={AS_KAPPA}, "
        f"join_buffer={JOIN_BUFFER_BPS}, BN α={BN_ALPHA}, η={ETA_BPS} bps/α",
        "- Equity = cash + Σ pos×mid (true MTM, not synthetic smoke)",
        "- Gates vs `mid_raw`: adj≥base, fills≥0.7×, inv_TW≤1.2×, fuse not +2pp worse",
        "",
        "## Arms / verdicts",
        "",
        "| arm | final equity | max DD | markout-adj | fills | inv_TW | fuse | gate | fair-lead 5s hit |",
        "|-----|--------------|--------|-------------|-------|--------|------|------|------------------|",
    ]
    for a in arms:
        lead = (a.get("fair_lead") or {}).get("5s") or {}
        hit = lead.get("hit_rate")
        hit_s = f"{hit:.3f}" if isinstance(hit, float) and math.isfinite(hit) else "—"
        g = gates.get(a["arm"], {})
        lines.append(
            f"| `{a['arm']}` | {a.get('final_equity_usd', float('nan')):.4f} | "
            f"{a.get('max_drawdown_usd', float('nan')):.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
            f"{a.get('n_fills')} | {a.get('inventory_tw_abs', float('nan')):.6g} | "
            f"{a.get('hard_fuse_rate', 0.0):.4f} | **{g.get('verdict', '—')}** | {hit_s} |"
        )
    lines += ["", "### Gate detail", ""]
    for name, g in gates.items():
        if name == "mid_raw":
            continue
        lines.append(f"- `{name}`: **{g.get('verdict')}** — {g.get('reason')}")

    lines += [
        "",
        f"**Best markout-adj:** `{best_arm}`.",
        "",
        "## Wire-into join_as next",
        "",
        f"Recommend researching **`{best_arm}`** as the fair input for `join_as` reservation "
        "(paper unit first; LIVE stays mid until soak). Module: "
        "`strategy/fair_mid.py` (`DERIBIT_MM_FAIR_MID=0` default).",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.relative_to(REPO)}`",
        f"- Equity PNG: `{PNG_OUT.relative_to(REPO)}`",
        f"- Quotes/fills PNG: `{PNG_QUOTES.relative_to(REPO)}`",
        f"- Notebook: `notebooks/fair_mid_trade_model.ipynb`",
        f"- Tests: `tests/test_fair_mid.py`",
        "",
        "## Honesty",
        "",
        "- Verdicts computed from this holdout only — do not invent PASS.",
        "- If Binance blocked, blend/full arms degrade to local micro/mid (logged).",
        "- Multi-window: primary window above; extend only with fresh CH tape.",
        "",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def main() -> int:
    print("=== Fair-mid equity sim (join_as width, LIVE untouched) ===")
    print(f"window_hours={WINDOW_HOURS}")
    books, trades, dmeta = load_deribit_with_sizes(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"size_cov={dmeta['size_coverage']:.3f} window {t0} → {t1} load={dmeta['load_s']:.1f}s"
    )
    _, _, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64) if len(bn_df) else None
    bn_mid = bn_df["mid"].to_numpy(dtype=float) if len(bn_df) else None
    bn_ok = bn_meta.get("status") == "ok"

    arm_names = [
        "mid_raw",
        "microprice",
        "cartea_mu",
        "binance_blend",
        "fair_full",
        "fair_full_ema",
    ]

    results: list[dict] = []
    for name in arm_names:
        need_bn = name in ("binance_blend", "fair_full", "fair_full_ema")
        if need_bn and not bn_ok:
            print(f"  SKIP {name}: binance unavailable ({bn_meta.get('blocker')})")
            continue
        results.append(
            run_arm(
                name,
                b_hold,
                t_hold,
                bn_ts=bn_ts if need_bn else None,
                bn_mid=bn_mid if need_bn else None,
                record_quotes=False,
            )
        )

    by_name = {a["arm"]: a for a in results}
    baseline = by_name.get("mid_raw")
    gates: dict = {}
    if baseline is not None:
        gates["mid_raw"] = {"verdict": "BASELINE", "reason": "reference"}
        for a in results:
            if a["arm"] == "mid_raw":
                continue
            gates[a["arm"]] = gate_vs_baseline(a, baseline)

    best = max(results, key=lambda r: float(r.get("markout_adj_pnl_usd", float("-inf"))))
    best_name = best["arm"]
    print(f"best adj arm: {best_name} — re-running with quote/fill trace…")
    need_bn = best_name in ("binance_blend", "fair_full", "fair_full_ema")
    best_traced = run_arm(
        best_name,
        b_hold,
        t_hold,
        bn_ts=bn_ts if need_bn else None,
        bn_mid=bn_mid if need_bn else None,
        record_quotes=True,
    )
    # merge trace into stored best
    for i, a in enumerate(results):
        if a["arm"] == best_name:
            results[i]["quote_trace"] = best_traced.get("quote_trace")
            results[i]["fill_trace"] = best_traced.get("fill_trace")
            break

    meta = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": dmeta.get("source"),
        "t0": str(t0),
        "t1": str(t1),
        "window": f"{t0} → {t1}",
        "window_hours": WINDOW_HOURS,
        "holdout_frac": HOLDOUT_FRAC,
        "holdout_books": len(b_hold),
        "holdout_trades": len(t_hold),
        "size_coverage": dmeta.get("size_coverage"),
        "binance": bn_meta,
        "best_arm": best_name,
        "gates": gates,
        "freeze": {
            "quote_model": "join_as",
            "layers": AS_LAYERS,
            "layer_step_bps": LAYER_STEP_BPS,
            "equity_btc": AS_EQUITY,
            "gamma": AS_GAMMA,
            "kappa": AS_KAPPA,
            "join_buffer_bps": JOIN_BUFFER_BPS,
            "bn_alpha": BN_ALPHA,
            "eta_bps": ETA_BPS,
            "fill_slack_mode": FILL_SLACK_MODE,
        },
        "live_unchanged": True,
        "equity_is_cash_plus_inv_mtm": True,
    }

    # Slim JSON: drop huge traces from non-best; keep best traces
    slim = []
    for a in results:
        row = dict(a)
        if a["arm"] != best_name:
            row.pop("quote_trace", None)
            row.pop("fill_trace", None)
        slim.append(_json_safe(row))

    payload = {"meta": meta, "arms": slim}
    PATH_OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {PATH_OUT}")

    plot_equity(slim, PNG_OUT, meta)
    print(f"wrote {PNG_OUT}")
    best_row = next(a for a in slim if a["arm"] == best_name)
    plot_quotes_fills(best_row, PNG_QUOTES, meta)
    print(f"wrote {PNG_QUOTES}")
    write_md(slim, meta, gates, best_name)
    print(f"wrote {MD_OUT}")

    print("\n=== VERDICT TABLE ===")
    for a in slim:
        g = gates.get(a["arm"], {})
        print(
            f"  {a['arm']:16s} adj={a.get('markout_adj_pnl_usd'):8.4f} "
            f"eq={a.get('final_equity_usd'):8.4f} fills={a.get('n_fills'):4} "
            f"→ {g.get('verdict', '—')}"
        )
    print(f"wire next: {best_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
