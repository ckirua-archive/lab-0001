#!/usr/bin/env python3
"""Sim-only OB1b: join-touch L0 + cum-size notch L1/L2 vs geometric G1/G1b.

Does **not** touch LIVE systemd / drop-ins / orders.
Uses native ClickHouse via ``~/.env`` (never ClickHouse MCP).

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_ob1b_placement.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import importlib.util

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))


def _load_layer_step_mod():
    path = REPO / "research" / "run_layer_step_binance_mid.py"
    spec = importlib.util.spec_from_file_location("run_layer_step_binance_mid", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_LS = _load_layer_step_mod()

AS_EQUITY = _LS.AS_EQUITY
AS_GAMMA = _LS.AS_GAMMA
AS_HOLDOUT_FRAC = _LS.AS_HOLDOUT_FRAC
AS_HORIZON_S = _LS.AS_HORIZON_S
AS_KAPPA = _LS.AS_KAPPA
AS_LAYERS = _LS.AS_LAYERS
AS_MARKOUT_HORIZONS_S = _LS.AS_MARKOUT_HORIZONS_S
AS_SIZE_GROWTH = _LS.AS_SIZE_GROWTH
BOOK_STRIDE_MS = _LS.BOOK_STRIDE_MS
CONTRACT_SIZE = _LS.CONTRACT_SIZE
ENV_PATH = _LS.ENV_PATH
FILL_SLACK_BPS = _LS.FILL_SLACK_BPS
FILL_SLACK_MODE = _LS.FILL_SLACK_MODE
FILL_SLACK_PAD_TICKS = _LS.FILL_SLACK_PAD_TICKS
INSTRUMENTS = _LS.INSTRUMENTS
REQUOTE_MS = _LS.REQUOTE_MS
TICK_SIZE = _LS.TICK_SIZE
VOL_SPOT_NAME = _LS.VOL_SPOT_NAME
WINDOW_HOURS = _LS.WINDOW_HOURS
GridFill = _LS.GridFill
_ch_client = _LS._ch_client
_scaled_bands = _LS._scaled_bands
_split_holdout = _LS._split_holdout
compute_grid_metrics = _LS.compute_grid_metrics
load_binance_mids = _LS.load_binance_mids
load_dotenv = _LS.load_dotenv
asof_mid = _LS.asof_mid
blend_fair_mid = _LS.blend_fair_mid

from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy import inventory as AS_INVENTORY  # noqa: E402
from deribit_mm.strategy import ladder as AS_LADDER  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

GEOM_LAYER_STEP_BPS = 1.0
NOTCH_MULTIPLES = (1.0, 3.0)
SEP_TICKS = 1.0
SEP_GATE_FRAC = 0.95


def parse_book_levels(raw: str) -> list[tuple[float, float]]:
    try:
        levels = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    out: list[tuple[float, float]] = []
    for lv in levels or []:
        try:
            px = float(lv["price"])
            sz = float(lv["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if px > 0.0 and sz > 0.0 and np.isfinite(px) and np.isfinite(sz):
            out.append((px, sz))
    return out


def load_deribit_depth(window_hours: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Like prior loader but keeps top-N bid/ask levels for OB notches."""
    client = _ch_client("deribit_btc")
    keys = [k for k, _ in INSTRUMENTS]
    key_to_name = dict(INSTRUMENTS)
    mx = client.execute(
        "SELECT max(received_at_ms) FROM book_snapshots "
        f"WHERE instrument_key IN {tuple(keys)}"
    )[0][0]
    if mx is None:
        raise RuntimeError("no book_snapshots for instruments")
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
    books = []
    n_depth = 0
    for ikey, ts, bj, aj in book_rows:
        name = key_to_name.get(str(ikey))
        if not name:
            continue
        bids = parse_book_levels(bj)
        asks = parse_book_levels(aj)
        if not bids or not asks:
            continue
        bid, ask = bids[0][0], asks[0][0]
        if ask <= bid:
            continue
        if len(bids) >= 2 and len(asks) >= 2:
            n_depth += 1
        books.append(
            {
                "ts_ms": int(ts),
                "instrument": name,
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
                "bids": bids,
                "asks": asks,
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
        "n_books_l2plus": n_depth,
        "source": f"ClickHouse deribit_btc ({len(INSTRUMENTS)} names, last {window_hours:g}h, depth)",
    }
    return pd.DataFrame(books), pd.DataFrame(trades), meta


def _as_geom_layers(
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
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]:
    params = AS_INVENTORY.ReservationParams(
        gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    half_bps = float(AS_INVENTORY.optimal_half_spread(sigma, T, fee_floor_bps, params))
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=layer_step_bps,
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8)
    bids_raw = AS_LADDER.build_ladder(
        "buy", r, half_abs, tick, qty0, n_layers, lim_long, cfg
    )
    asks_raw = AS_LADDER.build_ladder(
        "sell", r, half_abs, tick, qty0, n_layers, lim_short, cfg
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

    return _norm(bids_raw, "buy"), _norm(asks_raw, "sell")


def _as_ob_layers(
    *,
    mid: float,
    fair_mid: float,
    bid: float,
    ask: float,
    bid_levels: list[tuple[float, float]],
    ask_levels: list[tuple[float, float]],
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
    l0_mode: str = "join",
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]:
    params = AS_INVENTORY.ReservationParams(
        gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    half_bps = float(AS_INVENTORY.optimal_half_spread(sigma, T, fee_floor_bps, params))
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=GEOM_LAYER_STEP_BPS,  # unused by place_ob_ladder
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8)
    bids_raw = AS_LADDER.place_ob_ladder(
        "buy",
        r,
        half_abs,
        tick,
        qty0,
        n_layers,
        lim_long,
        cfg,
        bid_levels,
        opposite_touch=ask,
        l0_mode=l0_mode,
        notch_multiples=NOTCH_MULTIPLES,
    )
    asks_raw = AS_LADDER.place_ob_ladder(
        "sell",
        r,
        half_abs,
        tick,
        qty0,
        n_layers,
        lim_short,
        cfg,
        ask_levels,
        opposite_touch=bid,
        l0_mode=l0_mode,
        notch_multiples=NOTCH_MULTIPLES,
    )
    return (
        [(int(ly.layer), float(ly.price), float(ly.amount)) for ly in bids_raw],
        [(int(ly.layer), float(ly.price), float(ly.amount)) for ly in asks_raw],
    )


def _layer_sep_ok(
    bids: list[tuple[int, float, float]],
    asks: list[tuple[int, float, float]],
    tick: float,
) -> bool:
    """True if both sides with L0+L1 have |px_L1−px_L0| ≥ 1 tick."""

    def _side_ok(layers: list[tuple[int, float, float]]) -> bool | None:
        by = {int(i): float(px) for i, px, _ in layers}
        if 0 not in by or 1 not in by:
            return None
        return abs(by[1] - by[0]) + 1e-12 >= float(tick) * SEP_TICKS

    checks = [_side_ok(bids), _side_ok(asks)]
    present = [c for c in checks if c is not None]
    if not present:
        return False
    return all(present)


def run_mm_sim_ob(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    placement: str,
    equity_btc: float = AS_EQUITY,
    max_layers: int = AS_LAYERS,
    layer_step_bps: float = GEOM_LAYER_STEP_BPS,
    requote_ms: int = REQUOTE_MS,
    binance_alpha: float = 0.0,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    l0_mode: str = "join",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """AS sim with geometric or OB placement; records L1−L0 separation."""

    def _slack(mid: float) -> float:
        if FILL_SLACK_MODE == "off":
            return 0.0
        return default_fee_floor_slack_ticks(
            mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD_TICKS
        )

    soft, hard = _scaled_bands(equity_btc)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))
    placement = placement.lower().strip()

    fees = FeeSchedule()
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=max(1, int(max_layers)),
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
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

    has_depth = "bids" in books.columns and "asks" in books.columns
    events: list[tuple] = []
    for r in books.itertuples(index=False):
        if has_depth:
            events.append(
                (
                    int(r.ts_ms),
                    0,
                    str(r.instrument),
                    float(r.bid),
                    float(r.ask),
                    float(r.mid),
                    list(r.bids),
                    list(r.asks),
                )
            )
        else:
            events.append(
                (
                    int(r.ts_ms),
                    0,
                    str(r.instrument),
                    float(r.bid),
                    float(r.ask),
                    float(r.mid),
                    [(float(r.bid), 10.0)],
                    [(float(r.ask), 10.0)],
                )
            )
    for r in trades.itertuples(index=False):
        events.append((int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), str(r.side)))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    q_asks: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    last_mid = {n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names}
    last_reason = {n: "" for n in names}
    last_mode = "ok"
    fills: list[GridFill] = []
    path = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_bn_used = 0
    n_sep_events = 0
    n_sep_ok = 0
    sep_gaps: list[float] = []

    def net_delta() -> float:
        return float(sum(pos.values()))

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        if kind == 0:
            _, _, _, bid, ask, mid, bid_lv, ask_lv = ev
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
                    if has_bn and float(binance_alpha) > 0.0:
                        bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                        if bn is not None:
                            n_bn_used += 1
                    fair = blend_fair_mid(mid, bn, alpha=float(binance_alpha))
                    if placement == "ob":
                        qb, qa = _as_ob_layers(
                            mid=mid,
                            fair_mid=fair,
                            bid=bid,
                            ask=ask,
                            bid_levels=bid_lv,
                            ask_levels=ask_lv,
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
                            l0_mode=l0_mode,
                        )
                    else:
                        qb, qa = _as_geom_layers(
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
                        )
                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            qb = []
                        if not intent.asks:
                            qa = []
                    q_bids[name], q_asks[name] = qb, qa
                    # Separation sample whenever both sides have L0+L1, else any side.
                    by_b = {int(i): float(px) for i, px, _ in qb}
                    by_a = {int(i): float(px) for i, px, _ in qa}
                    sampled = False
                    if 0 in by_b and 1 in by_b:
                        sep_gaps.append(abs(by_b[1] - by_b[0]) / TICK_SIZE)
                        sampled = True
                    if 0 in by_a and 1 in by_a:
                        sep_gaps.append(abs(by_a[1] - by_a[0]) / TICK_SIZE)
                        sampled = True
                    if sampled:
                        n_sep_events += 1
                        if _layer_sep_ok(qb, qa, TICK_SIZE):
                            n_sep_ok += 1
            net = net_delta()
            path.append(
                {
                    "ts_ms": ts,
                    "instrument": name,
                    "mid": mid,
                    "portfolio_net_delta": net,
                    "pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
                    "reason": last_reason[name],
                    "mode": last_mode,
                }
            )
        else:
            _, _, _, px, sz, side = ev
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
                    fills.append(
                        GridFill(
                            ts,
                            name,
                            "sell",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before > 0,
                        )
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
                    fills.append(
                        GridFill(
                            ts,
                            name,
                            "buy",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before < 0,
                        )
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame([f.__dict__ for f in fills])
    sep_frac = (n_sep_ok / n_sep_events) if n_sep_events else 0.0
    summary = {
        "status": "ok",
        "placement": placement,
        "l0_mode": l0_mode if placement == "ob" else "geom",
        "max_layers": int(max_layers),
        "equity_btc": float(equity_btc),
        "layer_step_bps": float(layer_step_bps),
        "binance_alpha": float(binance_alpha),
        "n_bn_fair_lookups": n_bn_used,
        "soft_band": soft,
        "hard_band": hard,
        "n_names": n_inst,
        "n_fills": len(fills),
        "final_net_delta": net_delta(),
        "final_pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
        "n_quote_attempts": n_quote_attempts,
        "n_hard_fuse": n_hard_fuse,
        "hard_fuse_rate": (n_hard_fuse / n_quote_attempts) if n_quote_attempts else 0.0,
        "n_sep_quote_events": n_sep_events,
        "n_sep_ok": n_sep_ok,
        "sep_ok_frac": sep_frac,
        "median_l1_l0_ticks": float(np.median(sep_gaps)) if sep_gaps else float("nan"),
        "p05_l1_l0_ticks": float(np.percentile(sep_gaps, 5)) if sep_gaps else float("nan"),
    }
    return path_df, fill_df, summary


def evaluate_ob1b_gate(g1: dict, g1b: dict, ob1b: dict) -> dict:
    """Primary: adj PnL vs geometric + L1−L0 ≥1 tick on ≥95% quotes.

    Also report doc criteria 3–5 (depth share, inventory, fuse).
    """
    adj_vs_g1 = float(ob1b["markout_adj_pnl_usd"]) >= float(g1["markout_adj_pnl_usd"])
    adj_vs_g1b = float(ob1b["markout_adj_pnl_usd"]) >= float(g1b["markout_adj_pnl_usd"])
    pnl_ok = adj_vs_g1 and adj_vs_g1b
    sep_ok = float(ob1b.get("sep_ok_frac", 0.0)) >= SEP_GATE_FRAC

    # Depth fill share vs G1
    ob_share = float(ob1b.get("l_ge1_share", 0.0))
    g1_share = float(g1.get("l_ge1_share", 0.0))
    share_ok = ob_share + 1e-15 >= g1_share
    g1_l1_mo = (g1.get("markout_5s_by_layer") or {}).get(1)
    ob_l1_mo = (ob1b.get("markout_5s_by_layer") or {}).get(1)
    markout_better = False
    if g1_l1_mo is not None and ob_l1_mo is not None:
        if np.isfinite(g1_l1_mo) and np.isfinite(ob_l1_mo):
            markout_better = float(ob_l1_mo) > float(g1_l1_mo)
    depth_ok = share_ok or markout_better

    inv_ok = float(ob1b.get("inventory_tw_abs", 0.0)) <= 1.5 * float(
        g1.get("inventory_tw_abs", 0.0)
    )
    fuse_ok = float(ob1b.get("hard_fuse_rate", 0.0)) <= 1.1 * float(
        g1.get("hard_fuse_rate", 0.0)
    ) + 1e-15

    primary_pass = bool(pnl_ok and sep_ok)
    full_pass = bool(primary_pass and depth_ok and inv_ok and fuse_ok)
    reasons = [
        f"adj_pnl OB1b {ob1b['markout_adj_pnl_usd']:.4f} "
        f"{'≥' if adj_vs_g1 else '<'} G1 {g1['markout_adj_pnl_usd']:.4f} and "
        f"{'≥' if adj_vs_g1b else '<'} G1b {g1b['markout_adj_pnl_usd']:.4f}",
        f"sep_ok_frac={ob1b.get('sep_ok_frac', 0):.4f} "
        f"{'≥' if sep_ok else '<'} {SEP_GATE_FRAC} "
        f"(median L1−L0 ticks={ob1b.get('median_l1_l0_ticks')})",
        f"depth share_ok={share_ok} markout_better={markout_better} → depth_ok={depth_ok}",
        f"inv_ok={inv_ok} fuse_ok={fuse_ok}",
    ]
    return {
        "decision": "PASS" if primary_pass else "FAIL",
        "full_doc_decision": "PASS" if full_pass else "FAIL",
        "primary_pass": primary_pass,
        "pnl_ok": pnl_ok,
        "sep_ok": sep_ok,
        "depth_ok": depth_ok,
        "inv_ok": inv_ok,
        "fuse_ok": fuse_ok,
        "reason": "; ".join(reasons),
    }


def _fmt(r: dict) -> str:
    return (
        f"{r.get('arm')} placement={r.get('placement')} α={r.get('binance_alpha')} "
        f"adj={r.get('markout_adj_pnl_usd'):.4f} pnl={r.get('maker_pnl_usd'):.4f} "
        f"fills={r.get('n_fills')} by_L={r.get('fills_by_layer')} "
        f"L≥1%={r.get('l_ge1_share'):.3f} "
        f"sep%={r.get('sep_ok_frac', 0):.3f} med_sep_ticks={r.get('median_l1_l0_ticks')} "
        f"inv_TW={r.get('inventory_tw_abs'):.6g} max|net|={r.get('max_abs_net_delta'):.6g} "
        f"fuse={r.get('hard_fuse_rate'):.4f}"
    )


def main() -> int:
    _ = load_dotenv(ENV_PATH)  # ensure ~/.env readable early
    print("=== OB1b placement sim (LIVE untouched) ===")
    print("loading deribit depth books…")
    books, trades, dmeta = load_deribit_depth(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"L2+={dmeta['n_books_l2plus']:,} window {t0} → {t1} load={dmeta['load_s']:.1f}s"
    )

    _, _, b_hold, t_hold = _split_holdout(books, trades, AS_HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    print("loading binance BTCUSDT mids…")
    bn_df, bn_meta = load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    if bn_meta.get("status") != "ok":
        print("BLOCKED: need Binance mids for G1b/OB1b")
        return 2
    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
    bn_mid_arr = bn_df["mid"].to_numpy(dtype=float)

    arms = [
        ("G1", "geom", 0.0, "join"),
        ("G1b", "geom", 0.5, "join"),
        ("OB1b", "ob", 0.5, "join"),
    ]
    rows: list[dict] = []
    for arm, placement, alpha, l0 in arms:
        t0r = time.time()
        path_h, fill_h, summ = run_mm_sim_ob(
            b_hold,
            t_hold,
            placement=placement,
            equity_btc=AS_EQUITY,
            max_layers=AS_LAYERS,
            layer_step_bps=GEOM_LAYER_STEP_BPS,
            binance_alpha=alpha,
            bn_ts=bn_ts,
            bn_mid=bn_mid_arr,
            l0_mode=l0,
        )
        met = compute_grid_metrics(path_h, fill_h, b_hold, summ, AS_MARKOUT_HORIZONS_S)
        met.update(
            {
                "arm": arm,
                "split": "holdout",
                "sep_ok_frac": summ["sep_ok_frac"],
                "n_sep_quote_events": summ["n_sep_quote_events"],
                "n_sep_ok": summ["n_sep_ok"],
                "median_l1_l0_ticks": summ["median_l1_l0_ticks"],
                "p05_l1_l0_ticks": summ["p05_l1_l0_ticks"],
                "placement": summ["placement"],
                "l0_mode": summ["l0_mode"],
            }
        )
        rows.append(met)
        print(f"  [{time.time()-t0r:.1f}s] {_fmt(met)}")

    by_arm = {r["arm"]: r for r in rows}
    gate = evaluate_ob1b_gate(by_arm["G1"], by_arm["G1b"], by_arm["OB1b"])
    print("OB1b GATE:", gate["decision"], "| full_doc:", gate["full_doc_decision"])
    print(" ", gate["reason"])

    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_md = REPO / "research" / "OB1b_RESULTS.md"
    out_json = REPO / "research" / "ob1b_holdout.json"

    def _cell(r: dict) -> list[str]:
        return [
            str(r["arm"]),
            str(r["placement"]),
            f"{r['binance_alpha']}",
            f"{r['markout_adj_pnl_usd']:.4f}",
            f"{r['maker_pnl_usd']:.4f}",
            str(r["n_fills"]),
            f"`{r.get('fills_by_layer')}`",
            f"{r.get('l_ge1_share', 0):.3f}",
            f"{r.get('sep_ok_frac', 0):.4f}",
            f"{r.get('median_l1_l0_ticks')}",
            f"{r.get('inventory_tw_abs'):.6g}",
            f"{r.get('max_abs_net_delta'):.6g}",
            f"{r.get('hard_fuse_rate'):.4f}",
        ]

    header = (
        "| arm | placement | α | markout_adj_pnl | maker_pnl | fills | fills_by_layer | "
        "L≥1 share | sep≥1tick | med L1−L0 ticks | inv_TW | max\\|net\\| | fuse |"
    )
    sep = "|" + "|".join(["---"] * 13) + "|"
    body = "\n".join("| " + " | ".join(_cell(r)) + " |" for r in rows)

    md = "\n".join(
        [
            "# OB1b — join-touch L0 + cum-size notch L1/L2 (sim only)",
            "",
            f"**Run:** {run_utc} (script `research/run_ob1b_placement.py`; no nbconvert).",
            "",
            "**LIVE unchanged** — no systemd / live drop-in / live order changes.",
            "",
            "## Data",
            "",
            f"- {dmeta['source']}",
            f"- Window: `{t0}` → `{t1}` (UTC)",
            f"- books={len(books):,} trades={len(trades):,}; L2+ books={dmeta['n_books_l2plus']:,}; "
            f"holdout frac={AS_HOLDOUT_FRAC}",
            f"- holdout books={len(b_hold):,} trades={len(t_hold):,}",
            f"- Binance: {bn_meta}",
            "",
            "## Freeze",
            "",
            f"- `QUOTE_MODEL=as`, layers={AS_LAYERS}, equity={AS_EQUITY}, "
            f"γ={AS_GAMMA}, κ={AS_KAPPA}, T=7d, size_growth={AS_SIZE_GROWTH}",
            f"- Geometric step={GEOM_LAYER_STEP_BPS} bps (G1/G1b); OB notches "
            f"`{list(NOTCH_MULTIPLES)}×` clip; L0=`join`",
            f"- `FILL_SLACK_MODE={FILL_SLACK_MODE}`; AS fair mid + fee-floor clamp vs `r`",
            "",
            "## Results (holdout)",
            "",
            header,
            sep,
            body,
            "",
            f"**Primary gate (adj PnL vs G1∩G1b AND L1−L0 ≥1 tick on ≥{SEP_GATE_FRAC:.0%} quotes):** "
            f"**{gate['decision']}**",
            "",
            f"- {gate['reason']}",
            f"- Full doc criteria (depth/inv/fuse): **{gate['full_doc_decision']}**",
            "",
            "## Code",
            "",
            "- Helper: `lab/quant/.../deribit_mm/strategy/ladder.py` "
            "(`place_ob_ladder`, `depth_notch_price`)",
            "- Runner: `research/run_ob1b_placement.py`",
            "- Harness reuse: `research/run_layer_step_binance_mid.py` + `sim_fair_mid`",
            "- Artifacts: `research/OB1b_RESULTS.md`, `research/ob1b_holdout.json`",
            "",
            "## Explicit non-goals",
            "",
            "- LIVE `QUOTE_MODEL` / systemd / `MAX_LAYERS`",
            "- HVN / Cartea / toxicity / RV siblings",
            "- Commits unless requested",
            "",
        ]
    )
    out_md.write_text(md)
    payload = {
        "run_utc": run_utc,
        "data": {
            **dmeta,
            "window_start": str(t0),
            "window_end": str(t1),
            "n_books": len(books),
            "n_trades": len(trades),
            "holdout_books": len(b_hold),
            "holdout_trades": len(t_hold),
            "binance": bn_meta,
        },
        "freeze": {
            "layers": AS_LAYERS,
            "equity": AS_EQUITY,
            "gamma": AS_GAMMA,
            "kappa": AS_KAPPA,
            "layer_step_bps_geom": GEOM_LAYER_STEP_BPS,
            "notch_multiples": list(NOTCH_MULTIPLES),
            "l0_mode": "join",
            "fill_slack_mode": FILL_SLACK_MODE,
            "holdout_frac": AS_HOLDOUT_FRAC,
        },
        "arms": rows,
        "gate": gate,
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    print(f"wrote {out_md}")
    print(f"wrote {out_json}")
    return 0 if gate["decision"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
