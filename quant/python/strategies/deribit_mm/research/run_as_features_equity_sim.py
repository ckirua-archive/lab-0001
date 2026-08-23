#!/usr/bin/env python3
"""Holdout AS MM feature arms with equity time series (sim only).

Compares baseline AS vs Binance blend / toxicity / RV widen / Cartea α on the
same Deribit CH tape. Writes JSON + summary PNG + short markdown.

Does **not** touch LIVE systemd / drop-ins / orders. No ClickHouse MCP —
native driver via ``~/.env`` only.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_as_features_equity_sim.py
"""

from __future__ import annotations

import json
import math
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
from deribit_mm.strategy.mo_alpha import (  # noqa: E402
    MoAlphaConfig,
    MoAlphaTracker,
    apply_mo_alpha_reservation,
)
from deribit_mm.strategy.sim_fair_mid import asof_mid, blend_fair_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)
from deribit_mm.strategy.toxicity import ToxicityConfig, ToxicityTracker  # noqa: E402
from deribit_mm.strategy.vol_widen import (  # noqa: E402
    RvWidenConfig,
    RvWidenTracker,
    apply_rv_widen_sigma,
)

import run_layer_step_binance_mid as _LS  # noqa: E402

WINDOW_HOURS = 4.0
HOLDOUT_FRAC = 0.5
AS_LAYERS = _LS.AS_LAYERS
AS_EQUITY = _LS.AS_EQUITY
AS_GAMMA = _LS.AS_GAMMA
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
PATH_OUT = REPO / "research" / "as_strategy_features_equity.json"
PNG_OUT = REPO / "research" / "as_strategy_features_equity_summary.png"
MD_OUT = REPO / "research" / "AS_FEATURES_EQUITY_SIM.md"


def _as_quote_layers_feat(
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
    half_widen_bps: float = 0.0,
    size_mult: float = 1.0,
    mo_skew_reservation: float | None = None,
    no_trade_bid: bool = False,
    no_trade_ask: bool = False,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]:
    params = AS_INVENTORY.ReservationParams(
        gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    if mo_skew_reservation is not None and math.isfinite(mo_skew_reservation):
        r = float(mo_skew_reservation)
    half_bps = float(AS_INVENTORY.optimal_half_spread(sigma, T, fee_floor_bps, params))
    half_bps = float(half_bps) + max(0.0, float(half_widen_bps))
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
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
        else AS_LADDER.build_ladder("buy", r, half_abs, tick, qty0, n_layers, lim_long, cfg)
    )
    asks_raw = (
        []
        if no_trade_ask
        else AS_LADDER.build_ladder("sell", r, half_abs, tick, qty0, n_layers, lim_short, cfg)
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


def run_mm_sim_features(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    equity_btc: float = AS_EQUITY,
    layer_step_bps: float = LAYER_STEP_BPS,
    requote_ms: int = REQUOTE_MS,
    binance_alpha: float = 0.0,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    use_toxicity: bool = False,
    use_rv_widen: bool = False,
    use_mo_alpha: bool = False,
    mo_tracker: MoAlphaTracker | None = None,
    arm: str = "baseline",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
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

    events: list[tuple] = []
    for r in books.itertuples(index=False):
        events.append((int(r.ts_ms), 0, str(r.instrument), float(r.bid), float(r.ask), float(r.mid)))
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
    fills: list[dict] = []
    path: list[dict] = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_bn_used = 0
    n_tox_widen = 0
    n_tox_pause = 0
    n_rv_active = 0
    n_mo_skew = 0
    n_mo_pause = 0
    cum_fills = 0

    tox_cfg = replace(ToxicityConfig.from_env(), enabled=True) if use_toxicity else None
    tox_tr: dict[str, ToxicityTracker] = (
        {n: ToxicityTracker(tox_cfg) for n in names} if tox_cfg else {}
    )
    rv_cfg = replace(RvWidenConfig.from_env(), enabled=True) if use_rv_widen else None
    rv_tr: dict[str, RvWidenTracker] = (
        {n: RvWidenTracker(rv_cfg) for n in names} if rv_cfg else {}
    )
    if mo_tracker is not None:
        mo_tr = mo_tracker
    elif use_mo_alpha:
        mo_tr = MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
    else:
        mo_tr = None

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0
    last_equity_emit = -(10**18)
    last_feat = {"widen_bps": 0.0, "tox_flag": 0, "rv_risk_z": 0.0, "mo_alpha": 0.0}

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0

        if kind == 0:
            _, _, _, bid, ask, mid = ev
            last_mid[name] = mid
            if name in tox_tr:
                tox_tr[name].push_mid(ts_s, mid)
            if name in rv_tr:
                rv_tr[name].push_mid(ts_s, mid)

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

                half_widen = 0.0
                size_mult = 1.0
                no_bid = False
                no_ask = False
                mo_r: float | None = None
                feat_widen = 0.0
                feat_tox = 0
                feat_rz = 0.0
                feat_alpha = 0.0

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

                    if name in rv_tr:
                        rd = rv_tr[name].evaluate(now=ts_s)
                        half_widen += float(rd.widen_half_spread_bps)
                        size_mult *= float(rd.size_mult)
                        sigma = float(apply_rv_widen_sigma(sigma, rd))
                        feat_rz = float(rd.risk_z)
                        feat_widen += float(rd.widen_half_spread_bps)
                        if rd.widen_half_spread_bps > 0 or rd.size_mult < 1.0 - 1e-9:
                            n_rv_active += 1

                    if name in tox_tr:
                        td = tox_tr[name].evaluate(now=ts_s)
                        tw = float(getattr(td, "widen_half_spread_bps", 0.0) or 0.0)
                        half_widen += tw
                        if td.no_trade_bid:
                            no_bid = True
                            n_tox_pause += 1
                            feat_tox = -1
                        if td.no_trade_ask:
                            no_ask = True
                            n_tox_pause += 1
                            feat_tox = 1 if feat_tox == 0 else feat_tox
                        if tw > 0:
                            n_tox_widen += 1
                            feat_widen += tw
                            if feat_tox == 0:
                                feat_tox = 2

                    if mo_tr is not None:
                        md = mo_tr.evaluate(now=ts_s)
                        feat_alpha = float(md.alpha)
                        params = AS_INVENTORY.ReservationParams(
                            gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
                        )
                        q = AS_INVENTORY.combined_inventory_q(
                            pos[name], net, equity_btc, soft
                        )
                        T = float(params.horizon_years())
                        r0 = AS_INVENTORY.reservation_price(fair, q, sigma, T, params)
                        mo_r = float(apply_mo_alpha_reservation(r0, fair, md))
                        if abs(float(md.skew_bps)) > 1e-9:
                            n_mo_skew += 1
                        if md.no_trade_bid:
                            no_bid = True
                            n_mo_pause += 1
                        if md.no_trade_ask:
                            no_ask = True
                            n_mo_pause += 1

                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            no_bid = True
                        if not intent.asks:
                            no_ask = True

                    qb, qa = _as_quote_layers_feat(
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
                        half_widen_bps=half_widen,
                        size_mult=size_mult,
                        mo_skew_reservation=mo_r,
                        no_trade_bid=no_bid,
                        no_trade_ask=no_ask,
                    )
                    q_bids[name], q_asks[name] = qb, qa
                    last_feat = {
                        "widen_bps": feat_widen,
                        "tox_flag": feat_tox,
                        "rv_risk_z": feat_rz,
                        "mo_alpha": feat_alpha,
                    }

            net = net_delta()
            eq = mark_equity()
            if ts - last_equity_emit >= EQUITY_STRIDE_MS or not path:
                last_equity_emit = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": eq,
                        "portfolio_net_delta": net,
                        "n_fills": cum_fills,
                        "widen_bps": last_feat["widen_bps"],
                        "tox_flag": last_feat["tox_flag"],
                        "rv_risk_z": last_feat["rv_risk_z"],
                        "mo_alpha": last_feat["mo_alpha"],
                        "mode": last_mode,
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
                "portfolio_net_delta": net_delta(),
                "n_fills": cum_fills,
                "widen_bps": last_feat["widen_bps"],
                "tox_flag": last_feat["tox_flag"],
                "rv_risk_z": last_feat["rv_risk_z"],
                "mo_alpha": last_feat["mo_alpha"],
                "mode": last_mode,
            }
        )

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills)
    summary = {
        "status": "ok",
        "arm": arm,
        "quote_model": "as",
        "max_layers": AS_LAYERS,
        "equity_btc": float(equity_btc),
        "layer_step_bps": float(layer_step_bps),
        "binance_alpha": float(binance_alpha),
        "use_toxicity": use_toxicity,
        "use_rv_widen": use_rv_widen,
        "use_mo_alpha": use_mo_alpha,
        "n_bn_fair_lookups": n_bn_used,
        "n_tox_widen": n_tox_widen,
        "n_tox_pause": n_tox_pause,
        "n_rv_active": n_rv_active,
        "n_mo_skew": n_mo_skew,
        "n_mo_pause": n_mo_pause,
        "soft_band": soft,
        "hard_band": hard,
        "n_names": n_inst,
        "n_fills": len(fills),
        "final_net_delta": net_delta(),
        "final_pnl_usd": mark_equity(),
        "n_quote_attempts": n_quote_attempts,
        "n_hard_fuse": n_hard_fuse,
        "hard_fuse_rate": (n_hard_fuse / n_quote_attempts) if n_quote_attempts else 0.0,
    }
    return path_df, fill_df, summary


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
                "net_delta": float(r.portfolio_net_delta),
                "n_fills": int(r.n_fills),
                "widen_bps": float(getattr(r, "widen_bps", 0.0) or 0.0),
                "tox_flag": int(getattr(r, "tox_flag", 0) or 0),
                "rv_risk_z": float(getattr(r, "rv_risk_z", 0.0) or 0.0),
                "mo_alpha": float(getattr(r, "mo_alpha", 0.0) or 0.0),
            }
        )
    return out


def run_arm(
    name: str,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    binance_alpha: float = 0.0,
    bn_ts=None,
    bn_mid=None,
    use_toxicity: bool = False,
    use_rv_widen: bool = False,
    use_mo_alpha: bool = False,
    mo_tracker: MoAlphaTracker | None = None,
) -> dict:
    t0 = time.time()
    path, fills, summ = run_mm_sim_features(
        books,
        trades,
        equity_btc=AS_EQUITY,
        layer_step_bps=LAYER_STEP_BPS,
        binance_alpha=binance_alpha,
        bn_ts=bn_ts,
        bn_mid=bn_mid,
        use_toxicity=use_toxicity,
        use_rv_widen=use_rv_widen,
        use_mo_alpha=use_mo_alpha,
        mo_tracker=mo_tracker,
        arm=name,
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
    print(
        f"  [{met['runtime_s']:.1f}s] {name}: equity={met['final_equity_usd']:.4f} "
        f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={met.get('n_fills')} maxDD={met['max_drawdown_usd']:.4f} "
        f"pts={len(met['equity_curve'])}"
    )
    return met


def plot_summary(arms: list[dict], out_png: Path, meta: dict) -> None:
    colors = {
        "baseline": "#1f4e79",
        "binance_blend_0.5": "#3d7ab5",
        "toxicity": "#c45c26",
        "rv_widen": "#6aa84f",
        "cartea_alpha": "#8e44ad",
        "combo_tox_rv": "#b45f06",
    }
    fig = plt.figure(figsize=(12.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.0, 1.0])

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
    ax0.set_title("Equity / cumulative mark-to-mid PnL (holdout, real time series)")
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
        ax1.plot(xs, ys, lw=1.4, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax1.set_title("Cumulative fills")
    ax1.set_xlabel("hours")
    ax1.set_ylabel("count")
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["net_delta"] for p in curve]
        ax2.plot(xs, ys, lw=1.2, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax2.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax2.set_title("Net portfolio delta (BTC)")
    ax2.set_xlabel("hours")
    ax2.set_ylabel("BTC")
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 0])
    for key in ("rv_widen", "combo_tox_rv", "toxicity"):
        a = next((x for x in arms if x["arm"] == key), None)
        if not a:
            continue
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["widen_bps"] for p in curve]
        ax3.plot(xs, ys, lw=1.2, color=colors.get(key, "#333"), label=f"{key} widen")
    ax3.set_title("Optional overlay: widen_bps")
    ax3.set_xlabel("hours")
    ax3.set_ylabel("bps")
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.25)

    ax4 = fig.add_subplot(gs[2, 1])
    labels = [a["arm"] for a in arms]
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

    fig.suptitle(
        f"AS feature arms equity sim | {meta.get('window', '')} | LIVE untouched",
        fontsize=11,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(arms: list[dict], meta: dict, out_md: Path) -> None:
    lines = [
        "# AS strategy features — equity time-series sim",
        "",
        f"**Run:** {meta.get('run_utc')} (script `research/run_as_features_equity_sim.py`).",
        "",
        "**LIVE unchanged** — no systemd / live drop-in / live order changes. "
        "No ClickHouse MCP (native `~/.env` client).",
        "",
        "## Data",
        "",
        f"- {meta.get('source')}",
        f"- Full window: `{meta.get('t0')}` → `{meta.get('t1')}` ({meta.get('window_hours')}h)",
        f"- Holdout frac={HOLDOUT_FRAC}; holdout books={meta.get('holdout_books'):,} "
        f"trades={meta.get('holdout_trades'):,}",
        f"- Binance: {meta.get('binance')}",
        "",
        "## Freeze",
        "",
        f"- `QUOTE_MODEL=as`, layers={AS_LAYERS}, step={LAYER_STEP_BPS}, "
        f"equity={AS_EQUITY}, γ={AS_GAMMA}, κ={AS_KAPPA}, T=7d, fee_floor slack",
        "- Equity curve = mark-to-mid cash + Σ pos × mid, sampled every "
        f"{EQUITY_STRIDE_MS} ms (true time series, not endpoint bars).",
        "",
        "## Arms (holdout)",
        "",
        "| arm | final equity | max DD | markout-adj | fills | inv_TW | max\\|net\\| | fuse | notes |",
        "|-----|--------------|--------|-------------|-------|--------|-----------|------|-------|",
    ]
    for a in arms:
        notes = []
        if a.get("binance_alpha"):
            notes.append(f"α={a['binance_alpha']}")
        if a.get("use_toxicity"):
            notes.append(f"tox_w={a.get('n_tox_widen', 0)}/p={a.get('n_tox_pause', 0)}")
        if a.get("use_rv_widen"):
            notes.append(f"rv={a.get('n_rv_active', 0)}")
        if a.get("use_mo_alpha"):
            notes.append(f"mo_s={a.get('n_mo_skew', 0)}/p={a.get('n_mo_pause', 0)}")
        lines.append(
            f"| `{a['arm']}` | {a.get('final_equity_usd', float('nan')):.4f} | "
            f"{a.get('max_drawdown_usd', float('nan')):.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
            f"{a.get('n_fills')} | {a.get('inventory_tw_abs', float('nan')):.6g} | "
            f"{a.get('max_abs_net_delta', float('nan')):.6g} | "
            f"{a.get('hard_fuse_rate', 0.0):.4f} | {', '.join(notes) or '—'} |"
        )
    best = max(arms, key=lambda r: float(r.get("markout_adj_pnl_usd", float("-inf"))))
    lines += [
        "",
        f"**Best markout-adj on this window:** `{best['arm']}` "
        f"({best.get('markout_adj_pnl_usd'):.4f}).",
        "",
        "## Artifacts",
        "",
        f"- JSON (curves + table): `{PATH_OUT.relative_to(REPO)}`",
        f"- Summary PNG: `{PNG_OUT.relative_to(REPO)}`",
        f"- Notebook (load + plot): `notebooks/as_strategy_features_equity.ipynb`",
        "",
        "## Equity curves are real time series",
        "",
        "Yes — each arm stores a downsampled `equity_curve` of "
        "`(ts_ms, equity_usd, n_fills, net_delta, …)` over the holdout clock. "
        "Prior notebooks mostly showed endpoint bars / feature paths; this run "
        "adds the missing cumulative equity path.",
        "",
    ]
    out_md.write_text("\n".join(lines) + "\n")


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
    print("=== AS features equity sim (LIVE untouched) ===")
    print(f"window_hours={WINDOW_HOURS}")
    books, trades, dmeta = _LS.load_deribit(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"window {t0} → {t1} load={dmeta['load_s']:.1f}s"
    )
    _, _, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64) if len(bn_df) else None
    bn_mid = bn_df["mid"].to_numpy(dtype=float) if len(bn_df) else None
    bn_ok = bn_meta.get("status") == "ok"

    arms_spec = [
        {"name": "baseline"},
        {"name": "binance_blend_0.5", "binance_alpha": 0.5},
        {"name": "toxicity", "use_toxicity": True},
        {"name": "rv_widen", "use_rv_widen": True},
        {"name": "cartea_alpha", "use_mo_alpha": True},
        {"name": "combo_tox_rv", "use_toxicity": True, "use_rv_widen": True},
    ]

    results: list[dict] = []
    for spec in arms_spec:
        name = spec["name"]
        alpha = float(spec.get("binance_alpha", 0.0))
        if alpha > 0 and not bn_ok:
            print(f"  SKIP {name}: binance unavailable ({bn_meta.get('blocker')})")
            continue
        results.append(
            run_arm(
                name,
                b_hold,
                t_hold,
                binance_alpha=alpha,
                bn_ts=bn_ts if alpha > 0 else None,
                bn_mid=bn_mid if alpha > 0 else None,
                use_toxicity=bool(spec.get("use_toxicity")),
                use_rv_widen=bool(spec.get("use_rv_widen")),
                use_mo_alpha=bool(spec.get("use_mo_alpha")),
            )
        )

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
        "binance": bn_meta,
        "freeze": {
            "quote_model": "as",
            "layers": AS_LAYERS,
            "layer_step_bps": LAYER_STEP_BPS,
            "equity_btc": AS_EQUITY,
            "gamma": AS_GAMMA,
            "kappa": AS_KAPPA,
            "fill_slack_mode": FILL_SLACK_MODE,
        },
        "live_unchanged": True,
        "equity_curves_are_time_series": True,
    }

    slim_arms = [_json_safe(a) for a in results]
    payload = {"meta": meta, "arms": slim_arms}
    PATH_OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {PATH_OUT}")

    plot_summary(slim_arms, PNG_OUT, meta)
    print(f"wrote {PNG_OUT}")
    write_md(slim_arms, meta, MD_OUT)
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
