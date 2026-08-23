#!/usr/bin/env python3
"""Holdout equity sim for ranked MM Papers steals (sim only).

Arms: baseline AS, cartea_fixed, tox, rho_side_filter, volume_clock_cartea,
volume_clock_tox, inventory_withdraw, tox_ofi.

Does **not** touch LIVE systemd / drop-ins / overnight paper soaks.
No ClickHouse MCP — native ``~/.env`` driver only.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_mm_papers_steals_sim.py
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
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)
from deribit_mm.strategy.toxicity import ToxicityConfig, ToxicityTracker  # noqa: E402
from deribit_mm.strategy.book_imbalance import (  # noqa: E402
    RhoFilterConfig,
    evaluate_rho,
)
from deribit_mm.strategy.volume_clock import (  # noqa: E402
    VolumeClock,
    VolumeClockConfig,
)
from deribit_mm.strategy.inventory_withdraw import (  # noqa: E402
    InventoryWithdrawConfig,
    evaluate_inventory_withdraw,
)
from deribit_mm.strategy.ofi_features import (  # noqa: E402
    OfiConfig,
    OfiTracker,
    ofi_contribution,
)

import run_as_features_equity_sim as _AS  # noqa: E402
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
VC_WINDOW_VOL = 0.5  # BTC
OFI_PAUSE_ABS = 0.12

PATH_OUT = REPO / "research" / "mm_papers_steals_summary.json"
PNG_OUT = REPO / "research" / "mm_papers_steals_summary.png"
MD_OUT = REPO / "research" / "MM_PAPERS_STEALS_SIM.md"


def parse_bbo_sizes(bids_json: str, asks_json: str):
    try:
        bids = json.loads(bids_json)
        asks = json.loads(asks_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not bids or not asks:
        return None
    try:
        bid = float(bids[0]["price"])
        ask = float(asks[0]["price"])
        bid_sz = float(bids[0].get("size", bids[0].get("amount", 0.0)))
        ask_sz = float(asks[0].get("size", asks[0].get("amount", 0.0)))
    except (KeyError, TypeError, ValueError):
        return None
    if bid <= 0 or ask <= 0:
        return None
    return bid, ask, max(0.0, bid_sz), max(0.0, ask_sz)


def load_deribit_with_sizes(window_hours: float):
    """Like ``_LS.load_deribit`` but keeps best-level sizes for rho / OFI."""
    client = _LS._ch_client("deribit_btc")
    keys = [k for k, _ in _LS.INSTRUMENTS]
    key_to_name = dict(_LS.INSTRUMENTS)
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
    n_sized = 0
    for ikey, ts, bj, aj in book_rows:
        name = key_to_name.get(str(ikey))
        if not name:
            continue
        parsed = parse_bbo_sizes(bj, aj)
        if parsed is None:
            continue
        bid, ask, bid_sz, ask_sz = parsed
        if bid_sz > 0 or ask_sz > 0:
            n_sized += 1
        books.append(
            {
                "ts_ms": int(ts),
                "instrument": name,
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
                "bid_size": bid_sz,
                "ask_size": ask_sz,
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
        "source": (
            f"ClickHouse deribit_btc ({len(_LS.INSTRUMENTS)} names, "
            f"last {window_hours:g}h, BBO sizes)"
        ),
        "n_books_with_size": n_sized,
        "n_books": len(books),
        "size_coverage": (n_sized / len(books)) if books else 0.0,
    }
    return pd.DataFrame(books), pd.DataFrame(trades), meta


def _as_quote_layers_feat(**kwargs):
    return _AS._as_quote_layers_feat(**kwargs)


def run_mm_steals_sim(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    equity_btc: float = AS_EQUITY,
    layer_step_bps: float = LAYER_STEP_BPS,
    requote_ms: int = REQUOTE_MS,
    use_toxicity: bool = False,
    use_mo_alpha: bool = False,
    use_rho: bool = False,
    use_volume_clock: bool = False,
    use_inventory_withdraw: bool = False,
    use_ofi: bool = False,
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
    has_sizes = "bid_size" in books.columns and "ask_size" in books.columns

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
        bid_sz = float(getattr(r, "bid_size", 0.0) or 0.0) if has_sizes else 0.0
        ask_sz = float(getattr(r, "ask_size", 0.0) or 0.0) if has_sizes else 0.0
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
    q_bids: dict[str, list] = {n: [] for n in names}
    q_asks: dict[str, list] = {n: [] for n in names}
    last_mid = {n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names}
    last_reason = {n: "" for n in names}
    last_mode = "ok"
    fills: list[dict] = []
    path: list[dict] = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_tox_widen = 0
    n_tox_pause = 0
    n_mo_skew = 0
    n_mo_pause = 0
    n_rho_pause = 0
    n_inv_withdraw = 0
    n_ofi_pause = 0
    n_vc_updates = 0
    cum_fills = 0

    tox_cfg = replace(ToxicityConfig.from_env(), enabled=True) if use_toxicity else None
    tox_tr: dict[str, ToxicityTracker] = (
        {n: ToxicityTracker(tox_cfg) for n in names} if tox_cfg else {}
    )
    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if use_mo_alpha
        else None
    )
    rho_cfg = replace(RhoFilterConfig.from_env(), enabled=True) if use_rho else None
    vc_cfg = (
        replace(VolumeClockConfig.from_env(), enabled=True, window_vol=VC_WINDOW_VOL)
        if use_volume_clock
        else None
    )
    vc: dict[str, VolumeClock] = (
        {n: VolumeClock(vc_cfg) for n in names} if vc_cfg else {}
    )
    # Volume-clock Cartea: buffer MO counts until window_vol of tape.
    vc_buy = {n: 0 for n in names}
    vc_sell = {n: 0 for n in names}
    vc_vol_acc = {n: 0.0 for n in names}

    inv_cfg = (
        replace(InventoryWithdrawConfig.from_env(), enabled=True)
        if use_inventory_withdraw
        else None
    )
    ofi_cfg = replace(OfiConfig.from_env(), enabled=True) if use_ofi else None
    ofi_tr: dict[str, OfiTracker] = (
        {n: OfiTracker(ofi_cfg) for n in names} if ofi_cfg else {}
    )

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )
    last_equity_emit = -(10**18)
    last_feat = {"widen_bps": 0.0, "rho": 0.0, "ofi": 0.0, "q_frac": 0.0}

    def net_delta() -> float:
        return float(sum(pos.values()))

    def inventory_mtm() -> float:
        return sum(pos[n] * last_mid[n] for n in names)

    def mark_equity() -> float:
        """Account equity balance = cash + inventory mark-to-mid."""
        return cash + inventory_mtm()

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0

        if kind == 0:
            _, _, _, bid, ask, mid, bid_sz, ask_sz = ev
            last_mid[name] = mid
            if name in tox_tr:
                tox_tr[name].push_mid(ts_s, mid)
            if name in ofi_tr:
                ofi_tr[name].push_bbo(ts_s, bid, bid_sz, ask, ask_sz)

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
                mo_r = None
                feat_widen = 0.0
                feat_rho = 0.0
                feat_ofi = 0.0
                feat_qf = 0.0

                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                else:
                    sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                    lim_l = max(0.0, equity_btc / n_inst - max(0.0, pos[name]))
                    lim_s = max(0.0, equity_btc / n_inst + min(0.0, pos[name]))
                    fair = mid

                    if name in tox_tr:
                        # Volume-clock: remap tox wall window to equal-volume span.
                        if name in vc and vc_cfg is not None and vc_cfg.enabled:
                            span = vc[name].wall_window_s_proxy(ts_s)
                            tox_tr[name].config = replace(
                                tox_tr[name].config, window_s=max(0.05, min(30.0, span))
                            )
                            n_vc_updates += 1
                        td = tox_tr[name].evaluate(now=ts_s)
                        tw = float(getattr(td, "widen_half_spread_bps", 0.0) or 0.0)
                        half_widen += tw
                        if td.no_trade_bid:
                            no_bid = True
                            n_tox_pause += 1
                        if td.no_trade_ask:
                            no_ask = True
                            n_tox_pause += 1
                        if tw > 0:
                            n_tox_widen += 1
                            feat_widen += tw

                    if name in ofi_tr and ofi_cfg is not None:
                        ofi_raw = ofi_tr[name].ofi_window(now=ts_s)
                        ofi_c = ofi_contribution(ofi_raw, ofi_cfg)
                        feat_ofi = float(ofi_c)
                        # Fold OFI into side gate (feature steal, no DL).
                        if ofi_c >= OFI_PAUSE_ABS:
                            if not no_ask:
                                n_ofi_pause += 1
                            no_ask = True
                            half_widen = max(half_widen, 1.0)
                            feat_widen += 1.0
                        elif ofi_c <= -OFI_PAUSE_ABS:
                            if not no_bid:
                                n_ofi_pause += 1
                            no_bid = True
                            half_widen = max(half_widen, 1.0)
                            feat_widen += 1.0

                    if rho_cfg is not None:
                        rd = evaluate_rho(bid_sz, ask_sz, config=rho_cfg)
                        feat_rho = float(rd.rho)
                        if rd.no_trade_bid:
                            no_bid = True
                            n_rho_pause += 1
                        if rd.no_trade_ask:
                            no_ask = True
                            n_rho_pause += 1
                        half_widen += float(rd.widen_half_spread_bps)
                        feat_widen += float(rd.widen_half_spread_bps)

                    if inv_cfg is not None:
                        idec = evaluate_inventory_withdraw(net, soft, config=inv_cfg)
                        feat_qf = float(idec.q_frac)
                        if idec.no_trade_bid:
                            no_bid = True
                            n_inv_withdraw += 1
                        if idec.no_trade_ask:
                            no_ask = True
                            n_inv_withdraw += 1
                        size_mult *= float(idec.size_mult)

                    if mo_tr is not None:
                        md = mo_tr.evaluate(now=ts_s)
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
                        "rho": feat_rho,
                        "ofi": feat_ofi,
                        "q_frac": feat_qf,
                    }

            net = net_delta()
            inv = inventory_mtm()
            eq = cash + inv
            if ts - last_equity_emit >= EQUITY_STRIDE_MS or not path:
                last_equity_emit = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": eq,
                        "cash_usd": float(cash),
                        "inventory_mtm_usd": float(inv),
                        "portfolio_net_delta": net,
                        "n_fills": cum_fills,
                        "widen_bps": last_feat["widen_bps"],
                        "rho": last_feat["rho"],
                        "ofi": last_feat["ofi"],
                        "q_frac": last_feat["q_frac"],
                        "mode": last_mode,
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            # size in CH trades is USD notional for Deribit futures typically;
            # convert to BTC for volume clock using mid.
            mid_ref = last_mid.get(name, px)
            size_btc = (float(sz) / mid_ref) if mid_ref > 0 else 0.0

            if name in tox_tr:
                tox_tr[name].push_trade(ts_s, px, float(sz), side)
            if name in vc and vc_cfg is not None:
                vc[name].push_trade(ts_s, size_btc)
                if mo_tr is not None and use_volume_clock:
                    # Batch MO into equal-volume bars before Cartea update.
                    vc_vol_acc[name] += size_btc
                    if side == "buy":
                        vc_buy[name] += 1
                    else:
                        vc_sell[name] += 1
                    if vc_vol_acc[name] >= float(vc_cfg.window_vol):
                        for _ in range(vc_buy[name]):
                            mo_tr.push_aggressor(ts_s, side="buy")
                        for _ in range(vc_sell[name]):
                            mo_tr.push_aggressor(ts_s, side="sell")
                        n_vc_updates += 1
                        vc_buy[name] = 0
                        vc_sell[name] = 0
                        vc_vol_acc[name] = 0.0
                elif mo_tr is not None:
                    mo_tr.push_aggressor(ts_s, side=side)
            elif mo_tr is not None:
                mo_tr.push_aggressor(ts_s, side=side)

            net_before = net_delta()
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks = []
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
                new_bids = []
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
                "rho": last_feat["rho"],
                "ofi": last_feat["ofi"],
                "q_frac": last_feat["q_frac"],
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
        "use_toxicity": use_toxicity,
        "use_mo_alpha": use_mo_alpha,
        "use_rho": use_rho,
        "use_volume_clock": use_volume_clock,
        "use_inventory_withdraw": use_inventory_withdraw,
        "use_ofi": use_ofi,
        "has_book_sizes": bool(has_sizes),
        "n_tox_widen": n_tox_widen,
        "n_tox_pause": n_tox_pause,
        "n_mo_skew": n_mo_skew,
        "n_mo_pause": n_mo_pause,
        "n_rho_pause": n_rho_pause,
        "n_inv_withdraw": n_inv_withdraw,
        "n_ofi_pause": n_ofi_pause,
        "n_vc_updates": n_vc_updates,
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
                "cash_usd": float(getattr(r, "cash_usd", 0.0) or 0.0),
                "inventory_mtm_usd": float(getattr(r, "inventory_mtm_usd", 0.0) or 0.0),
                "net_delta": float(r.portfolio_net_delta),
                "n_fills": int(r.n_fills),
                "widen_bps": float(getattr(r, "widen_bps", 0.0) or 0.0),
                "rho": float(getattr(r, "rho", 0.0) or 0.0),
                "ofi": float(getattr(r, "ofi", 0.0) or 0.0),
                "q_frac": float(getattr(r, "q_frac", 0.0) or 0.0),
            }
        )
    return out


def run_arm(name: str, books: pd.DataFrame, trades: pd.DataFrame, **flags) -> dict:
    t0 = time.time()
    path, fills, summ = run_mm_steals_sim(
        books, trades, equity_btc=AS_EQUITY, layer_step_bps=LAYER_STEP_BPS, arm=name, **flags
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
        f"fills={met.get('n_fills')} maxDD={met['max_drawdown_usd']:.4f}"
    )
    return met


def verdict_for(arm: dict, baseline: dict, refs: dict) -> str:
    """Evidence-based PASS / FAIL / CONDITIONAL / SKIP / REFERENCE."""
    name = arm["arm"]
    if name == "baseline":
        return "REFERENCE"
    if name == "cartea_fixed":
        return "REFERENCE"
    if arm.get("status") == "conditional":
        return "CONDITIONAL"
    if arm.get("status") == "skipped":
        return "SKIP"

    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    base_adj = float(baseline.get("markout_adj_pnl_usd", float("nan")))
    fills = float(arm.get("n_fills", 0))
    base_fills = float(baseline.get("n_fills", 1))
    inv = float(arm.get("inventory_tw_abs", float("nan")))
    base_inv = float(baseline.get("inventory_tw_abs", float("nan")))

    if not math.isfinite(adj) or not math.isfinite(base_adj):
        return "CONDITIONAL"

    fills_ok = fills >= 0.70 * base_fills
    inv_ok = (not math.isfinite(inv)) or (not math.isfinite(base_inv)) or (inv <= 1.2 * base_inv)
    beats_base = adj > base_adj

    # Steal-specific gates from AR_MM_PAPERS_STEAL.md
    if name == "rho_side_filter":
        if beats_base and fills_ok and inv_ok:
            return "PASS"
        return "FAIL"
    if name in ("volume_clock_tox", "volume_clock_cartea"):
        # Beat chrono twin (tox / cartea) on markout-adj OR adverse-fill rate proxy.
        twin = refs.get("tox" if "tox" in name else "cartea_fixed")
        if twin is None:
            return "CONDITIONAL"
        twin_adj = float(twin.get("markout_adj_pnl_usd", float("nan")))
        if math.isfinite(twin_adj) and adj > twin_adj and fills_ok:
            return "PASS"
        return "FAIL"
    if name == "inventory_withdraw":
        # max|net| down and markout-adj >= discrete/baseline; fuse not up.
        max_net = float(arm.get("max_abs_net_delta", float("nan")))
        base_net = float(baseline.get("max_abs_net_delta", float("nan")))
        fuse = float(arm.get("hard_fuse_rate", 0.0))
        base_fuse = float(baseline.get("hard_fuse_rate", 0.0))
        net_ok = math.isfinite(max_net) and math.isfinite(base_net) and max_net <= base_net
        fuse_ok = fuse <= base_fuse + 1e-9
        if beats_base and net_ok and fuse_ok and fills_ok:
            return "PASS"
        return "FAIL"
    if name == "tox_ofi":
        twin = refs.get("tox")
        if twin is None:
            return "CONDITIONAL"
        twin_adj = float(twin.get("markout_adj_pnl_usd", float("nan")))
        if math.isfinite(twin_adj) and adj > twin_adj and fills_ok:
            return "PASS"
        return "FAIL"
    if name == "tox":
        if beats_base and fills_ok:
            return "PASS"
        return "FAIL"
    return "CONDITIONAL"


def plot_summary(arms: list[dict], out_png: Path, meta: dict) -> None:
    colors = {
        "baseline": "#1f4e79",
        "cartea_fixed": "#8e44ad",
        "tox": "#c45c26",
        "rho_side_filter": "#2e7d32",
        "volume_clock_cartea": "#6a1b9a",
        "volume_clock_tox": "#ef6c00",
        "inventory_withdraw": "#00838f",
        "tox_ofi": "#ad1457",
    }
    fig = plt.figure(figsize=(13.0, 10.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.55, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    for a in arms:
        if a.get("status") in ("skipped", "conditional") and not a.get("equity_curve"):
            continue
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["equity_usd"] for p in curve]
        ax0.plot(
            xs,
            ys,
            lw=1.9,
            color=colors.get(a["arm"], "#333"),
            label=a["arm"],
        )
    ax0.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax0.set_title(
        "Equity balance (cash + inventory MTM) — real MarketMakerEngine + CH tape"
    )
    ax0.set_xlabel("hours from holdout start")
    ax0.set_ylabel("equity balance USD")
    ax0.legend(loc="best", fontsize=7, ncol=4)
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
    labels, finals, adjs = [], [], []
    for a in arms:
        if a.get("status") in ("skipped",) and a.get("final_equity_usd") is None:
            continue
        labels.append(a["arm"])
        finals.append(float(a.get("final_equity_usd", 0.0) or 0.0))
        adjs.append(float(a.get("markout_adj_pnl_usd", 0.0) or 0.0))
    x = np.arange(len(labels))
    w = 0.38
    ax3.bar(x - w / 2, finals, width=w, color="#1f4e79", label="final equity balance")
    ax3.bar(x + w / 2, adjs, width=w, color="#8fb4d9", label="markout-adj")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=28, ha="right", fontsize=7)
    ax3.set_title("Final equity balance vs markout-adj")
    ax3.legend(fontsize=7)
    ax3.grid(True, axis="y", alpha=0.25)

    ax4 = fig.add_subplot(gs[2, 1])
    # Balance decomposition for PASS / REFERENCE arms (cash vs inventory MTM).
    highlight = [
        a
        for a in arms
        if a.get("verdict") in ("PASS", "REFERENCE") and a.get("equity_curve")
    ]
    if not highlight:
        highlight = [a for a in arms if a.get("equity_curve")][:2]
    for a in highlight:
        curve = a.get("equity_curve") or []
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        c = colors.get(a["arm"], "#333")
        ax4.plot(
            xs,
            [p.get("cash_usd", 0.0) for p in curve],
            lw=1.2,
            ls="--",
            color=c,
            label=f"{a['arm']} cash",
        )
        ax4.plot(
            xs,
            [p.get("inventory_mtm_usd", 0.0) for p in curve],
            lw=1.2,
            ls=":",
            color=c,
            label=f"{a['arm']} inv MTM",
        )
    ax4.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax4.set_title("Balance split (PASS/REFERENCE): cash vs inv MTM")
    ax4.set_xlabel("hours")
    ax4.set_ylabel("USD")
    ax4.legend(loc="best", fontsize=6, ncol=2)
    ax4.grid(True, alpha=0.25)

    fig.suptitle(
        f"MM Papers steals — real engine equity balance | {meta.get('window', '')} | "
        f"LIVE untouched | synthetic={meta.get('synthetic', False)}",
        fontsize=11,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(arms: list[dict], meta: dict, skips: list[dict], out_md: Path) -> None:
    lines = [
        "# MM Papers steals — equity time-series sim",
        "",
        f"**Run:** {meta.get('run_utc')} (script `research/run_mm_papers_steals_sim.py`).",
        "",
        "**LIVE unchanged** — no systemd / live drop-in / overnight paper soak changes. "
        "No ClickHouse MCP (native `~/.env` client).",
        "",
        "## Data",
        "",
        f"- {meta.get('source')}",
        f"- Full window: `{meta.get('t0')}` → `{meta.get('t1')}` ({meta.get('window_hours')}h)",
        f"- Holdout frac={HOLDOUT_FRAC}; holdout books={meta.get('holdout_books'):,} "
        f"trades={meta.get('holdout_trades'):,}",
        f"- BBO size coverage: {meta.get('size_coverage', 0):.1%} "
        f"({meta.get('n_books_with_size')}/{meta.get('n_books')} books)",
        "",
        "## Freeze",
        "",
        f"- `QUOTE_MODEL=as`, layers={AS_LAYERS}, step={LAYER_STEP_BPS}, "
        f"equity={AS_EQUITY}, γ={AS_GAMMA}, κ={AS_KAPPA}, T=7d, fee_floor slack",
        f"- Volume-clock window_vol={VC_WINDOW_VOL} BTC; OFI pause |contrib|>={OFI_PAUSE_ABS}",
        "- **Equity balance curve** = cash + Σ pos × mid (mark-to-mid), sampled every "
        f"{EQUITY_STRIDE_MS} ms — same definition as `as_strategy_features_equity`.",
        "",
        "## Path honesty (not synthetic)",
        "",
        "- **Engine:** `MarketMakerEngine` + AS `inventory`/`ladder` quote layers + "
        "`sim_fills.aggressor_hits_quote` (fee-floor slack) on ClickHouse books/trades.",
        "- **Not toy smoke:** fills, inventory, fuse, and equity balance are path "
        "integrals on the holdout tape (same family as discrete_hedge / AS features).",
        "- **Arms that need BBO sizes** (ρ, OFI): run only when size coverage ≥50%; "
        "otherwise marked **CONDITIONAL** with blocker (no fake sizes).",
        "- Notebook §8 module unit-checks are **import smoke only** — they are not "
        "the strategy PnL path and do not replace this sim.",
        "",
        "## Arms (holdout)",
        "",
        "| arm | final equity | max DD | markout-adj | fills | inv_TW | max\\|net\\| | fuse | verdict | notes |",
        "|-----|--------------|--------|-------------|-------|--------|-----------|------|---------|-------|",
    ]
    for a in arms:
        notes = []
        if a.get("use_toxicity"):
            notes.append(f"tox_w={a.get('n_tox_widen', 0)}/p={a.get('n_tox_pause', 0)}")
        if a.get("use_mo_alpha"):
            notes.append(f"mo_s={a.get('n_mo_skew', 0)}/p={a.get('n_mo_pause', 0)}")
        if a.get("use_rho"):
            notes.append(f"rho_p={a.get('n_rho_pause', 0)}")
        if a.get("use_volume_clock"):
            notes.append(f"vc={a.get('n_vc_updates', 0)}")
        if a.get("use_inventory_withdraw"):
            notes.append(f"inv_w={a.get('n_inv_withdraw', 0)}")
        if a.get("use_ofi"):
            notes.append(f"ofi_p={a.get('n_ofi_pause', 0)}")
        if a.get("blocker"):
            notes.append(f"blocker={a['blocker']}")
        lines.append(
            f"| `{a['arm']}` | {float(a.get('final_equity_usd', float('nan'))):.4f} | "
            f"{float(a.get('max_drawdown_usd', float('nan'))):.4f} | "
            f"{float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | "
            f"{a.get('n_fills')} | {float(a.get('inventory_tw_abs', float('nan'))):.6g} | "
            f"{float(a.get('max_abs_net_delta', float('nan'))):.6g} | "
            f"{float(a.get('hard_fuse_rate', 0.0)):.4f} | **{a.get('verdict','?')}** | "
            f"{', '.join(notes) or '—'} |"
        )

    lines += ["", "## Skipped / deferred (4–5)", ""]
    for s in skips:
        lines.append(f"- **{s['name']}**: {s['reason']}")

    passed = [a["arm"] for a in arms if a.get("verdict") == "PASS"]
    lines += [
        "",
        "## Promote candidates (paper unit tomorrow)",
        "",
    ]
    if passed:
        for p in passed:
            lines.append(f"- `{p}` — cleared holdout gate vs baseline / chrono twin.")
    else:
        lines.append("- None cleared PASS on this window. Keep modules default OFF.")

    lines += [
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.relative_to(REPO)}`",
        f"- PNG: `{PNG_OUT.relative_to(REPO)}`",
        f"- Notebook: `notebooks/mm_papers_steals_equity.ipynb`",
        "",
        "## Code hooks (default OFF)",
        "",
        "| steal | module | env master |",
        "|-------|--------|------------|",
        "| ρ side-filter | `strategy/book_imbalance.py` | `DERIBIT_MM_RHO_FILTER` |",
        "| volume clock | `strategy/volume_clock.py` | `DERIBIT_MM_VOLUME_CLOCK` |",
        "| inventory withdraw | `strategy/inventory_withdraw.py` | `DERIBIT_MM_INVENTORY_WITHDRAW` |",
        "| OFI features | `strategy/ofi_features.py` | `DERIBIT_MM_OFI` |",
        "",
        "Not wired into LIVE runner / overnight paper units.",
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
    print("=== MM Papers steals equity sim (LIVE untouched) ===")
    print(f"window_hours={WINDOW_HOURS}")
    books, trades, dmeta = load_deribit_with_sizes(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"size_cov={dmeta['size_coverage']:.1%} window {t0} → {t1} "
        f"load={dmeta['load_s']:.1f}s"
    )
    _, _, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    ofi_ok = float(dmeta.get("size_coverage", 0.0)) >= 0.5
    rho_ok = ofi_ok

    arms_spec = [
        {"name": "baseline"},
        {"name": "cartea_fixed", "use_mo_alpha": True},
        {"name": "tox", "use_toxicity": True},
        {"name": "rho_side_filter", "use_rho": True, "needs_sizes": True},
        {
            "name": "volume_clock_cartea",
            "use_mo_alpha": True,
            "use_volume_clock": True,
        },
        {
            "name": "volume_clock_tox",
            "use_toxicity": True,
            "use_volume_clock": True,
        },
        {"name": "inventory_withdraw", "use_inventory_withdraw": True},
        {
            "name": "tox_ofi",
            "use_toxicity": True,
            "use_ofi": True,
            "needs_sizes": True,
        },
    ]

    results: list[dict] = []
    for spec in arms_spec:
        name = spec["name"]
        needs_sizes = bool(spec.get("needs_sizes"))
        if needs_sizes and name == "rho_side_filter" and not rho_ok:
            results.append(
                {
                    "arm": name,
                    "status": "conditional",
                    "verdict": "CONDITIONAL",
                    "blocker": "BBO size coverage < 50%",
                    "final_equity_usd": None,
                    "markout_adj_pnl_usd": None,
                    "n_fills": None,
                    "equity_curve": [],
                }
            )
            print(f"  CONDITIONAL {name}: size coverage too low")
            continue
        if needs_sizes and name == "tox_ofi" and not ofi_ok:
            results.append(
                {
                    "arm": name,
                    "status": "conditional",
                    "verdict": "CONDITIONAL",
                    "blocker": "BBO size coverage < 50% (OFI needs Cont BBO sizes)",
                    "final_equity_usd": None,
                    "markout_adj_pnl_usd": None,
                    "n_fills": None,
                    "equity_curve": [],
                }
            )
            print(f"  CONDITIONAL {name}: size coverage too low")
            continue
        results.append(
            run_arm(
                name,
                b_hold,
                t_hold,
                use_toxicity=bool(spec.get("use_toxicity")),
                use_mo_alpha=bool(spec.get("use_mo_alpha")),
                use_rho=bool(spec.get("use_rho")),
                use_volume_clock=bool(spec.get("use_volume_clock")),
                use_inventory_withdraw=bool(spec.get("use_inventory_withdraw")),
                use_ofi=bool(spec.get("use_ofi")),
            )
        )

    by_name = {a["arm"]: a for a in results}
    baseline = by_name["baseline"]
    for a in results:
        if a.get("verdict"):
            continue
        a["verdict"] = verdict_for(a, baseline, by_name)

    skips = [
        {
            "name": "Fodra E[S(T)] drift reservation",
            "reason": (
                "Near-dup of B1@0.50 PASS (Binance mid blend + inventory skew already "
                "covers reservation drift economics). Document-only — no new LIVE flag."
            ),
        },
        {
            "name": "Risk-Alerts resilience pause",
            "reason": (
                "High risk of rebranding RV_WIDEN FAIL (both-side pause / widen on "
                "range spike). Default SKIP unless clearly orthogonal to RV proxy."
            ),
        },
    ]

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
        "n_books_with_size": dmeta.get("n_books_with_size"),
        "n_books": dmeta.get("n_books"),
        "freeze": {
            "quote_model": "as",
            "layers": AS_LAYERS,
            "layer_step_bps": LAYER_STEP_BPS,
            "equity_btc": AS_EQUITY,
            "gamma": AS_GAMMA,
            "kappa": AS_KAPPA,
            "vc_window_vol": VC_WINDOW_VOL,
            "ofi_pause_abs": OFI_PAUSE_ABS,
        },
        "live_unchanged": True,
        "synthetic": False,
        "equity_curves_are_time_series": True,
        "engine_path": (
            "MarketMakerEngine + AS inventory/ladder + sim_fills on CH books/trades"
        ),
        "equity_balance_def": "cash + sum(pos * mid)",
        "skips": skips,
    }

    slim_arms = [_json_safe(a) for a in results]
    payload = {"meta": meta, "arms": slim_arms, "skips": skips}
    PATH_OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {PATH_OUT}")

    plot_summary(slim_arms, PNG_OUT, meta)
    print(f"wrote {PNG_OUT}")
    write_md(slim_arms, meta, skips, MD_OUT)
    print(f"wrote {MD_OUT}")

    print("\n=== Verdicts ===")
    for a in slim_arms:
        print(
            f"  {a['arm']:22s} {a.get('verdict')}  "
            f"adj={a.get('markout_adj_pnl_usd')} fills={a.get('n_fills')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
