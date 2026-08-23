#!/usr/bin/env python3
"""Honest Deribit quote-strategy bake-off on CH ticks + BBO (research only).

Compares fat AS / mid±half / strict Kraken-style (slack=0) / fee-aware join /
prior winners (Cartea, B1@0.05, inventory_withdraw, AS L3) on the **same**
holdout tape. Maker fees charged on equity. Conservative post-only fills.

Does **not** start Deribit LIVE or flip LIVE configs. No ClickHouse MCP —
native ``clickhouse-driver`` via ``~/.env`` only.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_deribit_strat_bakeoff.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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

from deribit_mm.strategy.basis_features import (  # noqa: E402
    BasisEwma,
    BasisFeatureConfig,
    compute_basis_snapshot,
)
from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy import inventory as AS_INVENTORY  # noqa: E402
from deribit_mm.strategy import ladder as AS_LADDER  # noqa: E402
from deribit_mm.strategy.inventory_withdraw import (  # noqa: E402
    InventoryWithdrawConfig,
    evaluate_inventory_withdraw,
)
from deribit_mm.strategy.mo_alpha import (  # noqa: E402
    MoAlphaConfig,
    MoAlphaTracker,
    apply_mo_alpha_reservation,
)
from deribit_mm.strategy.sim_fair_mid import asof_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

import run_layer_step_binance_mid as _LS  # noqa: E402
import run_mm_papers_steals_sim as _ST  # noqa: E402

# ---------------------------------------------------------------------------
# Freeze (match prior research windows; fees ON equity)
# ---------------------------------------------------------------------------
WINDOW_HOURS = 4.0
WINDOW_HOURS_ALT = 8.0  # multi-window check for top arms
HOLDOUT_FRAC = 0.5
AS_LAYERS = _LS.AS_LAYERS
AS_EQUITY = _LS.AS_EQUITY
AS_GAMMA_FAT = 1.0  # "shit we had" — AS width ≈17 bps
AS_GAMMA_JOIN = 0.1  # join_as skew only
AS_KAPPA = _LS.AS_KAPPA
AS_HORIZON_S = _LS.AS_HORIZON_S
AS_SIZE_GROWTH = _LS.AS_SIZE_GROWTH
LAYER_STEP_BPS = 1.0
JOIN_BUFFER_BPS = 1.0
TICK_SIZE = _LS.TICK_SIZE
CONTRACT_SIZE = _LS.CONTRACT_SIZE
REQUOTE_MS = _LS.REQUOTE_MS
VOL_SPOT_NAME = _LS.VOL_SPOT_NAME
EQUITY_STRIDE_MS = 2_000
QUOTE_TRACE_STRIDE_MS = 1_000
QUOTE_TRACE_MAX = 2_500
FILL_SLACK_BPS = _LS.FILL_SLACK_BPS
FILL_SLACK_PAD = _LS.FILL_SLACK_PAD_TICKS
B1_SKEW_SCALE = 0.05
B1_ALPHA = 0.5
BAIT_MIN_SIZE_BTC = 0.05  # size-qualified BBO (USD→BTC later)
BAIT_PERSIST_MS = 800

PATH_OUT = REPO / "research" / "deribit_strat_bakeoff_summary.json"
PNG_EQ = REPO / "research" / "deribit_strat_bakeoff_equity.png"
PNG_QF = REPO / "research" / "deribit_strat_bakeoff_quotes_fills.png"
MD_OUT = REPO / "research" / "DERIBIT_STRAT_BAKEOFF.md"

BP = 1e-4


@dataclass
class ArmSpec:
    name: str
    family: str  # as | join_as | mid_pm_half
    gamma: float = AS_GAMMA_FAT
    fill_slack: str = "fee_floor"  # fee_floor | off
    use_mo_alpha: bool = False
    use_basis_b1: bool = False
    use_inv_withdraw: bool = False
    use_bait_defense: bool = False
    join_only_if_book_gt_floor: bool = False
    n_layers: int = AS_LAYERS
    notes: str = ""


ARMS: list[ArmSpec] = [
    ArmSpec(
        "fat_as_l3",
        "as",
        gamma=AS_GAMMA_FAT,
        notes=f"Yesterday drought: QUOTE_MODEL=as γ={AS_GAMMA_FAT} L{AS_LAYERS} "
        f"κ={AS_KAPPA} T=7d — optimal half ~15–18 bps behind 1-tick book",
    ),
    ArmSpec(
        "mid_pm_half",
        "mid_pm_half",
        gamma=AS_GAMMA_JOIN,
        n_layers=1,
        notes="Naive mid±fee_floor half; never cut inside BBO; L1 only",
    ),
    ArmSpec(
        "kraken_strict_slack0",
        "join_as",
        gamma=AS_GAMMA_JOIN,
        fill_slack="off",
        notes="Strict post-only cross of join/fee-floor px (slack=0). "
        "Honest on 1-tick Deribit books → expected ~0 fills",
    ),
    ArmSpec(
        "kraken_participate",
        "join_as",
        gamma=AS_GAMMA_JOIN,
        fill_slack="fee_floor",
        join_only_if_book_gt_floor=True,
        notes="Fee-aware join: half=max(fee_floor, book½+buf); queue slack; "
        "when book≤floor sit at floor (no fake touch join)",
    ),
    ArmSpec(
        "join_as_qslack",
        "join_as",
        gamma=AS_GAMMA_JOIN,
        fill_slack="fee_floor",
        notes="LIVE-style join_as width + AS skew γ=0.1 + fee-floor queue slack",
    ),
    ArmSpec(
        "baseline_as_l3",
        "as",
        gamma=AS_GAMMA_FAT,
        notes="Research REFERENCE: AS L3 γ=1 κ=5000 (same quote math as fat_as_l3)",
    ),
    ArmSpec(
        "cartea_fixed",
        "as",
        gamma=AS_GAMMA_FAT,
        use_mo_alpha=True,
        notes="Prior equity best: AS L3 + fixed Cartea MO-α reservation skew",
    ),
    ArmSpec(
        "basis_b1_0.05",
        "as",
        gamma=AS_GAMMA_FAT,
        use_basis_b1=True,
        notes="Prior PASS: α=0.5 Binance blend + EWMA basis skew scale=0.05",
    ),
    ArmSpec(
        "inventory_withdraw",
        "as",
        gamma=AS_GAMMA_FAT,
        use_inv_withdraw=True,
        notes="Prior PASS: soft cancel inventory-worsening side before hard fuse",
    ),
    ArmSpec(
        "bait_defense_join",
        "join_as",
        gamma=AS_GAMMA_JOIN,
        fill_slack="fee_floor",
        use_bait_defense=True,
        notes="Optional: join/fee-floor only when BBO size+persistence qualifies; "
        "else step one tick further out",
    ),
]


def _slack_ticks(mid: float, mode: str) -> float:
    if mode == "off":
        return 0.0
    return default_fee_floor_slack_ticks(
        mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD
    )


def _as_layers(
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
    gamma: float,
    mo_r: float | None = None,
    size_mult: float = 1.0,
    no_bid: bool = False,
    no_ask: bool = False,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]], float]:
    params = AS_INVENTORY.ReservationParams(
        gamma=gamma, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    if mo_r is not None and math.isfinite(mo_r):
        r = float(mo_r)
    half_bps = float(AS_INVENTORY.optimal_half_spread(sigma, T, fee_floor_bps, params))
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
    bid_half, ask_half = AS_INVENTORY.as_halves_fee_floor_clamp(
        mid, r, half_abs, fee_floor_bps
    )
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=LAYER_STEP_BPS,
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8) * max(0.0, float(size_mult))
    bids_raw = (
        []
        if no_bid
        else AS_LADDER.build_ladder("buy", r, bid_half, tick, qty0, n_layers, lim_long, cfg)
    )
    asks_raw = (
        []
        if no_ask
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

    return _norm(bids_raw, "buy"), _norm(asks_raw, "sell"), half_bps


def _join_as_layers(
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
    gamma: float,
    join_only_if_book_gt_floor: bool = False,
    bait_step_out: bool = False,
    size_mult: float = 1.0,
    no_bid: bool = False,
    no_ask: bool = False,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]], float]:
    params = AS_INVENTORY.ReservationParams(
        gamma=gamma, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    book_spread_bps = 0.0
    if mid > 0 and ask >= bid:
        book_spread_bps = (ask - bid) / mid / BP
    half_bps = float(
        AS_INVENTORY.join_half_spread_bps(
            fee_floor_bps, book_spread_bps, JOIN_BUFFER_BPS
        )
    )
    # Realistic participation: if book thinner than fee floor, stay at floor
    # (already encoded by join_half). Flag documents intent; no fake touch join.
    if join_only_if_book_gt_floor and book_spread_bps <= fee_floor_bps + 1e-9:
        half_bps = float(fee_floor_bps)
    if bait_step_out:
        half_bps = half_bps + (tick / mid / BP) if mid > 0 else half_bps + 1.0
    half_abs = abs(float(r if r else fair_mid)) * half_bps * BP
    bid_half, ask_half = AS_INVENTORY.as_halves_fee_floor_clamp(
        mid, r, half_abs, fee_floor_bps
    )
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=LAYER_STEP_BPS,
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8) * max(0.0, float(size_mult))
    bids_raw = (
        []
        if no_bid
        else AS_LADDER.build_ladder("buy", r, bid_half, tick, qty0, n_layers, lim_long, cfg)
    )
    asks_raw = (
        []
        if no_ask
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

    return _norm(bids_raw, "buy"), _norm(asks_raw, "sell"), half_bps


def _mid_pm_half_layers(
    *,
    mid: float,
    bid: float,
    ask: float,
    tick: float,
    fee_floor_bps: float,
    lim_long: float,
    lim_short: float,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]], float]:
    """L1 mid±fee_floor; amount is Deribit USD notional (min contract 10)."""
    half = float(fee_floor_bps)
    bpx = math.floor(mid * (1.0 - half * BP) / tick) * tick
    apx = math.ceil(mid * (1.0 + half * BP) / tick) * tick
    if bid > 0:
        bpx = min(bpx, math.floor(bid / tick) * tick)
    if ask > 0:
        apx = max(apx, math.ceil(ask / tick) * tick)
    # Match AS ladder min clip: 10 USD notional, capacity-clipped via lim_* BTC.
    amt = 10.0
    max_bid_usd = max(0.0, lim_long * mid) if mid > 0 else 0.0
    max_ask_usd = max(0.0, lim_short * mid) if mid > 0 else 0.0
    bid_amt = min(amt, max_bid_usd) if max_bid_usd >= 10.0 else 0.0
    ask_amt = min(amt, max_ask_usd) if max_ask_usd >= 10.0 else 0.0
    # Round to contract step
    bid_amt = math.floor(bid_amt / 10.0) * 10.0
    ask_amt = math.floor(ask_amt / 10.0) * 10.0
    bids = [(0, bpx, bid_amt)] if bid_amt >= 10.0 and bpx > 0 else []
    asks = [(0, apx, ask_amt)] if ask_amt >= 10.0 and apx > 0 else []
    if apx <= bpx:
        return [], [], half
    return bids, asks, half


def run_arm(
    arm: ArmSpec,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    record_quotes: bool = False,
) -> dict:
    t_arm = time.time()
    soft, hard = _LS._scaled_bands(AS_EQUITY)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))
    fees = FeeSchedule()
    maker_rate = float(fees.maker_rate)
    fee_floor_bps = float(fees.min_half_spread_bps)
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=arm.n_layers,
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
        quote_model="join_as" if arm.family == "join_as" else "as",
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

    has_sz = "bid_size" in books.columns and "ask_size" in books.columns
    events: list[tuple] = []
    for r in books.itertuples(index=False):
        bid_sz = float(getattr(r, "bid_size", 0.0) or 0.0) if has_sz else 0.0
        ask_sz = float(getattr(r, "ask_size", 0.0) or 0.0) if has_sz else 0.0
        events.append(
            (int(r.ts_ms), 0, str(r.instrument), float(r.bid), float(r.ask), float(r.mid), bid_sz, ask_sz)
        )
    for r in trades.itertuples(index=False):
        events.append(
            (int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), str(r.side))
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    fees_paid_usd = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list] = {n: [] for n in names}
    q_asks: dict[str, list] = {n: [] for n in names}
    last_mid = {n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names}
    last_bbo = {n: (0.0, 0.0, 0.0, 0.0) for n in names}
    last_half = 0.0
    fills: list[dict] = []
    path: list[dict] = []
    quote_trace: list[dict] = []
    n_quote = 0
    n_hard = 0
    n_mo = 0
    n_inv = 0
    n_bait = 0
    n_bn = 0
    cum_fills = 0
    last_eq = -(10**18)
    last_tr = -(10**18)
    t0_ms = int(events[0][0]) if events else 0

    # Bait-defense: track how long current BBO prices have persisted
    bait_bid_px = {n: 0.0 for n in names}
    bait_ask_px = {n: 0.0 for n in names}
    bait_bid_since = {n: 0 for n in names}
    bait_ask_since = {n: 0 for n in names}

    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if arm.use_mo_alpha
        else None
    )
    inv_cfg = (
        replace(InventoryWithdrawConfig.from_env(), enabled=True)
        if arm.use_inv_withdraw
        else None
    )
    basis_cfg = BasisFeatureConfig(
        enabled=True,
        fair_alpha=B1_ALPHA,
        basis_skew_scale=B1_SKEW_SCALE,
    )
    ewma = BasisEwma(halflife_s=30.0) if arm.use_basis_b1 else None
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0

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
            bid, ask, mid, bid_sz, ask_sz = ev[3], ev[4], ev[5], ev[6], ev[7]
            last_mid[name] = mid
            last_bbo[name] = (bid, ask, bid_sz, ask_sz)

            if arm.use_bait_defense:
                if abs(bid - bait_bid_px[name]) > 1e-9:
                    bait_bid_px[name] = bid
                    bait_bid_since[name] = ts
                if abs(ask - bait_ask_px[name]) > 1e-9:
                    bait_ask_px[name] = ask
                    bait_ask_since[name] = ts

            if ts - last_quote_ts[name] >= REQUOTE_MS:
                n_quote += 1
                now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                eng.update_vol_from_mids(
                    spot=float(last_mid.get(VOL_SPOT_NAME, mid)),
                    mids={n: last_mid[n] for n in names},
                    now=now,
                )
                net = net_delta()
                intent = eng.compute_quotes(
                    metas[name],
                    bid=bid,
                    ask=ask,
                    spot=mid,
                    equity_btc=AS_EQUITY,
                    position_size=pos[name],
                    n_instruments=n_inst,
                    portfolio_net_delta_btc=net,
                    now=now,
                )
                last_quote_ts[name] = ts
                if intent.reason in ("max_net_delta",) or intent.flatten_required:
                    n_hard += 1

                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                else:
                    sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                    lim_l = max(0.0, AS_EQUITY / n_inst - max(0.0, pos[name]))
                    lim_s = max(0.0, AS_EQUITY / n_inst + min(0.0, pos[name]))
                    no_bid = no_ask = False
                    size_mult = 1.0
                    mo_r = None
                    fair = float(mid)

                    if inv_cfg is not None:
                        idec = evaluate_inventory_withdraw(net, soft, config=inv_cfg)
                        if idec.no_trade_bid:
                            no_bid = True
                            n_inv += 1
                        if idec.no_trade_ask:
                            no_ask = True
                            n_inv += 1
                        size_mult *= float(idec.size_mult)

                    if mo_tr is not None:
                        md = mo_tr.evaluate(now=ts_s)
                        params = AS_INVENTORY.ReservationParams(
                            gamma=arm.gamma, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
                        )
                        q = AS_INVENTORY.combined_inventory_q(
                            pos[name], net, AS_EQUITY, soft
                        )
                        T = float(params.horizon_years())
                        r0 = AS_INVENTORY.reservation_price(fair, q, sigma, T, params)
                        mo_r = float(apply_mo_alpha_reservation(r0, fair, md))
                        if abs(float(md.skew_bps)) > 1e-9:
                            n_mo += 1
                        if md.no_trade_bid:
                            no_bid = True
                        if md.no_trade_ask:
                            no_ask = True

                    if arm.use_basis_b1 and has_bn and ewma is not None:
                        bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                        if bn is not None:
                            n_bn += 1
                            snap = compute_basis_snapshot(
                                mid,
                                binance_mid=bn,
                                ewma=ewma,
                                ts_ms=int(ts),
                                config=basis_cfg,
                            )
                            fair = float(snap.fair_mid)

                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            no_bid = True
                        if not intent.asks:
                            no_ask = True

                    bait_out = False
                    if arm.use_bait_defense:
                        # size in CH is USD notional for Deribit; convert via mid
                        min_sz_usd = BAIT_MIN_SIZE_BTC * mid
                        bid_ok = (
                            bid_sz >= min_sz_usd
                            and (ts - bait_bid_since[name]) >= BAIT_PERSIST_MS
                        )
                        ask_ok = (
                            ask_sz >= min_sz_usd
                            and (ts - bait_ask_since[name]) >= BAIT_PERSIST_MS
                        )
                        if not (bid_ok and ask_ok):
                            bait_out = True
                            n_bait += 1

                    if arm.family == "mid_pm_half":
                        qb, qa, half_bps = _mid_pm_half_layers(
                            mid=mid,
                            bid=bid,
                            ask=ask,
                            tick=TICK_SIZE,
                            fee_floor_bps=fee_floor_bps,
                            lim_long=lim_l,
                            lim_short=lim_s,
                        )
                    elif arm.family == "join_as":
                        qb, qa, half_bps = _join_as_layers(
                            mid=mid,
                            fair_mid=fair,
                            bid=bid,
                            ask=ask,
                            tick=TICK_SIZE,
                            local_btc=pos[name],
                            net_delta=net,
                            equity_btc=AS_EQUITY,
                            soft_btc=soft,
                            lim_long=lim_l,
                            lim_short=lim_s,
                            n_layers=arm.n_layers,
                            sigma=sigma,
                            fee_floor_bps=fee_floor_bps,
                            gamma=arm.gamma,
                            join_only_if_book_gt_floor=arm.join_only_if_book_gt_floor,
                            bait_step_out=bait_out,
                            size_mult=size_mult,
                            no_bid=no_bid,
                            no_ask=no_ask,
                        )
                    else:
                        qb, qa, half_bps = _as_layers(
                            mid=mid,
                            fair_mid=fair,
                            bid=bid,
                            ask=ask,
                            tick=TICK_SIZE,
                            local_btc=pos[name],
                            net_delta=net,
                            equity_btc=AS_EQUITY,
                            soft_btc=soft,
                            lim_long=lim_l,
                            lim_short=lim_s,
                            n_layers=arm.n_layers,
                            sigma=sigma,
                            fee_floor_bps=fee_floor_bps,
                            gamma=arm.gamma,
                            mo_r=mo_r,
                            size_mult=size_mult,
                            no_bid=no_bid,
                            no_ask=no_ask,
                        )
                    q_bids[name], q_asks[name] = qb, qa
                    last_half = half_bps

                    if (
                        record_quotes
                        and name == VOL_SPOT_NAME
                        and ts - last_tr >= QUOTE_TRACE_STRIDE_MS
                        and len(quote_trace) < QUOTE_TRACE_MAX
                    ):
                        last_tr = ts
                        qb0 = max((p for _, p, _ in qb), default=float("nan"))
                        qa0 = min((p for _, p, _ in qa), default=float("nan"))
                        quote_trace.append(
                            {
                                "ts_ms": ts,
                                "hours": (ts - t0_ms) / 3_600_000.0,
                                "mid": mid,
                                "bid": bid,
                                "ask": ask,
                                "our_bid": qb0,
                                "our_ask": qa0,
                                "half_bps": half_bps,
                            }
                        )

            if ts - last_eq >= EQUITY_STRIDE_MS or not path:
                last_eq = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": mark_equity(),
                        "cash_usd": float(cash),
                        "fees_paid_usd": float(fees_paid_usd),
                        "portfolio_net_delta": net_delta(),
                        "n_fills": cum_fills,
                        "half_bps": float(last_half),
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            if mo_tr is not None:
                mo_tr.push_aggressor(ts_s, side=side)
            slack = _slack_ticks(last_mid[name], arm.fill_slack)
            net_before = net_delta()
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list = []
                for layer_i, qpx, qamt in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    fee = fill_usd * maker_rate
                    pos[name] -= btc
                    cash += fill_usd
                    cash -= fee
                    fees_paid_usd += fee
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
                            "fee_usd": fee,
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
                new_bids: list = []
                for layer_i, qpx, qamt in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    fee = fill_usd * maker_rate
                    pos[name] += btc
                    cash -= fill_usd
                    cash -= fee
                    fees_paid_usd += fee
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
                            "fee_usd": fee,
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

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills) if fills else pd.DataFrame()
    summ = {
        "status": "ok",
        "arm": arm.name,
        "family": arm.family,
        "gamma": arm.gamma,
        "fill_slack": arm.fill_slack,
        "notes": arm.notes,
        "n_fills": len(fills),
        "final_pnl_usd": mark_equity(),
        "fees_paid_usd": float(fees_paid_usd),
        "final_net_delta": net_delta(),
        "n_quote_attempts": n_quote,
        "n_hard_fuse": n_hard,
        "hard_fuse_rate": (n_hard / n_quote) if n_quote else 0.0,
        "n_mo_skew": n_mo,
        "n_inv_withdraw": n_inv,
        "n_bait_step": n_bait,
        "n_bn_used": n_bn,
        "fee_floor_bps": fee_floor_bps,
        "maker_fee_bps": float(fees.maker_fee_bps),
    }
    if "pnl_usd" not in path_df.columns and "equity_usd" in path_df.columns:
        path_df = path_df.assign(pnl_usd=path_df["equity_usd"])
    met = _LS.compute_grid_metrics(path_df, fill_df, books, summ)
    eq = (
        path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(path_df)
        else np.array([])
    )
    met["final_equity_usd"] = float(eq[-1]) if len(eq) else float(summ["final_pnl_usd"])
    if len(eq):
        peak = np.maximum.accumulate(eq)
        met["max_drawdown_usd"] = float(np.max(peak - eq))
    else:
        met["max_drawdown_usd"] = 0.0
    # downsample equity
    curve = []
    if len(path_df):
        df = path_df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
        if len(df) > 800:
            idx = np.linspace(0, len(df) - 1, 800).astype(int)
            df = df.iloc[idx]
        for r in df.itertuples(index=False):
            curve.append(
                {
                    "ts_ms": int(r.ts_ms),
                    "equity_usd": float(r.equity_usd),
                    "net_delta": float(r.portfolio_net_delta),
                    "n_fills": int(r.n_fills),
                    "fees_paid_usd": float(getattr(r, "fees_paid_usd", 0.0) or 0.0),
                    "half_bps": float(getattr(r, "half_bps", 0.0) or 0.0),
                }
            )
    met["equity_curve"] = curve
    met["quote_trace"] = quote_trace
    # keep a few fills for chart
    if len(fill_df):
        fsub = fill_df
        if len(fsub) > 400:
            fsub = fsub.iloc[np.linspace(0, len(fsub) - 1, 400).astype(int)]
        met["fills_sample"] = [
            {
                "ts_ms": int(r.ts_ms),
                "side": str(r.side),
                "price": float(r.price),
                "instrument": str(r.instrument),
            }
            for r in fsub.itertuples(index=False)
        ]
    else:
        met["fills_sample"] = []
    met["runtime_s"] = round(time.time() - t_arm, 2)
    met["params"] = {
        "family": arm.family,
        "gamma": arm.gamma,
        "layers": arm.n_layers,
        "kappa": AS_KAPPA,
        "horizon_s": AS_HORIZON_S,
        "fill_slack": arm.fill_slack,
        "join_buffer_bps": JOIN_BUFFER_BPS,
        "fee_floor_bps": fee_floor_bps,
        "maker_fee_bps": float(fees.maker_fee_bps),
        "use_mo_alpha": arm.use_mo_alpha,
        "use_basis_b1": arm.use_basis_b1,
        "basis_skew_scale": B1_SKEW_SCALE if arm.use_basis_b1 else None,
        "use_inv_withdraw": arm.use_inv_withdraw,
        "use_bait_defense": arm.use_bait_defense,
        "join_only_if_book_gt_floor": arm.join_only_if_book_gt_floor,
    }
    print(
        f"  [{met['runtime_s']:.1f}s] {arm.name}: equity={met['final_equity_usd']:.4f} "
        f"adj={met.get('markout_adj_pnl_usd', float('nan')):.4f} "
        f"fills={met['n_fills']} fees={fees_paid_usd:.4f} "
        f"maxDD={met['max_drawdown_usd']:.4f}"
    )
    return met


def verdict_for(arm: dict, baseline: dict, refs: dict) -> tuple[str, list[str]]:
    name = arm["arm"]
    reasons: list[str] = []
    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    base_adj = float(baseline.get("markout_adj_pnl_usd", float("nan")))
    fills = float(arm.get("n_fills", 0))
    base_fills = float(baseline.get("n_fills", 1) or 1)
    inv = float(arm.get("inventory_tw_abs", float("nan")))
    base_inv = float(baseline.get("inventory_tw_abs", float("nan")))
    fuse = float(arm.get("hard_fuse_rate", 0.0))
    base_fuse = float(baseline.get("hard_fuse_rate", 0.0))

    if name in ("baseline_as_l3", "fat_as_l3"):
        # fat_as is the drought reference; baseline is research REFERENCE
        if name == "baseline_as_l3":
            return "REFERENCE", ["AS L3 γ=1 research freeze (fees ON)"]
        return "FAIL", [
            "LIVE drought class: AS γ=1 half ~15–18 bps vs ~0.07 bps book — "
            "not a competitive maker on Deribit 1-tick books"
        ]

    if name == "kraken_strict_slack0":
        if fills < 5:
            return "FAIL", [
                f"strict slack=0 → {int(fills)} fills on 1-tick books "
                "(fee floor sits outside touch; honest empty tape, not a strategy win)"
            ]
        return "CONDITIONAL", ["unexpected fills under slack=0 — recheck"]

    if name == "mid_pm_half":
        if not math.isfinite(adj):
            return "CONDITIONAL", ["non-finite adj"]
        if fills < 0.3 * base_fills:
            return "FAIL", [
                f"naive mid±half participation crushed ({int(fills)} vs baseline {int(base_fills)})"
            ]
        if adj > base_adj:
            return "CONDITIONAL", ["beats AS baseline on adj but not a researched winner"]
        return "FAIL", ["worse markout-adj than AS L3 baseline"]

    beats = math.isfinite(adj) and math.isfinite(base_adj) and adj > base_adj
    fills_ok = fills >= 0.70 * base_fills
    inv_ok = (not math.isfinite(inv)) or (not math.isfinite(base_inv)) or (inv <= 1.2 * base_inv)
    fuse_ok = fuse <= base_fuse + 1e-9

    if name in ("kraken_participate", "join_as_qslack", "bait_defense_join"):
        if fills < 5 and arm.get("fill_slack") == "off":
            return "FAIL", ["no participation"]
        if beats and fills_ok and inv_ok:
            return "PASS", [
                f"adj {adj:.4f} > base {base_adj:.4f}; fills {int(fills)} ≥ 0.7×{int(base_fills)}"
            ]
        if beats and not fills_ok:
            return "CONDITIONAL", [
                f"adj better ({adj:.4f} vs {base_adj:.4f}) but fills {int(fills)} < 0.7× baseline"
            ]
        if fills < 5:
            return "FAIL", [f"too few fills ({int(fills)}) under fee-aware join"]
        return "FAIL", [f"adj {adj:.4f} ≤ base {base_adj:.4f} or inv/fuse gate fail"]

    if name == "cartea_fixed":
        if beats and fills_ok:
            return "PASS", [f"prior winner confirmed: adj {adj:.4f} > base {base_adj:.4f}"]
        if beats:
            return "CONDITIONAL", ["adj better but fill gate soft"]
        return "FAIL", [f"adj {adj:.4f} ≤ base {base_adj:.4f} on this fee-ON window"]

    if name == "basis_b1_0.05":
        if arm.get("n_bn_used", 0) == 0:
            return "CONDITIONAL", ["Binance mids unused — blocked or empty"]
        if beats and fills_ok and inv_ok and fuse_ok:
            return "PASS", [f"B1@0.05 adj {adj:.4f} ≥ base; fills/inv/fuse ok"]
        if beats and not fills_ok:
            return "CONDITIONAL", ["adj better, fills soft"]
        return "FAIL", [f"adj {adj:.4f} vs base {base_adj:.4f}"]

    if name == "inventory_withdraw":
        max_net = float(arm.get("max_abs_net_delta", float("nan")))
        base_net = float(baseline.get("max_abs_net_delta", float("nan")))
        net_ok = math.isfinite(max_net) and math.isfinite(base_net) and max_net <= base_net
        if beats and net_ok and fuse_ok and fills_ok:
            return "PASS", ["max|net| down + adj ≥ baseline + fuse ok"]
        if beats and net_ok:
            return "CONDITIONAL", ["risk down / adj up but fill gate soft"]
        return "FAIL", ["did not clear inventory_withdraw gate vs baseline"]

    return "CONDITIONAL", reasons or ["no specific gate"]


def plot_equity(arms: list[dict], out: Path, meta: dict) -> None:
    colors = {
        "fat_as_l3": "#9e9e9e",
        "mid_pm_half": "#795548",
        "kraken_strict_slack0": "#c62828",
        "kraken_participate": "#ef6c00",
        "join_as_qslack": "#f9a825",
        "baseline_as_l3": "#1f4e79",
        "cartea_fixed": "#8e44ad",
        "basis_b1_0.05": "#2e7d32",
        "inventory_withdraw": "#00838f",
        "bait_defense_join": "#ad1457",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 8.5), constrained_layout=True)
    ax0, ax1 = axes
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ax0.plot(
            xs,
            [p["equity_usd"] for p in curve],
            lw=1.7,
            color=colors.get(a["arm"], "#333"),
            label=f"{a['arm']} [{a.get('verdict','?')}]",
        )
        ax1.plot(
            xs,
            [p["n_fills"] for p in curve],
            lw=1.3,
            color=colors.get(a["arm"], "#333"),
            label=a["arm"],
        )
    ax0.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax0.set_title("Equity (cash + inv MTM, maker fees deducted) — holdout")
    ax0.set_ylabel("USD")
    ax0.legend(loc="best", fontsize=7, ncol=3)
    ax0.grid(True, alpha=0.25)
    ax1.set_title("Cumulative fills")
    ax1.set_xlabel("hours from holdout start")
    ax1.set_ylabel("count")
    ax1.grid(True, alpha=0.25)
    fig.suptitle(
        f"Deribit strat bake-off | {meta.get('window', '')} | LIVE untouched",
        fontsize=11,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_quotes_fills(arms: list[dict], out: Path, meta: dict) -> None:
    """Quotes/fills for key arms: strict vs participate vs cartea."""
    want = ["kraken_strict_slack0", "kraken_participate", "cartea_fixed", "fat_as_l3"]
    by = {a["arm"]: a for a in arms}
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.5), constrained_layout=True)
    axes_flat = list(axes.ravel())
    for ax, name in zip(axes_flat, want):
        a = by.get(name)
        if not a:
            ax.set_visible(False)
            continue
        qt = a.get("quote_trace") or []
        fills = [f for f in (a.get("fills_sample") or []) if f.get("instrument") == VOL_SPOT_NAME]
        if qt:
            t0 = qt[0]["ts_ms"]
            xs = [(p["ts_ms"] - t0) / 3600_000 for p in qt]
            ax.plot(xs, [p["mid"] for p in qt], color="#333", lw=0.9, label="mid")
            ax.plot(xs, [p["bid"] for p in qt], color="#90caf9", lw=0.6, alpha=0.8, label="exch bid")
            ax.plot(xs, [p["ask"] for p in qt], color="#ef9a9a", lw=0.6, alpha=0.8, label="exch ask")
            ax.plot(
                xs,
                [p["our_bid"] for p in qt],
                color="#1565c0",
                lw=1.0,
                ls="--",
                label="our bid",
            )
            ax.plot(
                xs,
                [p["our_ask"] for p in qt],
                color="#c62828",
                lw=1.0,
                ls="--",
                label="our ask",
            )
        if fills and qt:
            t0 = qt[0]["ts_ms"]
            bx = [(f["ts_ms"] - t0) / 3600_000 for f in fills if f["side"] == "buy"]
            by_ = [f["price"] for f in fills if f["side"] == "buy"]
            sx = [(f["ts_ms"] - t0) / 3600_000 for f in fills if f["side"] == "sell"]
            sy = [f["price"] for f in fills if f["side"] == "sell"]
            if bx:
                ax.scatter(bx, by_, s=12, c="#2e7d32", marker="^", zorder=5, label="buy fill")
            if sx:
                ax.scatter(sx, sy, s=12, c="#6a1b9a", marker="v", zorder=5, label="sell fill")
        ax.set_title(f"{name} [{a.get('verdict','?')}] fills={a.get('n_fills',0)}")
        ax.set_xlabel("hours")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6, loc="best")
    fig.suptitle(
        f"Quotes vs BBO + fills (BTC-PERPETUAL) | {meta.get('window', '')}",
        fontsize=11,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


def recommend(arms: list[dict]) -> dict:
    """Pick next LIVE candidate — evidence only; prefer PASS with fills."""
    by = {a["arm"]: a for a in arms}
    ranked = []
    for a in arms:
        if a.get("verdict") not in ("PASS", "CONDITIONAL"):
            continue
        if a["arm"] in ("fat_as_l3", "baseline_as_l3", "kraken_strict_slack0"):
            continue
        ranked.append(a)
    ranked.sort(
        key=lambda a: (
            0 if a.get("verdict") == "PASS" else 1,
            -float(a.get("markout_adj_pnl_usd", float("-inf"))),
            -float(a.get("n_fills", 0)),
        )
    )
    if not ranked:
        return {
            "candidate": "none yet",
            "next_step": "paper soak",
            "rationale": "No arm cleared PASS/CONDITIONAL with usable economics on this window.",
        }
    best = ranked[0]
    # Gates remaining for LIVE
    gates = [
        "Multi-day paper soak markout vs shadow join_as / baseline",
        "Confirm fee-ON equity matches paper unit accounting",
        "1-tick book participation: do not promote slack=0 Kraken port as LIVE winner",
        "Sibling LIVE stop confirmed; no LIVE flip until soak gate clears",
    ]
    if best.get("verdict") != "PASS":
        gates.insert(0, "CONDITIONAL only — fill participation or inv gate soft")
        next_step = "paper soak"
    else:
        next_step = "paper soak"  # never jump straight to LIVE from one window
    return {
        "candidate": best["arm"],
        "verdict": best.get("verdict"),
        "markout_adj": best.get("markout_adj_pnl_usd"),
        "fills": best.get("n_fills"),
        "next_step": next_step,
        "rationale": (
            f"Best evidence arm `{best['arm']}` (adj={best.get('markout_adj_pnl_usd'):.4f}, "
            f"fills={best.get('n_fills')}). Still paper-soak before any LIVE attempt."
        ),
        "gates_remaining": gates,
        "reject_live_now": [
            "kraken_strict_slack0 (0 fills / misleading if treated as success)",
            "fat_as_l3 (LIVE fill drought class)",
        ],
    }


def write_md(arms: list[dict], meta: dict, rec: dict, alt: list[dict] | None) -> None:
    lines = [
        "# Deribit strategy bake-off",
        "",
        f"**Run:** {meta.get('run_utc')} (`research/run_deribit_strat_bakeoff.py`).",
        "",
        "**LIVE untouched — research/sim only.** No ClickHouse MCP (native `~/.env`).",
        "",
        "## Why `kraken_style_deribit_sim` looked wrong",
        "",
        "1. **Deribit BTC books are ~1 tick wide** (~0.07 bps on perp). "
        "Fee floor (~2.0–2.5 bps) forces join_as quotes **outside** touch.",
        "2. **Strict post-only slack=0** only fills when a public aggressor **crosses** "
        "our resting price. On 1-tick books that almost never happens → **0 fills**. "
        "That is honest microstructure, not a strategy that 'worked'.",
        "3. **Prior AS equity sims used fee-floor queue slack** (~tens of ticks) to "
        "approximate near-touch participation. Comparing slack=0 Kraken port to those "
        "arms without saying so is apples-to-oranges / misleading.",
        "4. **Fat AS γ=1** (`fat_as_l3`) quotes ~15–18 bps half — the LIVE fill drought. "
        "It can still print sim fills under queue slack while being uncompetitive LIVE.",
        "5. This bake-off charges **maker fees on equity** and puts all arms on the "
        "**same holdout tape** so the ranking is not vibes.",
        "",
        "## Data",
        "",
        f"- {meta.get('source')}",
        f"- Window: `{meta.get('window')}` ({meta.get('window_hours')}h), "
        f"holdout frac={HOLDOUT_FRAC}",
        f"- Holdout books={meta.get('holdout_books'):,} trades={meta.get('holdout_trades'):,}",
        f"- Size coverage={meta.get('size_coverage', 0):.1%}",
        f"- Binance: {meta.get('binance')}",
        "",
        "## Freeze",
        "",
        f"- Equity={AS_EQUITY} BTC, layers={AS_LAYERS}, step={LAYER_STEP_BPS}, κ={AS_KAPPA}, T=7d",
        f"- Maker fee charged on each fill; fee floor = maker+buffer "
        f"({meta.get('fee_floor_bps')} bps)",
        f"- Fill model: `aggressor_hits_quote` — `fee_floor` slack "
        f"({FILL_SLACK_BPS} bps+pad) unless arm sets slack=off",
        f"- join_as buffer={JOIN_BUFFER_BPS} bps; γ_join={AS_GAMMA_JOIN}; γ_fat={AS_GAMMA_FAT}",
        "",
        "## Verdict table (holdout)",
        "",
        "| arm | verdict | final equity | markout-adj | fills | fees | maxDD | inv_TW | notes |",
        "|-----|---------|-------------:|------------:|------:|-----:|------:|-------:|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | **{a.get('verdict','?')}** | "
            f"{float(a.get('final_equity_usd', float('nan'))):.4f} | "
            f"{float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | "
            f"{a.get('n_fills')} | {float(a.get('fees_paid_usd', 0.0)):.4f} | "
            f"{float(a.get('max_drawdown_usd', float('nan'))):.4f} | "
            f"{float(a.get('inventory_tw_abs', float('nan'))):.6g} | "
            f"{'; '.join(a.get('verdict_reasons') or []) or a.get('notes','')} |"
        )

    lines += [
        "",
        "### Exact params (arm 1 — yesterday-style)",
        "",
        f"- **`fat_as_l3`**: `QUOTE_MODEL=as`, γ={AS_GAMMA_FAT}, κ={AS_KAPPA}, "
        f"T={AS_HORIZON_S:g}s, layers={AS_LAYERS}, step={LAYER_STEP_BPS}, "
        f"equity={AS_EQUITY}, fee_floor slack ON. "
        "This is the LIVE drought math (half ≈ γσ²T/2 ≫ book).",
        f"- **`mid_pm_half`**: L1 at mid±`min_half_spread_bps` "
        f"({meta.get('fee_floor_bps')} bps), never cut inside BBO.",
        "",
        "## Recommended next LIVE candidate",
        "",
        f"- **Candidate:** `{rec.get('candidate')}`",
        f"- **Next step:** **{rec.get('next_step')}** (not LIVE yet)",
        f"- **Rationale:** {rec.get('rationale')}",
        "",
        "### Gates remaining",
        "",
    ]
    for g in rec.get("gates_remaining") or []:
        lines.append(f"- {g}")
    lines += [
        "",
        "### Do not promote",
        "",
    ]
    for g in rec.get("reject_live_now") or []:
        lines.append(f"- {g}")

    if alt:
        lines += [
            "",
            f"## Multi-window check ({WINDOW_HOURS_ALT}h holdout subset)",
            "",
            "| arm | markout-adj | equity | fills | verdict |",
            "|-----|------------:|-------:|------:|---------|",
        ]
        for a in alt:
            lines.append(
                f"| `{a['arm']}` | {float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | "
                f"{float(a.get('final_equity_usd', float('nan'))):.4f} | "
                f"{a.get('n_fills')} | **{a.get('verdict','?')}** |"
            )

    lines += [
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.relative_to(REPO)}`",
        f"- Equity PNG: `{PNG_EQ.relative_to(REPO)}`",
        f"- Quotes/fills PNG: `{PNG_QF.relative_to(REPO)}`",
        f"- Notebook: `notebooks/deribit_strat_bakeoff.ipynb`",
        "",
        "## Honesty",
        "",
        "- Verdicts from this holdout (+ optional multi-window); do not invent PASS.",
        "- Queue slack is a **research participation proxy**, not LIVE routing.",
        "- Prior sims without fee drag will not match fee-ON equity here.",
        "",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n")


def _json_safe(obj: Any) -> Any:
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


def _load_sized(window_hours: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    books, trades, meta = _ST.load_deribit_with_sizes(window_hours)
    if "bid_sz" in books.columns and "bid_size" not in books.columns:
        books = books.rename(columns={"bid_sz": "bid_size", "ask_sz": "ask_size"})
    return books, trades, meta


def _blocked_arm(spec: ArmSpec, reason: str) -> dict:
    return {
        "status": "conditional",
        "arm": spec.name,
        "verdict": "CONDITIONAL",
        "verdict_reasons": [reason],
        "n_fills": 0,
        "final_equity_usd": 0.0,
        "markout_adj_pnl_usd": 0.0,
        "max_drawdown_usd": 0.0,
        "inventory_tw_abs": 0.0,
        "fees_paid_usd": 0.0,
        "hard_fuse_rate": 0.0,
        "notes": spec.notes,
        "equity_curve": [],
        "quote_trace": [],
        "fills_sample": [],
    }


def run_window(
    window_hours: float,
    *,
    arm_filter: Callable[[ArmSpec], bool] | None = None,
    record_for: set[str] | None = None,
) -> tuple[list[dict], dict]:
    books, trades, dmeta = _load_sized(window_hours)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA {window_hours}h: books={len(books):,} trades={len(trades):,} "
        f"{t0} → {t1} size_cov={dmeta.get('size_coverage', 'n/a')}"
    )
    _, _, b_hold, t_hold = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")
    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64) if len(bn_df) else None
    bn_mid = bn_df["mid"].to_numpy(dtype=float) if len(bn_df) else None
    fees = FeeSchedule()

    specs = [a for a in ARMS if arm_filter is None or arm_filter(a)]
    results: list[dict] = []
    for spec in specs:
        need_bn = spec.use_basis_b1
        if need_bn and bn_meta.get("status") != "ok":
            print(f"  COND {spec.name}: binance unavailable")
            results.append(_blocked_arm(spec, f"binance blocked: {bn_meta.get('blocker')}"))
            continue
        met = run_arm(
            spec,
            b_hold,
            t_hold,
            bn_ts=bn_ts if need_bn else None,
            bn_mid=bn_mid if need_bn else None,
            record_quotes=bool(record_for and spec.name in record_for),
        )
        results.append(met)

    baseline = next(a for a in results if a["arm"] == "baseline_as_l3")
    refs = {a["arm"]: a for a in results}
    for a in results:
        v, reasons = verdict_for(a, baseline, refs)
        a["verdict"] = v
        a["verdict_reasons"] = reasons
        print(f"    → {a['arm']}: {v}")

    meta = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": dmeta.get("source"),
        "window": f"{t0} → {t1}",
        "t0": str(t0),
        "t1": str(t1),
        "window_hours": window_hours,
        "holdout_frac": HOLDOUT_FRAC,
        "holdout_books": len(b_hold),
        "holdout_trades": len(t_hold),
        "size_coverage": dmeta.get("size_coverage"),
        "n_books_with_size": dmeta.get("n_books_with_size", dmeta.get("n_books")),
        "binance": bn_meta,
        "fee_floor_bps": float(fees.min_half_spread_bps),
        "maker_fee_bps": float(fees.maker_fee_bps),
        "live_unchanged": True,
        "fees_on_equity": True,
    }
    return results, meta


def main() -> int:
    print("=== Deribit strat bake-off (LIVE untouched) ===")
    record = {"kraken_strict_slack0", "kraken_participate", "cartea_fixed", "fat_as_l3"}
    arms, meta = run_window(WINDOW_HOURS, record_for=record)
    rec = recommend(arms)

    top_names = {
        "baseline_as_l3",
        "cartea_fixed",
        "basis_b1_0.05",
        "inventory_withdraw",
        "kraken_participate",
        "join_as_qslack",
    }
    print(f"\n=== Multi-window {WINDOW_HOURS_ALT}h (subset) ===")
    alt_arms, alt_meta = run_window(
        WINDOW_HOURS_ALT,
        arm_filter=lambda a: a.name in top_names,
        record_for=None,
    )

    plot_equity(arms, PNG_EQ, meta)
    print(f"wrote {PNG_EQ}")
    plot_quotes_fills(arms, PNG_QF, meta)
    print(f"wrote {PNG_QF}")
    write_md(arms, meta, rec, alt_arms)
    print(f"wrote {MD_OUT}")

    slim = []
    for a in arms:
        s = {k: v for k, v in a.items() if k not in ("quote_trace",)}
        qt = a.get("quote_trace") or []
        if len(qt) > 500:
            qt = [qt[i] for i in np.linspace(0, len(qt) - 1, 500).astype(int)]
        s["quote_trace"] = qt
        slim.append(_json_safe(s))
    payload = {
        "meta": _json_safe(meta),
        "recommendation": _json_safe(rec),
        "arms": slim,
        "multi_window": {
            "meta": _json_safe(alt_meta),
            "arms": [
                _json_safe(
                    {
                        k: v
                        for k, v in a.items()
                        if k not in ("equity_curve", "quote_trace", "fills_sample")
                    }
                )
                for a in alt_arms
            ],
        },
    }
    PATH_OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {PATH_OUT}")
    print("\n=== RECOMMENDATION ===")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
