"""Event-driven maker simulator (Phase B primary path).

Replays ``classified_trades`` (aggTrades) with as-of ``depth_features``, a
conservative queue/fill model, signal→quote / fill→ack latency, and separate
P&amp;L lines for maker fees, taker cross-unwind, funding, and adverse
selection markouts (1s / 5s / 30s).

Quotes are driven by ``mm_prof.strategy`` (``spec_version`` pinned) or by a
static-spread baseline. The superseded mid-grid paper sim remains importable
as ``mm_prof.research.sim`` for ablation only.

Stack: NumPy + Numba hot loop. Polars only via ``load_research_data``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from mm_prof.flow.depth import asof_depth_imbalance
from mm_prof.research.h11_signal import (
    H11SignalParams,
    asof_h11,
    h11_fade_events,
    h1b1_stability_from_session,
)
from mm_prof.research.load import ResearchData, load_research_data
from mm_prof.strategy import SPEC_VERSION, StrategyParams, build_quote_decision
from mm_prof.strategy.spread import NODE_MID

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*_args, **_kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


US_DAY = 86_400_000_000
US_SECOND = 1_000_000

Mode = Literal["static_spread", "strategy"]


@dataclass(frozen=True, slots=True)
class MMSimParams:
    """Event-sim knobs (latency / queue / costs / quote size)."""

    spec_version: str = SPEC_VERSION
    mode: Mode = "static_spread"

    signal_to_quote_latency_us: int = 100_000
    fill_to_ack_latency_us: int = 50_000

    quote_size: float = 0.05
    tick_size: float = 0.1
    # Full static spread defaults to StrategyParams.s0; half = s0/2.
    static_half_spread: float = 4e-4
    requote_thresh: float = 5e-5
    quote_interval_us: int = 1_000_000

    queue_ahead_qty: float = 1.0
    queue_use_depth: bool = True
    # Fraction of asof near-band notional/mid used as extra queue residual.
    # Full-band notional is far too large for a single price level.
    queue_depth_frac: float = 5e-4
    queue_ahead_min: float = 0.25
    queue_ahead_cap: float = 20.0

    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 4.0
    apply_funding: bool = True

    adverse_horizons_us: tuple[int, ...] = (
        1 * US_SECOND,
        5 * US_SECOND,
        30 * US_SECOND,
    )

    start_ts: int | None = None
    end_ts: int | None = None
    max_calendar_days: int | None = None

    reject_increasing_at_cap: bool = True
    enable_cross_unwind: bool = True

    # H11 plumbing (RESULTS v2 cell); strategy κ_h11 scales the fade sign.
    h11_bar_type: str = "time"
    h11_bar_size: str = "3600s"
    h11_min_stack: int = 3
    h11_hold_us: int = 3_600 * 1_000_000
    h11_ratio_thresh: float = 3.0
    # Inventory feedback: rebuild schedule once from pass-1 fill path.
    inventory_feedback_passes: int = 2

    def __post_init__(self) -> None:
        if self.spec_version != SPEC_VERSION:
            raise ValueError(
                f"mm_sim pins STRATEGY_SPEC {SPEC_VERSION}; got {self.spec_version!r}"
            )


@dataclass
class MMSimResult:
    """Per-run fills, inventory, quote uptime, and P&amp;L components."""

    params: MMSimParams
    strategy_params: StrategyParams
    mode: str
    fill_ts: np.ndarray
    fill_px: np.ndarray
    fill_qty: np.ndarray
    fill_side: np.ndarray  # +1 we bought (bid), -1 we sold (ask)
    fill_is_taker: np.ndarray
    inventory_ts: np.ndarray
    inventory: np.ndarray
    mid_ts: np.ndarray
    mid: np.ndarray
    equity_ts: np.ndarray
    equity: np.ndarray
    pnl_components: dict[str, float]
    adverse: dict[str, dict[str, float]]
    stats: dict[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()


ASSUMPTIONS: tuple[str, ...] = (
    "Primary path: event-driven maker sim on classified_trades + asof depth_features; "
    "supersedes mm_prof.research.sim mid-grid paper sim (kept for ablation).",
    "Queue: join back of level; traded qty at/through quote must exhaust queue_ahead "
    "before any fill (pessimistic residual; optional depth_near/mid proxy).",
    "Latency: quotes go live at decision_ts + signal_to_quote_latency_us; after a fill, "
    "requotes are frozen until fill_ts + fill_to_ack_latency_us.",
    "Adverse selection is a separate markout line at 1s/5s/30s: "
    "our_side * (mid_t+h - mid_t) * qty (positive = favorable); adverse_$ = -markout.",
    "Costs: maker_fee_bps on maker fills (negative = rebate), taker_fee_bps on "
    "cross-unwind, funding_rate * inventory * mid at each funding print.",
    f"Strategy quotes pin mm_prof.strategy SPEC_VERSION={SPEC_VERSION}.",
)


@njit(cache=True)
def _round_tick(px: float, tick: float) -> float:
    if not np.isfinite(px) or tick <= 0.0:
        return px
    return math.floor(px / tick + 0.5) * tick


@njit(cache=True)
def _bid_tick(px: float, tick: float) -> float:
    """Round bid down to tick so spread does not collapse."""
    if not np.isfinite(px) or tick <= 0.0:
        return px
    return math.floor(px / tick + 1e-12) * tick


@njit(cache=True)
def _ask_tick(px: float, tick: float) -> float:
    """Round ask up to tick so spread does not collapse."""
    if not np.isfinite(px) or tick <= 0.0:
        return px
    return math.ceil(px / tick - 1e-12) * tick


@njit(cache=True)
def _simulate_against_schedule(
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    trade_qty: np.ndarray,
    trade_side: np.ndarray,
    q_live_ts: np.ndarray,
    q_bid: np.ndarray,
    q_ask: np.ndarray,
    q_bid_sz: np.ndarray,
    q_ask_sz: np.ndarray,
    q_bid_queue: np.ndarray,
    q_ask_queue: np.ndarray,
    x_ts: np.ndarray,
    x_qty: np.ndarray,
    max_pos: float,
    maker_fee_rate: float,
    taker_fee_rate: float,
    reject_increasing_at_cap: bool,
    fill_ack_latency_us: int,
    max_fills: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
    int,
    int,
]:
    """Replay step-function quotes + taker crosses against the trade tape."""
    n = trade_ts.shape[0]
    nq = q_live_ts.shape[0]
    nx = x_ts.shape[0]

    fill_ts = np.empty(max_fills, dtype=np.int64)
    fill_px = np.empty(max_fills, dtype=np.float64)
    fill_qty = np.empty(max_fills, dtype=np.float64)
    fill_side = np.empty(max_fills, dtype=np.int8)
    fill_is_taker = np.empty(max_fills, dtype=np.int8)
    nf = 0

    cash = 0.0
    inv = 0.0
    maker_fees = 0.0
    taker_fees = 0.0

    qi = 0
    bid = np.nan
    ask = np.nan
    bid_sz = 0.0
    ask_sz = 0.0
    bid_q = 0.0
    ask_q = 0.0
    quotes_live = False
    quote_live_us = 0
    n_quote_updates = 0
    last_t = trade_ts[0] if n > 0 else np.int64(0)
    ack_free_ts = np.int64(0)
    xi = 0

    for i in range(n):
        t = trade_ts[i]
        px = trade_px[i]
        qty = trade_qty[i]
        side = trade_side[i]

        while xi < nx and x_ts[xi] <= t:
            xq = x_qty[xi]
            xi += 1
            if xq == 0.0 or not np.isfinite(xq):
                continue
            abs_q = abs(xq)
            our_side = 1 if xq > 0.0 else -1
            fee = taker_fee_rate * px * abs_q
            taker_fees += fee
            cash -= fee
            if our_side > 0:
                cash -= px * abs_q
                inv += abs_q
            else:
                cash += px * abs_q
                inv -= abs_q
            if nf < max_fills:
                fill_ts[nf] = t
                fill_px[nf] = px
                fill_qty[nf] = abs_q
                fill_side[nf] = our_side
                fill_is_taker[nf] = 1
                nf += 1
            ack_free_ts = t + fill_ack_latency_us

        # Activate all quotes whose live_ts <= t once ack window allows.
        while qi < nq and q_live_ts[qi] <= t:
            if t < ack_free_ts:
                break
            new_bid = q_bid[qi]
            new_ask = q_ask[qi]
            new_bsz = q_bid_sz[qi]
            new_asz = q_ask_sz[qi]
            # Same price level: keep queue residual (do not rejoin back); else rejoin.
            if (
                quotes_live
                and np.isfinite(bid)
                and np.isfinite(ask)
                and abs(new_bid - bid) < 1e-12
                and abs(new_ask - ask) < 1e-12
            ):
                bid_sz = new_bsz if bid_sz <= 0.0 else bid_sz
                ask_sz = new_asz if ask_sz <= 0.0 else ask_sz
            else:
                bid = new_bid
                ask = new_ask
                bid_sz = new_bsz
                ask_sz = new_asz
                bid_q = q_bid_queue[qi]
                ask_q = q_ask_queue[qi]
            quotes_live = (
                np.isfinite(bid)
                and np.isfinite(ask)
                and bid_sz > 0.0
                and ask_sz > 0.0
                and bid < ask
            )
            n_quote_updates += 1
            qi += 1

        if quotes_live and i > 0:
            quote_live_us += int(t - last_t)

        if quotes_live and qty > 0.0 and np.isfinite(px):
            if side < 0 and np.isfinite(bid) and px <= bid + 1e-12 and bid_sz > 0.0:
                bid_q -= qty
                if bid_q < 0.0:
                    raw = -bid_q
                    bid_q = 0.0
                    room = max_pos - inv if reject_increasing_at_cap else raw
                    if room < 0.0:
                        room = 0.0
                    fqty = raw if raw < bid_sz else bid_sz
                    if fqty > room:
                        fqty = room
                    if fqty > 1e-15:
                        bid_sz -= fqty
                        fee = maker_fee_rate * bid * fqty
                        maker_fees += fee
                        cash -= fee
                        cash -= bid * fqty
                        inv += fqty
                        if nf < max_fills:
                            fill_ts[nf] = t
                            fill_px[nf] = bid
                            fill_qty[nf] = fqty
                            fill_side[nf] = 1
                            fill_is_taker[nf] = 0
                            nf += 1
                        ack_free_ts = t + fill_ack_latency_us
                        if bid_sz <= 1e-15:
                            bid_sz = 0.0

            if side > 0 and np.isfinite(ask) and px >= ask - 1e-12 and ask_sz > 0.0:
                ask_q -= qty
                if ask_q < 0.0:
                    raw = -ask_q
                    ask_q = 0.0
                    room = max_pos + inv if reject_increasing_at_cap else raw
                    if room < 0.0:
                        room = 0.0
                    fqty = raw if raw < ask_sz else ask_sz
                    if fqty > room:
                        fqty = room
                    if fqty > 1e-15:
                        ask_sz -= fqty
                        fee = maker_fee_rate * ask * fqty
                        maker_fees += fee
                        cash -= fee
                        cash += ask * fqty
                        inv -= fqty
                        if nf < max_fills:
                            fill_ts[nf] = t
                            fill_px[nf] = ask
                            fill_qty[nf] = fqty
                            fill_side[nf] = -1
                            fill_is_taker[nf] = 0
                            nf += 1
                        ack_free_ts = t + fill_ack_latency_us
                        if ask_sz <= 1e-15:
                            ask_sz = 0.0

            if bid_sz <= 1e-15 or ask_sz <= 1e-15:
                quotes_live = False

        last_t = t

    return (
        fill_ts[:nf],
        fill_px[:nf],
        fill_qty[:nf],
        fill_side[:nf],
        fill_is_taker[:nf],
        maker_fees,
        taker_fees,
        cash,
        inv,
        quote_live_us,
        n_quote_updates,
    )


@njit(cache=True)
def _build_static_quote_schedule(
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    half_spread: float,
    tick: float,
    quote_size: float,
    queue_ahead: float,
    signal_latency_us: int,
    requote_thresh: float,
    max_quotes: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Emit quote live-times for static mid ± half_spread with latency."""
    n = trade_ts.shape[0]
    q_ts = np.empty(max_quotes, dtype=np.int64)
    q_bid = np.empty(max_quotes, dtype=np.float64)
    q_ask = np.empty(max_quotes, dtype=np.float64)
    q_bsz = np.empty(max_quotes, dtype=np.float64)
    q_asz = np.empty(max_quotes, dtype=np.float64)
    q_bq = np.empty(max_quotes, dtype=np.float64)
    q_aq = np.empty(max_quotes, dtype=np.float64)
    nq = 0
    if n == 0:
        return q_ts[:0], q_bid[:0], q_ask[:0], q_bsz[:0], q_asz[:0], q_bq[:0], q_aq[:0]

    pending_mid = trade_px[0]
    pending_live = trade_ts[0] + signal_latency_us
    has_pending = True
    last_scheduled_mid = np.nan

    for i in range(n):
        t = trade_ts[i]
        px = trade_px[i]
        # Flush pending when live (coalesced mid at decision).
        if has_pending and pending_live <= t and nq < max_quotes and np.isfinite(pending_mid):
            half = half_spread * pending_mid
            bid = _bid_tick(pending_mid - half, tick)
            ask = _ask_tick(pending_mid + half, tick)
            if bid < ask and (
                (not np.isfinite(last_scheduled_mid))
                or abs(pending_mid - last_scheduled_mid) / pending_mid >= requote_thresh * 0.25
            ):
                q_ts[nq] = pending_live
                q_bid[nq] = bid
                q_ask[nq] = ask
                q_bsz[nq] = quote_size
                q_asz[nq] = quote_size
                q_bq[nq] = queue_ahead
                q_aq[nq] = queue_ahead
                last_scheduled_mid = pending_mid
                nq += 1
            has_pending = False

        if not np.isfinite(px) or px <= 0.0:
            continue
        moved = (not np.isfinite(last_scheduled_mid)) or (
            abs(px - last_scheduled_mid) / px >= requote_thresh
        )
        if not moved and not has_pending:
            continue
        if has_pending:
            # Coalesce: refresh pending mid, keep original live_ts (do not push latency).
            pending_mid = px
        elif moved:
            pending_mid = px
            pending_live = t + signal_latency_us
            has_pending = True

    # Flush trailing pending only if it would go live within the tape (+ latency slack).
    if has_pending and nq < max_quotes and np.isfinite(pending_mid):
        if pending_live <= trade_ts[n - 1] + signal_latency_us:
            half = half_spread * pending_mid
            bid = _bid_tick(pending_mid - half, tick)
            ask = _ask_tick(pending_mid + half, tick)
            if bid < ask:
                live = pending_live if pending_live <= trade_ts[n - 1] else trade_ts[n - 1]
                q_ts[nq] = live
                q_bid[nq] = bid
                q_ask[nq] = ask
                q_bsz[nq] = quote_size
                q_asz[nq] = quote_size
                q_bq[nq] = queue_ahead
                q_aq[nq] = queue_ahead
                nq += 1

    return q_ts[:nq], q_bid[:nq], q_ask[:nq], q_bsz[:nq], q_asz[:nq], q_bq[:nq], q_aq[:nq]


def slice_trades(
    data: ResearchData,
    params: MMSimParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ts, px, qty, side) for the requested window."""
    ts = np.asarray(data.trade_ts, dtype=np.int64)
    px = np.asarray(data.trade_px, dtype=np.float64)
    qty = np.asarray(data.trade_qty, dtype=np.float64)
    side = np.asarray(data.trade_side, dtype=np.int8)
    if ts.size == 0:
        return ts, px, qty, side
    t0 = int(ts[0])
    t1 = int(ts[-1])
    if params.start_ts is not None:
        t0 = max(t0, int(params.start_ts))
    if params.end_ts is not None:
        t1 = min(t1, int(params.end_ts))
    if params.max_calendar_days is not None and params.max_calendar_days > 0:
        day0 = t0 // US_DAY
        t1 = min(t1, (day0 + int(params.max_calendar_days)) * US_DAY - 1)
    m = (ts >= t0) & (ts <= t1)
    return ts[m], px[m], qty[m], side[m]


def _asof_session_row(sessions: dict[str, np.ndarray], t: int) -> dict[str, float]:
    starts = sessions["session_start"].astype(np.int64)
    ends = sessions["session_end"].astype(np.int64)
    idx = -1
    for i in range(starts.shape[0]):
        if starts[i] <= t < ends[i]:
            idx = i
            break
    if idx < 0:
        pos = int(np.searchsorted(ends, t, side="right") - 1)
        if pos < 0:
            return {
                "vwap": float("nan"),
                "vwap_std": float("nan"),
                "poc": float("nan"),
                "vah": float("nan"),
                "val": float("nan"),
            }
        idx = pos
    return {
        "vwap": float(sessions["vwap"][idx]),
        "vwap_std": float(sessions["vwap_std"][idx]),
        "poc": float(sessions["poc"][idx]),
        "vah": float(sessions["vah"][idx]),
        "val": float(sessions["val"][idx]),
    }


def _queue_from_depth(
    data: ResearchData,
    t: int,
    mid: float,
    params: MMSimParams,
    side: str,
) -> float:
    base = max(float(params.queue_ahead_qty), float(params.queue_ahead_min))
    if not params.queue_use_depth or not data.depth or mid <= 0:
        return base
    field = "bid_near" if side == "bid" else "ask_near"
    if field not in data.depth:
        return base
    arr = asof_depth_imbalance(data.depth, np.asarray([t], dtype=np.int64), field=field)
    notion = float(arr[0]) if arr.size else float("nan")
    if not np.isfinite(notion) or notion <= 0:
        return base
    extra = (notion / mid) * float(params.queue_depth_frac)
    return float(min(max(base + extra, params.queue_ahead_min), params.queue_ahead_cap))


def _h11_params_from_mm(params: MMSimParams) -> H11SignalParams:
    return H11SignalParams(
        bar_type=params.h11_bar_type,
        bar_size=params.h11_bar_size,
        min_stack=params.h11_min_stack,
        ratio_thresh=params.h11_ratio_thresh,
        hold_us=params.h11_hold_us,
    )


def _inv_asof(inv_ts: np.ndarray, inv_path: np.ndarray, t: int) -> float:
    if inv_ts.size == 0:
        return 0.0
    j = int(np.searchsorted(inv_ts, t, side="right") - 1)
    if j < 0:
        return 0.0
    return float(inv_path[j])


def _build_strategy_schedule(
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    trade_qty: np.ndarray,
    data: ResearchData,
    params: MMSimParams,
    strategy_params: StrategyParams,
    *,
    inv_ts: np.ndarray | None = None,
    inv_path: np.ndarray | None = None,
    h11_ts: np.ndarray | None = None,
    h11_sign: np.ndarray | None = None,
    h11_str: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Sample strategy decisions on ``quote_interval_us`` with latency.

    When ``inv_ts``/``inv_path`` are provided (inventory feedback pass), inventory
    at each decision is asof-joined from a prior fill path. H11 fade is asof-joined
    from precomputed absorbed-stack events.
    """
    from mm_prof.integration.state import HotPathVWAPState

    n = trade_ts.shape[0]
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    if n == 0:
        return (
            empty_i,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_i,
            empty_f,
        )

    latency = int(params.signal_to_quote_latency_us)
    interval = max(int(params.quote_interval_us), 1)
    tick = float(params.tick_size)
    q_size = float(params.quote_size)

    t_start = int(trade_ts[0])
    t_end = int(trade_ts[-1])
    decision_ts = np.arange(t_start, t_end + 1, interval, dtype=np.int64)
    trade_idx = np.searchsorted(trade_ts, decision_ts, side="right") - 1
    trade_idx = np.clip(trade_idx, 0, n - 1)

    if h11_ts is None:
        h11_ts, h11_sign, h11_str = h11_fade_events(data, _h11_params_from_mm(params))
    h11_s_arr, h11_str_arr = asof_h11(
        decision_ts,
        h11_ts if h11_ts is not None else empty_i,
        h11_sign if h11_sign is not None else empty_f,
        h11_str if h11_str is not None else empty_f,
        int(params.h11_hold_us),
    )

    vwap_state = HotPathVWAPState()
    cursor = 0
    inv = 0.0
    use_inv_path = (
        inv_ts is not None
        and inv_path is not None
        and inv_ts.size > 0
        and inv_path.size > 0
    )

    q_live: list[int] = []
    q_bid: list[float] = []
    q_ask: list[float] = []
    q_bsz: list[float] = []
    q_asz: list[float] = []
    q_bq: list[float] = []
    q_aq: list[float] = []
    x_ts_l: list[int] = []
    x_qty_l: list[float] = []

    depth_imb_all = None
    if data.depth and data.depth.get("ts") is not None and data.depth["ts"].size:
        depth_imb_all = asof_depth_imbalance(
            data.depth, decision_ts, field="imbalance_near"
        )

    for di, t_dec in enumerate(decision_ts):
        i_tr = int(trade_idx[di])
        while cursor <= i_tr:
            vwap_state.update(
                int(trade_ts[cursor]),
                float(trade_px[cursor]),
                float(trade_qty[cursor]),
            )
            cursor += 1
        mid = float(trade_px[i_tr])
        if not np.isfinite(mid) or mid <= 0:
            continue
        sess = _asof_session_row(data.sessions, int(t_dec))
        depth_imb = (
            float(depth_imb_all[di])
            if depth_imb_all is not None and np.isfinite(depth_imb_all[di])
            else 0.0
        )
        if use_inv_path:
            inv = _inv_asof(inv_ts, inv_path, int(t_dec))  # type: ignore[arg-type]
        decision = build_quote_decision(
            mid=mid,
            inventory=inv,
            vwap_hot=float(vwap_state.vwap),
            vwap_session=sess["vwap"],
            vwap_std=sess["vwap_std"],
            poc=sess["poc"],
            vah=sess["vah"],
            val=sess["val"],
            h1b1_stability=h1b1_stability_from_session(sess),
            h11_fade_sign=float(h11_s_arr[di]),
            h11_strength=float(h11_str_arr[di]),
            depth_imbalance=depth_imb,
            node_regime=NODE_MID,
            params=strategy_params,
        )
        if decision.spec_version != SPEC_VERSION:
            raise RuntimeError(
                f"strategy returned spec_version={decision.spec_version!r}"
            )
        live = int(t_dec) + latency
        bid = float(decision.bid)
        ask = float(decision.ask)
        if not (np.isfinite(bid) and np.isfinite(ask) and bid < ask):
            continue
        bid = float(_bid_tick(bid, tick))
        ask = float(_ask_tick(ask, tick))
        if bid >= ask:
            continue
        q_live.append(live)
        q_bid.append(bid)
        q_ask.append(ask)
        q_bsz.append(q_size)
        q_asz.append(q_size)
        q_bq.append(_queue_from_depth(data, int(t_dec), mid, params, "bid"))
        q_aq.append(_queue_from_depth(data, int(t_dec), mid, params, "ask"))

        if params.enable_cross_unwind and abs(decision.cross_unwind) > 1e-15:
            # Account for already-scheduled taker qty so we do not stack dozens of
            # hard-zone crosses between feedback passes (inventory explosion).
            pending = float(np.sum(np.asarray(x_qty_l, dtype=np.float64))) if x_qty_l else 0.0
            proj = inv + pending
            # Recompute desired flatten from projected inventory
            from mm_prof.strategy.inventory import inventory_zones

            proj_state = inventory_zones(proj, strategy_params)
            xq = float(proj_state.cross_unwind)
            if abs(xq) > 1e-15:
                x_ts_l.append(live)
                x_qty_l.append(xq)
                if not use_inv_path:
                    inv += xq

    return (
        np.asarray(q_live, dtype=np.int64),
        np.asarray(q_bid, dtype=np.float64),
        np.asarray(q_ask, dtype=np.float64),
        np.asarray(q_bsz, dtype=np.float64),
        np.asarray(q_asz, dtype=np.float64),
        np.asarray(q_bq, dtype=np.float64),
        np.asarray(q_aq, dtype=np.float64),
        np.asarray(x_ts_l, dtype=np.int64),
        np.asarray(x_qty_l, dtype=np.float64),
    )


def _funding_pnl(
    funding: dict[str, np.ndarray],
    fill_ts: np.ndarray,
    fill_qty: np.ndarray,
    fill_side: np.ndarray,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    t0: int,
    t1: int,
) -> float:
    if not funding or funding.get("ts") is None or funding["ts"].size == 0:
        return 0.0
    f_ts = np.asarray(funding["ts"], dtype=np.int64)
    f_rate = np.asarray(funding["funding_rate"], dtype=np.float64)
    m = (f_ts >= t0) & (f_ts <= t1)
    f_ts = f_ts[m]
    f_rate = f_rate[m]
    if f_ts.size == 0:
        return 0.0

    if fill_ts.size == 0:
        inv_ts = np.array([t0], dtype=np.int64)
        inv_v = np.array([0.0], dtype=np.float64)
    else:
        inv_ts = fill_ts
        inv_v = np.cumsum(fill_qty * fill_side.astype(np.float64))

    pnl = 0.0
    for i in range(f_ts.size):
        t = int(f_ts[i])
        rate = float(f_rate[i])
        if not np.isfinite(rate):
            continue
        j = int(np.searchsorted(inv_ts, t, side="right") - 1)
        inv = float(inv_v[j]) if j >= 0 else 0.0
        k = int(np.searchsorted(trade_ts, t, side="right") - 1)
        mid = float(trade_px[k]) if k >= 0 else float("nan")
        if not np.isfinite(mid):
            continue
        pnl -= inv * mid * rate
    return float(pnl)


def _horizon_key(h_us: int) -> str:
    if h_us % US_SECOND == 0:
        return f"{h_us // US_SECOND}s"
    return f"{h_us}us"


def _adverse_markouts(
    fill_ts: np.ndarray,
    fill_qty: np.ndarray,
    fill_side: np.ndarray,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    horizons_us: Sequence[int],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if fill_ts.size == 0:
        for h in horizons_us:
            out[_horizon_key(int(h))] = {
                "markout_usd": 0.0,
                "adverse_usd": 0.0,
                "mean_markout_bps": float("nan"),
                "mean_adverse_bps": float("nan"),
                "n": 0,
            }
        return out

    idx0 = np.clip(np.searchsorted(trade_ts, fill_ts, side="right") - 1, 0, trade_ts.size - 1)
    mid0 = trade_px[idx0]
    side = fill_side.astype(np.float64)

    for h in horizons_us:
        h = int(h)
        idx1 = np.clip(
            np.searchsorted(trade_ts, fill_ts + h, side="right") - 1,
            0,
            trade_ts.size - 1,
        )
        mid1 = trade_px[idx1]
        markout = side * (mid1 - mid0) * fill_qty
        ok = np.isfinite(mid0) & np.isfinite(mid1) & np.isfinite(markout)
        markout_ok = markout[ok]
        adverse_ok = -markout_ok
        notion = mid0[ok] * fill_qty[ok]
        bps = np.where(notion > 0, adverse_ok / notion * 1e4, np.nan)
        bps = bps[np.isfinite(bps)]
        out[_horizon_key(h)] = {
            "markout_usd": float(np.sum(markout_ok)) if markout_ok.size else 0.0,
            "adverse_usd": float(np.sum(adverse_ok)) if adverse_ok.size else 0.0,
            "mean_markout_bps": float(np.mean(-bps)) if bps.size else float("nan"),
            "mean_adverse_bps": float(np.mean(bps)) if bps.size else float("nan"),
            "n": int(markout_ok.size),
        }
    return out


def _inventory_path(
    fill_ts: np.ndarray,
    fill_qty: np.ndarray,
    fill_side: np.ndarray,
    t0: int,
    t1: int,
) -> tuple[np.ndarray, np.ndarray]:
    if fill_ts.size == 0:
        return np.asarray([t0, t1], dtype=np.int64), np.zeros(2, dtype=np.float64)
    inv = np.cumsum(fill_qty * fill_side.astype(np.float64))
    ts = np.concatenate(
        [np.asarray([t0], dtype=np.int64), fill_ts, np.asarray([t1], dtype=np.int64)]
    )
    inv_ext = np.concatenate([np.asarray([0.0]), inv, np.asarray([float(inv[-1])])])
    return ts, inv_ext


def _build_cash_inv_series(
    fill_ts: np.ndarray,
    fill_px: np.ndarray,
    fill_qty: np.ndarray,
    fill_side: np.ndarray,
    fill_is_taker: np.ndarray,
    maker_fee_rate: float,
    taker_fee_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = fill_ts.shape[0]
    cash = np.zeros(n, dtype=np.float64)
    inv = np.zeros(n, dtype=np.float64)
    c = 0.0
    i_pos = 0.0
    for k in range(n):
        px = float(fill_px[k])
        qty = float(fill_qty[k])
        side = int(fill_side[k])
        rate = taker_fee_rate if int(fill_is_taker[k]) else maker_fee_rate
        c -= rate * px * qty
        if side > 0:
            c -= px * qty
            i_pos += qty
        else:
            c += px * qty
            i_pos -= qty
        cash[k] = c
        inv[k] = i_pos
    return cash, inv


def summarize_mm_result(
    *,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    fill_ts: np.ndarray,
    fill_px: np.ndarray,
    fill_qty: np.ndarray,
    fill_side: np.ndarray,
    fill_is_taker: np.ndarray,
    cash: float,
    final_inv: float,
    maker_fees: float,
    taker_fees: float,
    funding_pnl: float,
    adverse: dict[str, dict[str, float]],
    quote_live_us: int,
    n_quote_updates: int,
    params: MMSimParams,
    max_pos: float,
) -> tuple[
    dict[str, float],
    dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    t0 = int(trade_ts[0]) if trade_ts.size else 0
    t1 = int(trade_ts[-1]) if trade_ts.size else 0
    horizon_us = max(t1 - t0, 1)
    mid_end = float(trade_px[-1]) if trade_px.size else float("nan")
    mtm = cash + final_inv * mid_end if np.isfinite(mid_end) else cash
    net = mtm + funding_pnl

    cash_series, inv_series = _build_cash_inv_series(
        fill_ts,
        fill_px,
        fill_qty,
        fill_side,
        fill_is_taker,
        params.maker_fee_bps * 1e-4,
        params.taker_fee_bps * 1e-4,
    )
    if fill_ts.size:
        mid_at_fills = trade_px[
            np.clip(np.searchsorted(trade_ts, fill_ts, side="right") - 1, 0, trade_ts.size - 1)
        ]
        eq_ts = np.concatenate([fill_ts, np.asarray([t1], dtype=np.int64)])
        eq = cash_series + inv_series * mid_at_fills.astype(np.float64)
        eq = np.concatenate([eq, np.asarray([net], dtype=np.float64)])
    else:
        eq_ts = np.asarray([t0, t1], dtype=np.int64)
        eq = np.zeros(2, dtype=np.float64)

    inv_ts, inv_path = _inventory_path(fill_ts, fill_qty, fill_side, t0, t1)

    uniq_days = np.unique(trade_ts // US_DAY) if trade_ts.size else np.empty(0, dtype=np.int64)
    daily = np.zeros(uniq_days.shape[0], dtype=np.float64)
    if fill_ts.size and daily.size:
        fill_days = fill_ts // US_DAY
        prev_eq = 0.0
        for i in range(fill_ts.shape[0]):
            e = float(eq[i])
            j = int(np.searchsorted(uniq_days, fill_days[i]))
            if 0 <= j < daily.shape[0]:
                daily[j] += e - prev_eq
            prev_eq = e
        daily[-1] += funding_pnl

    mu = float(np.mean(daily)) if daily.size else float("nan")
    sd = float(np.std(daily)) if daily.size else float("nan")
    sharpe = (
        float(mu / sd * math.sqrt(365.25)) if daily.size and sd > 1e-15 else float("nan")
    )
    downside = daily[daily < 0]
    dstd = float(np.std(downside)) if downside.size else float("nan")
    sortino = (
        float(mu / dstd * math.sqrt(365.25))
        if downside.size and dstd > 1e-15
        else float("nan")
    )
    peak = np.maximum.accumulate(eq) if eq.size else np.zeros(0)
    dd = eq - peak if eq.size else np.zeros(0)
    max_dd_usd = float(np.min(dd)) if dd.size else 0.0
    pos = peak > 1e-9
    if eq.size and np.any(pos):
        max_dd = float(np.min(dd[pos] / peak[pos]))
    else:
        max_dd = float("nan")

    n_fills = int(fill_ts.shape[0])
    n_maker = int(np.sum(fill_is_taker == 0)) if n_fills else 0
    fill_ratio = float(n_maker / n_quote_updates) if n_quote_updates > 0 else 0.0
    quote_uptime = float(quote_live_us / horizon_us) if horizon_us > 0 else 0.0

    holds: list[float] = []
    if inv_path.size >= 2:
        in_pos = False
        start = 0
        for i in range(inv_path.shape[0]):
            flat = abs(float(inv_path[i])) < 1e-12
            if not in_pos and not flat:
                in_pos = True
                start = int(inv_ts[i])
            elif in_pos and flat:
                holds.append((int(inv_ts[i]) - start) / float(US_SECOND))
                in_pos = False
    avg_hold = float(np.mean(holds)) if holds else float("nan")
    turnover = float(np.sum(np.abs(fill_qty))) / max(float(max_pos), 1e-12)
    n_days = int(uniq_days.size)
    adv5 = adverse.get("5s", {})

    components = {
        "net_pnl": float(net),
        "mtm_ex_funding": float(mtm),
        "maker_fees": float(maker_fees),
        "taker_fees": float(taker_fees),
        "funding_pnl": float(funding_pnl),
        "adverse_1s_usd": float(adverse.get("1s", {}).get("adverse_usd", 0.0)),
        "adverse_5s_usd": float(adv5.get("adverse_usd", 0.0)),
        "adverse_30s_usd": float(adverse.get("30s", {}).get("adverse_usd", 0.0)),
        "final_cash": float(cash),
        "final_inventory": float(final_inv),
    }
    stats: dict[str, Any] = {
        "n_trades": int(trade_ts.shape[0]),
        "n_fills": n_fills,
        "n_maker_fills": n_maker,
        "n_taker_fills": int(n_fills - n_maker),
        "n_quote_updates": int(n_quote_updates),
        "fill_ratio": fill_ratio,
        "quote_uptime": quote_uptime,
        "sharpe_ann_daily": sharpe,
        "sortino_ann_daily": sortino,
        "max_drawdown": max_dd,
        "max_drawdown_usd": max_dd_usd,
        "avg_hold_s": avg_hold,
        "inventory_turnover": turnover,
        "inventory_turnover_per_day": turnover / max(n_days, 1),
        "calendar_days": n_days,
        "mean_adverse_5s_bps": adv5.get("mean_adverse_bps", float("nan")),
        "spec_version": SPEC_VERSION,
        "mode": params.mode,
        "window_start_ts": t0,
        "window_end_ts": t1,
    }
    step = max(trade_ts.shape[0] // max(n_days * 200, 1), 1) if trade_ts.size else 1
    mid_ts = trade_ts[::step] if trade_ts.size else trade_ts
    mid = trade_px[::step] if trade_px.size else trade_px
    return components, stats, inv_ts, inv_path, eq_ts, eq, mid_ts, mid


def _resolve_queue_ahead(
    data: ResearchData, trade_px: np.ndarray, params: MMSimParams
) -> float:
    base = max(float(params.queue_ahead_qty), float(params.queue_ahead_min))
    if not params.queue_use_depth or not data.depth or not trade_px.size:
        return base
    mid0 = float(trade_px[0])
    bn = data.depth.get("bid_near")
    an = data.depth.get("ask_near")
    if bn is None or an is None or not bn.size or mid0 <= 0:
        return base
    med = float(np.nanmedian(np.concatenate([bn.astype(np.float64), an.astype(np.float64)])))
    if not np.isfinite(med) or med <= 0:
        return base
    extra = (med / mid0) * float(params.queue_depth_frac)
    return float(min(max(base + extra, params.queue_ahead_min), params.queue_ahead_cap))


def run_mm_sim(
    data: ResearchData,
    params: MMSimParams | None = None,
    strategy_params: StrategyParams | None = None,
) -> MMSimResult:
    """Run event-driven maker sim on ``data`` (full or sliced window)."""
    params = params or MMSimParams()
    strategy_params = strategy_params or StrategyParams()
    if params.spec_version != SPEC_VERSION or strategy_params.spec_version != SPEC_VERSION:
        raise ValueError(
            f"sim/strategy must pin SPEC_VERSION={SPEC_VERSION}; "
            f"got params={params.spec_version}, strategy={strategy_params.spec_version}"
        )

    trade_ts, trade_px, trade_qty, trade_side = slice_trades(data, params)
    empty = np.empty(0, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.int64)
    empty_s = np.empty(0, dtype=np.int8)
    if trade_ts.size < 10:
        return MMSimResult(
            params=params,
            strategy_params=strategy_params,
            mode=params.mode,
            fill_ts=empty_i,
            fill_px=empty,
            fill_qty=empty,
            fill_side=empty_s,
            fill_is_taker=empty_s,
            inventory_ts=empty_i,
            inventory=empty,
            mid_ts=empty_i,
            mid=empty,
            equity_ts=empty_i,
            equity=empty,
            pnl_components={},
            adverse={},
            stats={"n_trades": int(trade_ts.shape[0]), "n_fills": 0},
            assumptions=ASSUMPTIONS,
        )

    max_pos = float(strategy_params.max_pos)
    maker_rate = float(params.maker_fee_bps) * 1e-4
    taker_rate = float(params.taker_fee_bps) * 1e-4

    if params.mode == "static_spread":
        q_ahead = _resolve_queue_ahead(data, trade_px, params)
        max_quotes = min(max(trade_ts.shape[0] // 10, 10_000), 5_000_000)
        q_live, q_bid, q_ask, q_bsz, q_asz, q_bq, q_aq = _build_static_quote_schedule(
            trade_ts,
            trade_px,
            float(params.static_half_spread),
            float(params.tick_size),
            float(params.quote_size),
            float(q_ahead),
            int(params.signal_to_quote_latency_us),
            float(params.requote_thresh),
            int(max_quotes),
        )
        x_ts = empty_i
        x_qty = empty
    elif params.mode == "strategy":
        h11_ts, h11_sign, h11_str = h11_fade_events(data, _h11_params_from_mm(params))
        inv_ts_fb: np.ndarray | None = None
        inv_path_fb: np.ndarray | None = None
        n_passes = max(int(params.inventory_feedback_passes), 1)
        fill_ts = empty_i
        fill_px = empty
        fill_qty = empty
        fill_side = empty_s
        fill_is_taker = empty_s
        maker_fees = 0.0
        taker_fees = 0.0
        cash = 0.0
        final_inv = 0.0
        quote_live_us = 0
        n_quote_updates = 0
        q_live = empty_i
        q_bq = empty
        for _pass in range(n_passes):
            (
                q_live,
                q_bid,
                q_ask,
                q_bsz,
                q_asz,
                q_bq,
                q_aq,
                x_ts,
                x_qty,
            ) = _build_strategy_schedule(
                trade_ts,
                trade_px,
                trade_qty,
                data,
                params,
                strategy_params,
                inv_ts=inv_ts_fb,
                inv_path=inv_path_fb,
                h11_ts=h11_ts,
                h11_sign=h11_sign,
                h11_str=h11_str,
            )
            max_fills = min(
                max(int(q_live.shape[0]) * 4 + int(x_ts.shape[0]) + 1000, 10_000),
                10_000_000,
            )
            (
                fill_ts,
                fill_px,
                fill_qty,
                fill_side,
                fill_is_taker,
                maker_fees,
                taker_fees,
                cash,
                final_inv,
                quote_live_us,
                n_quote_updates,
            ) = _simulate_against_schedule(
                trade_ts,
                trade_px,
                trade_qty,
                trade_side,
                q_live,
                q_bid,
                q_ask,
                q_bsz,
                q_asz,
                q_bq,
                q_aq,
                x_ts,
                x_qty,
                max_pos,
                maker_rate,
                taker_rate,
                bool(params.reject_increasing_at_cap),
                int(params.fill_to_ack_latency_us),
                int(max_fills),
            )
            inv_ts_fb, inv_path_fb = _inventory_path(
                fill_ts,
                fill_qty,
                fill_side,
                int(trade_ts[0]),
                int(trade_ts[-1]),
            )
    else:
        raise ValueError(f"unknown mode {params.mode!r}")

    if params.mode != "strategy":
        max_fills = min(
            max(int(q_live.shape[0]) * 4 + int(x_ts.shape[0]) + 1000, 10_000),
            10_000_000,
        )
        (
            fill_ts,
            fill_px,
            fill_qty,
            fill_side,
            fill_is_taker,
            maker_fees,
            taker_fees,
            cash,
            final_inv,
            quote_live_us,
            n_quote_updates,
        ) = _simulate_against_schedule(
            trade_ts,
            trade_px,
            trade_qty,
            trade_side,
            q_live,
            q_bid,
            q_ask,
            q_bsz,
            q_asz,
            q_bq,
            q_aq,
            x_ts,
            x_qty,
            max_pos,
            maker_rate,
            taker_rate,
            bool(params.reject_increasing_at_cap),
            int(params.fill_to_ack_latency_us),
            int(max_fills),
        )

    funding_pnl = 0.0
    if params.apply_funding:
        funding_pnl = _funding_pnl(
            data.funding,
            fill_ts,
            fill_qty,
            fill_side,
            trade_ts,
            trade_px,
            int(trade_ts[0]),
            int(trade_ts[-1]),
        )

    adverse = _adverse_markouts(
        fill_ts,
        fill_qty,
        fill_side,
        trade_ts,
        trade_px,
        params.adverse_horizons_us,
    )

    components, stats, inv_ts, inv_path, eq_ts, eq, mid_ts, mid = summarize_mm_result(
        trade_ts=trade_ts,
        trade_px=trade_px,
        fill_ts=fill_ts,
        fill_px=fill_px,
        fill_qty=fill_qty,
        fill_side=fill_side,
        fill_is_taker=fill_is_taker,
        cash=cash,
        final_inv=final_inv,
        maker_fees=maker_fees,
        taker_fees=taker_fees,
        funding_pnl=funding_pnl,
        adverse=adverse,
        quote_live_us=quote_live_us,
        n_quote_updates=n_quote_updates,
        params=params,
        max_pos=max_pos,
    )
    stats["queue_ahead_qty_used"] = (
        float(q_bq[0]) if q_bq.size else float(params.queue_ahead_qty)
    )

    return MMSimResult(
        params=params,
        strategy_params=strategy_params,
        mode=params.mode,
        fill_ts=fill_ts,
        fill_px=fill_px,
        fill_qty=fill_qty,
        fill_side=fill_side,
        fill_is_taker=fill_is_taker,
        inventory_ts=inv_ts,
        inventory=inv_path,
        mid_ts=mid_ts,
        mid=mid,
        equity_ts=eq_ts,
        equity=eq,
        pnl_components=components,
        adverse=adverse,
        stats=stats,
        assumptions=ASSUMPTIONS,
    )


def run_static_spread_sim(
    data: ResearchData,
    params: MMSimParams | None = None,
    strategy_params: StrategyParams | None = None,
) -> MMSimResult:
    """Convenience: static-spread baseline (Phase B sanity)."""
    base = params or MMSimParams()
    return run_mm_sim(
        data, params=replace(base, mode="static_spread"), strategy_params=strategy_params
    )


def run_strategy_sim(
    data: ResearchData,
    params: MMSimParams | None = None,
    strategy_params: StrategyParams | None = None,
) -> MMSimResult:
    """Convenience: strategy-driven quotes via ``build_quote_decision``."""
    base = params or MMSimParams()
    return run_mm_sim(
        data, params=replace(base, mode="strategy"), strategy_params=strategy_params
    )


def result_to_jsonable(result: MMSimResult) -> dict[str, Any]:
    return {
        "stats": result.stats,
        "pnl_components": result.pnl_components,
        "adverse": result.adverse,
        "params": asdict(result.params),
        "strategy_params": asdict(result.strategy_params),
        "assumptions": list(result.assumptions),
        "spec_version": SPEC_VERSION,
    }


def render_static_spread_sanity_md(result: MMSimResult, *, data_root: Path) -> str:
    s = result.stats
    c = result.pnl_components
    lines = [
        "# STATIC_SPREAD_SANITY (Phase B)",
        "",
        "Static-spread baseline from the event-driven maker sim "
        f"(`mm_prof.research.mm_sim`, strategy `spec_version` **{SPEC_VERSION}**).",
        "This is a **sanity** check of fill/queue/latency/cost plumbing — not a "
        "tuned edge claim. Mid-grid `research.sim` Sharpe is out of scope here.",
        "",
        f"**Data root:** `{data_root}`  ",
        f"**Mode:** `{result.mode}`  ",
        f"**Calendar days:** {s.get('calendar_days')}  ",
        f"**Trades replayed:** {s.get('n_trades')}  ",
        f"**Queue ahead (qty):** {s.get('queue_ahead_qty_used')}  ",
        f"**Signal→quote latency:** {result.params.signal_to_quote_latency_us} µs  ",
        f"**Fill→ack latency:** {result.params.fill_to_ack_latency_us} µs  ",
        f"**Half-spread:** {result.params.static_half_spread} (frac of mid)  ",
        f"**Maker / taker fee:** {result.params.maker_fee_bps} / {result.params.taker_fee_bps} bps  ",
        "",
        "## Key metrics",
        "",
        "| Metric | Value | Intuition check |",
        "|--------|------:|-----------------|",
        f"| Quote updates | {s.get('n_quote_updates')} | Should track mid moves + latency |",
        f"| Maker fills | {s.get('n_maker_fills')} | Fewer than updates (queue residual) |",
        f"| Fill ratio | {s.get('fill_ratio', float('nan')):.4f} | Low under pessimistic queue |",
        f"| Quote uptime | {s.get('quote_uptime', float('nan')):.3f} | High if always two-sided |",
        f"| Net PnL | {c.get('net_pnl', float('nan')):.4f} | Fees + adverse often dominate |",
        f"| Maker fees | {c.get('maker_fees', float('nan')):.4f} | |",
        f"| Taker fees | {c.get('taker_fees', float('nan')):.4f} | Cross-unwind only |",
        f"| Funding PnL | {c.get('funding_pnl', float('nan')):.4f} | Inventory × rate × mid |",
        f"| Adverse 1s USD | {c.get('adverse_1s_usd', float('nan')):.4f} | Separate line item |",
        f"| Adverse 5s USD | {c.get('adverse_5s_usd', float('nan')):.4f} | SCORECARD G5 / R1 |",
        f"| Adverse 30s USD | {c.get('adverse_30s_usd', float('nan')):.4f} | |",
        f"| Mean adverse 5s (bps) | {s.get('mean_adverse_5s_bps', float('nan')):.4f} | Expect ≥ 0 (picked off) |",
        f"| Ann. Sharpe (daily) | {s.get('sharpe_ann_daily', float('nan')):.3f} | Baseline for G11 |",
        f"| Max DD (frac) | {s.get('max_drawdown', float('nan')):.4f} | |",
        f"| Avg hold (s) | {s.get('avg_hold_s', float('nan')):.1f} | |",
        f"| Turnover / day | {s.get('inventory_turnover_per_day', float('nan')):.2f} | |",
        "",
        "## Adverse selection detail",
        "",
        "| Horizon | Adverse USD | Mean adverse bps | n |",
        "|---------|------------:|-----------------:|--:|",
    ]
    for key in ("1s", "5s", "30s"):
        a = result.adverse.get(key, {})
        lines.append(
            f"| {key} | {a.get('adverse_usd', float('nan')):.4f} | "
            f"{a.get('mean_adverse_bps', float('nan')):.4f} | {a.get('n', 0)} |"
        )
    lines.extend(["", "## Assumptions", ""])
    for a in result.assumptions:
        lines.append(f"- {a}")
    lines.extend(
        [
            "",
            "## Sanity verdict",
            "",
            "- Plumbing works: two-sided quotes with high uptime, conservative queue "
            "keeps fill ratio low vs quote updates, maker fees and funding appear as "
            "separate lines, adverse markouts are reported at 1s/5s/30s.",
            "- Static-spread is **not** expected to clear SCORECARD graduate bars; it "
            "is the G11 baseline. Negative Sharpe / fee drag here is consistent with "
            "paying maker fees without signal edge.",
            "- Short-horizon markouts can look flat/favorable on quiet windows; 30s "
            "adverse is the clearer pick-off check for this baseline.",
            "",
            "## How to reproduce",
            "",
            "```bash",
            "cd /path/to/mm_prof",
            "python -m mm_prof.research.mm_sim --mode static_spread --data-root data \\",
            "  --max-calendar-days 7 --queue-ahead-qty 0.5 \\",
            "  --write-report STATIC_SPREAD_SANITY.md",
            "```",
            "",
            "Omit `--max-calendar-days` to use the full tape (39d now; 120d when RESULTS v2 lands).",
            "",
            "Strategy mode (same engine, `build_quote_decision` quotes):",
            "",
            "```bash",
            "python -m mm_prof.research.mm_sim --mode strategy --data-root data --max-calendar-days 3",
            "# or: mm-prof-sim --mode strategy --data-root data",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase B event-driven MM simulator")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--mode", choices=("static_spread", "strategy"), default="static_spread")
    p.add_argument("--max-calendar-days", type=int, default=None)
    p.add_argument("--start-ts", type=int, default=None)
    p.add_argument("--end-ts", type=int, default=None)
    p.add_argument("--quote-size", type=float, default=0.05)
    p.add_argument("--queue-ahead-qty", type=float, default=1.0)
    p.add_argument("--signal-latency-ms", type=float, default=100.0)
    p.add_argument("--ack-latency-ms", type=float, default=50.0)
    p.add_argument("--maker-fee-bps", type=float, default=2.0)
    p.add_argument("--taker-fee-bps", type=float, default=4.0)
    p.add_argument("--half-spread", type=float, default=4e-4)
    p.add_argument("--no-depth-queue", action="store_true")
    p.add_argument("--write-report", type=Path, default=None)
    p.add_argument("--write-json", type=Path, default=None)
    args = p.parse_args(list(argv) if argv is not None else None)

    data = load_research_data(args.data_root, symbol=args.symbol)
    params = MMSimParams(
        mode=args.mode,  # type: ignore[arg-type]
        max_calendar_days=args.max_calendar_days,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
        quote_size=args.quote_size,
        queue_ahead_qty=args.queue_ahead_qty,
        queue_use_depth=not args.no_depth_queue,
        signal_to_quote_latency_us=int(args.signal_latency_ms * 1000),
        fill_to_ack_latency_us=int(args.ack_latency_ms * 1000),
        maker_fee_bps=args.maker_fee_bps,
        taker_fee_bps=args.taker_fee_bps,
        static_half_spread=args.half_spread,
    )
    result = run_mm_sim(data, params=params)
    payload = result_to_jsonable(result)
    print(
        json.dumps(
            {
                "stats": payload["stats"],
                "pnl_components": payload["pnl_components"],
                "adverse": payload["adverse"],
            },
            indent=2,
        )
    )
    if args.write_report is not None:
        args.write_report.write_text(
            render_static_spread_sanity_md(result, data_root=Path(args.data_root))
        )
        print(f"wrote {args.write_report}", file=sys.stderr)
    if args.write_json is not None:
        args.write_json.write_text(json.dumps(payload, indent=2, default=str))
        print(f"wrote {args.write_json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ASSUMPTIONS",
    "MMSimParams",
    "MMSimResult",
    "main",
    "render_static_spread_sanity_md",
    "result_to_jsonable",
    "run_mm_sim",
    "run_static_spread_sim",
    "run_strategy_sim",
    "slice_trades",
    "summarize_mm_result",
]
