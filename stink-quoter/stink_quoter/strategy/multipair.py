"""Multipair stink-quote backtest with shared inventory.

Assumption (preferred paper path)
---------------------------------
- Each fill is sized with ``equity_usd`` (default $100) risk knobs.
- ``max_positions=1`` is **global** across pairs: only one open lot at a time.
- More fills come from rotating into whichever pair dumps, not from shallower depth.

Also supports independent per-pair runs and an equal-risk combine (equity/N).

``max_base_qty`` from BTC paper defaults is cleared — it is coin-unit specific
and would crush alt sizing; ``max_notional`` / risk budgets remain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .exit_logic import ExitBook, evaluate_exit_with_fill, init_exit_book, needs_hvn_levels
from .sizing import compute_size, open_book_risk_usd, position_risk_usd
from .sim import (
    BacktestResult,
    DenseBars,
    FILL_MODES,
    _compute_features,
    _minutes_to_bars,
    _placement_is_profile,
    fill_touches,
    run_backtest,
    rung_armed,
)
from .stink import StinkParams, paper_params

# Optional research arm filter: ctx → size multiplier (0=skip, 0.5=half, 1=full).
EntrySizeMultFn = Callable[[Mapping[str, Any]], float]


DEFAULT_PAIRS: tuple[str, ...] = (
    "XBTUSD",
    "ETHUSD",
    "SOLUSD",
    "XRPUSD",
    "HYPEUSD",
    "ADAUSD",
    "LINKUSD",
)


def multipair_paper_params(*, equity_usd: float | None = None) -> StinkParams:
    """Paper / multipair defaults: tuned gates + risk sizing, no BTC qty cap."""
    p = paper_params(equity_usd=equity_usd)
    return p.with_updates(max_base_qty=None)


@dataclass(slots=True)
class MultiPosition:
    pair: str
    fill_i: int  # pair-local bar index
    fill_ts: int
    fill_px: float
    size: float
    depth: float
    exit_ts: int
    exit_i: int = -1
    exit_px: float = float("nan")
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_bps: float = 0.0
    exit_book: ExitBook | None = None
    orig_size: float = 0.0
    entry_id: int = 0  # groups scale-out slices


@dataclass(slots=True)
class PairState:
    pair: str
    bars: DenseBars
    feat: Any
    profile_limits: np.ndarray | None
    ts_index: dict[int, int]
    hvn_levels: np.ndarray | None = None


@dataclass(slots=True)
class MultipairResult:
    params: StinkParams
    pairs: list[str]
    mode: str  # "global_max1" | "independent" | "equal_risk"
    fills: int
    wins: int
    losses: int
    win_rate: float
    net_pnl_usd: float
    avg_pnl_bps: float
    sharpe_like: float
    max_dd_usd: float
    avg_hold_m: float
    avg_risk_usd: float
    avg_size: float
    avg_notional: float
    per_pair: dict[str, dict[str, float | int]]
    positions: list[MultiPosition] = field(default_factory=list)
    equity_usd: np.ndarray = field(default_factory=lambda: np.empty(0))
    equity_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    notes: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "pairs": list(self.pairs),
            "fills": self.fills,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "net_pnl_usd": self.net_pnl_usd,
            "avg_pnl_bps": self.avg_pnl_bps,
            "sharpe_like": self.sharpe_like,
            "max_dd_usd": self.max_dd_usd,
            "avg_hold_m": self.avg_hold_m,
            "avg_risk_usd": self.avg_risk_usd,
            "avg_size": self.avg_size,
            "avg_notional": self.avg_notional,
            "per_pair": self.per_pair,
            "notes": self.notes,
        }


def _metrics_from_pnls(
    pnl_usd: np.ndarray,
    pnl_bps: np.ndarray,
    *,
    holds_m: np.ndarray | None = None,
    risks: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    notionals: np.ndarray | None = None,
    equity: np.ndarray | None = None,
) -> dict[str, float | int]:
    fills = int(pnl_usd.shape[0])
    wins = int(np.sum(pnl_usd > 0)) if fills else 0
    losses = int(np.sum(pnl_usd <= 0)) if fills else 0
    win_rate = wins / fills if fills else 0.0
    avg_bps = float(np.mean(pnl_bps)) if fills else 0.0
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    if equity is not None and len(equity):
        peak = np.maximum.accumulate(equity)
        max_dd = float((equity - peak).min())
    else:
        max_dd = 0.0
    return {
        "fills": fills,
        "wins": wins,
        "losses": losses,
        "win_rate": float(win_rate),
        "net_pnl_usd": float(pnl_usd.sum()) if fills else 0.0,
        "avg_pnl_bps": avg_bps,
        "sharpe_like": float(sharpe),
        "max_dd_usd": max_dd,
        "avg_hold_m": float(np.mean(holds_m)) if holds_m is not None and fills else 0.0,
        "avg_risk_usd": float(np.mean(risks)) if risks is not None and fills else 0.0,
        "avg_size": float(np.mean(sizes)) if sizes is not None and fills else 0.0,
        "avg_notional": float(np.mean(notionals)) if notionals is not None and fills else 0.0,
    }


def _result_row(res: BacktestResult) -> dict[str, float | int]:
    return {
        "fills": res.fills,
        "wins": res.wins,
        "losses": res.losses,
        "win_rate": res.win_rate,
        "net_pnl_usd": res.net_pnl_usd,
        "avg_pnl_bps": res.avg_pnl_bps,
        "sharpe_like": res.sharpe_like,
        "max_dd_usd": res.max_dd_usd,
        "avg_hold_m": res.avg_hold_m,
        "avg_risk_usd": res.avg_risk_usd,
        "avg_size": res.avg_size,
        "avg_notional": res.avg_notional,
    }


def prepare_pair(
    pair: str,
    bars: DenseBars,
    params: StinkParams,
    *,
    profile_limits: np.ndarray | None = None,
    hvn_levels: np.ndarray | None = None,
) -> PairState:
    if _placement_is_profile(params):
        if profile_limits is None:
            raise ValueError("profile_limits required for profile placement")
        if int(profile_limits.shape[0]) != len(bars):
            raise ValueError("profile_limits length must match bars")
    if needs_hvn_levels(params):
        if hvn_levels is None:
            raise ValueError("hvn_levels required for hvn/scale/soft exit modes")
        if int(hvn_levels.shape[0]) != len(bars):
            raise ValueError("hvn_levels length must match bars")
    feat = _compute_features(bars, params)
    ts_index = {int(t): i for i, t in enumerate(bars.ts.tolist())}
    return PairState(
        pair=pair,
        bars=bars,
        feat=feat,
        profile_limits=profile_limits,
        ts_index=ts_index,
        hvn_levels=hvn_levels,
    )


def spot_arm_context_features(
    st: PairState,
    *,
    j: int,
    depth: float,
    mid: float,
    ref: float,
) -> dict[str, Any]:
    """Causal arm-time features for spot fee-hurdle / EV filters (long-only)."""
    feat = st.feat
    k = max(0, int(j) - 1)  # completed-bar parity with futures live fee hurdle
    flow_share = float(feat.sell_share5[k]) if k < len(feat.sell_share5) else 0.0
    flow_ratio = float(feat.sell_ratio[k]) if k < len(feat.sell_ratio) else 0.0
    flow_vol = float(feat.flow_vol5[k]) if k < len(feat.flow_vol5) else 0.0
    rv = float(feat.rv[k]) if np.isfinite(feat.rv[k]) else float("nan")
    rv_thr = float(feat.rv_thr)
    rv_ratio = float(rv / rv_thr) if (np.isfinite(rv) and rv_thr > 0) else float("nan")
    hour = int(feat.hours[k]) if k < len(feat.hours) else 0
    dd = float((ref - mid) / ref) if ref > 0 else float("nan")
    return {
        "pair": st.pair,
        "side": "long",
        "depth": float(depth),
        "mid": float(mid),
        "ref": float(ref),
        "rv": rv,
        "rv_thr": rv_thr,
        "rv_ratio": rv_ratio,
        "hour": hour,
        "us_hour": int(14 <= hour < 21),
        "flow_share": flow_share,
        "flow_ratio": flow_ratio,
        "log_flow_ratio": float(np.log1p(max(flow_ratio, 0.0))),
        "flow_vol": flow_vol,
        "log_flow_vol": float(np.log1p(max(flow_vol, 0.0))),
        "dd": dd,
        "j": int(j),
        "side_short": 0.0,
    }


def run_multipair_backtest(
    pair_states: Sequence[PairState],
    params: StinkParams | None = None,
    *,
    max_positions_global: int | None = None,
    fill_mode: str = "bar_low",
    entry_size_mult: EntrySizeMultFn | None = None,
) -> MultipairResult:
    """Walk the union of pair timestamps with a shared open-position book.

    ``entry_size_mult`` (optional): research arm filter. Called with
    :func:`spot_arm_context_features` at the fill bar; return 0 to skip,
    0.5 for half size, 1 for full. Default ``None`` preserves live/sim parity.
    """
    p = params or multipair_paper_params()
    p.validate()
    fill_mode = fill_mode.lower().strip()
    if fill_mode not in FILL_MODES:
        raise ValueError(f"unknown fill_mode: {fill_mode!r}; expected one of {FILL_MODES}")
    size_mult_fn = entry_size_mult
    states = list(pair_states)
    if not states:
        empty = MultipairResult(
            params=p,
            pairs=[],
            mode="global_max1",
            fills=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            net_pnl_usd=0.0,
            avg_pnl_bps=0.0,
            sharpe_like=0.0,
            max_dd_usd=0.0,
            avg_hold_m=0.0,
            avg_risk_usd=0.0,
            avg_size=0.0,
            avg_notional=0.0,
            per_pair={},
            notes="no pairs",
        )
        return empty

    cap = int(max_positions_global if max_positions_global is not None else p.max_positions)
    if cap < 1:
        raise ValueError("max_positions_global must be >= 1")

    # Shared timeline = union of all pair bar timestamps (sorted).
    ts_set: set[int] = set()
    for st in states:
        ts_set.update(int(t) for t in st.bars.ts.tolist())
    shared_ts = np.asarray(sorted(ts_set), dtype=np.int64)
    n = len(shared_ts)

    bm = max(1, int(states[0].bars.bar_minutes))
    warmup_bars = _minutes_to_bars(p.warmup_m, bm)
    exit_secs = int(p.exit_horizon_m) * 60
    depths = np.asarray(p.depths, dtype=np.float64)
    size_frac = np.asarray(p.size_fractions, dtype=np.float64)
    n_rungs = len(depths)
    fee = p.fee_bps * 1e-4
    use_profile = _placement_is_profile(p)

    open_pos: list[MultiPosition] = []
    closed: list[MultiPosition] = []
    equity = np.zeros(n, dtype=np.float64)
    realized = 0.0
    next_entry_id = 1
    use_hvn_exit = needs_hvn_levels(p)

    def _realize_multi(
        pos: MultiPosition,
        *,
        j: int,
        exit_ts: int,
        px: float,
        size: float,
        reason: str,
    ) -> MultiPosition:
        notional_in = pos.fill_px * size
        notional_out = px * size
        pnl = (px - pos.fill_px) * size - fee * (notional_in + notional_out)
        return MultiPosition(
            pair=pos.pair,
            fill_i=pos.fill_i,
            fill_ts=pos.fill_ts,
            fill_px=pos.fill_px,
            size=float(size),
            depth=pos.depth,
            exit_ts=int(exit_ts),
            exit_i=j,
            exit_px=float(px),
            exit_reason=reason,
            pnl_usd=float(pnl),
            pnl_bps=float(pnl / max(notional_in, 1e-12) * 1e4),
            orig_size=pos.orig_size or pos.size,
            entry_id=pos.entry_id,
        )

    for i, ts in enumerate(shared_ts):
        tsi = int(ts)

        # --- exits ---
        still: list[MultiPosition] = []
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = st.ts_index.get(tsi)
            if j is None:
                still.append(pos)
                continue
            book = pos.exit_book or ExitBook(peak_px=pos.fill_px)
            slices = evaluate_exit_with_fill(
                p,
                book,
                fill_px=pos.fill_px,
                high=float(st.bars.high[j]),
                low=float(st.bars.low[j]),
                close=float(st.bars.close[j]),
                timed_out=(tsi >= pos.exit_ts),
            )
            pos.exit_book = book
            remaining = float(pos.size)
            for slc in slices:
                qty = remaining * float(slc.size_frac)
                if qty <= 0:
                    continue
                lot = _realize_multi(
                    pos, j=j, exit_ts=tsi, px=float(slc.px), size=qty, reason=slc.reason
                )
                realized += lot.pnl_usd
                closed.append(lot)
                remaining -= qty
            pos.size = remaining
            if remaining > 1e-16:
                still.append(pos)
        open_pos = still

        # --- fills (global inventory) ---
        if len(open_pos) < cap:
            open_risk = open_book_risk_usd([(pos.size, pos.fill_px) for pos in open_pos], p)
            for st in states:
                if len(open_pos) >= cap:
                    break
                j = st.ts_index.get(tsi)
                if j is None or j < warmup_bars:
                    continue
                ref = st.feat.ref_high[j]
                if not (np.isfinite(ref) and ref > 0):
                    continue
                mid = float(st.bars.close[j])
                rv_i = float(st.feat.rv[j]) if np.isfinite(st.feat.rv[j]) else float("nan")
                hvn_row = (
                    st.hvn_levels[j]
                    if use_hvn_exit and st.hvn_levels is not None
                    else None
                )

                def _append_lot(limit: float, depth: float, sf: float) -> bool:
                    nonlocal open_risk, next_entry_id
                    sm = 1.0
                    if size_mult_fn is not None:
                        ctx = spot_arm_context_features(
                            st, j=j, depth=float(depth), mid=mid, ref=float(ref)
                        )
                        sm = float(size_mult_fn(ctx))
                        if not np.isfinite(sm) or sm <= 0.0:
                            return False
                    dec = compute_size(
                        p,
                        limit_px=limit,
                        mid_px=mid,
                        depth=depth,
                        size_fraction=sf,
                        hour=int(st.feat.hours[j]),
                        rv=rv_i,
                        rv_thr=float(st.feat.rv_thr),
                        n_open=len(open_pos),
                        open_risk_usd=open_risk,
                    )
                    qty = float(dec.size) * float(sm)
                    if qty <= 0:
                        return False
                    book = init_exit_book(
                        p,
                        fill_px=float(limit),
                        ref_high=float(ref),
                        hvn_levels_row=hvn_row,
                    )
                    open_pos.append(
                        MultiPosition(
                            pair=st.pair,
                            fill_i=j,
                            fill_ts=tsi,
                            fill_px=float(limit),
                            size=qty,
                            depth=depth,
                            exit_ts=tsi + exit_secs,
                            exit_book=book,
                            orig_size=qty,
                            entry_id=next_entry_id,
                        )
                    )
                    next_entry_id += 1
                    open_risk = open_book_risk_usd(
                        [(pos.size, pos.fill_px) for pos in open_pos], p
                    )
                    return True

                if use_profile:
                    if not rung_armed(j, 0, 1, st.feat, p, close=mid):
                        continue
                    assert st.profile_limits is not None
                    limit = float(st.profile_limits[j])
                    if not fill_touches(st.bars, j, limit, fill_mode=fill_mode):
                        continue
                    depth = float((ref - limit) / ref)
                    _append_lot(limit, depth, float(size_frac[0]))
                else:
                    order = np.argsort(depths)
                    for rung in order:
                        if len(open_pos) >= cap:
                            break
                        if not rung_armed(j, int(rung), n_rungs, st.feat, p, close=mid):
                            continue
                        depth = float(depths[rung])
                        limit = float(ref * (1.0 - depth))
                        if not fill_touches(st.bars, j, limit, fill_mode=fill_mode):
                            continue
                        _append_lot(limit, depth, float(size_frac[rung]))

        # --- MTM ---
        mtm = realized
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = st.ts_index.get(tsi)
            px = float(st.bars.close[j]) if j is not None else pos.fill_px
            mtm += (px - pos.fill_px) * pos.size
        equity[i] = mtm

    # Force-close leftovers at last available close for that pair.
    if open_pos:
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = len(st.bars) - 1
            lot = _realize_multi(
                pos,
                j=j,
                exit_ts=int(st.bars.ts[j]),
                px=float(st.bars.close[j]),
                size=float(pos.size),
                reason="eod",
            )
            realized += lot.pnl_usd
            closed.append(lot)
        open_pos = []
        if n:
            equity[-1] = realized

    # Aggregate scale-out slices → one trade per entry_id.
    from collections import defaultdict

    groups: dict[int, list[MultiPosition]] = defaultdict(list)
    for c in closed:
        groups[int(c.entry_id) if c.entry_id else id(c)].append(c)
    trade_closed: list[MultiPosition] = []
    for eid in sorted(groups):
        lots = groups[eid]
        usd = float(sum(c.pnl_usd for c in lots))
        sz = float(sum(c.size for c in lots))
        fill_px = float(lots[0].fill_px)
        notional_in = fill_px * sz
        last = max(lots, key=lambda c: (c.exit_ts, c.exit_i))
        trade_closed.append(
            MultiPosition(
                pair=lots[0].pair,
                fill_i=lots[0].fill_i,
                fill_ts=lots[0].fill_ts,
                fill_px=fill_px,
                size=sz,
                depth=lots[0].depth,
                exit_ts=last.exit_ts,
                exit_i=last.exit_i,
                exit_px=last.exit_px,
                exit_reason="+".join(dict.fromkeys(c.exit_reason for c in lots)),
                pnl_usd=usd,
                pnl_bps=float(usd / max(notional_in, 1e-12) * 1e4),
                orig_size=sz,
                entry_id=eid,
            )
        )
    closed = trade_closed

    pnl_usd = np.asarray([c.pnl_usd for c in closed], dtype=np.float64)
    pnl_bps = np.asarray([c.pnl_bps for c in closed], dtype=np.float64)
    holds = np.asarray(
        [(c.exit_ts - c.fill_ts) / 60.0 for c in closed], dtype=np.float64
    )
    risks = np.asarray(
        [position_risk_usd(c.size, c.fill_px, p) for c in closed], dtype=np.float64
    )
    sizes = np.asarray([c.size for c in closed], dtype=np.float64)
    notionals = np.asarray([c.size * c.fill_px for c in closed], dtype=np.float64)
    agg = _metrics_from_pnls(
        pnl_usd,
        pnl_bps,
        holds_m=holds,
        risks=risks,
        sizes=sizes,
        notionals=notionals,
        equity=equity,
    )

    per_pair: dict[str, dict[str, float | int]] = {}
    for pair in [s.pair for s in states]:
        mask = [c for c in closed if c.pair == pair]
        pu = np.asarray([c.pnl_usd for c in mask], dtype=np.float64)
        pb = np.asarray([c.pnl_bps for c in mask], dtype=np.float64)
        hm = np.asarray([(c.exit_ts - c.fill_ts) / 60.0 for c in mask], dtype=np.float64)
        rk = np.asarray([position_risk_usd(c.size, c.fill_px, p) for c in mask], dtype=np.float64)
        sz = np.asarray([c.size for c in mask], dtype=np.float64)
        nt = np.asarray([c.size * c.fill_px for c in mask], dtype=np.float64)
        # Pair equity: only that pair's closed PnL path is approximate; use trade sum DD=0.
        per_pair[pair] = _metrics_from_pnls(pu, pb, holds_m=hm, risks=rk, sizes=sz, notionals=nt)

    return MultipairResult(
        params=p,
        pairs=[s.pair for s in states],
        mode="global_max1",
        fills=int(agg["fills"]),
        wins=int(agg["wins"]),
        losses=int(agg["losses"]),
        win_rate=float(agg["win_rate"]),
        net_pnl_usd=float(agg["net_pnl_usd"]),
        avg_pnl_bps=float(agg["avg_pnl_bps"]),
        sharpe_like=float(agg["sharpe_like"]),
        max_dd_usd=float(agg["max_dd_usd"]),
        avg_hold_m=float(agg["avg_hold_m"]),
        avg_risk_usd=float(agg["avg_risk_usd"]),
        avg_size=float(agg["avg_size"]),
        avg_notional=float(agg["avg_notional"]),
        per_pair=per_pair,
        positions=closed,
        equity_usd=equity,
        equity_ts=shared_ts,
        notes=(
            f"shared equity=${p.equity_usd:.0f}, max_positions={cap} global; "
            "sized with multipair_paper_params (max_base_qty=None)"
        ),
    )


def run_independent_pair(
    bars: DenseBars,
    params: StinkParams,
    *,
    profile_limits: np.ndarray | None = None,
    fill_mode: str = "bar_low",
) -> BacktestResult:
    """Single-pair backtest (same params; typically equity=$100 each)."""
    return run_backtest(bars, params, profile_limits=profile_limits, fill_mode=fill_mode)


def combine_equal_risk(
    pair_results: dict[str, BacktestResult],
    *,
    equity_total: float = 100.0,
) -> MultipairResult:
    """Sum independent runs that were sized at equity_total / N each.

    Does **not** enforce global max_positions — concurrent fills across pairs
    are allowed. MaxDD is sum of per-pair mark-to-market equities on an
    intersected timeline when possible; else sum of net PnL only.
    """
    pairs = list(pair_results.keys())
    n = len(pairs)
    if n == 0:
        p = multipair_paper_params(equity_usd=equity_total)
        return MultipairResult(
            params=p,
            pairs=[],
            mode="equal_risk",
            fills=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            net_pnl_usd=0.0,
            avg_pnl_bps=0.0,
            sharpe_like=0.0,
            max_dd_usd=0.0,
            avg_hold_m=0.0,
            avg_risk_usd=0.0,
            avg_size=0.0,
            avg_notional=0.0,
            per_pair={},
            notes="no pairs",
        )

    # Align equity curves on timestamp intersection (or union with 0 fill).
    ts_sets = [set(int(t) for t in r.equity_ts.tolist()) for r in pair_results.values()]
    common = set.intersection(*ts_sets) if ts_sets else set()
    if common:
        shared = np.asarray(sorted(common), dtype=np.int64)
        eq = np.zeros(len(shared), dtype=np.float64)
        for r in pair_results.values():
            idx = {int(t): i for i, t in enumerate(r.equity_ts.tolist())}
            for k, t in enumerate(shared):
                j = idx.get(int(t))
                if j is not None:
                    eq[k] += r.equity_usd[j]
    else:
        shared = np.empty(0, dtype=np.int64)
        eq = np.empty(0)

    all_bps: list[float] = []
    all_usd: list[float] = []
    holds: list[float] = []
    risks: list[float] = []
    sizes: list[float] = []
    notionals: list[float] = []
    per_pair = {k: _result_row(v) for k, v in pair_results.items()}
    for r in pair_results.values():
        all_usd.extend(float(x) for x in r.trade_pnl_usd.tolist())
        all_bps.extend(float(x) for x in r.trade_pnl_bps.tolist())
        if r.positions:
            bm = 1
            holds.extend(max(0, c.exit_i - c.fill_i) * bm for c in r.positions)
        risks.append(r.avg_risk_usd)
        sizes.append(r.avg_size)
        notionals.append(r.avg_notional)

    pu = np.asarray(all_usd, dtype=np.float64)
    pb = np.asarray(all_bps, dtype=np.float64)
    hm = np.asarray(holds, dtype=np.float64) if holds else None
    agg = _metrics_from_pnls(pu, pb, holds_m=hm, equity=eq if len(eq) else None)
    # avg risk/size/notional: mean of pair means (rough)
    base = next(iter(pair_results.values())).params
    return MultipairResult(
        params=base,
        pairs=pairs,
        mode="equal_risk",
        fills=int(agg["fills"]),
        wins=int(agg["wins"]),
        losses=int(agg["losses"]),
        win_rate=float(agg["win_rate"]),
        net_pnl_usd=float(agg["net_pnl_usd"]),
        avg_pnl_bps=float(agg["avg_pnl_bps"]),
        sharpe_like=float(agg["sharpe_like"]),
        max_dd_usd=float(agg["max_dd_usd"]),
        avg_hold_m=float(agg["avg_hold_m"]),
        avg_risk_usd=float(np.mean(risks)) if risks else 0.0,
        avg_size=float(np.mean(sizes)) if sizes else 0.0,
        avg_notional=float(np.mean(notionals)) if notionals else 0.0,
        per_pair=per_pair,
        equity_usd=eq,
        equity_ts=shared,
        notes=(
            f"independent sims at equity=${equity_total / n:.2f} each "
            f"(${equity_total:.0f}/N); concurrent positions allowed"
        ),
    )


def scaled_profile_bin_size(*, pair_mid: float, btc_mid: float, base_bin: float = 50.0) -> float:
    """Scale BTC $50 profile bins to roughly similar relative width."""
    if pair_mid <= 0 or btc_mid <= 0:
        return base_bin
    return float(max(base_bin * pair_mid / btc_mid, 1e-6))


def scaled_volume_v(*, pair_mid: float, btc_mid: float, base_v: float = 5.0) -> float:
    """Scale vol-bar threshold to similar USD notional (5 BTC ref)."""
    if pair_mid <= 0 or btc_mid <= 0:
        return base_v
    return float(max(base_v * btc_mid / pair_mid, 1e-9))
