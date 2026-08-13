"""Path-dependent paper / shadow simulation for Phase 2 survivors.

Translates RESULTS shortlist signals into long/short/flat exposure on a
regular mid grid, accumulates equity net of a fixed round-trip bps cost,
and supports small parameter grids for sensitivity plots.

Stack: NumPy (+ optional Numba for equity path). Polars only via
``load_research_data`` / ``load_stack_events``. No pandas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mm_prof.flow.depth import asof_depth_imbalance
from mm_prof.integration.paper import parse_results_survivors
from mm_prof.research.forward import (
    DEFAULT_ROUNDTRIP_BPS,
    event_grid,
    mid_at_or_after,
)
from mm_prof.research.load import (
    ResearchData,
    filter_bar_delta,
    load_research_data,
    load_stack_events,
)

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*_args, **_kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


# RESULTS v2 shortlist (post-ablation). Prefer parse_results_survivors(RESULTS.md).
DEFAULT_SURVIVORS: tuple[str, ...] = (
    "H1B.1",
    "H11",
)

US_DAY = 86_400_000_000
GRID_5M = 5 * 60 * 1_000_000
SECONDS_PER_YEAR = 365.25 * 24 * 3600.0


@dataclass(frozen=True)
class SimParams:
    """Paper-sim knobs. Neutral MM levers map to signed exposure + size scale."""

    signal_ids: tuple[str, ...] = DEFAULT_SURVIVORS
    grid_step_us: int = GRID_5M
    roundtrip_bps: float = DEFAULT_ROUNDTRIP_BPS
    # H4 — VWAP z reversion
    h4_z_thresh: float = 1.0
    # H11 — stacked imbalance fade (RESULTS winner cell as default)
    h11_bar_type: str = "time"
    h11_bar_size: str = "3600s"
    h11_min_stack: int = 3
    h11_j: int = 3
    h11_delta_bps: float = 5.0
    h11_m: int = 5
    h11_hold_steps: int = 3
    h11_ratio_thresh: float = 3.0
    # H8 — OI-conditioned delta divergence fade
    h8_bar_type: str = "tick"
    h8_bar_size: str = "500"
    h8_n: int = 20
    h8_m: int = 5
    h8_hold_steps: int = 3
    # DEPTH — book imbalance lean
    depth_abs_thresh: float = 0.15
    # H5 — lean toward nearest preferred untested zone
    h5_max_dist_bps: float = 25.0
    h5_zone_types: tuple[str, ...] = ("npoc", "gap", "tail")
    # H1B.1 — session POC / centroid as FV lean
    h1b1_z_thresh: float = 0.5
    # H3 — HVN/LVN size scale (spread regime → risk)
    h3_hvn_scale: float = 1.15
    h3_lvn_scale: float = 0.55
    h3_mid_scale: float = 1.0
    # H10 — wider prior VA → smaller size
    h10_width_ref: float = 0.01
    h10_min_scale: float = 0.35
    h10_max_scale: float = 1.25
    # Composition
    vote_threshold: float = 0.35
    max_position: float = 1.0


@dataclass
class SimResult:
    ts: np.ndarray
    mid: np.ndarray
    position: np.ndarray
    step_return: np.ndarray
    pnl: np.ndarray
    equity: np.ndarray
    drawdown: np.ndarray
    votes: dict[str, np.ndarray]
    scale: np.ndarray
    params: SimParams
    stats: dict[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()


def default_survivors(
    results_path: Path | str | None = None,
    *,
    fallback: Sequence[str] = DEFAULT_SURVIVORS,
) -> tuple[str, ...]:
    """Prefer live RESULTS.md / phase2_metrics.json shortlist when present."""
    if results_path is None:
        return tuple(fallback)
    path = Path(results_path)
    if not path.exists():
        return tuple(fallback)
    ids = parse_results_survivors(path)
    return tuple(ids) if ids else tuple(fallback)


def _as_str(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(str)


def _prior_session_at(sessions: dict[str, np.ndarray], t0: np.ndarray) -> dict[str, np.ndarray]:
    ends = sessions["session_end"].astype(np.int64)
    order = np.argsort(ends, kind="mergesort")
    ends_s = ends[order]
    t0 = np.asarray(t0, dtype=np.int64)
    pos = np.searchsorted(ends_s, t0, side="right") - 1
    idx = np.full(t0.shape, -1, dtype=np.int64)
    ok = pos >= 0
    idx[ok] = order[pos[ok]]
    return {"idx": idx, "ok": ok & (idx >= 0)}


def _current_session_at(sessions: dict[str, np.ndarray], t0: np.ndarray) -> dict[str, np.ndarray]:
    starts = sessions["session_start"].astype(np.int64)
    ends = sessions["session_end"].astype(np.int64)
    t0 = np.asarray(t0, dtype=np.int64)
    idx = np.full(t0.shape, -1, dtype=np.int64)
    for i in range(starts.shape[0]):
        m = (t0 >= starts[i]) & (t0 < ends[i]) & (idx < 0)
        idx[m] = i
    return {"idx": idx, "ok": idx >= 0}


def _bar_mid_proxy(data: ResearchData, bars: dict[str, np.ndarray]) -> np.ndarray:
    return mid_at_or_after(data.trade_ts, data.trade_px, bars["bar_end"].astype(np.int64))


@njit(cache=True)
def _equity_path(
    position: np.ndarray,
    step_return: np.ndarray,
    one_way_cost: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position[t-1] earns step_return[t]; turnover charged one-way cost."""
    n = position.shape[0]
    pnl = np.zeros(n, dtype=np.float64)
    equity = np.zeros(n, dtype=np.float64)
    drawdown = np.zeros(n, dtype=np.float64)
    peak = 0.0
    prev_pos = 0.0
    eq = 0.0
    for i in range(n):
        r = step_return[i]
        if i == 0 or not np.isfinite(r):
            gross = 0.0
        else:
            gross = prev_pos * r
        pos = position[i]
        if not np.isfinite(pos):
            pos = 0.0
        cost = abs(pos - prev_pos) * one_way_cost
        p = gross - cost
        pnl[i] = p
        eq += p
        equity[i] = eq
        if eq > peak:
            peak = eq
        drawdown[i] = eq - peak
        prev_pos = pos
    return pnl, equity, drawdown


def _apply_hold(event_ts: np.ndarray, event_sign: np.ndarray, grid_ts: np.ndarray, hold_steps: int) -> np.ndarray:
    """Scatter signed events onto a regular grid with a short hold window."""
    out = np.zeros(grid_ts.shape[0], dtype=np.float64)
    if event_ts.size == 0 or hold_steps <= 0:
        return out
    idx = np.searchsorted(grid_ts, event_ts, side="left")
    n = grid_ts.shape[0]
    for i in range(event_ts.shape[0]):
        j0 = int(idx[i])
        if j0 >= n:
            continue
        s = float(event_sign[i])
        if not np.isfinite(s) or s == 0.0:
            continue
        j1 = min(n, j0 + int(hold_steps))
        for j in range(j0, j1):
            # later events overwrite (path-dependent last-signal wins within hold)
            out[j] = s
    return out


def _vote_h4(
    data: ResearchData,
    t0: np.ndarray,
    mid: np.ndarray,
    z_thresh: float,
) -> np.ndarray:
    cur = _current_session_at(data.sessions, t0)
    idx = cur["idx"]
    ok = cur["ok"] & np.isfinite(mid)
    vwap = data.sessions["vwap"][idx]
    vstd = data.sessions["vwap_std"][idx]
    ok &= vstd > 0
    z = np.zeros(t0.shape[0], dtype=np.float64)
    z[ok] = (mid[ok] - vwap[ok]) / vstd[ok]
    vote = np.zeros(t0.shape[0], dtype=np.float64)
    strong = ok & (np.abs(z) >= float(z_thresh))
    vote[strong] = -np.sign(z[strong])
    return vote


def _vote_h1b1(
    data: ResearchData,
    t0: np.ndarray,
    mid: np.ndarray,
    z_thresh: float,
) -> np.ndarray:
    """Lean toward prior-session POC (FV location proxy; GMM won H1B.1 fits)."""
    prior = _prior_session_at(data.sessions, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    poc = data.sessions["poc"][idx]
    vstd = data.sessions["vwap_std"][idx]
    ok &= np.isfinite(poc) & (poc > 0)
    z = np.zeros(t0.shape[0], dtype=np.float64)
    denom = np.where(vstd > 0, vstd, poc * 0.001)
    z[ok] = (mid[ok] - poc[ok]) / denom[ok]
    vote = np.zeros(t0.shape[0], dtype=np.float64)
    strong = ok & (np.abs(z) >= float(z_thresh))
    vote[strong] = -np.sign(z[strong])
    return vote


def _vote_depth(
    data: ResearchData,
    t0: np.ndarray,
    abs_thresh: float,
) -> np.ndarray:
    vote = np.zeros(t0.shape[0], dtype=np.float64)
    if not data.depth or data.depth.get("ts") is None or data.depth["ts"].shape[0] < 2:
        return vote
    imb = asof_depth_imbalance(data.depth, t0, field="imbalance_near")
    ok = np.isfinite(imb) & (np.abs(imb) >= float(abs_thresh))
    vote[ok] = np.sign(imb[ok])
    return vote


def _vote_h5(
    data: ResearchData,
    t0: np.ndarray,
    mid: np.ndarray,
    max_dist_bps: float,
    zone_types: Sequence[str],
) -> np.ndarray:
    """Lean toward nearest still-untested zone center within distance band."""
    vote = np.zeros(t0.shape[0], dtype=np.float64)
    zones = data.zones
    if not zones or zones.get("create_ts") is None or zones["create_ts"].shape[0] == 0:
        return vote
    create = zones["create_ts"].astype(np.int64)
    fill = zones["fill_ts"].astype(np.int64)
    status = _as_str(zones["fill_status"])
    ztype = _as_str(zones["zone_type"])
    lo = zones["price_low"].astype(np.float64)
    hi = zones["price_high"].astype(np.float64)
    center = 0.5 * (lo + hi)
    allowed = np.isin(ztype, list(zone_types))
    active_base = allowed & ((status == "untested") | (status == "partial"))

    for i in range(t0.shape[0]):
        if not np.isfinite(mid[i]) or mid[i] <= 0:
            continue
        t = int(t0[i])
        m = active_base & (create <= t) & ((fill < 0) | (fill > t) | (status == "partial"))
        if not np.any(m):
            continue
        d = (center[m] - mid[i]) / mid[i]
        j = int(np.argmin(np.abs(d)))
        dist_bps = abs(float(d[j])) * 1e4
        if dist_bps <= float(max_dist_bps) and dist_bps > 0:
            vote[i] = float(np.sign(d[j]))
    return vote


def _scale_h3(
    data: ResearchData,
    t0: np.ndarray,
    mid: np.ndarray,
    params: SimParams,
) -> np.ndarray:
    """HVN → slightly larger size; LVN → cut size (wider justified spread)."""
    scale = np.full(t0.shape[0], params.h3_mid_scale, dtype=np.float64)
    profiles = data.profiles
    if not profiles or profiles.get("profile_id") is None:
        return scale
    pids = _as_str(profiles["profile_id"])
    store: dict[str, tuple[np.ndarray, np.ndarray, float, float, float]] = {}
    for pid in np.unique(pids):
        m = pids == pid
        vol = profiles["volume"][m]
        pr = profiles["price"][m]
        if vol.size == 0:
            continue
        med = float(np.median(vol))
        if not np.isfinite(med) or med <= 0:
            continue
        vn = vol / med
        store[str(pid)] = (
            pr,
            vol,
            med,
            float(np.quantile(vn, 0.2)),
            float(np.quantile(vn, 0.8)),
        )
    prior = _prior_session_at(data.sessions, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    for i in np.flatnonzero(ok):
        pid = str(data.sessions["session_id"][idx[i]])
        if pid not in store:
            continue
        pr, vol, med, q20, q80 = store[pid]
        j = int(np.argmin(np.abs(pr - mid[i])))
        vn = float(vol[j] / med)
        if vn >= q80:
            scale[i] = params.h3_hvn_scale
        elif vn <= q20:
            scale[i] = params.h3_lvn_scale
    return scale


def _scale_h10(data: ResearchData, t0: np.ndarray, params: SimParams) -> np.ndarray:
    """Inverse size vs prior-session VA width (vol regime)."""
    scale = np.ones(t0.shape[0], dtype=np.float64)
    prior = _prior_session_at(data.sessions, t0)
    idx = prior["idx"]
    ok = prior["ok"]
    vah = data.sessions["vah"][idx]
    val = data.sessions["val"][idx]
    poc = data.sessions["poc"][idx]
    width = np.full(t0.shape[0], np.nan, dtype=np.float64)
    good = ok & np.isfinite(vah) & np.isfinite(val) & np.isfinite(poc) & (poc > 0) & (vah > val)
    width[good] = (vah[good] - val[good]) / poc[good]
    ref = max(float(params.h10_width_ref), 1e-9)
    raw = ref / np.maximum(width, 1e-9)
    scale[good] = np.clip(raw[good], params.h10_min_scale, params.h10_max_scale)
    return scale


def _events_h11(data: ResearchData, params: SimParams) -> tuple[np.ndarray, np.ndarray]:
    """Absorbed stack fade events → (ts, sign) with sign = fade direction (+1 long)."""
    stacks = load_stack_events(
        data,
        params.h11_bar_type,
        params.h11_bar_size,
        min_stack_length=params.h11_min_stack,
    )
    if stacks.get("bar_end") is None or stacks["bar_end"].size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    ratio = stacks.get("imbalance_ratio")
    sel = np.arange(stacks["bar_end"].shape[0])
    if ratio is not None:
        rmask = np.asarray(ratio, dtype=np.float64) >= float(params.h11_ratio_thresh)
        sel = np.flatnonzero(rmask)
        if sel.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    bars = filter_bar_delta(data.bar_delta, params.h11_bar_type, params.h11_bar_size)
    mid = _bar_mid_proxy(data, bars)
    bar_index = bars["bar_index"].astype(np.int64)
    pos = {int(bar_index[i]): i for i in range(bar_index.shape[0])}
    direction = _as_str(stacks["stack_direction"])
    s_bar = stacks["bar_index"].astype(np.int64)
    ev_ts = stacks["bar_end"].astype(np.int64)

    ts_out: list[int] = []
    sign_out: list[float] = []
    J = int(params.h11_j)
    M = int(params.h11_m)
    thr_bps = float(params.h11_delta_bps)
    for si in sel:
        bi = int(s_bar[si])
        if bi not in pos:
            continue
        i0 = pos[bi]
        if i0 + max(J, M) >= mid.shape[0] or not np.isfinite(mid[i0]):
            continue
        direc = direction[si]
        window = mid[i0 + 1 : i0 + 1 + J]
        if window.size < J:
            continue
        thr = mid[i0] * (thr_bps * 1e-4)
        if direc == "buy":
            failed = float(np.max(window)) < mid[i0] + thr
            sign = -1.0
        else:
            failed = float(np.min(window)) > mid[i0] - thr
            sign = 1.0
        if not failed:
            continue
        ts_out.append(int(ev_ts[si]))
        sign_out.append(sign)
    return (
        np.asarray(ts_out, dtype=np.int64),
        np.asarray(sign_out, dtype=np.float64),
    )


def _events_h8(data: ResearchData, params: SimParams) -> tuple[np.ndarray, np.ndarray]:
    """OI-conditioned divergence fade events."""
    bars = filter_bar_delta(data.bar_delta, params.h8_bar_type, params.h8_bar_size)
    if bars["bar_end"].shape[0] <= params.h8_n + params.h8_m + 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    mid = _bar_mid_proxy(data, bars)
    cum = bars["cum_delta"].astype(np.float64)
    n = mid.shape[0]
    N = int(params.h8_n)
    long_div = np.zeros(n, dtype=bool)
    short_div = np.zeros(n, dtype=bool)
    for i in range(N, n):
        w_mid = mid[i - N : i + 1]
        w_cd = cum[i - N : i + 1]
        if not np.all(np.isfinite(w_mid)):
            continue
        if mid[i] >= np.max(w_mid[:-1]) - 1e-12 and cum[i] < np.max(w_cd[:-1]):
            long_div[i] = True
        if mid[i] <= np.min(w_mid[:-1]) + 1e-12 and cum[i] > np.min(w_cd[:-1]):
            short_div[i] = True

    oi_ts = data.oi["ts"].astype(np.int64)
    oi_v = data.oi["sum_open_interest"].astype(np.float64)
    order = np.argsort(oi_ts)
    oi_ts = oi_ts[order]
    oi_v = oi_v[order]
    d_oi = np.diff(oi_v, prepend=oi_v[0])
    ev_ts = bars["bar_end"].astype(np.int64)
    oi_idx = np.searchsorted(oi_ts, ev_ts, side="right") - 1
    eps = float(np.nanstd(d_oi) * 0.1) if np.isfinite(np.nanstd(d_oi)) else 0.0
    # Prefer OI_down for long-div fade (covering) and OI_up for short-div fade —
    # fragile / squeeze regimes. Flat OI keeps a weaker half-weight via skip.
    keep = np.zeros(n, dtype=bool)
    sign = np.zeros(n, dtype=np.float64)
    valid = oi_idx >= 1
    oi_up = valid & (d_oi[oi_idx] > eps)
    oi_dn = valid & (d_oi[oi_idx] < -eps)
    # Fade long divergence when OI not confirming (OI_down / flat-ish)
    m_long = long_div & (oi_dn | (~oi_up & valid))
    m_short = short_div & (oi_up | (~oi_dn & valid))
    keep[m_long] = True
    sign[m_long] = -1.0
    keep[m_short] = True
    sign[m_short] = 1.0
    return ev_ts[keep], sign[keep]


def summarize_equity(
    ts: np.ndarray,
    pnl: np.ndarray,
    equity: np.ndarray,
    drawdown: np.ndarray,
    position: np.ndarray,
    *,
    grid_step_us: int,
) -> dict[str, Any]:
    finite = np.isfinite(pnl)
    p = pnl[finite]
    total = float(equity[-1]) if equity.size else 0.0
    step_s = max(grid_step_us / 1_000_000.0, 1.0)
    ann_factor = np.sqrt(SECONDS_PER_YEAR / step_s)
    mu = float(np.mean(p)) if p.size else float("nan")
    sd = float(np.std(p)) if p.size else float("nan")
    sharpe = float(mu / sd * ann_factor) if p.size and sd > 1e-15 else float("nan")
    # trade ≈ position change away from / to flat or flip
    dpos = np.diff(position, prepend=0.0)
    trade_count = int(np.sum(np.abs(dpos) > 1e-12))
    max_dd = float(np.min(drawdown)) if drawdown.size else 0.0
    win = float(np.mean(p > 0)) if p.size else float("nan")
    return {
        "n_steps": int(ts.shape[0]),
        "total_pnl": total,
        "mean_step_pnl": mu,
        "std_step_pnl": sd,
        "sharpe_ann": sharpe,
        "max_drawdown": max_dd,
        "trade_count": trade_count,
        "win_rate_steps": win,
        "avg_abs_position": float(np.mean(np.abs(position))) if position.size else 0.0,
        "time_in_market": float(np.mean(np.abs(position) > 1e-12)) if position.size else 0.0,
        "grid_step_us": int(grid_step_us),
        "calendar_days": int(np.unique(ts // US_DAY).size) if ts.size else 0,
    }


ASSUMPTIONS: tuple[str, ...] = (
    "Paper book: unit notional long/short/flat on a regular mid grid (default 5m); "
    "not a full L2 queue simulator.",
    "Mid from classified_trades (first trade at/after grid ts); step return = Δmid/mid.",
    f"Costs: one-way = roundtrip_bps/2 on |Δposition| (default round-trip "
    f"{DEFAULT_ROUNDTRIP_BPS} bps, matching Phase 2 RESULTS haircut).",
    "RESULTS v2 survivors map to MM levers: H1B.1 → FV confidence / location lean; "
    "H11 → absorbed stack fade vote (time:3600s|min_stack=3). Demoted IDs ignored.",
    "H11 uses absorption-filtered stack fade (fail to extend in stack direction).",
    "H1B.1 uses prior-session POC as FV location proxy (GMM won session fits).",
    "Position = clip(mean(active votes)) if |mean vote| ≥ vote_threshold else 0 "
    "(no H3/H10 size scales in v2 shortlist).",
    "No live order routing; research/shadow only (see INTEGRATION.md).",
    "Primary event-driven path is mm_prof.research.mm_sim (strategy mode); this "
    "mid-grid sim remains for ablation / notebook sensitivity only.",
)


def run_paper_sim(
    data: ResearchData,
    params: SimParams | None = None,
) -> SimResult:
    """Run path-dependent paper sim on ``data`` with ``params``."""
    params = params or SimParams()
    ids = tuple(params.signal_ids)
    ts_trades, px = data.trade_ts, data.trade_px
    t0 = event_grid(int(ts_trades[0]), int(ts_trades[-1]), int(params.grid_step_us))
    if t0.size < 3:
        empty = np.empty(0, dtype=np.float64)
        return SimResult(
            ts=t0,
            mid=empty,
            position=empty,
            step_return=empty,
            pnl=empty,
            equity=empty,
            drawdown=empty,
            votes={},
            scale=empty,
            params=params,
            stats={"n_steps": 0, "total_pnl": 0.0, "sharpe_ann": float("nan")},
            assumptions=ASSUMPTIONS,
        )

    mid = mid_at_or_after(ts_trades, px, t0)
    # step returns aligned to t0[i] earned by position held into i from i-1
    step_return = np.full(t0.shape[0], np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        step_return[1:] = (mid[1:] - mid[:-1]) / mid[:-1]

    votes: dict[str, np.ndarray] = {}
    active = set(ids)

    if "H4" in active:
        votes["H4"] = _vote_h4(data, t0, mid, params.h4_z_thresh)
    if "H1B.1" in active:
        votes["H1B.1"] = _vote_h1b1(data, t0, mid, params.h1b1_z_thresh)
    if "DEPTH" in active:
        votes["DEPTH"] = _vote_depth(data, t0, params.depth_abs_thresh)
    if "H5" in active:
        votes["H5"] = _vote_h5(data, t0, mid, params.h5_max_dist_bps, params.h5_zone_types)
    if "H11" in active:
        ets, esign = _events_h11(data, params)
        votes["H11"] = _apply_hold(ets, esign, t0, params.h11_hold_steps)
    if "H8" in active:
        ets, esign = _events_h8(data, params)
        votes["H8"] = _apply_hold(ets, esign, t0, params.h8_hold_steps)

    # Size scales (always 1.0 when signal inactive)
    scale = np.ones(t0.shape[0], dtype=np.float64)
    if "H3" in active:
        scale = scale * _scale_h3(data, t0, mid, params)
    if "H10" in active:
        scale = scale * _scale_h10(data, t0, params)

    if votes:
        stack = np.vstack([votes[k] for k in votes])
        # mean over contributing directional signals; zeros dilute — intentional
        mean_vote = np.mean(stack, axis=0)
    else:
        mean_vote = np.zeros(t0.shape[0], dtype=np.float64)

    position = np.zeros(t0.shape[0], dtype=np.float64)
    take = np.abs(mean_vote) >= float(params.vote_threshold)
    position[take] = np.clip(
        mean_vote[take] * scale[take],
        -float(params.max_position),
        float(params.max_position),
    )

    one_way = float(params.roundtrip_bps) * 1e-4 * 0.5
    pnl, equity, drawdown = _equity_path(
        position.astype(np.float64),
        np.nan_to_num(step_return, nan=0.0),
        one_way,
    )
    stats = summarize_equity(
        t0, pnl, equity, drawdown, position, grid_step_us=params.grid_step_us
    )
    stats["signal_ids"] = list(ids)
    stats["active_directional"] = list(votes.keys())
    stats["roundtrip_bps"] = float(params.roundtrip_bps)

    return SimResult(
        ts=t0,
        mid=mid,
        position=position,
        step_return=step_return,
        pnl=pnl,
        equity=equity,
        drawdown=drawdown,
        votes=votes,
        scale=scale,
        params=params,
        stats=stats,
        assumptions=ASSUMPTIONS,
    )


def param_grid_product(grid: dict[str, Sequence[Any]]) -> list[SimParams]:
    """Cartesian product of overrides → list of SimParams."""
    keys = list(grid.keys())
    if not keys:
        return [SimParams()]
    combos: list[dict[str, Any]] = [{}]
    for k in keys:
        nxt: list[dict[str, Any]] = []
        for base in combos:
            for v in grid[k]:
                row = dict(base)
                row[k] = v
                nxt.append(row)
        combos = nxt
    out: list[SimParams] = []
    base = SimParams()
    for row in combos:
        out.append(replace(base, **row))
    return out


def sweep_params(
    data: ResearchData,
    grid: dict[str, Sequence[Any]],
    *,
    base: SimParams | None = None,
) -> list[dict[str, Any]]:
    """Run ``run_paper_sim`` over a parameter grid; return rows for heatmaps."""
    base = base or SimParams()
    keys = list(grid.keys())
    rows: list[dict[str, Any]] = []
    # Build product
    combos: list[dict[str, Any]] = [{}]
    for k in keys:
        nxt = []
        for c in combos:
            for v in grid[k]:
                row = dict(c)
                row[k] = v
                nxt.append(row)
        combos = nxt

    for overrides in combos:
        # signal_ids may be passed as list
        clean = dict(overrides)
        if "signal_ids" in clean and not isinstance(clean["signal_ids"], tuple):
            clean["signal_ids"] = tuple(clean["signal_ids"])
        params = replace(base, **clean)
        res = run_paper_sim(data, params)
        row = {k: overrides[k] for k in keys}
        row.update(
            {
                "total_pnl": res.stats.get("total_pnl"),
                "sharpe_ann": res.stats.get("sharpe_ann"),
                "max_drawdown": res.stats.get("max_drawdown"),
                "trade_count": res.stats.get("trade_count"),
                "time_in_market": res.stats.get("time_in_market"),
            }
        )
        rows.append(row)
    return rows


def pivot_metric(
    rows: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str,
    metric: str = "sharpe_ann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_labels, y_labels, Z[y,x]) for heatmap plotting."""
    xs = sorted({r[x_key] for r in rows}, key=lambda v: (str(type(v)), str(v)))
    ys = sorted({r[y_key] for r in rows}, key=lambda v: (str(type(v)), str(v)))
    x_index = {v: i for i, v in enumerate(xs)}
    y_index = {v: i for i, v in enumerate(ys)}
    z = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
    for r in rows:
        z[y_index[r[y_key]], x_index[r[x_key]]] = float(r[metric]) if r[metric] is not None else np.nan
    return np.asarray(xs, dtype=object), np.asarray(ys, dtype=object), z


def load_sim_bundle(
    data_root: Path | str,
    symbol: str = "BTCUSDT",
    *,
    results_path: Path | str | None = None,
) -> tuple[ResearchData, tuple[str, ...]]:
    root = Path(data_root)
    data = load_research_data(root, symbol=symbol)
    if results_path is None:
        # Prefer package-adjacent RESULTS when data_root is ./data
        cand = [
            root.parent / "RESULTS.md",
            root / "research" / "phase2_metrics.json",
            Path("RESULTS.md"),
        ]
        results_path = next((c for c in cand if c.exists()), None)
    survivors = default_survivors(results_path)
    return data, survivors


def stats_table(result: SimResult) -> list[tuple[str, str]]:
    s = result.stats
    return [
        ("Total PnL (frac)", f"{s.get('total_pnl', float('nan')):.6f}"),
        ("Ann. Sharpe", f"{s.get('sharpe_ann', float('nan')):.3f}"),
        ("Max drawdown", f"{s.get('max_drawdown', float('nan')):.6f}"),
        ("Trade count", f"{s.get('trade_count', 0)}"),
        ("Win rate (steps)", f"{s.get('win_rate_steps', float('nan')):.3f}"),
        ("Time in market", f"{s.get('time_in_market', float('nan')):.3f}"),
        ("Avg |position|", f"{s.get('avg_abs_position', float('nan')):.3f}"),
        ("Steps", f"{s.get('n_steps', 0)}"),
        ("Calendar days", f"{s.get('calendar_days', 0)}"),
        ("Signals", ",".join(s.get("signal_ids", []))),
    ]


def result_to_jsonable(result: SimResult) -> dict[str, Any]:
    return {
        "stats": result.stats,
        "params": asdict(result.params),
        "assumptions": list(result.assumptions),
    }


__all__ = [
    "ASSUMPTIONS",
    "DEFAULT_SURVIVORS",
    "SimParams",
    "SimResult",
    "default_survivors",
    "load_sim_bundle",
    "param_grid_product",
    "pivot_metric",
    "result_to_jsonable",
    "run_paper_sim",
    "stats_table",
    "summarize_equity",
    "sweep_params",
]
