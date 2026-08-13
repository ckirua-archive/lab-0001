"""H11 absorbed-stack fade events for strategy / mm_sim (RESULTS v2 cell)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mm_prof.research.load import ResearchData, filter_bar_delta, load_stack_events
from mm_prof.research.forward import mid_at_or_after


@dataclass(frozen=True, slots=True)
class H11SignalParams:
    """Plumbing for RESULTS v2 H11 cell ``time:3600s|min_stack=3``."""

    bar_type: str = "time"
    bar_size: str = "3600s"
    min_stack: int = 3
    j: int = 3
    m: int = 5
    delta_bps: float = 5.0
    ratio_thresh: float = 3.0
    # How long a fade sign remains active after absorption (us).
    hold_us: int = 3_600 * 1_000_000  # 1h default (= bar size)
    require_absorption: bool = True


def _bar_mid_proxy(data: ResearchData, bars: dict[str, np.ndarray]) -> np.ndarray:
    ends = bars["bar_end"].astype(np.int64)
    return mid_at_or_after(data.trade_ts, data.trade_px, ends)


def h11_absorbed_rows(
    data: ResearchData,
    params: H11SignalParams | None = None,
    *,
    bars: dict[str, np.ndarray] | None = None,
    mid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Absorbed stacks with bar positions. No entry timing.

    Columns: ``i0``, ``stack_ts``, ``sign``, ``strength``, ``mid0``.
    ``sign``: +1 fade sell absorption (long), -1 fade buy absorption (short).
    """
    p = params or H11SignalParams()
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    empty = {
        "i0": empty_i,
        "stack_ts": empty_i,
        "sign": empty_f,
        "strength": empty_f,
        "mid0": empty_f,
    }
    try:
        stacks = load_stack_events(
            data,
            p.bar_type,
            p.bar_size,
            min_stack_length=p.min_stack,
        )
    except Exception:
        return empty
    if stacks.get("bar_end") is None or stacks["bar_end"].size == 0:
        return empty

    ratio = stacks.get("imbalance_ratio")
    sel = np.arange(stacks["bar_end"].shape[0])
    if ratio is not None:
        rmask = np.asarray(ratio, dtype=np.float64) >= float(p.ratio_thresh)
        sel = np.flatnonzero(rmask)
        if sel.size == 0:
            return empty

    if bars is None:
        try:
            bars = filter_bar_delta(data.bar_delta, p.bar_type, p.bar_size)
        except Exception:
            return empty
    if not bars or bars.get("bar_end") is None or bars["bar_end"].size == 0:
        return empty
    if mid is None:
        mid = _bar_mid_proxy(data, bars)
    bar_index = bars["bar_index"].astype(np.int64)
    pos = {int(bar_index[i]): i for i in range(bar_index.shape[0])}
    direction = np.asarray(stacks["stack_direction"]).astype(str)
    s_bar = stacks["bar_index"].astype(np.int64)
    ev_ts = stacks["bar_end"].astype(np.int64)
    ratios = (
        np.asarray(ratio, dtype=np.float64)
        if ratio is not None
        else np.ones(ev_ts.shape[0], dtype=np.float64)
    )

    i0_out: list[int] = []
    ts_out: list[int] = []
    sign_out: list[float] = []
    str_out: list[float] = []
    mid0_out: list[float] = []
    J = int(p.j)
    thr_bps = float(p.delta_bps)
    require_abs = bool(p.require_absorption)
    for si in sel:
        bi = int(s_bar[si])
        if bi not in pos:
            continue
        i0 = pos[bi]
        if i0 >= mid.shape[0] or not np.isfinite(mid[i0]):
            continue
        direc = direction[si]
        if direc == "buy":
            sign = -1.0
        else:
            sign = 1.0
        if require_abs and J > 0:
            if i0 + J >= mid.shape[0]:
                continue
            window = mid[i0 + 1 : i0 + 1 + J]
            if window.size < J:
                continue
            thr = mid[i0] * (thr_bps * 1e-4)
            if direc == "buy":
                failed = float(np.max(window)) < mid[i0] + thr
            else:
                failed = float(np.min(window)) > mid[i0] - thr
            if not failed:
                continue
        strength = float(np.clip(ratios[si] / max(p.ratio_thresh, 1e-9), 0.0, 1.0))
        i0_out.append(i0)
        ts_out.append(int(ev_ts[si]))
        sign_out.append(sign)
        str_out.append(strength)
        mid0_out.append(float(mid[i0]))
    return {
        "i0": np.asarray(i0_out, dtype=np.int64),
        "stack_ts": np.asarray(ts_out, dtype=np.int64),
        "sign": np.asarray(sign_out, dtype=np.float64),
        "strength": np.asarray(str_out, dtype=np.float64),
        "mid0": np.asarray(mid0_out, dtype=np.float64),
    }


def h11_fade_events(
    data: ResearchData,
    params: H11SignalParams | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Absorbed stack fade → ``(event_ts, fade_sign, strength)``.

    ``event_ts`` is the **stack** bar_end (look-ahead vs the J-bar filter).
    Causal entry uses ``h11_absorbed_rows`` + entry at ``i0 + J``.

    ``fade_sign``: +1 lean bid (fade sell absorption), -1 lean ask.
    """
    rows = h11_absorbed_rows(data, params)
    return rows["stack_ts"], rows["sign"], rows["strength"]


def asof_h11(
    decision_ts: np.ndarray,
    event_ts: np.ndarray,
    fade_sign: np.ndarray,
    strength: np.ndarray,
    hold_us: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Asof-join H11 fade onto decision timestamps with hold window."""
    n = decision_ts.shape[0]
    out_s = np.zeros(n, dtype=np.float64)
    out_str = np.zeros(n, dtype=np.float64)
    if event_ts.size == 0 or n == 0:
        return out_s, out_str
    order = np.argsort(event_ts, kind="mergesort")
    ets = event_ts[order]
    es = fade_sign[order]
    est = strength[order]
    idx = np.searchsorted(ets, decision_ts, side="right") - 1
    for i in range(n):
        j = int(idx[i])
        if j < 0:
            continue
        age = int(decision_ts[i]) - int(ets[j])
        if 0 <= age <= int(hold_us):
            # Linear decay over hold window
            decay = 1.0 - age / float(max(hold_us, 1))
            out_s[i] = float(es[j])
            out_str[i] = float(est[j]) * decay
    return out_s, out_str


def h1b1_stability_from_session(sess: dict[str, float]) -> float:
    """Proxy fit stability when per-session GMM scores are not on the hot path."""
    if (
        np.isfinite(sess.get("poc", float("nan")))
        and np.isfinite(sess.get("vwap", float("nan")))
        and np.isfinite(sess.get("vwap_std", float("nan")))
        and float(sess["vwap_std"]) > 0.0
    ):
        return 1.0
    if np.isfinite(sess.get("poc", float("nan"))) or np.isfinite(sess.get("vwap", float("nan"))):
        return 0.55
    return 0.0


__all__ = [
    "H11SignalParams",
    "asof_h11",
    "h11_absorbed_rows",
    "h11_fade_events",
    "h1b1_stability_from_session",
]
