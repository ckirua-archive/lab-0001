"""Rolling and composite volume profiles (NumPy; no pandas)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mm_prof.core.kernels import histogram_from_trades, session_vwap_stats, signed_delta
from mm_prof.profile.va import value_area

US_HOUR = 3_600_000_000
US_DAY = 86_400_000_000


@dataclass(frozen=True, slots=True)
class RollingWindowSpec:
    """Rolling lookback profile with fixed refresh cadence."""

    lookback_us: int
    refresh_us: int
    name: str

    @property
    def profile_prefix(self) -> str:
        return f"rolling:{self.name}"


@dataclass(frozen=True, slots=True)
class CompositeWindowSpec:
    """Volume-weighted merge of the last N completed sessions."""

    n_sessions: int
    name: str

    @property
    def profile_prefix(self) -> str:
        return f"composite:{self.name}"


# Defaults documented in PROFILE_DATA_SPEC.md
DEFAULT_ROLLING_WINDOWS: tuple[RollingWindowSpec, ...] = (
    RollingWindowSpec(lookback_us=4 * US_HOUR, refresh_us=15 * 60_000_000, name="4h@15m"),
    RollingWindowSpec(lookback_us=24 * US_HOUR, refresh_us=60 * 60_000_000, name="24h@1h"),
)

DEFAULT_COMPOSITE_WINDOWS: tuple[CompositeWindowSpec, ...] = (
    CompositeWindowSpec(n_sessions=4, name="last4"),
    CompositeWindowSpec(n_sessions=8, name="last8"),
)


def _empty_histogram() -> dict[str, np.ndarray]:
    return {
        "symbol": np.empty(0, dtype=object),
        "profile_id": np.empty(0, dtype=object),
        "window_type": np.empty(0, dtype=object),
        "window_name": np.empty(0, dtype=object),
        "profile_start": np.empty(0, dtype=np.int64),
        "profile_end": np.empty(0, dtype=np.int64),
        "price": np.empty(0, dtype=np.float64),
        "volume": np.empty(0, dtype=np.float64),
    }


def _empty_metrics() -> dict[str, np.ndarray]:
    return {
        "symbol": np.empty(0, dtype=object),
        "profile_id": np.empty(0, dtype=object),
        "window_type": np.empty(0, dtype=object),
        "window_name": np.empty(0, dtype=object),
        "profile_start": np.empty(0, dtype=np.int64),
        "profile_end": np.empty(0, dtype=np.int64),
        "poc": np.empty(0, dtype=np.float64),
        "vah": np.empty(0, dtype=np.float64),
        "val": np.empty(0, dtype=np.float64),
        "value_area_fraction": np.empty(0, dtype=np.float64),
        "total_volume": np.empty(0, dtype=np.float64),
        "window_delta": np.empty(0, dtype=np.float64),
        "vwap": np.empty(0, dtype=np.float64),
        "vwap_std": np.empty(0, dtype=np.float64),
        "vwap_upper_1": np.empty(0, dtype=np.float64),
        "vwap_lower_1": np.empty(0, dtype=np.float64),
        "n_sessions_merged": np.empty(0, dtype=np.int32),
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    parts = [p for p in parts if p and next(iter(p.values())).shape[0] > 0]
    if not parts:
        return {}
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _metrics_row(
    *,
    symbol: str,
    profile_id: str,
    window_type: str,
    window_name: str,
    start: int,
    end: int,
    prices: np.ndarray,
    volumes: np.ndarray,
    side: np.ndarray | None,
    value_area_fraction: float,
    n_sessions_merged: int = 0,
) -> dict[str, np.ndarray]:
    hp, hv = histogram_from_trades(prices, volumes)
    poc, vah, val, total = value_area(hp, hv, value_area_fraction)
    if side is not None and side.shape[0] == volumes.shape[0]:
        delta = float(signed_delta(volumes, side))
    else:
        delta = 0.0
    vwap, std, upper, lower = session_vwap_stats(prices, volumes)

    def _opt(x: float | None) -> float:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        return float(x)

    return {
        "symbol": np.array([symbol], dtype=object),
        "profile_id": np.array([profile_id], dtype=object),
        "window_type": np.array([window_type], dtype=object),
        "window_name": np.array([window_name], dtype=object),
        "profile_start": np.array([start], dtype=np.int64),
        "profile_end": np.array([end], dtype=np.int64),
        "poc": np.array([_opt(poc)], dtype=np.float64),
        "vah": np.array([_opt(vah)], dtype=np.float64),
        "val": np.array([_opt(val)], dtype=np.float64),
        "value_area_fraction": np.array([value_area_fraction], dtype=np.float64),
        "total_volume": np.array([total], dtype=np.float64),
        "window_delta": np.array([delta], dtype=np.float64),
        "vwap": np.array([_opt(vwap)], dtype=np.float64),
        "vwap_std": np.array([_opt(std)], dtype=np.float64),
        "vwap_upper_1": np.array([_opt(upper)], dtype=np.float64),
        "vwap_lower_1": np.array([_opt(lower)], dtype=np.float64),
        "n_sessions_merged": np.array([n_sessions_merged], dtype=np.int32),
    }


def _histogram_rows(
    *,
    symbol: str,
    profile_id: str,
    window_type: str,
    window_name: str,
    start: int,
    end: int,
    prices: np.ndarray,
    volumes: np.ndarray,
) -> dict[str, np.ndarray]:
    hp, hv = histogram_from_trades(prices, volumes)
    m = hp.shape[0]
    return {
        "symbol": np.full(m, symbol, dtype=object),
        "profile_id": np.full(m, profile_id, dtype=object),
        "window_type": np.full(m, window_type, dtype=object),
        "window_name": np.full(m, window_name, dtype=object),
        "profile_start": np.full(m, start, dtype=np.int64),
        "profile_end": np.full(m, end, dtype=np.int64),
        "price": hp,
        "volume": hv,
    }


def build_rolling_profiles(
    classified: dict[str, np.ndarray],
    *,
    symbol: str,
    specs: tuple[RollingWindowSpec, ...] = DEFAULT_ROLLING_WINDOWS,
    value_area_fraction: float = 0.70,
    include_histograms: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Materialize rolling lookback profiles at each refresh cadence.

    Set ``include_histograms=False`` on long windows to keep only
    ``window_metrics`` (POC/VA/VWAP) and avoid multi-hundred-M-row hist tables.
    """
    ts = np.asarray(classified["ts"], dtype=np.int64)
    symbols = np.asarray(classified["symbol"])
    mask = symbols == symbol
    if not np.any(mask):
        return _empty_histogram(), _empty_metrics()

    ts = ts[mask]
    price = np.asarray(classified["price"], dtype=np.float64)[mask]
    qty = np.asarray(classified["quantity"], dtype=np.float64)[mask]
    side = np.asarray(classified["aggressor_side"], dtype=np.int8)[mask]
    order = np.argsort(ts, kind="mergesort")
    ts, price, qty, side = ts[order], price[order], qty[order], side[order]
    if ts.size == 0:
        return _empty_histogram(), _empty_metrics()

    hist_parts: list[dict[str, np.ndarray]] = []
    metric_parts: list[dict[str, np.ndarray]] = []

    for spec in specs:
        t0 = int(ts[0])
        t1 = int(ts[-1])
        # First refresh at earliest time where a full lookback is available.
        first_end = t0 + spec.lookback_us
        if first_end > t1:
            continue
        # Align refresh grid to epoch multiples of refresh_us.
        end = ((first_end + spec.refresh_us - 1) // spec.refresh_us) * spec.refresh_us
        while end <= t1:
            start = end - spec.lookback_us
            lo = np.searchsorted(ts, start, side="left")
            hi = np.searchsorted(ts, end, side="left")
            if hi > lo:
                pid = f"{spec.profile_prefix}:{end}"
                if include_histograms:
                    hist_parts.append(
                        _histogram_rows(
                            symbol=symbol,
                            profile_id=pid,
                            window_type="rolling",
                            window_name=spec.name,
                            start=start,
                            end=end,
                            prices=price[lo:hi],
                            volumes=qty[lo:hi],
                        )
                    )
                metric_parts.append(
                    _metrics_row(
                        symbol=symbol,
                        profile_id=pid,
                        window_type="rolling",
                        window_name=spec.name,
                        start=start,
                        end=end,
                        prices=price[lo:hi],
                        volumes=qty[lo:hi],
                        side=side[lo:hi],
                        value_area_fraction=value_area_fraction,
                    )
                )
            end += spec.refresh_us

    hist = _concat(hist_parts) or _empty_histogram()
    metrics = _concat(metric_parts) or _empty_metrics()
    return hist, metrics


def merge_session_histograms(
    prices_list: list[np.ndarray],
    volumes_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Volume-weighted merge: sum volumes at identical prices across sessions."""
    if not prices_list:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    all_p = np.concatenate(prices_list)
    all_v = np.concatenate(volumes_list)
    return histogram_from_trades(all_p, all_v)


def build_composite_profiles(
    session_metrics: dict[str, np.ndarray],
    profile_histogram: dict[str, np.ndarray],
    *,
    symbol: str,
    specs: tuple[CompositeWindowSpec, ...] = DEFAULT_COMPOSITE_WINDOWS,
    value_area_fraction: float = 0.70,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """At each completed session close, merge the last N session histograms.

    Merge is volume-weighted (volumes summed at shared prices). Only sessions
    with ``window_type`` absent or ``session`` in the source histogram are used.
    """
    if not session_metrics or session_metrics["session_id"].shape[0] == 0:
        return _empty_histogram(), _empty_metrics()

    ends = np.asarray(session_metrics["session_end"], dtype=np.int64)
    starts = np.asarray(session_metrics["session_start"], dtype=np.int64)
    sids = np.asarray(session_metrics["session_id"]).astype(str)
    order = np.argsort(ends, kind="mergesort")
    ends, starts, sids = ends[order], starts[order], sids[order]

    # Index session histograms in one pass (avoid O(n_sessions × n_rows) scans).
    src_pids = np.asarray(profile_histogram["profile_id"]).astype(str)
    if "window_type" in profile_histogram:
        wt = np.asarray(profile_histogram["window_type"]).astype(str)
        sess_mask = (wt == "session") | (wt == "")
    else:
        sess_mask = np.ones(src_pids.shape[0], dtype=bool)
    price_all = np.asarray(profile_histogram["price"], dtype=np.float64)
    vol_all = np.asarray(profile_histogram["volume"], dtype=np.float64)
    idx = np.flatnonzero(sess_mask)
    hist_by_sid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if idx.size:
        order = idx[np.argsort(src_pids[idx], kind="mergesort")]
        pids_sorted = src_pids[order]
        # Boundaries of contiguous equal profile_id runs.
        cuts = np.flatnonzero(pids_sorted[1:] != pids_sorted[:-1]) + 1
        starts_i = np.concatenate(([0], cuts))
        ends_i = np.concatenate((cuts, [pids_sorted.shape[0]]))
        for a, b in zip(starts_i.tolist(), ends_i.tolist()):
            sid = str(pids_sorted[a])
            rows = order[a:b]
            hist_by_sid[sid] = (price_all[rows], vol_all[rows])

    hist_parts: list[dict[str, np.ndarray]] = []
    metric_parts: list[dict[str, np.ndarray]] = []

    for spec in specs:
        for i in range(len(sids)):
            lo = max(0, i + 1 - spec.n_sessions)
            chunk = list(sids[lo : i + 1])
            if len(chunk) < 1:
                continue
            prices_l: list[np.ndarray] = []
            vols_l: list[np.ndarray] = []
            for sid in chunk:
                if sid not in hist_by_sid:
                    continue
                p, v = hist_by_sid[sid]
                if p.size:
                    prices_l.append(p)
                    vols_l.append(v)
            if not prices_l:
                continue
            hp, hv = merge_session_histograms(prices_l, vols_l)
            if hp.size == 0:
                continue
            profile_start = int(starts[lo])
            profile_end = int(ends[i])
            pid = f"{spec.profile_prefix}:{sids[i]}"
            m = hp.shape[0]
            hist_parts.append(
                {
                    "symbol": np.full(m, symbol, dtype=object),
                    "profile_id": np.full(m, pid, dtype=object),
                    "window_type": np.full(m, "composite", dtype=object),
                    "window_name": np.full(m, spec.name, dtype=object),
                    "profile_start": np.full(m, profile_start, dtype=np.int64),
                    "profile_end": np.full(m, profile_end, dtype=np.int64),
                    "price": hp,
                    "volume": hv,
                }
            )
            poc, vah, val, total = value_area(hp, hv, value_area_fraction)
            # VWAP approx from histogram support
            vwap, std, upper, lower = session_vwap_stats(hp, hv)

            def _opt(x: float | None) -> float:
                if x is None or (isinstance(x, float) and np.isnan(x)):
                    return np.nan
                return float(x)

            metric_parts.append(
                {
                    "symbol": np.array([symbol], dtype=object),
                    "profile_id": np.array([pid], dtype=object),
                    "window_type": np.array(["composite"], dtype=object),
                    "window_name": np.array([spec.name], dtype=object),
                    "profile_start": np.array([profile_start], dtype=np.int64),
                    "profile_end": np.array([profile_end], dtype=np.int64),
                    "poc": np.array([_opt(poc)], dtype=np.float64),
                    "vah": np.array([_opt(vah)], dtype=np.float64),
                    "val": np.array([_opt(val)], dtype=np.float64),
                    "value_area_fraction": np.array([value_area_fraction], dtype=np.float64),
                    "total_volume": np.array([total], dtype=np.float64),
                    "window_delta": np.array([np.nan], dtype=np.float64),
                    "vwap": np.array([_opt(vwap)], dtype=np.float64),
                    "vwap_std": np.array([_opt(std)], dtype=np.float64),
                    "vwap_upper_1": np.array([_opt(upper)], dtype=np.float64),
                    "vwap_lower_1": np.array([_opt(lower)], dtype=np.float64),
                    "n_sessions_merged": np.array([len(prices_l)], dtype=np.int32),
                }
            )

    hist = _concat(hist_parts) or _empty_histogram()
    metrics = _concat(metric_parts) or _empty_metrics()
    return hist, metrics


def annotate_session_histograms(
    hist: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Add window_type=session / window_name=session to session histograms."""
    if not hist or hist["profile_id"].shape[0] == 0:
        return hist
    out = dict(hist)
    n = out["profile_id"].shape[0]
    if "window_type" not in out:
        out["window_type"] = np.full(n, "session", dtype=object)
    if "window_name" not in out:
        out["window_name"] = np.full(n, "session", dtype=object)
    return out


__all__ = [
    "CompositeWindowSpec",
    "DEFAULT_COMPOSITE_WINDOWS",
    "DEFAULT_ROLLING_WINDOWS",
    "RollingWindowSpec",
    "annotate_session_histograms",
    "build_composite_profiles",
    "build_rolling_profiles",
    "merge_session_histograms",
]
