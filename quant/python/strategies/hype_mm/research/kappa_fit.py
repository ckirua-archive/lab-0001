"""Fit AS κ for native HYPE from public trade-through exposures.

Does **not** copy Kraken BTC κ=0.17. Uses synthetic resting quotes at a depth
grid against contemporaneous BBO + public trades (same Poisson MLE recipe as
`kraken_mm.research.fill_intensity`).

When paper fills + quotes exist with enough depth variation, prefer those.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kraken_mm.research.fill_intensity import (
    IntensityFit,
    depth_curve,
    poisson_fit,
)

BP = 1e-4
DEFAULT_DEPTH_GRID_BPS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0)


@dataclass
class KappaReport:
    instrument: str
    source: str
    A: float
    kappa: float
    A_se: float
    kappa_se: float
    converged: bool
    n_fills: int
    exposure_s: float
    half_life_bps: float
    intensity_half_bps: float
    note: str
    by_side: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _intensity_half_bps(kappa: float, gamma: float = 0.1) -> float:
    k = float(kappa)
    g = float(gamma)
    if not math.isfinite(k) or k <= 0:
        return float("nan")
    if g <= 0:
        return 1.0 / k
    return (1.0 / g) * math.log1p(g / k)


def build_synthetic_intervals(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    depth_grid_bps: Sequence[float] = DEFAULT_DEPTH_GRID_BPS,
    max_interval_s: float = 5.0,
    side: str = "bid",
) -> pd.DataFrame:
    """Exposure intervals: rest at each depth from touch; attribute trade-throughs.

    bid side ← sell aggressors with price <= quote
    ask side ← buy aggressors with price >= quote
    """
    if books.empty or trades.empty:
        return pd.DataFrame()
    b = books.sort_values("ts_ms").reset_index(drop=True).copy()
    t = trades.sort_values("ts_ms").reset_index(drop=True).copy()
    b["ts_next"] = b["ts_ms"].shift(-1)
    b = b.dropna(subset=["ts_next"])
    b["dt_s"] = (b["ts_next"] - b["ts_ms"]).clip(lower=0) / 1000.0
    b["exposure_s"] = b["dt_s"].clip(upper=max_interval_s)
    b = b[b["exposure_s"] > 0].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame()

    # Map each trade to the book row whose [ts_ms, ts_next) contains it.
    book_idx = np.searchsorted(b["ts_ms"].to_numpy(), t["ts_ms"].to_numpy(), side="right") - 1
    valid = (book_idx >= 0) & (book_idx < len(b))
    t = t.loc[valid].copy()
    book_idx = book_idx[valid]
    t["_bi"] = book_idx
    age_s = (t["ts_ms"].to_numpy() - b.loc[t["_bi"], "ts_ms"].to_numpy()) / 1000.0
    t = t.loc[age_s <= b.loc[t["_bi"], "exposure_s"].to_numpy()].copy()
    if t.empty:
        # still emit empty-fill intervals for structure
        pass

    want = "sell" if side == "bid" else "buy"
    t_side = t[t["side"] == want] if not t.empty else t

    rows: list[dict[str, Any]] = []
    for depth in depth_grid_bps:
        depth = float(depth)
        if side == "bid":
            quote = b["bid"].to_numpy() * (1.0 - depth * BP)
        else:
            quote = b["ask"].to_numpy() * (1.0 + depth * BP)
        n_fills = np.zeros(len(b), dtype=np.int64)
        if not t_side.empty:
            bi = t_side["_bi"].to_numpy(dtype=np.int64)
            px = t_side["price"].to_numpy(dtype=float)
            q_at = quote[bi]
            hit = px <= q_at if side == "bid" else px >= q_at
            if hit.any():
                counts = np.bincount(bi[hit], minlength=len(b))
                n_fills = counts.astype(np.int64)
        for i in range(len(b)):
            rows.append(
                {
                    "ts": pd.to_datetime(int(b.at[i, "ts_ms"]), unit="ms", utc=True),
                    "instrument": str(b.at[i, "instrument"]) if "instrument" in b.columns else "perp:HYPE",
                    "side": side,
                    "depth_bps": depth,
                    "exposure_s": float(b.at[i, "exposure_s"]),
                    "n_fills": int(n_fills[i]),
                    "book_spread_bps": float(b.at[i, "book_spread_bps"]),
                    "mid": float(b.at[i, "mid"]),
                }
            )
    return pd.DataFrame(rows)


def fit_kappa_from_public(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    depth_grid_bps: Sequence[float] = DEFAULT_DEPTH_GRID_BPS,
    gamma: float = 0.1,
    max_interval_s: float = 5.0,
    subsample_books: int | None = 25_000,
) -> KappaReport:
    b = books
    if subsample_books and len(b) > subsample_books:
        # evenly spaced subsample to keep wall-clock sane
        idx = np.linspace(0, len(b) - 1, subsample_books, dtype=int)
        b = b.iloc[idx].reset_index(drop=True)

    by_side: list[dict[str, Any]] = []
    pooled_depth: list[float] = []
    pooled_exp: list[float] = []
    pooled_fills: list[float] = []
    notes: list[str] = []

    for side in ("bid", "ask"):
        intervals = build_synthetic_intervals(
            b, trades, depth_grid_bps=depth_grid_bps, max_interval_s=max_interval_s, side=side
        )
        if intervals.empty:
            notes.append(f"{side}: no intervals")
            continue
        # Aggregate to (depth) exposure/fills for a clean MLE (many identical depths).
        g = intervals.groupby("depth_bps", as_index=False).agg(
            exposure_s=("exposure_s", "sum"),
            n_fills=("n_fills", "sum"),
        )
        A, kappa, A_se, kappa_se, conv = poisson_fit(g["depth_bps"], g["exposure_s"], g["n_fills"])
        n_fills = int(g["n_fills"].sum())
        exposure = float(g["exposure_s"].sum())
        fit = IntensityFit(
            instrument="perp:HYPE",
            side=side,
            n_fills=n_fills,
            exposure_s=exposure,
            A=A,
            kappa=kappa,
            A_se=A_se,
            kappa_se=kappa_se,
            converged=conv,
            n_intervals=int(len(intervals)),
            depth_p50=float(g["depth_bps"].median()),
            depth_p90=float(g["depth_bps"].quantile(0.9)),
            note="synthetic trade-through grid",
        )
        by_side.append(
            {
                **asdict(fit),
                "half_life_bps": fit.half_life_bps,
                "curve": depth_curve(intervals).to_dict(orient="list"),
                "agg": g.to_dict(orient="list"),
            }
        )
        pooled_depth.extend(g["depth_bps"].tolist())
        pooled_exp.extend(g["exposure_s"].tolist())
        pooled_fills.extend(g["n_fills"].tolist())
        if not math.isfinite(kappa) or kappa <= 0:
            notes.append(f"{side}: kappa={kappa}")

    if not pooled_depth:
        return KappaReport(
            instrument="perp:HYPE",
            source="public_trade_through",
            A=float("nan"),
            kappa=float("nan"),
            A_se=float("nan"),
            kappa_se=float("nan"),
            converged=False,
            n_fills=0,
            exposure_s=0.0,
            half_life_bps=float("nan"),
            intensity_half_bps=float("nan"),
            note="no data; " + "; ".join(notes),
            by_side=by_side,
        )

    A, kappa, A_se, kappa_se, conv = poisson_fit(pooled_depth, pooled_exp, pooled_fills)
    note = (
        "Synthetic depths vs public aggressors — not own paper fills. "
        "Recalibrate after paper soak has depth variation + fills. "
        + ("; ".join(notes) if notes else "")
    )
    return KappaReport(
        instrument="perp:HYPE",
        source="public_trade_through",
        A=A,
        kappa=kappa,
        A_se=A_se,
        kappa_se=kappa_se,
        converged=conv,
        n_fills=int(sum(pooled_fills)),
        exposure_s=float(sum(pooled_exp)),
        half_life_bps=(math.log(2.0) / kappa) if kappa and kappa > 0 else float("nan"),
        intensity_half_bps=_intensity_half_bps(kappa, gamma),
        note=note.strip(),
        by_side=by_side,
    )


def fit_kappa_from_paper(
    quotes: pd.DataFrame,
    fills: pd.DataFrame,
    *,
    gamma: float = 0.1,
    max_interval_s: float = 30.0,
    min_fills: int = 20,
) -> KappaReport | None:
    """Own-quote κ when paper journal has enough fills (preferred once soak matures)."""
    if quotes.empty or fills.empty or len(fills) < min_fills:
        return None
    from kraken_mm.research.fill_intensity import attribute_fills, build_intervals, fit_instrument_side

    q = quotes.copy()
    if "ts" not in q.columns:
        return None
    q["ts"] = pd.to_datetime(q["ts"], utc=True)
    q["instrument"] = q.get("coin", pd.Series(["HYPE"] * len(q))).fillna("HYPE")
    mid = q["mid"].astype(float)
    q["bid_dist_bps"] = (mid - q["q_bid"].astype(float)) / mid / BP
    q["ask_dist_bps"] = (q["q_ask"].astype(float) - mid) / mid / BP
    q["book_spread_bps"] = (q["ask"].astype(float) - q["bid"].astype(float)) / mid / BP

    f = fills.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    f["instrument"] = "HYPE"
    f["side"] = f["side"].astype(str).str.lower()

    by_side: list[dict[str, Any]] = []
    pooled_d: list[float] = []
    pooled_e: list[float] = []
    pooled_n: list[float] = []
    for side in ("bid", "ask"):
        intervals = build_intervals(q, side=side, max_interval_s=max_interval_s)
        intervals = attribute_fills(intervals, f, side=side)
        fit = fit_instrument_side(intervals, instrument="HYPE", side=side, min_fills=min_fills)
        by_side.append(asdict(fit))
        if fit.converged and math.isfinite(fit.kappa):
            pooled_d.extend(intervals["depth_bps"].tolist())
            pooled_e.extend(intervals["exposure_s"].tolist())
            pooled_n.extend(intervals["n_fills"].tolist())

    if not pooled_d:
        return KappaReport(
            instrument="HYPE",
            source="paper_journal",
            A=float("nan"),
            kappa=float("nan"),
            A_se=float("nan"),
            kappa_se=float("nan"),
            converged=False,
            n_fills=int(len(fills)),
            exposure_s=0.0,
            half_life_bps=float("nan"),
            intensity_half_bps=float("nan"),
            note=f"paper fills={len(fills)} but κ not identifiable yet",
            by_side=by_side,
        )
    A, kappa, A_se, kappa_se, conv = poisson_fit(pooled_d, pooled_e, pooled_n)
    return KappaReport(
        instrument="HYPE",
        source="paper_journal",
        A=A,
        kappa=kappa,
        A_se=A_se,
        kappa_se=kappa_se,
        converged=conv,
        n_fills=int(sum(pooled_n)),
        exposure_s=float(sum(pooled_e)),
        half_life_bps=(math.log(2.0) / kappa) if kappa and kappa > 0 else float("nan"),
        intensity_half_bps=_intensity_half_bps(kappa, gamma),
        note="fitted from own paper quote exposures",
        by_side=by_side,
    )
