"""Evaluate MMSimResult against frozen SCORECARD.md thresholds (Phase D)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mm_prof.research.mm_sim import MMSimResult, US_DAY, US_SECOND

SCORECARD_VERSION = "1.0.0"

# Graduate thresholds (SCORECARD.md 1.0.0) — do not soften after peeking.
G1_SHARPE = 0.75
G2_SORTINO = 1.00
G3_MAX_DD = 0.08
G4_TTR_DAYS = 10.0
G5_ADVERSE_BPS = 0.50
G6_FILL_RATIO = 0.05
G7_UPTIME = 0.85
G8_TURNOVER_LO = 2.0
G8_TURNOVER_HI = 80.0
G9_HOLD_LO_S = 30.0
G9_HOLD_HI_S = 4.0 * 3600.0
G10_ABS_BETA = 0.35
G11_SHARPE_EDGE = 0.25

K1_MAX_DD = 0.12
K2_ADVERSE_BPS = 1.0
K3_SHARPE = 0.0
R1_ADVERSE_BPS = 0.35
R2_DD_LO = 0.06


@dataclass
class ScorecardRow:
    id: str
    metric: str
    value: float
    threshold: str
    passed: bool | None  # None = n/a


@dataclass
class ScorecardResult:
    scorecard_version: str
    spec_version: str
    mode: str
    held_out: bool
    config_id: str
    rows: list[ScorecardRow] = field(default_factory=list)
    kill_flags: list[str] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)
    graduate: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorecard_version": self.scorecard_version,
            "spec_version": self.spec_version,
            "mode": self.mode,
            "held_out": self.held_out,
            "config_id": self.config_id,
            "graduate": self.graduate,
            "kill_flags": list(self.kill_flags),
            "review_flags": list(self.review_flags),
            "rows": [
                {
                    "id": r.id,
                    "metric": r.metric,
                    "value": r.value,
                    "threshold": r.threshold,
                    "passed": r.passed,
                }
                for r in self.rows
            ],
            "extras": self.extras,
        }


def time_to_recovery_days(equity_ts: np.ndarray, equity: np.ndarray) -> float:
    """Calendar days from DD trough back to prior peak; inf if unrecovered."""
    if equity.size < 2:
        return float("nan")
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    trough_i = int(np.argmin(dd))
    if dd[trough_i] >= -1e-15:
        return 0.0
    prior_peak = float(peak[trough_i])
    after = equity[trough_i:]
    rec = np.flatnonzero(after >= prior_peak - 1e-12)
    if rec.size == 0:
        return float("inf")
    t0 = int(equity_ts[trough_i])
    t1 = int(equity_ts[trough_i + int(rec[0])])
    return float((t1 - t0) / float(US_DAY))


def beta_vs_btc(
    result: MMSimResult,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    *,
    notional_ref: float | None = None,
) -> float:
    """OLS β of daily strategy returns on daily BTC mid returns.

    Strategy daily return = Δequity / (max_pos * mid_ref) so β is dimensionless
    (not dollar-PnL / return, which explodes the scale).
    """
    if result.equity_ts.size < 2 or trade_ts.size < 2:
        return float("nan")
    max_pos = float(result.strategy_params.max_pos) if result.strategy_params.max_pos > 0 else 1.0
    days = np.unique(trade_ts // US_DAY)
    if days.size < 3:
        return float("nan")
    strat = np.zeros(days.shape[0], dtype=np.float64)
    btc = np.zeros(days.shape[0], dtype=np.float64)
    eq_ts = result.equity_ts
    eq = result.equity
    prev_e = 0.0
    for i, d in enumerate(days):
        t0 = int(d * US_DAY)
        t1 = int((d + 1) * US_DAY)
        j1 = int(np.searchsorted(eq_ts, t1, side="right") - 1)
        e1 = float(eq[j1]) if j1 >= 0 else prev_e
        d_eq = e1 - prev_e
        prev_e = e1
        k0 = int(np.searchsorted(trade_ts, t0, side="left"))
        k1 = int(np.searchsorted(trade_ts, t1, side="right") - 1)
        if not (0 <= k0 <= k1 < trade_ts.size and trade_px[k0] > 0):
            strat[i] = float("nan")
            btc[i] = float("nan")
            continue
        mid0 = float(trade_px[k0])
        mid1 = float(trade_px[k1])
        btc[i] = mid1 / mid0 - 1.0
        notion = float(notional_ref) if notional_ref is not None else max_pos * mid0
        strat[i] = d_eq / notion if notion > 1e-12 else float("nan")
    m = np.isfinite(strat) & np.isfinite(btc)
    if int(m.sum()) < 3:
        return float("nan")
    x = btc[m]
    y = strat[m]
    x = x - np.mean(x)
    y = y - np.mean(y)
    den = float(np.dot(x, x))
    if den < 1e-18:
        return float("nan")
    return float(np.dot(x, y) / den)


def evaluate_scorecard(
    result: MMSimResult,
    *,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    held_out: bool,
    config_id: str,
    static_sharpe: float | None = None,
) -> ScorecardResult:
    s = result.stats
    sharpe = float(s.get("sharpe_ann_daily", float("nan")))
    sortino = float(s.get("sortino_ann_daily", float("nan")))
    max_dd = float(s.get("max_drawdown", float("nan")))
    # max_dd stored as negative fraction in summarize; SCORECARD uses magnitude ≤ 0.08
    max_dd_mag = abs(max_dd) if np.isfinite(max_dd) else float("nan")
    ttr = time_to_recovery_days(result.equity_ts, result.equity)
    adv_bps = float(s.get("mean_adverse_5s_bps", float("nan")))
    fill_ratio = float(s.get("fill_ratio", float("nan")))
    uptime = float(s.get("quote_uptime", float("nan")))
    turnover = float(s.get("inventory_turnover_per_day", float("nan")))
    hold = float(s.get("avg_hold_s", float("nan")))
    beta = beta_vs_btc(result, trade_ts, trade_px)
    abs_beta = abs(beta) if np.isfinite(beta) else float("nan")

    def _finite_ge(v: float, thr: float) -> bool:
        return bool(np.isfinite(v) and v >= thr)

    def _finite_le(v: float, thr: float) -> bool:
        return bool(np.isfinite(v) and v <= thr)

    def _in_range(v: float, lo: float, hi: float) -> bool:
        return bool(np.isfinite(v) and lo <= v <= hi)

    g11_delta = (
        sharpe - float(static_sharpe)
        if static_sharpe is not None and np.isfinite(sharpe) and np.isfinite(static_sharpe)
        else float("nan")
    )

    rows = [
        ScorecardRow("G1", "Ann. Sharpe", sharpe, f"≥ {G1_SHARPE}", _finite_ge(sharpe, G1_SHARPE)),
        ScorecardRow("G2", "Ann. Sortino", sortino, f"≥ {G2_SORTINO}", _finite_ge(sortino, G2_SORTINO)),
        ScorecardRow("G3", "Max DD", max_dd_mag, f"≤ {G3_MAX_DD}", _finite_le(max_dd_mag, G3_MAX_DD)),
        ScorecardRow(
            "G4",
            "Time-to-recovery (d)",
            ttr if np.isfinite(ttr) else float("inf"),
            f"≤ {G4_TTR_DAYS}",
            bool(np.isfinite(ttr) and ttr <= G4_TTR_DAYS),
        ),
        ScorecardRow(
            "G5",
            "Adverse 5s (bps eq.)",
            adv_bps,
            f"≤ {G5_ADVERSE_BPS}",
            _finite_le(adv_bps, G5_ADVERSE_BPS),
        ),
        ScorecardRow(
            "G6", "Fill ratio", fill_ratio, f"≥ {G6_FILL_RATIO}", _finite_ge(fill_ratio, G6_FILL_RATIO)
        ),
        ScorecardRow("G7", "Quote uptime", uptime, f"≥ {G7_UPTIME}", _finite_ge(uptime, G7_UPTIME)),
        ScorecardRow(
            "G8",
            "Inv. turnover / day",
            turnover,
            f"[{G8_TURNOVER_LO}, {G8_TURNOVER_HI}]",
            _in_range(turnover, G8_TURNOVER_LO, G8_TURNOVER_HI),
        ),
        ScorecardRow(
            "G9",
            "Avg hold",
            hold,
            f"[{G9_HOLD_LO_S}s, {G9_HOLD_HI_S}s]",
            _in_range(hold, G9_HOLD_LO_S, G9_HOLD_HI_S),
        ),
        ScorecardRow(
            "G10",
            "|Beta| vs BTC",
            abs_beta,
            f"≤ {G10_ABS_BETA}",
            _finite_le(abs_beta, G10_ABS_BETA),
        ),
        ScorecardRow(
            "G11",
            "vs static-spread Sharpe",
            g11_delta,
            f"≥ +{G11_SHARPE_EDGE}",
            _finite_ge(g11_delta, G11_SHARPE_EDGE),
        ),
    ]

    kill: list[str] = []
    review: list[str] = []
    if np.isfinite(max_dd_mag) and max_dd_mag >= K1_MAX_DD:
        kill.append("K1")
    if np.isfinite(adv_bps) and adv_bps >= K2_ADVERSE_BPS:
        kill.append("K2")
    if held_out and np.isfinite(sharpe) and sharpe < K3_SHARPE:
        kill.append("K3")
    if np.isfinite(uptime) and uptime < 0.50:
        kill.append("K5")
    if np.isfinite(adv_bps) and adv_bps > R1_ADVERSE_BPS:
        review.append("R1")
    if np.isfinite(max_dd_mag) and R2_DD_LO < max_dd_mag <= G3_MAX_DD:
        review.append("R2")

    graduate = all(r.passed for r in rows) and not kill
    return ScorecardResult(
        scorecard_version=SCORECARD_VERSION,
        spec_version=str(s.get("spec_version", "")),
        mode=str(result.mode),
        held_out=held_out,
        config_id=config_id,
        rows=rows,
        kill_flags=kill,
        review_flags=review,
        graduate=graduate,
        extras={
            "sharpe": sharpe,
            "sortino": sortino,
            "max_dd_mag": max_dd_mag,
            "ttr_days": ttr,
            "adverse_5s_bps": adv_bps,
            "fill_ratio": fill_ratio,
            "quote_uptime": uptime,
            "turnover_per_day": turnover,
            "avg_hold_s": hold,
            "beta": beta,
            "static_sharpe": static_sharpe,
            "g11_delta": g11_delta,
            "net_pnl": result.pnl_components.get("net_pnl"),
            "n_fills": s.get("n_fills"),
            "calendar_days": s.get("calendar_days"),
        },
    )


def render_scorecard_panel(sc: ScorecardResult) -> str:
    lines = [
        f"scorecard_version: {sc.scorecard_version}",
        f"spec_version:      {sc.spec_version}",
        f"mode:              {sc.mode}",
        f"held_out:          {'yes' if sc.held_out else 'no'}",
        f"config_id:         {sc.config_id}",
        "",
        "| ID | Metric | Value | Threshold | Pass? |",
        "|----|--------|------:|-----------|-------|",
    ]
    for r in sc.rows:
        val = r.value
        if isinstance(val, float) and (math.isinf(val) or (isinstance(val, float) and val != val)):
            vs = "inf" if math.isinf(val) else "nan"
        else:
            vs = f"{val:.4g}" if isinstance(val, float) else str(val)
        ps = "yes" if r.passed else ("no" if r.passed is False else "n/a")
        lines.append(f"| {r.id} | {r.metric} | {vs} | {r.threshold} | {ps} |")
    flags = ",".join(sc.kill_flags + sc.review_flags) if (sc.kill_flags or sc.review_flags) else "none"
    lines.extend(
        [
            "",
            f"Kill/Review flags: {flags}",
            f"Graduate: {'yes' if sc.graduate else 'no'}",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "SCORECARD_VERSION",
    "ScorecardResult",
    "ScorecardRow",
    "beta_vs_btc",
    "evaluate_scorecard",
    "render_scorecard_panel",
    "time_to_recovery_days",
]
