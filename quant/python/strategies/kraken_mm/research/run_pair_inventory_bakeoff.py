"""Kraken BTC–ETH pair-inventory bakeoff (research only; no LIVE OE).

Arms
----
- ``dn_static``: residual target with static β=1 dollar-neutral hedge
- ``ols_60m``: residual target with causal rolling OLS β (60×1m)
- ``ewma_hl30``: residual target with EWMA β (halflife 30)
- ``srb`` / ``srb_cascade``: v1 (both-leg HARD expand; cascade freezes) — kill baseline
- ``srb_v2``: Soft-Residual Budget redesign — expand soft only on the
  **offsetting** leg; outside Br pull to ``0.5·Br`` with 2× clip; HARD fuse
- ``srb_v2_cascade``: v2 + cascade disables soft expansion (both SOFT) but
  keeps residual pull (no freeze — v1 freeze killed residual)

Primary tape: Binance UM 1m BTCUSDT/ETHUSDT (multi-day; Kraken PF charts
cap ~1440). Fee model: maker 2 bps on hedge rebalance notional.

Usage (from ``quant/python/strategies``)::

    python3 -m kraken_mm.research.run_pair_inventory_bakeoff --days 3
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from kraken_mm.research.run_pair_inventory_diagnostics import (
    OUT_DIR,
    align_bars,
    ewma_beta,
    fetch_binance_klines,
    fetch_kraken_ohlc,
    rolling_ols_beta,
    _ffill_beta,
)

MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0  # unused unless force flatten
SOFT_USD = 80.0  # per-name soft (spirit of ~$100 sleeve soft reserve)
HARD_USD = 120.0
RESIDUAL_SOFT_FRAC = 0.20  # Br = util * equity * frac (~70 @ E=500)
EQUITY_USD = 500.0
UTIL_FRAC = 0.70
CLIP_USD = 12.0  # max hedge clip per bar (matches LIVE MAX_CLIP_USD spirit)
INV_SHOCK_USD = 8.0  # MM inventory deposit scale per bar
STRESS_BETA_FLOOR = 1.25
Z_BAND = 2.0

ARMS = ("dn_static", "ols_60m", "ewma_hl30", "srb", "srb_cascade", "srb_v2", "srb_v2_cascade")


@dataclass
class ArmResult:
    name: str
    n_bars: int
    span_h: float
    resid_path_vol: float
    time_in_band_z: float
    time_in_band_Br: float
    residual_mtm_end: float
    fee_drag_usd: float
    fee_adj_proxy_end: float
    peak_abs_corr_delta: float
    peak_abs_btc_usd: float
    peak_abs_eth_usd: float
    hedge_turnover_usd: float
    n_hedge_bars: int
    n_cascade_bars: int
    mean_abs_residual: float
    ols_beta_median: float | None
    notes: str = ""


def _causal_cascade_mask(
    pb: np.ndarray, *, lookback: int = 60, q: float = 0.90, hold: int = 3
) -> np.ndarray:
    """Causal BTC cascade proxy: |r| exceeds trailing quantile, held ``hold`` bars.

    Stand-in for LiqReversalTracker when forceOrder JSONL is empty — documented gap.
    """
    n = len(pb)
    rx = np.diff(np.log(pb), prepend=np.nan)
    mask = np.zeros(n, dtype=bool)
    active = 0
    for i in range(1, n):
        hist = np.abs(rx[max(1, i - lookback) : i])
        hist = hist[np.isfinite(hist)]
        if len(hist) < max(20, lookback // 3):
            if active > 0:
                active -= 1
                mask[i] = True
            continue
        thr = float(np.quantile(hist, q))
        if np.isfinite(rx[i]) and abs(float(rx[i])) >= thr and thr > 0:
            active = hold
        if active > 0:
            mask[i] = True
            active -= 1
    return mask


def _simulate_mm_inventory(
    pb: np.ndarray,
    pe: np.ndarray,
    *,
    seed: int = 42,
    clamp_usd: float = HARD_USD,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal toxic MM inventory deposits in USD delta (pre-hedge).

    Positive = long USD notional. Inventory accumulates *with* the move
    (adverse selection). Clamped at ``clamp_usd`` (default HARD) so SRB can
    expand beyond SOFT; each arm applies its own soft policy.
    """
    rng = np.random.default_rng(seed)
    n = len(pb)
    rb = np.diff(np.log(pb), prepend=0.0)
    re = np.diff(np.log(pe), prepend=0.0)
    db = np.zeros(n)
    de = np.zeros(n)
    for i in range(1, n):
        shock_b = INV_SHOCK_USD * (0.35 + 40.0 * abs(float(rb[i])))
        shock_e = INV_SHOCK_USD * (0.35 + 40.0 * abs(float(re[i])))
        dep_b = math.copysign(shock_b, float(rb[i]) if rb[i] != 0 else 1.0)
        dep_e = math.copysign(shock_e, float(re[i]) if re[i] != 0 else 1.0)
        dep_b += float(rng.normal(0.0, INV_SHOCK_USD * 0.15))
        dep_e += float(rng.normal(0.0, INV_SHOCK_USD * 0.15))
        db[i] = float(np.clip(db[i - 1] + dep_b, -clamp_usd, clamp_usd))
        de[i] = float(np.clip(de[i - 1] + dep_e, -clamp_usd, clamp_usd))
    return db, de


def _residual(db: float, de: float, beta: float) -> float:
    return de - beta * db


def _corr_delta(db: float, de: float, stress_beta: float) -> float:
    return db + stress_beta * de


def _apply_hedge_clip(
    db: float,
    de: float,
    *,
    beta: float,
    target_r: float,
    max_clip: float,
    prefer_btc: bool = True,
) -> tuple[float, float, float]:
    """Move residual toward target_r by adjusting one leg; return (db, de, traded_usd)."""
    r = _residual(db, de, beta)
    need = target_r - r  # positive need ⇒ want higher residual ⇒ buy ETH or sell β·BTC
    if abs(need) < 1e-9:
        return db, de, 0.0
    traded = min(abs(need), max_clip)
    if prefer_btc:
        # Adjust BTC: Δr = -β Δdb ⇒ Δdb = -need/β
        if abs(beta) < 1e-9:
            de = de + math.copysign(traded, need)
            return db, de, traded
        ddb = -math.copysign(traded, need) / abs(beta) * math.copysign(1.0, beta)
        # ddb magnitude in USD of BTC leg
        # residual change from db shift: -beta * ddb
        # want -beta * ddb = need (approx with clip)
        ddb = -need / beta
        ddb = float(np.clip(ddb, -max_clip, max_clip))
        return db + ddb, de, abs(ddb)
    else:
        dde = float(np.clip(need, -max_clip, max_clip))
        return db, de + dde, abs(dde)


def _arm_beta(name: str, i: int, beta_ols_f: np.ndarray, beta_ew_f: np.ndarray) -> float:
    if name == "dn_static":
        return 1.0
    if name == "ewma_hl30":
        return float(beta_ew_f[i])
    return float(beta_ols_f[i])  # ols / srb family


def _offsetting_soft_caps(
    raw_b: float,
    raw_e: float,
    *,
    beta: float,
    cascade_lock: bool,
) -> tuple[float, float]:
    """SRB v2 soft policy: expand to HARD only on the residual-offsetting leg.

    r = e - β b. If r > 0 (ETH-heavy), BTC long offsets → allow BTC to HARD,
    ETH stays SOFT. If r < 0, expand ETH only. Cascade lock → both SOFT.
    Always fuse-aware: never exceed HARD.
    """
    if cascade_lock:
        return (
            float(np.clip(raw_b, -SOFT_USD, SOFT_USD)),
            float(np.clip(raw_e, -SOFT_USD, SOFT_USD)),
        )
    # Provisional residual from soft-clamped notionals (no hedges yet)
    b0 = float(np.clip(raw_b, -SOFT_USD, SOFT_USD))
    e0 = float(np.clip(raw_e, -SOFT_USD, SOFT_USD))
    r0 = e0 - beta * b0
    cap_b = SOFT_USD
    cap_e = SOFT_USD
    if r0 > 1e-9:
        # Need more BTC (or less ETH): expand BTC soft if raw wants long BTC
        if raw_b > SOFT_USD:
            cap_b = HARD_USD
        if raw_b < -SOFT_USD and r0 > 0:
            # short BTC worsens r when r>0 — keep BTC at SOFT
            cap_b = SOFT_USD
    elif r0 < -1e-9:
        if raw_e > SOFT_USD:
            cap_e = HARD_USD
        if raw_e < -SOFT_USD and r0 < 0:
            cap_e = SOFT_USD
    # Also allow expansion on the short side when that offsets:
    # r>0 offset by shorting ETH → expand ETH short to HARD
    if r0 > 1e-9 and raw_e < -SOFT_USD:
        cap_e = HARD_USD
    if r0 < -1e-9 and raw_b < -SOFT_USD:
        cap_b = HARD_USD
    return (
        float(np.clip(raw_b, -cap_b, cap_b)),
        float(np.clip(raw_e, -cap_e, cap_e)),
    )


def simulate_arm(
    name: str,
    pb: np.ndarray,
    pe: np.ndarray,
    inv_b: np.ndarray,
    inv_e: np.ndarray,
    beta_ols: np.ndarray,
    beta_ew: np.ndarray,
    cascade: np.ndarray,
    *,
    eval_beta: np.ndarray | None = None,
    return_paths: bool = False,
) -> tuple[ArmResult, np.ndarray] | tuple[ArmResult, np.ndarray, dict[str, np.ndarray]]:
    """Run one arm; residual metrics use common ``eval_beta`` (default OLS)."""
    n = len(pb)
    Br = EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC
    beta_ols_f = _ffill_beta(beta_ols, 1.0)
    beta_ew_f = _ffill_beta(beta_ew, 1.0)
    eval_b = _ffill_beta(eval_beta if eval_beta is not None else beta_ols, 1.0)

    hedge_b = 0.0
    hedge_e = 0.0
    resid_eval = np.zeros(n)
    z_series = np.full(n, np.nan)
    corr_series = np.zeros(n)
    port_b_s = np.zeros(n)
    port_e_s = np.zeros(n)
    fees = 0.0
    turnover = 0.0
    n_hedge = 0
    mtm = 0.0
    prev_b = prev_e = 0.0
    mtm_s = np.zeros(n)
    fee_cum_s = np.zeros(n)
    equity_s = np.zeros(n)
    resid_hist: list[float] = []
    is_v2 = name in ("srb_v2", "srb_v2_cascade")
    is_v1_srb = name in ("srb", "srb_cascade")
    uses_cascade = name in ("srb_cascade", "srb_v2_cascade")

    for i in range(n):
        raw_b, raw_e = float(inv_b[i]), float(inv_e[i])
        beta_h = _arm_beta(name, i, beta_ols_f, beta_ew_f)
        casc = bool(cascade[i]) and uses_cascade

        # Per-arm inventory soft policy
        if name in ("dn_static", "ols_60m", "ewma_hl30"):
            db = float(np.clip(raw_b, -SOFT_USD, SOFT_USD))
            de = float(np.clip(raw_e, -SOFT_USD, SOFT_USD))
        elif is_v2:
            db, de = _offsetting_soft_caps(
                raw_b, raw_e, beta=beta_h, cascade_lock=casc
            )
        elif name == "srb":
            db = float(np.clip(raw_b, -HARD_USD, HARD_USD))
            de = float(np.clip(raw_e, -HARD_USD, HARD_USD))
        else:  # srb_cascade v1
            if casc:
                db = float(np.clip(raw_b, -SOFT_USD, SOFT_USD))
                de = float(np.clip(raw_e, -SOFT_USD, SOFT_USD))
            else:
                db = float(np.clip(raw_b, -HARD_USD, HARD_USD))
                de = float(np.clip(raw_e, -HARD_USD, HARD_USD))

        port_b = float(np.clip(db + hedge_b, -HARD_USD, HARD_USD))
        port_e = float(np.clip(de + hedge_e, -HARD_USD, HARD_USD))
        hedge_b, hedge_e = port_b - db, port_e - de

        # v1 cascade froze β→1; v2 keeps β but locks soft expansion only
        r_beta = beta_h if not (casc and name == "srb_cascade") else 1.0
        r_ctrl = _residual(port_b, port_e, r_beta)

        if i > 0:
            rb = float(pb[i] / pb[i - 1] - 1.0)
            re_ = float(pe[i] / pe[i - 1] - 1.0)
            mtm += prev_b * rb + prev_e * re_

        traded = 0.0
        if name in ("dn_static", "ols_60m", "ewma_hl30"):
            if abs(r_ctrl) > 1.0:
                nb, ne, traded = _apply_hedge_clip(
                    port_b, port_e, beta=beta_h, target_r=0.0, max_clip=CLIP_USD
                )
                hedge_b += nb - port_b
                hedge_e += ne - port_e
        elif is_v2:
            # Faster pull to 0.5·Br; 2× clip; never freeze on cascade
            if abs(r_ctrl) > Br:
                target = math.copysign(0.5 * Br, r_ctrl)
                clip = 2.0 * CLIP_USD
                nb, ne, traded = _apply_hedge_clip(
                    port_b, port_e, beta=beta_h, target_r=target, max_clip=clip
                )
                hedge_b += nb - port_b
                hedge_e += ne - port_e
        elif name == "srb":
            if abs(r_ctrl) > Br:
                target = math.copysign(Br * 0.85, r_ctrl)
                nb, ne, traded = _apply_hedge_clip(
                    port_b, port_e, beta=beta_h, target_r=target, max_clip=CLIP_USD
                )
                hedge_b += nb - port_b
                hedge_e += ne - port_e
        elif name == "srb_cascade":
            if casc:
                traded = 0.0  # v1 freeze (known failure mode)
            elif abs(r_ctrl) > Br:
                target = math.copysign(Br * 0.85, r_ctrl)
                nb, ne, traded = _apply_hedge_clip(
                    port_b, port_e, beta=beta_h, target_r=target, max_clip=CLIP_USD
                )
                hedge_b += nb - port_b
                hedge_e += ne - port_e

        port_b = float(np.clip(db + hedge_b, -HARD_USD, HARD_USD))
        port_e = float(np.clip(de + hedge_e, -HARD_USD, HARD_USD))
        hedge_b, hedge_e = port_b - db, port_e - de

        if traded > 0:
            n_hedge += 1
            turnover += traded
            fees += traded * MAKER_FEE_BPS * 1e-4

        eb = float(eval_b[i])
        r_eval = _residual(port_b, port_e, eb)
        resid_eval[i] = r_eval
        resid_hist.append(r_eval)
        if len(resid_hist) > 30:
            hist = np.asarray(resid_hist[-60:], dtype=float)
            s = float(np.std(hist))
            z_series[i] = r_eval / s if s > 1e-9 else 0.0
        stress_b = max(STRESS_BETA_FLOOR, abs(eb))
        corr_series[i] = _corr_delta(port_b, port_e, stress_b)
        port_b_s[i], port_e_s[i] = port_b, port_e
        prev_b, prev_e = port_b, port_e
        if return_paths:
            mtm_s[i] = mtm
            fee_cum_s[i] = fees
            equity_s[i] = mtm - fees

    z_ok = np.isfinite(z_series)
    n_casc = int(np.sum(cascade)) if uses_cascade else 0
    res = ArmResult(
        name=name,
        n_bars=n,
        span_h=float(n) / 60.0,
        resid_path_vol=float(np.std(np.diff(resid_eval))),
        time_in_band_z=float(np.mean(np.abs(z_series[z_ok]) < Z_BAND)) if z_ok.any() else float("nan"),
        time_in_band_Br=float(np.mean(np.abs(resid_eval) <= Br)),
        residual_mtm_end=float(mtm),
        fee_drag_usd=float(fees),
        fee_adj_proxy_end=float(mtm - fees),
        peak_abs_corr_delta=float(np.max(np.abs(corr_series))),
        peak_abs_btc_usd=float(np.max(np.abs(port_b_s))),
        peak_abs_eth_usd=float(np.max(np.abs(port_e_s))),
        hedge_turnover_usd=float(turnover),
        n_hedge_bars=n_hedge,
        n_cascade_bars=n_casc,
        mean_abs_residual=float(np.mean(np.abs(resid_eval))),
        ols_beta_median=float(np.nanmedian(beta_ols)) if np.isfinite(beta_ols).any() else None,
        notes=(
            f"eval_beta=ols; Br={Br:.1f}; cascade_frac={float(np.mean(cascade)):.3f}; "
            f"v2_offset_soft={is_v2}"
        ),
    )
    if return_paths:
        return res, resid_eval, {
            "residual": resid_eval,
            "corr_delta": corr_series,
            "mtm": mtm_s,
            "fee_cum": fee_cum_s,
            "equity_fee_adj": equity_s,
            "port_btc_usd": port_b_s,
            "port_eth_usd": port_e_s,
        }
    return res, resid_eval


def promote_or_kill(rows: list[ArmResult]) -> dict[str, Any]:
    """Promote SRB only if it beats ols_60m on peak|corrΔ| and does not blow resid_vol."""
    by = {r.name: r for r in rows}
    base = by.get("dn_static")
    ols = by.get("ols_60m")
    reasons: list[str] = []
    verdict = "no_promote"

    if base and ols:
        vol_imp = (base.resid_path_vol - ols.resid_path_vol) / max(base.resid_path_vol, 1e-12)
        if vol_imp >= 0.05:
            reasons.append(f"H1: ols_60m resid_vol cut {vol_imp:.1%} vs dn_static (baseline)")
        else:
            reasons.append(f"H1 weak vs dn: {vol_imp:.1%}")

    # Evaluate all SRB variants vs ols_60m (promote bar)
    srb_candidates = [r for r in rows if r.name.startswith("srb")]
    h3_ok = False
    promoted_arm = None
    for srb in srb_candidates:
        if ols is None:
            break
        peak_imp = (ols.peak_abs_corr_delta - srb.peak_abs_corr_delta) / max(
            ols.peak_abs_corr_delta, 1e-12
        )
        vol_ratio = srb.resid_path_vol / max(ols.resid_path_vol, 1e-12)
        beats_peak = peak_imp > 0.0  # strictly better peak|corrΔ| than ols
        vol_ok = vol_ratio <= 1.15  # do not blow resid_vol
        tag = (
            f"{srb.name}: peak_vs_ols={peak_imp:+.1%}, resid_vol_ratio={vol_ratio:.2f}"
        )
        if beats_peak and vol_ok:
            reasons.append(f"H3 PASS {tag}")
            h3_ok = True
            promoted_arm = srb.name
        else:
            reasons.append(f"H3 FAIL {tag}")

    def score(r: ArmResult) -> float:
        return (
            -3.0 * r.resid_path_vol
            + 1.5 * r.time_in_band_Br
            + 0.02 * r.fee_adj_proxy_end
            - 0.01 * r.peak_abs_corr_delta
            - 0.05 * r.fee_drag_usd
        )

    ranked = sorted(rows, key=score, reverse=True)
    winner = ranked[0].name if ranked else None
    h1_ok = False
    if base and ols:
        h1_ok = (base.resid_path_vol - ols.resid_path_vol) / max(base.resid_path_vol, 1e-12) >= 0.05

    if h3_ok and promoted_arm:
        verdict = "conditional_paper_shadow"
        reasons.append(
            f"Promote {promoted_arm}: beats ols_60m peak|corrΔ| without blowing resid_vol"
        )
    else:
        reasons.append(
            "no_promote — keep ols_60m as research residual-control baseline"
        )

    return {
        "verdict": verdict,
        "winner_by_score": winner,
        "research_baseline": "ols_60m",
        "promoted_srb": promoted_arm,
        "ranked": [r.name for r in ranked],
        "reasons": reasons,
        "h1_ok": h1_ok,
        "h3_ok": h3_ok,
    }


def _plot_bakeoff(path: Path, rows: list[ArmResult], resid_paths: dict[str, np.ndarray]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    names = [r.name for r in rows]
    vols = [r.resid_path_vol for r in rows]
    peaks = [r.peak_abs_corr_delta for r in rows]
    x = np.arange(len(names))
    axes[0].bar(x - 0.15, vols, width=0.3, label="resid path vol")
    ax2 = axes[0].twinx()
    ax2.bar(x + 0.15, peaks, width=0.3, color="#ff7f0e", alpha=0.7, label="peak |corrΔ|")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15)
    axes[0].set_ylabel("resid path vol")
    ax2.set_ylabel("peak |corrΔ| USD")
    axes[0].set_title("Kraken BTC–ETH pair inventory bakeoff")
    axes[0].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    for name, series in resid_paths.items():
        t_h = np.arange(len(series)) / 60.0
        axes[1].plot(t_h, series, lw=0.7, label=name)
    axes[1].axhline(EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC, ls="--", color="gray", lw=0.7)
    axes[1].axhline(-EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC, ls="--", color="gray", lw=0.7)
    axes[1].set_xlabel("hours")
    axes[1].set_ylabel("residual USD")
    axes[1].legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_residual_series(
    name: str,
    pb: np.ndarray,
    pe: np.ndarray,
    inv_b: np.ndarray,
    inv_e: np.ndarray,
    beta_ols: np.ndarray,
    beta_ew: np.ndarray,
    cascade: np.ndarray,
) -> np.ndarray:
    """Return residual path for plotting (mirrors control in _peak_portfolio_metrics)."""
    n = len(pb)
    Br = EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC
    hedge_b = hedge_e = 0.0
    out = np.zeros(n)
    beta_ols_f = _ffill_beta(beta_ols, 1.0)
    beta_ew_f = _ffill_beta(beta_ew, 1.0)
    for i in range(n):
        db, de = float(inv_b[i]), float(inv_e[i])
        if name == "dn_static":
            beta = 1.0
        elif name == "ols_60m":
            beta = float(beta_ols_f[i])
        elif name == "ewma_hl30":
            beta = float(beta_ew_f[i])
        else:
            beta = float(beta_ols_f[i])
        casc = bool(cascade[i]) and name == "srb_cascade"
        port_b, port_e = db + hedge_b, de + hedge_e
        r = _residual(port_b, port_e, beta if not casc else 1.0)
        if name in ("dn_static", "ols_60m", "ewma_hl30"):
            if abs(r) > 1.0:
                nb, ne, _ = _apply_hedge_clip(
                    port_b, port_e, beta=beta, target_r=0.0, max_clip=CLIP_USD
                )
                hedge_b += nb - port_b
                hedge_e += ne - port_e
        elif name == "srb" and abs(r) > Br:
            target = math.copysign(Br * 0.85, r)
            nb, ne, _ = _apply_hedge_clip(
                port_b, port_e, beta=beta, target_r=target, max_clip=CLIP_USD
            )
            hedge_b += nb - port_b
            hedge_e += ne - port_e
        elif name == "srb_cascade" and not casc and abs(r) > Br:
            target = math.copysign(Br * 0.85, r)
            nb, ne, _ = _apply_hedge_clip(
                port_b, port_e, beta=beta, target_r=target, max_clip=CLIP_USD
            )
            hedge_b += nb - port_b
            hedge_e += ne - port_e
        port_b = float(np.clip(db + hedge_b, -HARD_USD, HARD_USD))
        port_e = float(np.clip(de + hedge_e, -HARD_USD, HARD_USD))
        hedge_b, hedge_e = port_b - db, port_e - de
        out[i] = _residual(port_b, port_e, beta if not casc else 1.0)
    return out


def run(*, days: float = 3.0, arms: tuple[str, ...] = ARMS, seed: int = 42) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(120, int(days * 24 * 60))
    gaps: list[str] = []

    btc = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
    eth = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
    ts, pb, pe = align_bars(btc, eth)
    source = "binance_um_1m"
    if len(ts) < 200:
        gaps.append("binance_align_thin")
        btc_k = fetch_kraken_ohlc("PF_XBTUSD", count=1440)
        eth_k = fetch_kraken_ohlc("PF_ETHUSD", count=1440)
        ts, pb, pe = align_bars(btc_k, eth_k)
        source = "kraken_pf_ohlc_1m_fallback"
    if len(ts) < 200:
        raise RuntimeError("insufficient aligned bars for bakeoff")

    # Note Kraken PF cap
    gaps.append("kraken_pf_charts_cap_1440_primary_is_binance_um_proxy")
    gaps.append("cascade_uses_btc_return_quantile_proxy_not_forceOrder_JSONL")

    beta_ols, _resid, _z = rolling_ols_beta(pb, pe, 60)
    beta_ew = ewma_beta(pb, pe, halflife=30)
    cascade = _causal_cascade_mask(pb)
    inv_b, inv_e = _simulate_mm_inventory(pb, pe, seed=seed)

    rows: list[ArmResult] = []
    resid_paths: dict[str, np.ndarray] = {}
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        res, path = simulate_arm(arm, pb, pe, inv_b, inv_e, beta_ols, beta_ew, cascade)
        rows.append(res)
        resid_paths[arm] = path

    decision = promote_or_kill(rows)
    fig_path = OUT_DIR / "pair_inventory_bakeoff.png"
    _plot_bakeoff(fig_path, rows, resid_paths)

    table = [
        {
            "arm": r.name,
            "resid_path_vol": round(r.resid_path_vol, 6),
            "time_in_band_z2": round(r.time_in_band_z, 4),
            "time_in_band_Br": round(r.time_in_band_Br, 4),
            "mean_abs_resid": round(r.mean_abs_residual, 4),
            "resid_mtm": round(r.residual_mtm_end, 4),
            "fee_drag": round(r.fee_drag_usd, 4),
            "fee_adj_proxy": round(r.fee_adj_proxy_end, 4),
            "peak_abs_corr_delta": round(r.peak_abs_corr_delta, 2),
            "peak_abs_btc": round(r.peak_abs_btc_usd, 2),
            "peak_abs_eth": round(r.peak_abs_eth_usd, 2),
            "hedge_turnover": round(r.hedge_turnover_usd, 2),
            "n_hedge_bars": r.n_hedge_bars,
            "n_cascade_bars": r.n_cascade_bars,
        }
        for r in rows
    ]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Kraken-only BTC-ETH pair inventory research; no LIVE OE",
        "source": source,
        "n_bars": int(len(ts)),
        "span_h": float((ts[-1] - ts[0]) / 3600.0),
        "t0": datetime.fromtimestamp(float(ts[0]), tz=timezone.utc).isoformat(),
        "t1": datetime.fromtimestamp(float(ts[-1]), tz=timezone.utc).isoformat(),
        "knobs": {
            "SOFT_USD": SOFT_USD,
            "HARD_USD": HARD_USD,
            "EQUITY_USD": EQUITY_USD,
            "UTIL_FRAC": UTIL_FRAC,
            "RESIDUAL_SOFT_FRAC": RESIDUAL_SOFT_FRAC,
            "Br": EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC,
            "CLIP_USD": CLIP_USD,
            "MAKER_FEE_BPS": MAKER_FEE_BPS,
            "STRESS_BETA_FLOOR": STRESS_BETA_FLOOR,
            "seed": seed,
        },
        "cascade_proxy_frac": float(np.mean(cascade)),
        "ols_beta_median": float(np.nanmedian(beta_ols)),
        "table": table,
        "decision": decision,
        "gaps": gaps,
        "artifacts": {
            "json": str(OUT_DIR / "pair_inventory_bakeoff_summary.json"),
            "png": str(fig_path),
            "research": str(OUT_DIR / "RESEARCH.md"),
        },
    }
    (OUT_DIR / "pair_inventory_bakeoff_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    # Markdown table
    md_lines = [
        "# Pair inventory bakeoff results",
        "",
        f"Generated: `{summary['generated_at']}`",
        f"Source: `{source}` · span `{summary['span_h']:.2f}h` · n=`{summary['n_bars']}`",
        f"Br=`{summary['knobs']['Br']:.1f}` USD · cascade_proxy_frac=`{summary['cascade_proxy_frac']:.3f}`",
        "",
        f"**Verdict: `{decision['verdict']}`** · winner_by_score=`{decision['winner_by_score']}`",
        "",
        "| Arm | resid_vol | in_z2 | in_Br | mean\\|r\\| | fee_adj | fee_drag | peak\\|corrΔ\\| | hedge_bars |",
        "|-----|----------:|------:|------:|----------:|--------:|---------:|-------------:|-----------:|",
    ]
    for row in table:
        md_lines.append(
            f"| `{row['arm']}` | {row['resid_path_vol']:.4f} | {row['time_in_band_z2']:.3f} | "
            f"{row['time_in_band_Br']:.3f} | {row['mean_abs_resid']:.2f} | {row['fee_adj_proxy']:.3f} | "
            f"{row['fee_drag']:.3f} | {row['peak_abs_corr_delta']:.1f} | {row['n_hedge_bars']} |"
        )
    md_lines.extend(["", "## Decision reasons", ""])
    for r in decision["reasons"]:
        md_lines.append(f"- {r}")
    md_lines.extend(["", "## Gaps", ""])
    for g in gaps:
        md_lines.append(f"- `{g}`")
    md_lines.extend(
        [
            "",
            "## Artifacts",
            f"- JSON: `{OUT_DIR / 'pair_inventory_bakeoff_summary.json'}`",
            f"- PNG: `{fig_path}`",
        ]
    )
    (OUT_DIR / "PAIR_INVENTORY_BAKEOFF.md").write_text("\n".join(md_lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument(
        "--arms",
        type=str,
        default=",".join(ARMS),
        help="comma-separated arms",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    summary = run(days=float(args.days), arms=arms, seed=int(args.seed))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
