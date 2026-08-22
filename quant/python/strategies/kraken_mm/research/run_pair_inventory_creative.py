"""Creative round: pair inventory construction via Kraken MM (research only).

Mental model
------------
1. **Fast MM** on BTC and ETH builds inventory through maker-style fills
   (join / lean / tox / soft-hard).
2. **Pair layer** shapes the *other* symbol's fill intensity (worsen-only
   quote skew / soft-band asymmetry) so the portfolio residual
   ``r = Δ$_ETH − β Δ$_BTC`` stays near a band — **pair-trading by
   constructing inventory**, not by slamming hedges.
3. Aggressive RO clips are a **fuse backstop** only.

Promote lens
------------
An arm that matches ``ols_60m`` residual control with **far fewer clips**
and more MM skew/inventory transfer **wins**, even if resid_vol is
slightly worse. Clip-churn residual compression alone is not the goal.

Usage (from ``quant/python/strategies``)::

    python3 -m kraken_mm.research.run_pair_inventory_creative --days 3
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from kraken_mm.research.run_pair_inventory_bakeoff import (
    CLIP_USD,
    EQUITY_USD,
    HARD_USD,
    INV_SHOCK_USD,
    MAKER_FEE_BPS,
    RESIDUAL_SOFT_FRAC,
    SOFT_USD,
    STRESS_BETA_FLOOR,
    UTIL_FRAC,
    _apply_hedge_clip,
    _causal_cascade_mask,
    _corr_delta,
    _residual,
)

# Pair-via-MM maker fee on skew-directed fills (same maker bps)
SKEW_FILL_FRAC = 0.42  # fraction of directed skew that converts to fill/bar
BACKSTOP_BR_MULT = 1.75  # clips only when |r| > mult * Br
OLS_VOL_TOL = 1.30  # resid_vol may be up to 30% worse than ols (pair-via-MM lens)
CLIP_REDUCE_MIN = 0.40  # need ≥40% fewer clip bars than ols_clip control

CREATIVE_ARMS = (
    "ols_60m_clip",  # control: residual→0 via clips (old lens)
    "skew_only",  # E5: worsen-only inventory transfer; clips at hard only
    "beta_regime_corr",  # E1
    "beta_session",  # E1
    "br_asymmetric",  # E2
    "br_tox_scaled",  # E2
    "basis_gate_skew",  # E3
    "cascade_pause_skew",  # E4
    "cascade_prehedge_skew",  # E4
    "btc_leg_skew",  # E5
    "kalman_sleeve_ou",  # E6 invention
)


@dataclass
class CreativeResult:
    name: str
    family: str
    resid_path_vol: float
    peak_abs_corr_delta: float
    mean_abs_residual: float
    time_in_band_Br: float
    time_building_in_band: float  # |r|<Br AND inventory growing
    fee_drag_clips: float
    fee_drag_mm: float
    fee_adj_proxy: float
    clip_turnover: float
    skew_turnover: float
    n_clip_bars: int
    n_skew_fill_bars: int
    resid_reduction_from_skew_frac: float  # of |Δr| attributed to skew fills
    resid_reduction_from_clips_frac: float
    max_abs_residual: float
    notes: str = ""


def _rolling_corr(rx: np.ndarray, ry: np.ndarray, window: int) -> np.ndarray:
    n = len(rx)
    out = np.full(n, np.nan)
    for i in range(window, n):
        x = rx[i - window : i]
        y = ry[i - window : i]
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < window // 2:
            continue
        out[i] = float(np.corrcoef(x[m], y[m])[0, 1])
    return out


def _kalman_beta(rx: np.ndarray, ry: np.ndarray, *, q: float = 1e-5, r: float = 1e-4) -> np.ndarray:
    """Causal scalar Kalman filter for β in ry ≈ β rx."""
    n = len(rx)
    beta = np.full(n, np.nan)
    x = 1.0  # state
    p = 1.0
    for i in range(1, n):
        if not (np.isfinite(rx[i]) and np.isfinite(ry[i])):
            beta[i] = x
            continue
        # predict
        p = p + q
        h = float(rx[i])
        s = h * h * p + r
        k = (p * h) / s if s > 1e-18 else 0.0
        innov = float(ry[i]) - h * x
        x = x + k * innov
        p = (1.0 - k * h) * p
        beta[i] = max(0.3, min(2.5, x))
    return _ffill_beta(beta, 1.0)


def _parse_kraken_candles(raw: dict[str, Any]) -> list[dict[str, float]]:
    candles = raw.get("candles") or raw.get("data") or []
    bars: list[dict[str, float]] = []
    for c in candles:
        if isinstance(c, dict):
            ts = float(c.get("time") or c.get("timestamp") or c.get("t") or 0)
            if ts > 1e12:
                ts /= 1000.0
            cl = float(c.get("close") or c.get("c") or 0)
            if cl <= 0 or ts <= 0:
                continue
            bars.append({"ts": ts, "close": cl})
        else:
            ts = float(c[0])
            if ts > 1e12:
                ts /= 1000.0
            bars.append({"ts": ts, "close": float(c[4])})
    bars.sort(key=lambda b: b["ts"])
    return bars


def _fetch_basis_series(n_target: int) -> tuple[np.ndarray, np.ndarray, str]:
    """PF−FF basis bps for BTC and ETH (Kraken charts, capped ~1440)."""
    import urllib.request

    def one(sym: str) -> list[dict[str, float]]:
        url = f"https://futures.kraken.com/api/charts/v1/trade/{sym}/1m?count={min(n_target, 1440)}"
        req = urllib.request.Request(url, headers={"User-Agent": "kraken-mm-creative/0.1"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            return _parse_kraken_candles(json.loads(resp.read().decode()))

    try:
        pf_b, ff_b = one("PF_XBTUSD"), one("FF_XBTUSD_261225")
        pf_e, ff_e = one("PF_ETHUSD"), one("FF_ETHUSD_260925")
    except Exception as exc:  # noqa: BLE001
        return np.array([]), np.array([]), f"basis_fetch_failed:{exc}"

    def basis(pf: list[dict[str, float]], ff: list[dict[str, float]]) -> dict[int, float]:
        tp = {int(x["ts"]): x["close"] for x in pf}
        tf = {int(x["ts"]): x["close"] for x in ff}
        out = {}
        for t in sorted(set(tp) & set(tf)):
            if tp[t] > 0:
                out[t] = 1e4 * (tf[t] / tp[t] - 1.0)
        return out

    bb, be = basis(pf_b, ff_b), basis(pf_e, ff_e)
    common = sorted(set(bb) & set(be))
    if len(common) < 100:
        return np.array([]), np.array([]), "basis_align_thin"
    return (
        np.asarray([bb[t] for t in common], dtype=float),
        np.asarray([be[t] for t in common], dtype=float),
        f"kraken_pf_ff_n={len(common)}",
    )


def _tox_proxy(inv: np.ndarray, rets: np.ndarray) -> np.ndarray:
    """Rolling alignment of inventory sign with returns (adverse = toxic)."""
    n = len(inv)
    out = np.zeros(n)
    for i in range(1, n):
        # positive tox if long & up or short & down continued
        if abs(inv[i - 1]) < 1e-9 or not np.isfinite(rets[i]):
            out[i] = out[i - 1] * 0.95
            continue
        adverse = 1.0 if inv[i - 1] * rets[i] > 0 else -1.0
        out[i] = 0.9 * out[i - 1] + 0.1 * adverse
    return out


def simulate_mm_pair_arm(
    name: str,
    pb: np.ndarray,
    pe: np.ndarray,
    *,
    beta_ols: np.ndarray,
    beta_ew: np.ndarray,
    beta_kalman: np.ndarray,
    cascade: np.ndarray,
    corr60: np.ndarray,
    basis_btc: np.ndarray | None,
    basis_eth: np.ndarray | None,
    ts: np.ndarray,
    seed: int = 42,
    return_paths: bool = False,
) -> CreativeResult | tuple[CreativeResult, dict[str, np.ndarray]]:
    """MM inventory construction + optional clip backstop.

    When ``return_paths``: also return ts/residual/equity_fee_adj/mtm/fee_cum.
    """
    n = len(pb)
    Br0 = EQUITY_USD * UTIL_FRAC * RESIDUAL_SOFT_FRAC
    rng = np.random.default_rng(seed + hash(name) % 10007)
    rb = np.diff(np.log(pb), prepend=0.0)
    re = np.diff(np.log(pe), prepend=0.0)
    beta_ols_f = _ffill_beta(beta_ols, 1.0)
    beta_ew_f = _ffill_beta(beta_ew, 1.0)
    beta_k_f = _ffill_beta(beta_kalman, 1.0)

    db = de = 0.0  # inventory USD
    resid = np.zeros(n)
    corr_s = np.zeros(n)
    mtm_s = np.zeros(n)
    fee_cum_s = np.zeros(n)
    equity_s = np.zeros(n)
    mtm = 0.0
    prev_db = prev_de = 0.0
    fees_clip = fees_mm = 0.0
    clip_turn = skew_turn = 0.0
    n_clip = n_skew = 0
    skew_dabs = clip_dabs = 0.0
    building_in_band = 0
    in_band = 0
    abs_hist: list[float] = []
    max_abs_r = 0.0
    # OU state for E6
    ou_mean = 0.0
    ou_var = 1.0

    family = {
        "ols_60m_clip": "control_clip",
        "skew_only": "E5_skew",
        "beta_regime_corr": "E1_regime",
        "beta_session": "E1_regime",
        "br_asymmetric": "E2_bands",
        "br_tox_scaled": "E2_bands",
        "basis_gate_skew": "E3_basis",
        "cascade_pause_skew": "E4_cascade",
        "cascade_prehedge_skew": "E4_cascade",
        "btc_leg_skew": "E5_skew",
        "kalman_sleeve_ou": "E6_invention",
    }.get(name, "other")

    for i in range(n):
        if return_paths and i > 0:
            rb_px = float(pb[i] / pb[i - 1] - 1.0)
            re_px = float(pe[i] / pe[i - 1] - 1.0)
            mtm += prev_db * rb_px + prev_de * re_px

        # --- β selection ---
        if name == "ols_60m_clip":
            beta = float(beta_ols_f[i])
        elif name == "beta_regime_corr":
            c = float(corr60[i]) if np.isfinite(corr60[i]) else 0.7
            # high corr → blend toward stress floor; calm → ols
            if c >= 0.85:
                beta = max(STRESS_BETA_FLOOR, float(beta_ols_f[i]))
            elif c <= 0.55:
                beta = float(beta_ols_f[i])
            else:
                w = (c - 0.55) / 0.30
                beta = (1 - w) * float(beta_ols_f[i]) + w * max(
                    STRESS_BETA_FLOOR, float(beta_ols_f[i])
                )
        elif name == "beta_session":
            # UTC hour from ts
            hour = int(datetime.fromtimestamp(float(ts[i]), tz=timezone.utc).hour)
            # US cash 14-21 UTC: use ewma (faster); Asia 0-7: ols slow; else ols
            if 14 <= hour < 21:
                beta = float(beta_ew_f[i])
            elif hour < 7:
                beta = 0.7 * float(beta_ols_f[i]) + 0.3 * float(beta_ew_f[i])
            else:
                beta = float(beta_ols_f[i])
        elif name == "kalman_sleeve_ou":
            beta = float(beta_k_f[i])
        elif name == "ols_sleeve_ou":
            beta = float(beta_ols_f[i])
        elif name == "ewma_sleeve_ou":
            beta = float(beta_ew_f[i])
        elif name == "fixed_beta_ou":
            beta = 1.068  # bakeoff ols_beta_median; no online β
        else:
            beta = float(beta_ols_f[i])

        casc = bool(cascade[i])
        r_pre = _residual(db, de, beta)

        # --- Br policy ---
        Br = Br0
        tox_b = 1.0 if db * rb[i] > 0 else 0.0
        tox_e = 1.0 if de * re[i] > 0 else 0.0
        tox = max(tox_b, tox_e)
        if name == "br_asymmetric":
            # widen band when both legs same-sign building (inventory construction)
            if db * de > 0 and abs(r_pre) < Br0:
                Br = Br0 * 1.5
            elif db * de < 0:
                Br = Br0 * 0.75  # already offsetting — tighten
        elif name == "br_tox_scaled":
            # widen when toxic build (don't fight with clips); tighten when healthy MR
            Br = Br0 * (1.0 + 0.6 * tox)
            if tox < 0.2 and abs(r_pre) > 0:
                Br = Br0 * 0.7

        # cascade pause of *pair skew* (not MM freeze)
        skew_paused = name == "cascade_pause_skew" and casc
        prehedge = name == "cascade_prehedge_skew" and casc

        # basis gate: only apply pair skew when PF-FF dislocation agrees
        basis_ok = True
        if name == "basis_gate_skew" and basis_btc is not None and i < len(basis_btc):
            # if ETH rich vs BTC on dated basis relative, prefer ETH short inventory etc.
            # Gate: require |basis_eth - basis_btc| > 2bps to allow skew
            basis_ok = abs(float(basis_eth[i]) - float(basis_btc[i])) >= 2.0

        # E6 OU: estimate mean-reversion of residual; scale skew strength by κ
        skew_strength = 1.0
        if name in ("kalman_sleeve_ou", "ols_sleeve_ou", "ewma_sleeve_ou", "fixed_beta_ou"):
            # online OU: dr = -κ(r - μ)dt + σ dW → κ ≈ 1 - corr(r_t, r_{t+1})
            abs_hist.append(r_pre)
            if len(abs_hist) > 40:
                series = np.asarray(abs_hist[-80:], dtype=float)
                if len(series) > 5:
                    c1 = np.corrcoef(series[:-1], series[1:])[0, 1]
                    if np.isfinite(c1):
                        kappa = max(0.0, min(1.0, 1.0 - float(c1)))
                        skew_strength = 0.6 + 1.8 * kappa  # stronger when residual MR
            # sleeve budget: prefer BTC sleeve (0.55) for residual park
            # (encoded below via prefer_btc in skew)

        # --- Natural MM fills (adverse selection) ---
        shock_b = INV_SHOCK_USD * (0.25 + 35.0 * abs(float(rb[i])))
        shock_e = INV_SHOCK_USD * (0.25 + 35.0 * abs(float(re[i])))
        dep_b = math.copysign(shock_b, float(rb[i]) if rb[i] != 0 else 1.0)
        dep_e = math.copysign(shock_e, float(re[i]) if re[i] != 0 else 1.0)
        dep_b += float(rng.normal(0, INV_SHOCK_USD * 0.12))
        dep_e += float(rng.normal(0, INV_SHOCK_USD * 0.12))

        # Soft clamp (MM local bands)
        db_try = float(np.clip(db + dep_b, -SOFT_USD, SOFT_USD))
        de_try = float(np.clip(de + dep_e, -SOFT_USD, SOFT_USD))
        # natural fill accepted
        nat_db, nat_de = db_try - db, de_try - de
        db, de = db_try, de_try
        if abs(nat_db) + abs(nat_de) > 1e-9:
            fees_mm += (abs(nat_db) + abs(nat_de)) * MAKER_FEE_BPS * 1e-4

        r_mid = _residual(db, de, beta)
        growing = abs(db) + abs(de) > abs(db - nat_db) + abs(de - nat_de) + 1e-9

        # --- Pair skew inventory transfer (core product) ---
        # Desired: move residual toward 0 by biasing MM fills on offsetting leg.
        # Positive r (ETH-heavy) → encourage BTC long fills / ETH short fills.
        skew_db = skew_de = 0.0
        allow_skew = not skew_paused and basis_ok and name != "ols_60m_clip"
        if name == "ols_60m_clip":
            allow_skew = False

        if allow_skew and abs(r_mid) > 0.25 * Br:
            # directed fill size ∝ residual pressure
            pressure = min(1.5, abs(r_mid) / max(Br, 1e-9)) * skew_strength
            fill = SKEW_FILL_FRAC * INV_SHOCK_USD * pressure
            if prehedge:
                fill *= 1.6  # stronger pair skew ahead of cascade
            prefer_btc = name in (
                "btc_leg_skew",
                "kalman_sleeve_ou",
                "ols_sleeve_ou",
                "ewma_sleeve_ou",
                "fixed_beta_ou",
                "skew_only",
                "beta_regime_corr",
                                  "beta_session", "br_asymmetric", "br_tox_scaled",
                                  "basis_gate_skew", "cascade_pause_skew", "cascade_prehedge_skew")
            if r_mid > 0:
                # need more BTC or less ETH
                if prefer_btc or name != "btc_leg_skew":
                    skew_db = fill  # buy BTC inventory via MM
                if name != "btc_leg_skew":
                    skew_de = -0.5 * fill  # lean ETH short / reduce long
            else:
                if prefer_btc or name != "btc_leg_skew":
                    skew_db = -fill
                if name != "btc_leg_skew":
                    skew_de = 0.5 * fill

            # Fuse-aware: never expand the worsen side past HARD; never expand
            # add-side when already soft-long toxic on that name (one-sentence clip lesson).
            if db * skew_db > 0 and abs(db) > 0.85 * SOFT_USD:
                skew_db *= 0.25  # damp add into soft
            if de * skew_de > 0 and abs(de) > 0.85 * SOFT_USD:
                skew_de *= 0.25

            new_b = float(np.clip(db + skew_db, -HARD_USD, HARD_USD))
            new_e = float(np.clip(de + skew_de, -HARD_USD, HARD_USD))
            realized_db, realized_de = new_b - db, new_e - de
            if abs(realized_db) + abs(realized_de) > 1e-9:
                n_skew += 1
                skew_turn += abs(realized_db) + abs(realized_de)
                fees_mm += (abs(realized_db) + abs(realized_de)) * MAKER_FEE_BPS * 1e-4
                r_after_skew = _residual(new_b, new_e, beta)
                skew_dabs += max(0.0, abs(r_mid) - abs(r_after_skew))
                db, de = new_b, new_e

        r_post_skew = _residual(db, de, beta)

        # --- Clip backstop (fuse) ---
        clip_thr = Br * BACKSTOP_BR_MULT
        if name == "ols_60m_clip":
            clip_thr = 1.0  # aggressive control
        if name == "skew_only":
            clip_thr = HARD_USD * 0.9  # almost never clip; hard fuse only
        # br_* arms: clip only outside Br*mult
        traded = 0.0
        if abs(r_post_skew) > clip_thr:
            target = 0.0 if name == "ols_60m_clip" else math.copysign(0.5 * Br, r_post_skew)
            prefer = name != "btc_leg_skew"  # btc_leg prefers btc=True actually
            prefer_btc_clip = True
            if name == "btc_leg_skew":
                prefer_btc_clip = True
            nb, ne, traded = _apply_hedge_clip(
                db, de, beta=beta, target_r=target, max_clip=CLIP_USD, prefer_btc=prefer_btc_clip
            )
            nb = float(np.clip(nb, -HARD_USD, HARD_USD))
            ne = float(np.clip(ne, -HARD_USD, HARD_USD))
            if traded > 0:
                n_clip += 1
                clip_turn += traded
                fees_clip += traded * MAKER_FEE_BPS * 1e-4  # treat as maker RO when possible
                r_after = _residual(nb, ne, beta)
                clip_dabs += max(0.0, abs(r_post_skew) - abs(r_after))
                db, de = nb, ne

        r = _residual(db, de, beta)
        resid[i] = r
        stress_b = max(STRESS_BETA_FLOOR, abs(beta))
        corr_s[i] = _corr_delta(db, de, stress_b)
        max_abs_r = max(max_abs_r, abs(r))
        if abs(r) <= Br:
            in_band += 1
            if growing or n_skew > 0:
                building_in_band += 1
        if return_paths:
            fee_now = fees_clip + fees_mm
            mtm_s[i] = mtm
            fee_cum_s[i] = fee_now
            equity_s[i] = mtm - fee_now
            prev_db, prev_de = db, de

    total_red = skew_dabs + clip_dabs
    result = CreativeResult(
        name=name,
        family=family,
        resid_path_vol=float(np.std(np.diff(resid))),
        peak_abs_corr_delta=float(np.max(np.abs(corr_s))),
        mean_abs_residual=float(np.mean(np.abs(resid))),
        time_in_band_Br=float(in_band / max(n, 1)),
        time_building_in_band=float(building_in_band / max(n, 1)),
        fee_drag_clips=float(fees_clip),
        fee_drag_mm=float(fees_mm),
        fee_adj_proxy=float(-fees_clip - fees_mm),  # inventory MTM omitted; fee focus
        clip_turnover=float(clip_turn),
        skew_turnover=float(skew_turn),
        n_clip_bars=n_clip,
        n_skew_fill_bars=n_skew,
        resid_reduction_from_skew_frac=float(skew_dabs / total_red) if total_red > 1e-9 else 0.0,
        resid_reduction_from_clips_frac=float(clip_dabs / total_red) if total_red > 1e-9 else 0.0,
        max_abs_residual=float(max_abs_r),
        notes=f"Br0={Br0:.1f}; backstop_mult={BACKSTOP_BR_MULT}",
    )
    if return_paths:
        return result, {
            "ts": np.asarray(ts, dtype=float),
            "residual": resid,
            "corr_delta": corr_s,
            "mtm": mtm_s,
            "fee_cum": fee_cum_s,
            "equity_fee_adj": equity_s,
        }
    return result


def score_pair_via_mm(row: CreativeResult, ols: CreativeResult) -> float:
    """Higher = better pair-via-MM. Prefer skew control, few clips, ok residual."""
    vol_ratio = row.resid_path_vol / max(ols.resid_path_vol, 1e-12)
    clip_ratio = row.n_clip_bars / max(ols.n_clip_bars, 1)
    return (
        + 3.0 * row.resid_reduction_from_skew_frac
        + 2.0 * row.time_building_in_band
        + 1.5 * row.time_in_band_Br
        - 2.5 * min(vol_ratio, 3.0)
        - 2.0 * min(clip_ratio, 3.0)
        - 0.01 * row.peak_abs_corr_delta
        - 0.05 * row.fee_drag_clips
        + 0.5 * (row.skew_turnover / max(row.skew_turnover + row.clip_turnover, 1e-9))
    )


def promote_or_kill(rows: list[CreativeResult]) -> dict[str, Any]:
    by = {r.name: r for r in rows}
    ols = by.get("ols_60m_clip")
    reasons: list[str] = []
    if ols is None:
        return {"verdict": "error", "reasons": ["missing ols_60m_clip"]}

    ranked = sorted(rows, key=lambda r: score_pair_via_mm(r, ols), reverse=True)
    promoted = None
    for r in ranked:
        if r.name == "ols_60m_clip":
            continue
        vol_ok = r.resid_path_vol <= ols.resid_path_vol * OLS_VOL_TOL
        clip_ok = r.n_clip_bars <= ols.n_clip_bars * (1.0 - CLIP_REDUCE_MIN)
        skew_ok = r.resid_reduction_from_skew_frac >= 0.35 or r.n_skew_fill_bars >= 100
        band_ok = r.time_in_band_Br >= ols.time_in_band_Br - 0.05
        peak_ok = r.peak_abs_corr_delta <= ols.peak_abs_corr_delta * 1.15
        tag = (
            f"{r.name}: vol_ratio={r.resid_path_vol/ols.resid_path_vol:.2f} "
            f"clip_ratio={r.n_clip_bars/max(ols.n_clip_bars,1):.2f} "
            f"skew_frac={r.resid_reduction_from_skew_frac:.2f} "
            f"build_in_band={r.time_building_in_band:.2f}"
        )
        if vol_ok and clip_ok and skew_ok and band_ok and peak_ok:
            reasons.append(f"PROMOTE {tag}")
            promoted = r.name
            break
        reasons.append(f"KILL {tag}")

    verdict = "conditional_paper_shadow" if promoted else "no_promote_ols_clip_control_only"
    if not promoted:
        reasons.append(
            "No arm beats ols_60m_clip on pair-via-MM lens "
            "(resid within +25%, ≥40% fewer clips, meaningful skew share)."
        )
        # Still pick best research candidate for architecture note
        candidates = [r for r in ranked if r.name != "ols_60m_clip"]
        best = candidates[0].name if candidates else None
        reasons.append(f"Best pair-via-MM score (not promote): {best}")
    return {
        "verdict": verdict,
        "promoted": promoted,
        "winner_by_pair_mm_score": ranked[0].name if ranked else None,
        "research_baseline": "ols_60m_clip",
        "ranked": [r.name for r in ranked],
        "reasons": reasons,
    }


def _plot(path: Path, rows: list[CreativeResult], ols_name: str = "ols_60m_clip") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ols = next(r for r in rows if r.name == ols_name)
    names = [r.name for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    vols = [r.resid_path_vol / ols.resid_path_vol for r in rows]
    clips = [r.n_clip_bars / max(ols.n_clip_bars, 1) for r in rows]
    skewf = [r.resid_reduction_from_skew_frac for r in rows]
    axes[0].bar(x - 0.2, vols, width=0.25, label="resid_vol / ols")
    axes[0].bar(x + 0.05, clips, width=0.25, label="clip_bars / ols")
    axes[0].bar(x + 0.3, skewf, width=0.25, label="skew resid-reduction frac")
    axes[0].axhline(1.0, color="gray", ls="--", lw=0.7)
    axes[0].axhline(OLS_VOL_TOL, color="red", ls=":", lw=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Creative round: pair inventory via MM (vs ols_60m_clip)")

    build = [r.time_building_in_band for r in rows]
    fees = [r.fee_drag_clips for r in rows]
    axes[1].bar(x - 0.15, build, width=0.3, label="time building in band")
    ax2 = axes[1].twinx()
    ax2.bar(x + 0.15, fees, width=0.3, color="#ff7f0e", alpha=0.7, label="clip fee drag")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    axes[1].set_ylabel("fraction")
    ax2.set_ylabel("fee USD")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(*, days: float = 3.0, seed: int = 42) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(120, int(days * 24 * 60))
    gaps: list[str] = []

    btc = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
    eth = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
    ts, pb, pe = align_bars(btc, eth)
    source = "binance_um_1m"
    if len(ts) < 200:
        raise RuntimeError("insufficient bars")

    rx = np.diff(np.log(pb), prepend=np.nan)
    ry = np.diff(np.log(pe), prepend=np.nan)
    beta_ols, _, _ = rolling_ols_beta(pb, pe, 60)
    beta_ew = ewma_beta(pb, pe, 30)
    beta_k = _kalman_beta(rx, ry)
    cascade = _causal_cascade_mask(pb)
    corr60 = _rolling_corr(rx, ry, 60)

    # Basis: align PF-FF to binance length by reindexing last N
    bb, be, basis_note = _fetch_basis_series(min(len(ts), 1440))
    basis_btc = basis_eth = None
    if len(bb) >= 100:
        # map onto end of binance window
        basis_btc = np.full(len(ts), np.nan)
        basis_eth = np.full(len(ts), np.nan)
        k = min(len(bb), len(ts))
        basis_btc[-k:] = bb[-k:]
        basis_eth[-k:] = be[-k:]
        # ffill within
        basis_btc = _ffill_beta(basis_btc, 0.0)
        basis_eth = _ffill_beta(basis_eth, 0.0)
    else:
        gaps.append(basis_note)
        gaps.append("basis_gate_arm_uses_neutral_gate_when_basis_missing")

    gaps.append("cascade_proxy=btc_|r|_trailing_q90_not_forceOrder")
    gaps.append("MM_fills_are_synthetic_adverse+skew_directed_not_L2_queue")

    rows: list[CreativeResult] = []
    for arm in CREATIVE_ARMS:
        rows.append(
            simulate_mm_pair_arm(
                arm,
                pb,
                pe,
                beta_ols=beta_ols,
                beta_ew=beta_ew,
                beta_kalman=beta_k,
                cascade=cascade,
                corr60=corr60,
                basis_btc=basis_btc,
                basis_eth=basis_eth,
                ts=ts,
                seed=seed,
            )
        )

    decision = promote_or_kill(rows)
    fig = OUT_DIR / "creative_round_bakeoff.png"
    _plot(fig, rows)

    ols = next(r for r in rows if r.name == "ols_60m_clip")
    table = []
    for r in rows:
        table.append(
            {
                **asdict(r),
                "vol_vs_ols": r.resid_path_vol / ols.resid_path_vol,
                "clips_vs_ols": r.n_clip_bars / max(ols.n_clip_bars, 1),
                "pair_mm_score": score_pair_via_mm(r, ols),
            }
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "framing": "pair inventory construction via MM; clips=backstop",
        "source": source,
        "span_h": float((ts[-1] - ts[0]) / 3600.0),
        "n_bars": len(ts),
        "basis_note": basis_note,
        "cascade_frac": float(np.mean(cascade)),
        "ols_beta_median": float(np.nanmedian(beta_ols)),
        "table": table,
        "decision": decision,
        "gaps": gaps,
        "promote_rule": {
            "resid_vol_max_vs_ols": OLS_VOL_TOL,
            "min_clip_reduction": CLIP_REDUCE_MIN,
            "min_skew_resid_frac_or_skew_bars": "0.35 or >=100 skew bars",
        },
        "artifacts": {
            "json": str(OUT_DIR / "creative_round_summary.json"),
            "png": str(fig),
            "md": str(OUT_DIR / "CREATIVE_ROUND.md"),
        },
    }
    (OUT_DIR / "creative_round_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    md = [
        "# Creative round — pair inventory via MM",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "**Framing:** Fast Kraken MM builds inventory; pair layer shapes the other "
        "symbol via worsen-only skew / soft asymmetry so the β-residual stays near "
        "band. Aggressive clips = fuse backstop only.",
        "",
        f"**Verdict: `{decision['verdict']}`** · promoted=`{decision.get('promoted')}` · "
        f"best_score=`{decision.get('winner_by_pair_mm_score')}`",
        "",
        "| Arm | family | resid_vol | vs_ols | clips | vs_ols_clips | skew_frac | "
        "build_in_band | clip_fees | peak|corr| | score |",
        "|-----|--------|----------:|-------:|------:|-------------:|----------:|"
        "---------------:|----------:|-----------:|------:|",
    ]
    for row in sorted(table, key=lambda x: -x["pair_mm_score"]):
        md.append(
            f"| `{row['name']}` | {row['family']} | {row['resid_path_vol']:.4f} | "
            f"{row['vol_vs_ols']:.2f} | {row['n_clip_bars']} | {row['clips_vs_ols']:.2f} | "
            f"{row['resid_reduction_from_skew_frac']:.2f} | {row['time_building_in_band']:.3f} | "
            f"{row['fee_drag_clips']:.3f} | {row['peak_abs_corr_delta']:.1f} | "
            f"{row['pair_mm_score']:.3f} |"
        )
    md += ["", "## Reasons", ""]
    for r in decision["reasons"]:
        md.append(f"- {r}")
    md += ["", "## Gaps", ""]
    for g in gaps:
        md.append(f"- `{g}`")
    md += [
        "",
        "## Architecture implication",
        "",
        "If nothing promotes: shared residual controller for future Kraken MM should "
        "default to **ols_60m β driving worsen-only cross-symbol skew** with clips "
        "only at fuse — measure success by inventory construction in-band, not hedge churn.",
        "",
    ]
    (OUT_DIR / "CREATIVE_ROUND.md").write_text("\n".join(md) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    print(json.dumps(run(days=float(args.days), seed=int(args.seed)), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
