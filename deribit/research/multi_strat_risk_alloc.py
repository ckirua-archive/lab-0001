"""Multi-sleeve risk allocator (research-only).

Phase A: load fee-on equity curves → incremental dedupe → 1m Δequity returns →
shrunk covariance → long-only ERC weights (Σw=1, w≤w_max) → synthetic portfolio
diagnostics vs equal-weight / 100% fair_tox.

Phase B (budget map / re-sim) lives elsewhere; this module only stubs the
weight→tilt scale helper used by unit tests.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
DEFAULT_W_MAX = 0.60
EQUITY_TWIN_TOL = 1e-9
RETURN_CORR_DROP = 0.999
BARS_PER_YEAR_1M = 365.25 * 24 * 60  # ~525_960
ANN_SQRT = math.sqrt(BARS_PER_YEAR_1M)

REQUIRED_COLS = ("arm", "ts_ms", "equity_usd")


@dataclass
class AllocResult:
    kept_arms: list[str]
    dropped_arms: list[dict[str, Any]]
    weights: dict[str, float]
    diagnostics: dict[str, Any]
    synthetic: dict[str, Any]
    cov_method: str
    w_max: float = DEFAULT_W_MAX
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Load / returns
# ---------------------------------------------------------------------------


def load_equity_curves(path: Path | str) -> pd.DataFrame:
    """Load parquet with schema ``arm, ts_ms, equity_usd`` (+ optional cols)."""
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"equity parquet missing columns {missing}; got {list(df.columns)}")
    out = df[list(REQUIRED_COLS) + [c for c in df.columns if c not in REQUIRED_COLS]].copy()
    out["arm"] = out["arm"].astype(str)
    out["ts_ms"] = out["ts_ms"].astype(np.int64)
    out["equity_usd"] = out["equity_usd"].astype(float)
    return out.sort_values(["arm", "ts_ms"]).reset_index(drop=True)


def pivot_equity(df: pd.DataFrame) -> pd.DataFrame:
    """Wide equity matrix indexed by ts_ms (columns = arms)."""
    wide = (
        df.pivot_table(index="ts_ms", columns="arm", values="equity_usd", aggfunc="last")
        .sort_index()
    )
    wide.columns = [str(c) for c in wide.columns]
    return wide


def align_equity_1m(wide: pd.DataFrame) -> pd.DataFrame:
    """Reindex to 1-minute grid and forward-fill last equity."""
    if wide.empty:
        return wide
    t0 = int(wide.index.min())
    t1 = int(wide.index.max())
    start = (t0 // MINUTE_MS) * MINUTE_MS
    end = (t1 // MINUTE_MS) * MINUTE_MS
    if end < start:
        return wide.iloc[0:0]
    grid = np.arange(start, end + MINUTE_MS, MINUTE_MS, dtype=np.int64)
    aligned = wide.reindex(wide.index.union(grid)).sort_index()
    aligned = aligned.ffill().reindex(grid)
    aligned = aligned.dropna(how="all")
    return aligned


def equity_delta_returns(aligned: pd.DataFrame) -> pd.DataFrame:
    """1-minute Δequity returns; drop first bar."""
    rets = aligned.diff().iloc[1:]
    return rets.dropna(how="all")


# ---------------------------------------------------------------------------
# Incremental dedupe
# ---------------------------------------------------------------------------


def _max_abs_equity_diff(a: pd.Series, b: pd.Series) -> float:
    both = pd.concat([a, b], axis=1).dropna()
    if both.empty:
        return float("inf")
    return float(np.max(np.abs(both.iloc[:, 0].to_numpy() - both.iloc[:, 1].to_numpy())))


def _return_corr(ra: pd.Series, rb: pd.Series) -> float:
    both = pd.concat([ra, rb], axis=1).dropna()
    if len(both) < 3:
        return float("nan")
    c = both.iloc[:, 0].corr(both.iloc[:, 1])
    return float(c) if c == c else float("nan")


def incremental_dedupe(
    equity_wide: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    twin_tol: float = EQUITY_TWIN_TOL,
    corr_drop: float = RETURN_CORR_DROP,
    prefer_order: list[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Keep arms in order; drop ≡ twin or corr > corr_drop vs already kept.

    ``prefer_order`` (if given) sorts candidates first; remaining arms follow
    lexicographic order of any arms not listed.
    """
    arms = list(equity_wide.columns)
    if prefer_order:
        rank = {a: i for i, a in enumerate(prefer_order)}
        arms = sorted(arms, key=lambda a: (rank.get(a, len(prefer_order)), a))
    else:
        arms = sorted(arms)

    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for arm in arms:
        drop_reason: dict[str, Any] | None = None
        for k in kept:
            mad = _max_abs_equity_diff(equity_wide[arm], equity_wide[k])
            if mad < twin_tol:
                drop_reason = {
                    "arm": arm,
                    "reason": "equity_twin",
                    "twin": k,
                    "max_abs_diff": mad,
                }
                break
            if arm in returns.columns and k in returns.columns:
                corr = _return_corr(returns[arm], returns[k])
                if corr == corr and corr > corr_drop:
                    drop_reason = {
                        "arm": arm,
                        "reason": "return_corr",
                        "twin": k,
                        "corr": corr,
                    }
                    break
        if drop_reason is not None:
            dropped.append(drop_reason)
        else:
            kept.append(arm)
    return kept, dropped


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------


def shrink_covariance(R: np.ndarray) -> tuple[np.ndarray, str]:
    """Ledoit–Wolf if sklearn available; else 0.5 sample + 0.5 diag."""
    X = np.asarray(R, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("R must be T×K with K>=1")
    mask = np.isfinite(X).all(axis=1)
    X = X[mask]
    if X.shape[0] < 2:
        raise ValueError("need ≥2 finite return rows for covariance")

    try:
        from sklearn.covariance import LedoitWolf  # type: ignore

        lw = LedoitWolf().fit(X)
        return np.asarray(lw.covariance_, dtype=float), "ledoit_wolf"
    except Exception:
        sample = np.cov(X, rowvar=False, ddof=1)
        if sample.ndim == 0:
            sample = np.array([[float(sample)]])
        diag = np.diag(np.diag(sample))
        return 0.5 * sample + 0.5 * diag, "diag_load_0.5"


# ---------------------------------------------------------------------------
# Simplex projection + ERC
# ---------------------------------------------------------------------------


def project_capped_simplex(v: np.ndarray, w_max: float, sum_to: float = 1.0) -> np.ndarray:
    """Project onto {w: Σw=sum_to, 0≤w_i≤w_max} (Euclidean)."""
    v = np.asarray(v, dtype=float).copy()
    n = v.size
    if n == 0:
        return v
    if w_max * n < sum_to - 1e-12:
        raise ValueError(f"infeasible: n*w_max={w_max * n} < sum_to={sum_to}")
    lo = float(np.min(v) - w_max - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, 0.0, w_max)
        s = float(w.sum())
        if s > sum_to:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - hi, 0.0, w_max)
    deficit = sum_to - float(w.sum())
    if abs(deficit) > 1e-12:
        room = w_max - w
        free = room > 1e-15
        if deficit > 0 and free.any():
            add = np.zeros_like(w)
            add[free] = room[free]
            scale = deficit / float(add.sum()) if add.sum() > 0 else 0.0
            w = np.clip(w + scale * add, 0.0, w_max)
        elif deficit < 0 and (w > 1e-15).any():
            take = w.copy()
            scale = (-deficit) / float(take.sum())
            w = np.clip(w - scale * take, 0.0, w_max)
    s = float(w.sum())
    if abs(s - sum_to) > 1e-10 and s > 0:
        w = w * (sum_to / s)
        w = np.clip(w, 0.0, w_max)
        if abs(float(w.sum()) - sum_to) > 1e-8:
            free_idx = int(np.argmax(w_max - w))
            w[free_idx] = min(w_max, max(0.0, w[free_idx] + (sum_to - float(w.sum()))))
    return w


def erc_weights(
    cov: np.ndarray,
    *,
    w_max: float = DEFAULT_W_MAX,
    max_iter: int = 5_000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Long-only equal risk contribution via iterative RC reweight + projection."""
    Sigma = np.asarray(cov, dtype=float)
    n = Sigma.shape[0]
    if Sigma.shape != (n, n):
        raise ValueError("cov must be square")
    if n == 1:
        return np.array([1.0])
    w = project_capped_simplex(np.full(n, 1.0 / n), w_max)
    for _ in range(max_iter):
        Sw = Sigma @ w
        port_var = float(w @ Sw)
        if port_var <= 0 or not math.isfinite(port_var):
            break
        rc = w * Sw
        rc = np.maximum(rc, 1e-18)
        target = port_var / n
        w_new = w * (target / rc)
        w_new = project_capped_simplex(w_new, w_max)
        if float(np.linalg.norm(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    return w


def inverse_vol_weights(cov: np.ndarray, *, w_max: float = DEFAULT_W_MAX) -> np.ndarray:
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    inv = 1.0 / vol
    return project_capped_simplex(inv, w_max)


def max_sharpe_diag_weights(
    mean: np.ndarray, cov: np.ndarray, *, w_max: float = DEFAULT_W_MAX
) -> np.ndarray:
    """Cheap long-only max-Sharpe diagnostic (diag vol; clip + simplex)."""
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    score = np.asarray(mean, dtype=float) / vol
    score = np.maximum(score, 0.0)
    if float(score.sum()) <= 0:
        return project_capped_simplex(np.ones_like(score), w_max)
    return project_capped_simplex(score, w_max)


# ---------------------------------------------------------------------------
# Diagnostics + synthetic portfolio
# ---------------------------------------------------------------------------


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    Sw = cov @ w
    return w * Sw


def portfolio_metrics(
    returns: pd.Series | np.ndarray,
    *,
    ann_sqrt: float = ANN_SQRT,
) -> dict[str, float]:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {
            "mean_d_equity": float("nan"),
            "vol": float("nan"),
            "sharpe_ann": float("nan"),
            "max_drawdown_usd": float("nan"),
            "final_equity_usd": float("nan"),
            "n_bars": 0,
        }
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    vol = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    mu = float(np.mean(r))
    sharpe = (mu / vol) * ann_sqrt if vol > 0 else float("nan")
    return {
        "mean_d_equity": mu,
        "vol": vol,
        "sharpe_ann": float(sharpe),
        "max_drawdown_usd": float(dd.min()) if dd.size else 0.0,
        "final_equity_usd": float(equity[-1]),
        "n_bars": int(r.size),
    }


def tilt_scale_from_weight(
    w_sleeve: float, w_ref: float, tilt_frac_base: float = 1.0
) -> float:
    """``tilt_frac_eff = tilt_frac_base * (w_sleeve / w_ref)`` (0 if w_ref≤0)."""
    if w_ref <= 0 or not math.isfinite(w_ref):
        return 0.0
    if not math.isfinite(w_sleeve):
        return 0.0
    return float(tilt_frac_base) * (float(w_sleeve) / float(w_ref))


def clip_scale_from_weight(w_i: float, w_fair: float) -> float:
    """``clip_scale_i = w_i / w_fair`` (0 if w_fair≤0). Hard caps stay unscaled."""
    if w_fair <= 0 or not math.isfinite(w_fair):
        return 0.0
    if not math.isfinite(w_i):
        return 0.0
    return float(w_i) / float(w_fair)



def map_erc_weights_to_budget(
    weights: dict[str, float],
    *,
    w_ref_arm: str = "fair_tox",
    tilt_frac_base: float = 0.15,
    carry_arm: str = "carry_on_fair_tox",
    fade_arm: str = "ridge_carry_fade_control",
) -> dict[str, Any]:
    """Map long-only ERC weights → clip/tilt scales under a single mid policy.

    Composed executable arm = ``fair_tox`` mid + carry/fade tilts:
    ``tilt_frac_eff = |tilt_carry - tilt_fade|`` with sign from the net,
    where each sleeve tilt uses ``tilt_frac_base * (w / w_ref)``.
    Mid-book ``clip_scale`` stays 1.0 (fair reference); overlay clip scales
    are reported for diagnostics. Hard inventory caps are never scaled.
    """
    w_ref = float(weights.get(w_ref_arm, 0.0))
    per_sleeve: dict[str, Any] = {}
    for a, w in weights.items():
        ww = float(w)
        per_sleeve[a] = {
            "weight": ww,
            "tilt_scale": tilt_scale_from_weight(ww, w_ref, 1.0),
            "tilt_frac_eff": tilt_scale_from_weight(ww, w_ref, tilt_frac_base),
            "clip_scale": clip_scale_from_weight(ww, w_ref),
        }
    w_c = float(weights.get(carry_arm, 0.0))
    w_f = float(weights.get(fade_arm, 0.0))
    tilt_c = tilt_scale_from_weight(w_c, w_ref, tilt_frac_base)
    tilt_f = tilt_scale_from_weight(w_f, w_ref, tilt_frac_base)
    net = tilt_c - tilt_f  # carry +1, fade −1
    composed = {
        "mid_policy": w_ref_arm,
        "w_ref": w_ref,
        "tilt_frac_base": float(tilt_frac_base),
        "tilt_frac_carry": float(tilt_c),
        "tilt_frac_fade": float(tilt_f),
        "tilt_frac_eff": float(abs(net)),
        "carry_sign": 1.0 if net >= 0.0 else -1.0,
        "clip_scale": 1.0,
        "clip_scale_overlay": clip_scale_from_weight(w_c + w_f, w_ref),
        "hard_caps_unchanged": True,
        "carry_arm": carry_arm,
        "fade_arm": fade_arm,
    }
    return {
        "w_ref_arm": w_ref_arm,
        "tilt_frac_base": float(tilt_frac_base),
        "per_sleeve": per_sleeve,
        "composed": composed,
    }


def evaluate_budget_promote(
    resim: dict[str, Any],
    fair_tox: dict[str, Any],
    *,
    equal_weight_synth_equity: float,
    inv_mult: float = 1.2,
) -> dict[str, Any]:
    """Research promote gate for Phase-B single-book re-sim.

    PASS requires fee-on equity and signed 5s markout to beat 100% ``fair_tox``
    **and** fee-on equity to beat equal-weight synthetic, with inventory TW|Δ|
    and max|Δ| ≤ ``inv_mult`` × fair_tox. Otherwise diagnostic-only FAIL.
    """

    def _f(d: dict[str, Any], *keys: str, default: float = float("nan")) -> float:
        for k in keys:
            if k in d and d[k] is not None:
                try:
                    return float(d[k])
                except (TypeError, ValueError):
                    pass
        return float(default)

    eq_b = _f(resim, "fee_on_equity_usd", "final_equity_usd")
    eq_f = _f(fair_tox, "fee_on_equity_usd", "final_equity_usd")
    mo_b = _f(resim, "signed_markout_5s_usd", "markout_5s_usd")
    mo_f = _f(fair_tox, "signed_markout_5s_usd", "markout_5s_usd")
    inv_b = _f(resim, "inventory_tw_abs")
    inv_f = _f(fair_tox, "inventory_tw_abs")
    mx_b = _f(resim, "max_abs_net_delta")
    mx_f = _f(fair_tox, "max_abs_net_delta")
    eq_ew = float(equal_weight_synth_equity)

    checks = {
        "equity_beats_fair_tox": bool(eq_b > eq_f),
        "equity_beats_equal_weight_synth": bool(eq_b > eq_ew),
        "mo5_beats_fair_tox": bool(mo_b > mo_f),
        "inventory_tw_abs_le_1.2x": bool(inv_b <= inv_mult * inv_f + 1e-15),
        "max_abs_net_delta_le_1.2x": bool(mx_b <= inv_mult * mx_f + 1e-15),
    }
    passed = all(checks.values())
    return {
        "verdict": "PASS" if passed else "FAIL",
        "diagnostic_only": not passed,
        "checks": checks,
        "numbers": {
            "resim_fee_on_equity_usd": eq_b,
            "fair_tox_fee_on_equity_usd": eq_f,
            "equal_weight_synth_equity_usd": eq_ew,
            "resim_signed_markout_5s_usd": mo_b,
            "fair_tox_signed_markout_5s_usd": mo_f,
            "resim_inventory_tw_abs": inv_b,
            "fair_tox_inventory_tw_abs": inv_f,
            "resim_max_abs_net_delta": mx_b,
            "fair_tox_max_abs_net_delta": mx_f,
            "inv_mult": float(inv_mult),
        },
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

DEFAULT_PREFER_ORDER = [
    "mid_raw",
    "fair_tox",
    "ridge_carry_fade_control",
    "carry_on_fair_tox",
]


def run_allocator(
    equity_df: pd.DataFrame,
    *,
    w_max: float = DEFAULT_W_MAX,
    prefer_order: list[str] | None = None,
    fair_tox_arm: str = "fair_tox",
) -> AllocResult:
    """Full Phase-A pipeline from long equity curves."""
    wide = pivot_equity(equity_df)
    aligned = align_equity_1m(wide)
    rets_all = equity_delta_returns(aligned)
    kept, dropped = incremental_dedupe(
        aligned,
        rets_all,
        prefer_order=prefer_order if prefer_order is not None else DEFAULT_PREFER_ORDER,
    )
    if not kept:
        raise ValueError("no arms left after dedupe")

    rets = rets_all[kept].dropna(how="any")
    if len(rets) < 2:
        raise ValueError("insufficient aligned return bars after dedupe")

    R = rets.to_numpy(dtype=float)
    cov, cov_method = shrink_covariance(R)
    w = erc_weights(cov, w_max=w_max)
    mean = R.mean(axis=0)
    w_inv = inverse_vol_weights(cov, w_max=w_max)
    w_ms = max_sharpe_diag_weights(mean, cov, w_max=w_max)

    rc = risk_contributions(w, cov)
    port_var = float(w @ cov @ w)
    cond = float(np.linalg.cond(cov)) if cov.size else float("nan")
    sleeve_vol = np.sqrt(np.maximum(np.diag(cov), 0.0))
    sleeve_sharpe = np.where(sleeve_vol > 0, (mean / sleeve_vol) * ANN_SQRT, np.nan)

    weights = {a: float(w[i]) for i, a in enumerate(kept)}
    diagnostics: dict[str, Any] = {
        "cov_method": cov_method,
        "cov_condition_number": cond,
        "portfolio_variance": port_var,
        "portfolio_vol": math.sqrt(port_var) if port_var >= 0 else float("nan"),
        "per_sleeve": {
            a: {
                "vol": float(sleeve_vol[i]),
                "mean_d_equity": float(mean[i]),
                "sharpe_ann": float(sleeve_sharpe[i]) if sleeve_sharpe[i] == sleeve_sharpe[i] else None,
                "risk_contribution": float(rc[i]),
                "risk_contribution_share": float(rc[i] / port_var) if port_var > 0 else None,
                "marginal_risk": float((cov @ w)[i]),
            }
            for i, a in enumerate(kept)
        },
        "diag_weights": {
            "inverse_vol": {a: float(w_inv[i]) for i, a in enumerate(kept)},
            "max_sharpe_diag": {a: float(w_ms[i]) for i, a in enumerate(kept)},
        },
        "n_return_bars": int(len(rets)),
        "ann_sqrt_bars": ANN_SQRT,
    }

    r_erc = R @ w
    r_ew = R @ np.full(len(kept), 1.0 / len(kept))
    syn: dict[str, Any] = {
        "erc": portfolio_metrics(r_erc),
        "equal_weight": portfolio_metrics(r_ew),
    }
    if fair_tox_arm in kept:
        j = kept.index(fair_tox_arm)
        syn["fair_tox_100pct"] = portfolio_metrics(R[:, j])
        w_fair = weights[fair_tox_arm]
        syn["tilt_scale_stub"] = {a: tilt_scale_from_weight(weights[a], w_fair) for a in kept}
        syn["clip_scale_stub"] = {a: clip_scale_from_weight(weights[a], w_fair) for a in kept}
    else:
        syn["fair_tox_100pct"] = None
        syn["note"] = f"{fair_tox_arm!r} not in kept arms after dedupe"

    syn["erc"]["equity_path_tail"] = [
        float(x) for x in np.cumsum(r_erc)[-min(5, len(r_erc)) :]
    ]

    return AllocResult(
        kept_arms=kept,
        dropped_arms=dropped,
        weights=weights,
        diagnostics=diagnostics,
        synthetic=syn,
        cov_method=cov_method,
        w_max=w_max,
    )


def write_outputs(result: AllocResult, out_dir: Path | str) -> dict[str, Path]:
    """Write JSON + Markdown under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "multi_strat_risk_alloc.json"
    md_path = out / "multi_strat_risk_alloc.md"
    payload = result.to_dict()
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown(result), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def _format_markdown(result: AllocResult) -> str:
    lines: list[str] = []
    lines.append("# Multi-strat risk allocator (Phase A)\n")
    lines.append(
        "**Scope:** research-only capital-split upper bound. "
        "Not paper/LIVE. Not a single-book executable mix of mids.\n"
    )
    lines.append(f"- Covariance: **{result.cov_method}**\n")
    lines.append(f"- `w_max`: **{result.w_max}**\n")
    lines.append(f"- Kept arms ({len(result.kept_arms)}): `{', '.join(result.kept_arms)}`\n")
    if result.dropped_arms:
        lines.append("\n## Dropped (incremental dedupe)\n")
        for d in result.dropped_arms:
            lines.append(f"- `{d.get('arm')}` — {d.get('reason')} vs `{d.get('twin')}`\n")
    lines.append("\n## ERC weights\n")
    lines.append("| arm | weight |\n|---|---:|\n")
    for a, w in result.weights.items():
        lines.append(f"| `{a}` | {w:.6f} |\n")
    cond = result.diagnostics.get("cov_condition_number")
    lines.append(f"\n- Σ condition number: **{cond}**\n")
    lines.append("\n## Synthetic portfolio (fee-on Δequity)\n")
    for name in ("erc", "equal_weight", "fair_tox_100pct"):
        m = result.synthetic.get(name)
        if not m:
            lines.append(f"- **{name}**: n/a\n")
            continue
        lines.append(
            f"- **{name}**: final={m.get('final_equity_usd'):.4f} "
            f"maxDD={m.get('max_drawdown_usd'):.4f} "
            f"sharpe_ann={m.get('sharpe_ann'):.4f} "
            f"vol={m.get('vol'):.6f}\n"
        )
    lines.append(
        "\n## Note\n"
        "Phase A is a capital-split **upper bound** (independent books). "
        "Phase B maps weights → clip/tilt under a **single** mid (`fair_tox`) "
        "and re-sims; see `budget_resim.json`. Research-only — not paper/LIVE.\n"
    )
    return "".join(lines)


def default_paths(repo: Path | None = None) -> dict[str, Path]:
    root = repo or Path(__file__).resolve().parents[1]
    return {
        "repo": root,
        "fixture": root / "research" / "fixtures" / "arm_equity_curves_fixture.parquet",
        "bakeoff": root
        / "research"
        / "out"
        / "ridge_signal_bakeoff"
        / "arm_equity_curves.parquet",
        "out_dir": root / "research" / "out" / "multi_strat_risk_alloc",
    }
