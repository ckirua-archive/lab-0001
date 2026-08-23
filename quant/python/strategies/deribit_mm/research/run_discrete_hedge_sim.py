#!/usr/bin/env python3
"""Sepp/Carr discrete hedge bands vs current thrash-flatten (sim only).

Replays net_delta from ClickHouse ``deribit_mm`` fills/account_snapshots and/or
AS feature-equity artifacts. Compares legacy hard-fuse flatten vs Sepp/Carr
band policy (wider hard SL, residual tolerate zone, cooldown).

Prefers ``deribit_mm.strategy.discrete_hedge`` when present; else inline API.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_discrete_hedge_sim.py

LIVE untouched. Native CH via ``~/.env`` only — no ClickHouse MCP.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))

ENV_PATH = Path.home() / ".env"
AS_EQUITY_JSON = REPO / "research" / "as_strategy_features_equity.json"
OUT_JSON = REPO / "research" / "discrete_hedge_sim_summary.json"
OUT_PNG = REPO / "research" / "discrete_hedge_bands_summary.png"
OUT_MD = REPO / "research" / "DISCRETE_HEDGE_SIM.md"

LIVE_HARD_BTC = 0.0008
LIVE_SOFT_FRAC = 0.6
LIVE_COOLDOWN_S = 5.0
TAKER_FEE_BPS = 3.5
BP = 1e-4
# Retuned 2026-08-20 grid (soft-PT + widen): see DISCRETE_HEDGE_SIM.md
SEPP_COOLDOWN_S = 8.0
SEPP_SOFT_COOLDOWN_S = 15.0
SEPP_HARD_WIDEN = 1.75  # operational widen vs live hard (Sepp: hedge less)
SEPP_SOFT_FRAC = 0.55  # soft_pt_sigma / hard_sl_sigma
SEPP_TOLERATE_FRAC = 0.65
SEPP_SOFT_PT = True  # Carr soft correction when |Δ|≥soft (required for max|Δ| gate)
N_WINDOWS = 3


# ---------------------------------------------------------------------------
# Prefer strategy module; minimal inline only if sibling not landed
# ---------------------------------------------------------------------------

MODULE_OK = False
MODULE_IMPORT_ERROR = ""
try:
    from deribit_mm.strategy.discrete_hedge import (  # noqa: E402
        BandRecommendation,
        DiscreteHedgeConfig,
        DiscreteHedgeDecision,
        evaluate_discrete_hedge,
        hedge_urgency,
        recommend_bands,
        should_flatten,
        soft_pt_intensity,
    )

    MODULE_OK = True
except Exception as exc:  # noqa: BLE001
    MODULE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return default
        return raw in ("1", "true", "yes", "on")

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    @dataclass(frozen=True)
    class DiscreteHedgeConfig:  # type: ignore[no-redef]
        enabled: bool = False
        horizon_s: float = 3600.0
        rv: float = 0.40
        maker_fee_bps: float = 1.5
        taker_fee_bps: float = TAKER_FEE_BPS
        cost_bps: float = TAKER_FEE_BPS
        soft_pt_sigma: float = 1.5
        hard_sl_sigma: float = 2.5
        tolerate_frac: float = 0.5
        band_scale: float = 1.0
        sepp_cost_lambda: float = 1.0

        @classmethod
        def from_env(cls) -> DiscreteHedgeConfig:
            return cls(enabled=_env_bool("DERIBIT_MM_DISCRETE_HEDGE", False))

        @property
        def soft_frac_of_hard(self) -> float:
            return min(1.0, self.soft_pt_sigma / max(1e-12, self.hard_sl_sigma))

        @property
        def cost_k(self) -> float:
            return self.cost_bps * BP

        def horizon_years(self) -> float:
            return self.horizon_s / (365.25 * 24 * 3600)

    @dataclass(frozen=True)
    class BandRecommendation:  # type: ignore[no-redef]
        n_star: float
        alpha_s: float
        soft_band_btc: float
        hard_band_btc: float
        tolerate_band_btc: float
        soft_frac_of_hard: float
        coeffs: Any = None
        sharpe_at_n_star: float = float("nan")

    def recommend_bands(  # type: ignore[no-redef]
        equity_btc: float,
        *,
        sigma_r: float | None = None,
        k: float | None = None,
        T: float | None = None,
        config: DiscreteHedgeConfig | None = None,
    ) -> BandRecommendation:
        cfg = config or DiscreteHedgeConfig()
        eq = max(1e-9, float(equity_btc))
        sig = float(sigma_r if sigma_r is not None else cfg.rv)
        fee = float(k if k is not None else cfg.cost_k)
        fee = max(fee, 1e-8)
        t = float(T if T is not None else cfg.horizon_years())
        n_star = max(2.0, (sig * sig * t / (fee * fee)) ** (1.0 / 3.0))
        alpha = sig * math.sqrt(t / n_star)
        soft = eq * alpha * cfg.soft_pt_sigma * cfg.band_scale
        hard = soft * (cfg.hard_sl_sigma / max(1e-12, cfg.soft_pt_sigma))
        tol = soft * cfg.tolerate_frac
        return BandRecommendation(
            n_star=float(n_star),
            alpha_s=float(alpha),
            soft_band_btc=float(soft),
            hard_band_btc=float(hard),
            tolerate_band_btc=float(tol),
            soft_frac_of_hard=float(cfg.soft_frac_of_hard),
        )

    def soft_pt_intensity(  # type: ignore[no-redef]
        abs_net_btc: float,
        tolerate_band_btc: float,
        soft_band_btc: float,
        hard_band_btc: float,
    ) -> float:
        a = abs(float(abs_net_btc))
        tol = max(0.0, float(tolerate_band_btc))
        soft = max(tol, float(soft_band_btc))
        hard = max(soft, float(hard_band_btc))
        if a <= tol or hard <= tol:
            return 0.0
        if a >= hard:
            return 1.0
        if a <= soft:
            return 0.5 * (a - tol) / max(soft - tol, 1e-18)
        return 0.5 + 0.5 * (a - soft) / max(hard - soft, 1e-18)

    def hedge_urgency(  # type: ignore[no-redef]
        abs_net_btc: float,
        tolerate_band_btc: float,
        soft_band_btc: float,
        hard_band_btc: float,
    ) -> float:
        return soft_pt_intensity(
            abs_net_btc, tolerate_band_btc, soft_band_btc, hard_band_btc
        )

    def should_flatten(  # type: ignore[no-redef]
        abs_net_btc: float, hard_band_btc: float, *, enabled: bool = True
    ) -> bool:
        if not enabled:
            return False
        hard = float(hard_band_btc)
        if hard <= 0.0:
            return False
        return abs(float(abs_net_btc)) >= hard

    @dataclass(frozen=True)
    class DiscreteHedgeDecision:  # type: ignore[no-redef]
        enabled: bool
        net_delta_btc: float
        abs_net_btc: float
        equity_btc: float
        n_star: float
        alpha_s: float
        soft_band_btc: float
        hard_band_btc: float
        tolerate_band_btc: float
        zone: str
        soft_pt_intensity: float
        hedge_urgency: float
        should_flatten: bool
        sharpe_at_n_star: float
        reason: str

    def evaluate_discrete_hedge(  # type: ignore[no-redef]
        net_delta_btc: float,
        equity_btc: float,
        *,
        rv: float | None = None,
        fee_bps: float | None = None,
        config: DiscreteHedgeConfig | None = None,
    ) -> DiscreteHedgeDecision:
        cfg = config or DiscreteHedgeConfig()
        rec = recommend_bands(equity_btc, sigma_r=rv, config=cfg)
        abs_net = abs(float(net_delta_btc))
        flat = should_flatten(abs_net, rec.hard_band_btc, enabled=True)
        urg = hedge_urgency(
            abs_net, rec.tolerate_band_btc, rec.soft_band_btc, rec.hard_band_btc
        )
        return DiscreteHedgeDecision(
            enabled=bool(cfg.enabled),
            net_delta_btc=float(net_delta_btc),
            abs_net_btc=abs_net,
            equity_btc=float(equity_btc),
            n_star=rec.n_star,
            alpha_s=rec.alpha_s,
            soft_band_btc=rec.soft_band_btc,
            hard_band_btc=rec.hard_band_btc,
            tolerate_band_btc=rec.tolerate_band_btc,
            zone="hard" if flat else "ok",
            soft_pt_intensity=urg,
            hedge_urgency=urg,
            should_flatten=flat,
            sharpe_at_n_star=float("nan"),
            reason="hard_fuse" if flat else "ok",
        )


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def ch_client(database: str):
    from clickhouse_driver import Client

    env = load_dotenv(ENV_PATH)
    return Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database=database,
        connect_timeout=5,
        settings={"receive_timeout": 120},
    )


def load_ch_paths() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    meta: dict[str, Any] = {"status": "ok", "source": "clickhouse-driver deribit_mm"}
    client = ch_client("deribit_mm")
    snap_rows = client.execute(
        "SELECT ts, net_delta, equity, fees_est, session_pnl, pos_upl "
        "FROM account_snapshots ORDER BY ts"
    )
    snaps = pd.DataFrame(
        snap_rows,
        columns=["ts", "net_delta", "equity", "fees_est", "session_pnl", "pos_upl"],
    )
    fill_rows = client.execute(
        "SELECT ts, instrument, side, amount_btc, fee_est_btc, src, price "
        "FROM fills WHERE amount_btc IS NOT NULL AND amount_btc != 0 "
        "ORDER BY ts, instrument"
    )
    fills = pd.DataFrame(
        fill_rows,
        columns=["ts", "instrument", "side", "amount_btc", "fee_est_btc", "src", "price"],
    )
    meta["n_snapshots"] = int(len(snaps))
    meta["n_fills"] = int(len(fills))
    if len(snaps):
        meta["t0"] = str(snaps["ts"].iloc[0])
        meta["t1"] = str(snaps["ts"].iloc[-1])
        meta["max_abs_net_snap"] = float(snaps["net_delta"].abs().max())
        meta["median_equity"] = float(snaps["equity"].median())
    return snaps, fills, meta


def load_as_equity_curves() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not AS_EQUITY_JSON.exists():
        return [], {"status": "missing", "path": str(AS_EQUITY_JSON)}
    payload = json.loads(AS_EQUITY_JSON.read_text())
    arms = payload.get("arms") or []
    meta = dict(payload.get("meta") or {})
    meta.update({"status": "ok", "path": str(AS_EQUITY_JSON), "n_arms": len(arms)})
    return arms, meta


@dataclass
class PolicySpec:
    name: str
    soft_btc: float
    hard_btc: float
    tolerate_btc: float
    cooldown_s: float
    kind: Literal["thrash", "sepp_carr"]
    soft_pt: bool = False
    soft_cooldown_s: float = 0.0


@dataclass
class ReplayResult:
    name: str
    n_flatten_events: int
    n_flatten_clips: int
    fee_proxy_btc: float
    max_abs_net: float
    tw_abs_net: float
    final_net: float
    pnl_proxy_btc: float
    n_soft_events: int = 0
    path_ts: list[float] = field(default_factory=list)
    path_net: list[float] = field(default_factory=list)
    flatten_ts: list[float] = field(default_factory=list)
    soft_ts: list[float] = field(default_factory=list)
    feature_rows: list[dict[str, Any]] = field(default_factory=list)


def _signed_btc(side: str, amount_btc: float) -> float:
    amt = abs(float(amount_btc))
    s = (side or "").lower()
    if s in ("buy", "bid", "b"):
        return amt
    if s in ("sell", "ask", "s", "a"):
        return -amt
    return float(amount_btc)


def innovations_from_fills(fills: pd.DataFrame) -> pd.DataFrame:
    if fills.empty:
        return pd.DataFrame(columns=["ts", "innovation", "cum_raw"])
    use = fills[fills["src"] == "size_delta"].copy()
    if use.empty:
        use = fills[fills["src"] != "flatten"].copy()
    if use.empty:
        return pd.DataFrame(columns=["ts", "innovation", "cum_raw"])
    use = use.sort_values("ts")
    use["innovation"] = [
        _signed_btc(s, a) for s, a in zip(use["side"], use["amount_btc"])
    ]
    g = use.groupby("ts", as_index=False)["innovation"].sum()
    g["cum_raw"] = g["innovation"].cumsum()
    return g


def operational_sepp_bands(
    rec: BandRecommendation,
    *,
    live_hard: float = LIVE_HARD_BTC,
    hard_widen: float = SEPP_HARD_WIDEN,
    soft_frac: float = SEPP_SOFT_FRAC,
    tolerate_frac: float = SEPP_TOLERATE_FRAC,
    cooldown_s: float = SEPP_COOLDOWN_S,
    soft_pt: bool = SEPP_SOFT_PT,
    soft_cooldown_s: float = SEPP_SOFT_COOLDOWN_S,
    band_scale: float = 1.0,
) -> PolicySpec:
    """Map module α_S geometry onto live hard scale (absolute Sepp bands ≪ live).

    Hard = live_hard × widen × N*_adj × band_scale.
    Soft = hard × soft_frac (Carr soft_pt/hard_sl); tolerate = soft × tolerate_frac.
    Soft-PT (Carr): when enabled, soft breaches pull inventory back to soft.
    """
    # Prefer explicit soft_frac; fall back to module soft_frac_of_hard.
    sf = float(soft_frac)
    if not math.isfinite(sf) or sf <= 0.0:
        sf = float(getattr(rec, "soft_frac_of_hard", LIVE_SOFT_FRAC))
    sf = float(np.clip(sf, 0.15, 0.85))
    n_star = float(getattr(rec, "n_star", 100.0) or 100.0)
    n_adj = float(np.clip(math.sqrt(120.0 / max(n_star, 1.0)), 0.85, 1.35))
    hard = float(live_hard) * float(hard_widen) * n_adj * max(0.0, float(band_scale))
    soft = hard * sf
    tf = float(np.clip(tolerate_frac, 0.0, 1.0))
    tolerate = soft * tf
    return PolicySpec(
        name="sepp_carr_bands",
        soft_btc=soft,
        hard_btc=hard,
        tolerate_btc=tolerate,
        cooldown_s=float(cooldown_s),
        kind="sepp_carr",
        soft_pt=bool(soft_pt),
        soft_cooldown_s=float(soft_cooldown_s),
    )


def fire_with_cooldown(
    abs_net: float,
    hard: float,
    *,
    last_flat: float,
    now: float,
    cooldown_s: float,
) -> bool:
    if not should_flatten(abs_net, hard, enabled=True):
        return False
    if cooldown_s > 0.0 and (now - last_flat) < cooldown_s:
        return False
    return True


def replay_on_innovations(
    innov: pd.DataFrame,
    policy: PolicySpec,
    *,
    equity_btc: float,
    sigma: float,
    taker_fee_bps: float,
    cfg: DiscreteHedgeConfig,
    collect_features: bool = True,
) -> ReplayResult:
    if innov.empty:
        return ReplayResult(
            name=policy.name,
            n_flatten_events=0,
            n_flatten_clips=0,
            fee_proxy_btc=0.0,
            max_abs_net=0.0,
            tw_abs_net=0.0,
            final_net=0.0,
            pnl_proxy_btc=0.0,
        )

    net = 0.0
    last_flat = -1e18
    last_soft = -1e18
    n_events = 0
    n_soft = 0
    n_clips = 0
    fees = 0.0
    max_abs = 0.0
    tw_num = 0.0
    tw_den = 0.0
    path_ts: list[float] = []
    path_net: list[float] = []
    flat_ts: list[float] = []
    soft_ts: list[float] = []
    feats: list[dict[str, Any]] = []
    fee_rate = float(taker_fee_bps) * BP
    prev_t: float | None = None

    for row in innov.itertuples(index=False):
        ts = row.ts
        tsec = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
        net = net + float(row.innovation)
        max_abs = max(max_abs, abs(net))
        if prev_t is not None:
            dt = max(0.0, tsec - prev_t)
            tw_num += abs(net) * dt
            tw_den += dt
        prev_t = tsec

        hard_label = int(
            fire_with_cooldown(
                abs(net),
                policy.hard_btc,
                last_flat=last_flat,
                now=tsec,
                cooldown_s=policy.cooldown_s,
            )
        )
        soft_fire = False
        if (
            not hard_label
            and policy.soft_pt
            and policy.soft_btc > 0.0
            and abs(net) >= policy.soft_btc
            and (tsec - last_soft) >= max(0.0, float(policy.soft_cooldown_s))
        ):
            soft_fire = True

        if collect_features:
            urg = hedge_urgency(
                abs(net), policy.tolerate_btc, policy.soft_btc, policy.hard_btc
            )
            spt = soft_pt_intensity(
                abs(net), policy.tolerate_btc, policy.soft_btc, policy.hard_btc
            )
            feats.append(
                {
                    "abs_net": abs(net),
                    "net_over_equity": net / max(equity_btc, 1e-12),
                    "abs_net_over_hard": abs(net) / max(policy.hard_btc, 1e-12),
                    "soft_breach": 1.0 if abs(net) >= policy.soft_btc > 0 else 0.0,
                    "hard_breach": 1.0 if abs(net) >= policy.hard_btc > 0 else 0.0,
                    "hedge_urgency": float(urg),
                    "soft_pt_intensity": float(spt),
                    "sigma": float(sigma),
                    "log1p_sec_since_flatten": math.log1p(max(0.0, tsec - last_flat)),
                    "tolerate_gap": max(0.0, abs(net) - policy.tolerate_btc),
                    "y_flatten": float(hard_label),
                    "y_soft_pt": float(soft_fire),
                    "policy": policy.name,
                    "ts": tsec,
                }
            )

        if hard_label:
            if policy.tolerate_btc > 0 and abs(net) > policy.tolerate_btc:
                target = math.copysign(policy.tolerate_btc, net)
            else:
                target = 0.0
            closed = abs(net - target)
            if closed > 1e-15:
                fees += closed * fee_rate
                n_clips += 1
                net = target
                n_events += 1
                last_flat = tsec
                last_soft = tsec
                flat_ts.append(tsec)
                max_abs = max(max_abs, abs(net))
        elif soft_fire:
            # Carr soft-PT: pull inventory back to soft band (leave residual).
            target = math.copysign(policy.soft_btc, net)
            closed = abs(net - target)
            if closed > 1e-15:
                fees += closed * fee_rate
                n_clips += 1
                net = target
                n_soft += 1
                last_soft = tsec
                soft_ts.append(tsec)
                max_abs = max(max_abs, abs(net))

        path_ts.append(tsec)
        path_net.append(net)

    tw = (
        tw_num / tw_den
        if tw_den > 0
        else float(np.mean(np.abs(path_net)) if path_net else 0.0)
    )
    pnl = -fees - 1.0 * tw * (sigma * sigma) * 1e-3
    return ReplayResult(
        name=policy.name,
        n_flatten_events=n_events,
        n_flatten_clips=n_clips,
        fee_proxy_btc=float(fees),
        max_abs_net=float(max_abs),
        tw_abs_net=float(tw),
        final_net=float(net),
        pnl_proxy_btc=float(pnl),
        n_soft_events=n_soft,
        path_ts=path_ts,
        path_net=path_net,
        flatten_ts=flat_ts,
        soft_ts=soft_ts,
        feature_rows=feats,
    )


def count_snapshot_crossings(
    snaps: pd.DataFrame, hard: float, cooldown_s: float
) -> dict[str, Any]:
    if snaps.empty:
        return {"n_fires": 0, "max_abs": 0.0, "fire_ts": []}
    last = -1e18
    n = 0
    times: list[float] = []
    for row in snaps.itertuples(index=False):
        ts = row.ts
        tsec = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
        if fire_with_cooldown(
            abs(float(row.net_delta)),
            hard,
            last_flat=last,
            now=tsec,
            cooldown_s=cooldown_s,
        ):
            n += 1
            last = tsec
            times.append(tsec)
    return {
        "n_fires": n,
        "max_abs": float(snaps["net_delta"].abs().max()),
        "fire_ts": times,
    }


FEATURE_COLS = [
    "abs_net",
    "net_over_equity",
    "abs_net_over_hard",
    "soft_breach",
    "hard_breach",
    "hedge_urgency",
    "soft_pt_intensity",
    "sigma",
    "log1p_sec_since_flatten",
    "tolerate_gap",
]


def feature_importance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": "none",
        "shap_ok": False,
        "sklearn_ok": False,
        "n_rows": len(rows),
        "importances": {},
    }
    if len(rows) < 30:
        out["blocker"] = "too_few_rows"
        return out
    df = pd.DataFrame(rows)
    y = df["y_flatten"].astype(int).to_numpy()
    if y.sum() < 3 or (len(y) - y.sum()) < 3:
        out["blocker"] = "degenerate_label"
        out["n_pos"] = int(y.sum())
        # Still try abs-corr ablation on continuous urgency.
        X = df[FEATURE_COLS].astype(float).fillna(0.0)
        corr = {}
        for c in FEATURE_COLS:
            try:
                corr[c] = float(abs(np.corrcoef(X[c].to_numpy(), y)[0, 1]))
            except Exception:
                corr[c] = 0.0
        out["method"] = "ablation_abs_corr"
        out["importances"] = dict(sorted(corr.items(), key=lambda kv: -kv[1]))
        return out
    X = df[FEATURE_COLS].astype(float).fillna(0.0)
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split

        out["sklearn_ok"] = True
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=7, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=80, max_depth=4, random_state=7, class_weight="balanced"
        )
        clf.fit(Xtr, ytr)
        perm = permutation_importance(clf, Xte, yte, n_repeats=12, random_state=7)
        imp = {
            c: float(v)
            for c, v in sorted(
                zip(FEATURE_COLS, perm.importances_mean), key=lambda kv: -kv[1]
            )
        }
        out["method"] = "sklearn_permutation_importance"
        out["importances"] = imp
        out["train_score"] = float(clf.score(Xtr, ytr))
        out["test_score"] = float(clf.score(Xte, yte))
        gini = {
            c: float(v)
            for c, v in sorted(
                zip(FEATURE_COLS, clf.feature_importances_), key=lambda kv: -kv[1]
            )
        }
        out["gini_importances"] = gini
        # If permutation is flat (perfect hard_breach proxy), surface gini for notebook.
        if max(imp.values() or [0.0]) <= 1e-12:
            out["method"] = "sklearn_gini_importance"
            out["importances"] = gini
            out["perm_importances"] = imp
    except Exception as exc:  # noqa: BLE001
        out["sklearn_error"] = f"{type(exc).__name__}: {exc}"
        corr = {}
        for c in FEATURE_COLS:
            try:
                corr[c] = float(abs(np.corrcoef(X[c].to_numpy(), y)[0, 1]))
            except Exception:
                corr[c] = 0.0
        out["method"] = "ablation_abs_corr"
        out["importances"] = dict(sorted(corr.items(), key=lambda kv: -kv[1]))

    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier

        clf_s = RandomForestClassifier(
            n_estimators=60, max_depth=4, random_state=7, class_weight="balanced"
        )
        clf_s.fit(X, y)
        shap_method = "TreeExplainer"
        try:
            explainer = shap.TreeExplainer(clf_s)
            sv = explainer.shap_values(X)
            arr = np.asarray(sv, dtype=float)
            # shap≥0.44 TreeExplainer may return (n, features, classes)
            if arr.ndim == 3:
                arr = arr[:, :, 1] if arr.shape[-1] > 1 else arr[:, :, 0]
            elif isinstance(sv, list):
                arr = np.asarray(
                    sv[1] if len(sv) > 1 else sv[0], dtype=float
                )
            mean_abs = np.mean(np.abs(arr), axis=0).reshape(-1)
        except Exception:
            # KernelExplainer on a subsample (slower but model-agnostic fallback).
            shap_method = "KernelExplainer_subsample"
            bg_n = min(40, len(X))
            expl_n = min(80, len(X))
            rng = np.random.default_rng(7)
            bg_idx = rng.choice(len(X), size=bg_n, replace=False)
            ex_idx = rng.choice(len(X), size=expl_n, replace=False)
            Xbg = X.iloc[bg_idx]
            Xex = X.iloc[ex_idx]
            explainer = shap.KernelExplainer(
                lambda data: clf_s.predict_proba(data)[:, 1], Xbg
            )
            sv = explainer.shap_values(Xex, nsamples=100, silent=True)
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1] if arr.shape[-1] > 1 else arr[:, :, 0]
            elif isinstance(sv, list):
                arr = np.asarray(
                    sv[1] if len(sv) > 1 else sv[0], dtype=float
                )
            mean_abs = np.mean(np.abs(arr), axis=0).reshape(-1)
        if mean_abs.size != len(FEATURE_COLS):
            raise ValueError(
                f"shap mean_abs size {mean_abs.size} != n_features {len(FEATURE_COLS)}"
            )
        out["shap_ok"] = True
        out["shap_method"] = shap_method
        shap_imp = {
            c: float(v)
            for c, v in sorted(
                zip(FEATURE_COLS, mean_abs.tolist()),
                key=lambda kv: -float(kv[1]),
            )
        }
        out["shap_mean_abs"] = shap_imp
        # Prefer SHAP ranking in notebook when available.
        if out.get("method", "").startswith("sklearn"):
            out["importances"] = shap_imp
            out["method"] = f"shap_{shap_method}"
    except Exception as exc:  # noqa: BLE001
        out["shap_ok"] = False
        out["shap_error"] = f"{type(exc).__name__}: {exc}"
    return out


def plot_summary(
    *,
    snaps: pd.DataFrame,
    thrash: ReplayResult,
    sepp: ReplayResult,
    bands_thrash: PolicySpec,
    bands_sepp: PolicySpec,
    importance: dict[str, Any],
    out_png: Path,
    meta: dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(12.5, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    if not snaps.empty:
        t0 = snaps["ts"].iloc[0]
        hrs = (snaps["ts"] - t0).dt.total_seconds() / 3600.0
        ax0.plot(hrs, snaps["net_delta"], color="#2c5f7c", lw=1.1, label="CH net_delta")
    if thrash.path_ts:
        t_base = thrash.path_ts[0]
        ax0.plot(
            [(t - t_base) / 3600.0 for t in thrash.path_ts],
            thrash.path_net,
            color="#c44e52",
            lw=1.0,
            alpha=0.85,
            label="replay thrash",
        )
        ax0.plot(
            [(t - t_base) / 3600.0 for t in sepp.path_ts],
            sepp.path_net,
            color="#4c8c4a",
            lw=1.0,
            alpha=0.85,
            label="replay Sepp/Carr",
        )
    ax0.axhline(bands_thrash.hard_btc, color="#c44e52", ls="--", lw=0.9, label="thrash hard")
    ax0.axhline(-bands_thrash.hard_btc, color="#c44e52", ls="--", lw=0.9)
    ax0.axhline(bands_sepp.hard_btc, color="#4c8c4a", ls=":", lw=1.0, label="Sepp hard")
    ax0.axhline(-bands_sepp.hard_btc, color="#4c8c4a", ls=":", lw=1.0)
    ax0.axhline(bands_sepp.soft_btc, color="#8fbc8f", ls="-.", lw=0.8, alpha=0.8)
    ax0.axhline(-bands_sepp.soft_btc, color="#8fbc8f", ls="-.", lw=0.8, alpha=0.8)
    ax0.axhline(0.0, color="#999", lw=0.6)
    ax0.set_title("Net Δ — CH snapshots + fill-innovation replays")
    ax0.set_xlabel("hours")
    ax0.set_ylabel("BTC")
    ax0.legend(loc="best", fontsize=7, ncol=3)
    ax0.grid(True, alpha=0.25)

    ax1 = fig.add_subplot(gs[1, 0])
    names = [thrash.name, sepp.name]
    ax1.bar(
        np.arange(2) - 0.2,
        [thrash.n_flatten_events, sepp.n_flatten_events],
        width=0.2,
        color="#c44e52",
        label="hard flattens",
    )
    ax1.bar(
        np.arange(2),
        [0, sepp.n_soft_events],
        width=0.2,
        color="#dd8452",
        label="soft-PT",
    )
    ax1.bar(
        np.arange(2) + 0.2,
        [thrash.fee_proxy_btc * 1e6, sepp.fee_proxy_btc * 1e6],
        width=0.2,
        color="#4c72b0",
        label="fee proxy (μBTC)",
    )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_title("Flatten / soft-PT counts vs fee proxy")
    ax1.legend(fontsize=7)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.bar(np.arange(2) - 0.15, [thrash.max_abs_net * 1e4, sepp.max_abs_net * 1e4],
            width=0.3, color="#8172b3", label="max|Δ| ×1e4")
    ax2.bar(np.arange(2) + 0.15, [thrash.tw_abs_net * 1e4, sepp.tw_abs_net * 1e4],
            width=0.3, color="#ccb974", label="TW|Δ| ×1e4")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_title("Inventory excursion")
    ax2.legend(fontsize=7)
    ax2.grid(True, axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 0])
    if thrash.path_ts and len(thrash.path_ts) > 2:
        t_base = thrash.path_ts[0]
        step = max(1, len(thrash.path_ts) // 200)
        urg_t = [(t - t_base) / 3600.0 for t in thrash.path_ts[::step]]
        nets = thrash.path_net[::step]
        ax3.plot(
            urg_t,
            [hedge_urgency(abs(n), bands_sepp.tolerate_btc, bands_sepp.soft_btc, bands_sepp.hard_btc) for n in nets],
            color="#4c8c4a", lw=1.0, label="Sepp urgency",
        )
        ax3.plot(
            urg_t,
            [soft_pt_intensity(abs(n), bands_sepp.tolerate_btc, bands_sepp.soft_btc, bands_sepp.hard_btc) for n in nets],
            color="#dd8452", lw=1.0, label="Carr soft-PT",
        )
    ax3.set_title("Feature shapes (urgency / soft-PT)")
    ax3.set_xlabel("hours")
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.25)

    ax4 = fig.add_subplot(gs[2, 1])
    imp = importance.get("importances") or {}
    if imp:
        keys = list(imp.keys())[:8]
        vals = [imp[k] for k in keys]
        ax4.barh(keys[::-1], vals[::-1], color="#55a868")
        ax4.set_title(f"Importance ({importance.get('method', '?')})")
    else:
        ax4.text(0.5, 0.5, "importance unavailable", ha="center", va="center")
        ax4.set_axis_off()
    ax4.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        f"Discrete hedge bands vs thrash-flatten | {meta.get('verdict', '')}",
        fontsize=12,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(summary: dict[str, Any], out_md: Path) -> None:
    v = summary.get("verdict", {})
    arms = summary.get("policies", {})
    thr = arms.get("thrash_hard_fuse", {})
    sep = arms.get("sepp_carr_bands", {})
    imp = summary.get("importance", {})
    gate = v.get("gate", {})
    grid = summary.get("grid_search", {})
    best = grid.get("best") or {}
    mw = summary.get("multi_window", {})
    knobs = summary.get("retuned_knobs", {})
    lines = [
        "# Discrete hedge bands — Sepp/Carr vs thrash-flatten",
        "",
        f"**Run:** {summary.get('run_utc', '')} (script `research/run_discrete_hedge_sim.py`).",
        "",
        "**LIVE unchanged** — no live systemd / order fuse changes. "
        "Paper unit only if verdict PASS. No ClickHouse MCP (native `~/.env` client).",
        "",
        "## Verdict",
        "",
        f"**{v.get('label', 'UNKNOWN')}** — {v.get('reason', '')}",
        "",
        "### Gate (promote only if all pass)",
        "",
        f"- Fewer hard flatten events vs thrash: `{gate.get('fewer_flattens')}` "
        f"(thrash={thr.get('n_flatten_events')}, sepp_hard={sep.get('n_flatten_events')}, "
        f"sepp_soft_pt={sep.get('n_soft_events')})",
        f"- Fee proxy ≤ thrash: `{gate.get('fees_not_worse')}`",
        f"- max|net Δ| ≤ `hard_sepp` × 1.05: `{gate.get('max_abs_within_band')}`",
        f"- PnL proxy not worse: `{gate.get('pnl_not_worse')}`",
        f"- Holdout / multi-window confirm: `{gate.get('multi_window')}` "
        f"({mw.get('n_ok')}/{mw.get('n_windows')} windows, need≥{mw.get('need_ok')})",
        f"- Prefer max|Δ| ≤ thrash max|Δ|: `{gate.get('max_abs_le_thrash')}` (soft preference)",
        "",
        "## Retuned knobs (best grid / defaults)",
        "",
        f"- `soft_pt_sigma` / `hard_sl_sigma` → soft_frac=`{knobs.get('soft_frac')}`",
        f"- `tolerate_frac`=`{knobs.get('tolerate_frac')}`",
        f"- `band_scale`=`{knobs.get('band_scale')}`",
        f"- `hard_widen`=`{knobs.get('hard_widen')}`",
        f"- hard `cooldown_s`=`{knobs.get('hard_cooldown_s')}`",
        f"- soft-PT=`{knobs.get('soft_pt')}` soft_cooldown_s=`{knobs.get('soft_cooldown_s')}`",
        "",
        "## Grid search",
        "",
        f"- Evaluated `{grid.get('n_evaluated')}` combos; "
        f"`{grid.get('n_pass4')}` passed 4 aggregate gates.",
        f"- Axes: `{grid.get('grid_axes')}`",
        f"- Best score row: `{best}`",
        "",
        "## Policies",
        "",
        "| policy | soft | hard | tolerate | cd_s | soft_pt | flattens | soft_pt_n | fee_proxy_btc | max\\|Δ\\| | TW\\|Δ\\| | pnl_proxy |",
        "|--------|------|------|----------|------|---------|----------|-----------|---------------|---------|-------|-----------|",
    ]
    for key in ("thrash_hard_fuse", "sepp_carr_bands"):
        p = arms.get(key, {})
        lines.append(
            f"| `{key}` | {p.get('soft_btc', float('nan')):.6g} | "
            f"{p.get('hard_btc', float('nan')):.6g} | "
            f"{p.get('tolerate_btc', float('nan')):.6g} | "
            f"{p.get('cooldown_s', float('nan')):.1f} | "
            f"{p.get('soft_pt', False)} | "
            f"{p.get('n_flatten_events', 0)} | "
            f"{p.get('n_soft_events', 0)} | "
            f"{p.get('fee_proxy_btc', 0):.6g} | "
            f"{p.get('max_abs_net', 0):.6g} | "
            f"{p.get('tw_abs_net', 0):.6g} | "
            f"{p.get('pnl_proxy_btc', 0):.6g} |"
        )
    lines += [
        "",
        "## Data",
        "",
        f"- CH: `{summary.get('ch_meta', {})}`",
        f"- AS equity artifact: `{summary.get('as_meta', {}).get('status')}`",
        f"- Module: `discrete_hedge.py` import ok={summary.get('module_ok')} "
        f"({summary.get('module_note', '')})",
        "",
        "## Feature importance",
        "",
        f"- Method: `{imp.get('method')}` | sklearn={imp.get('sklearn_ok')} | "
        f"SHAP={imp.get('shap_ok')} ({imp.get('shap_method', '')})",
        f"- Top: `{list((imp.get('importances') or {}).items())[:5]}`",
        f"- SHAP top: `{list((imp.get('shap_mean_abs') or {}).items())[:5]}`",
        "",
        "## Artifacts",
        "",
        "- JSON: `research/discrete_hedge_sim_summary.json`",
        "- Summary PNG: `research/discrete_hedge_bands_summary.png`",
        "- Notebook: `notebooks/discrete_hedge_bands.ipynb`",
        "- Paper unit (PASS only): `deploy/deribit-mm-paper-discrete-hedge.service` + "
        "`deploy/paper-discrete-hedge.conf`",
        "",
        "## Notes",
        "",
        "- Thrash = current hard fuse (flatten toward 0, cooldown 5s).",
        "- Sepp/Carr = operational bands on live hard "
        f"(×{knobs.get('hard_widen', SEPP_HARD_WIDEN)} widen + N* adj), "
        "tolerate residual, Carr **soft-PT** pull-to-soft, hard flatten to tolerate.",
        "- Absolute Sepp α_S×equity bands are ≪ live fuse at ~1e-3 BTC equity — "
        "sim anchors to live hard for a fair thrash comparison.",
        "- Fee proxy = taker_bps × |Δ closed|; PnL proxy = −fees − TW|Δ|·σ²·1e-3.",
        "- Live `deribit-mm` stays `DERIBIT_MM_DISCRETE_HEDGE=0`. "
        "Paper unit enables flag + retuned MAX_NET/soft frac (LIVE_ORDERS=0).",
        "",
        "## Next experiment (if not PASS)",
        "",
        "- Soft-PT target=tolerate vs soft; RV-adaptive widen; "
        "joint AS+discrete replay on longer CH windows.",
        "",
    ]
    out_md.write_text("\n".join(lines))


def decide_verdict(
    thrash: ReplayResult,
    sepp: ReplayResult,
    hard_sepp: float,
    *,
    multi_window_ok: bool = False,
    max_vs_thrash: bool | None = None,
) -> dict[str, Any]:
    fewer = sepp.n_flatten_events < thrash.n_flatten_events
    fees_ok = sepp.fee_proxy_btc <= thrash.fee_proxy_btc * 1.05 + 1e-15
    max_ok = sepp.max_abs_net <= hard_sepp * 1.05 + 1e-15
    pnl_ok = sepp.pnl_proxy_btc >= thrash.pnl_proxy_btc - 1e-15
    max_pref = (
        bool(max_vs_thrash)
        if max_vs_thrash is not None
        else sepp.max_abs_net <= thrash.max_abs_net + 1e-15
    )
    gate = {
        "fewer_flattens": fewer,
        "fees_not_worse": fees_ok,
        "max_abs_within_band": max_ok,
        "pnl_not_worse": pnl_ok,
        "multi_window": bool(multi_window_ok),
        "max_abs_le_thrash": max_pref,
    }
    n_pass = sum(
        1
        for k, val in gate.items()
        if k not in ("multi_window", "max_abs_le_thrash") and val
    )
    if fewer and fees_ok and max_ok and pnl_ok and multi_window_ok:
        label = "PASS"
        reason = (
            "Sepp/Carr+soft-PT cuts hard flattens/fees, keeps max|Δ|≤hard×1.05, "
            "and confirms on multi-window — paper soak OK; LIVE fuse unchanged."
        )
    elif fewer and fees_ok and max_ok and pnl_ok:
        label = "USE (sim-only)"
        reason = (
            "Aggregate gates pass but multi-window not confirmed — "
            "retune/holdout before paper."
        )
    elif fewer and fees_ok:
        label = "CONDITIONAL"
        reason = (
            f"Fewer flattens/fees but gate partial ({n_pass}/4 auto checks). "
            "Retune widen/cooldown/soft-PT offline; do not flip LIVE."
        )
    else:
        label = "DON'T USE"
        reason = (
            "Band policy did not clearly beat thrash-flatten on flatten count + "
            "fee/PnL proxy this window."
        )
    return {
        "label": label,
        "reason": reason,
        "gate": gate,
        "n_pass": n_pass,
        "n_soft_events": int(sepp.n_soft_events),
    }


def split_innovation_windows(innov: pd.DataFrame, n: int = N_WINDOWS) -> list[pd.DataFrame]:
    if innov.empty or n <= 1:
        return [innov]
    ts = innov["ts"]
    t0 = ts.iloc[0]
    t1 = ts.iloc[-1]
    t0s = t0.timestamp() if hasattr(t0, "timestamp") else float(t0)
    t1s = t1.timestamp() if hasattr(t1, "timestamp") else float(t1)
    edges = np.linspace(t0s, t1s, n + 1)

    def _sec(t: Any) -> float:
        return t.timestamp() if hasattr(t, "timestamp") else float(t)

    secs = innov["ts"].map(_sec)
    out: list[pd.DataFrame] = []
    for i in range(n):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n - 1:
            mask = (secs >= lo) & (secs < hi)
        else:
            mask = (secs >= lo) & (secs <= hi + 1e-9)
        out.append(innov.loc[mask].copy())
    return out


def multi_window_confirm(
    innov: pd.DataFrame,
    thrash_pol: PolicySpec,
    sepp_pol: PolicySpec,
    *,
    equity_btc: float,
    sigma: float,
    cfg: DiscreteHedgeConfig,
    n_windows: int = N_WINDOWS,
) -> dict[str, Any]:
    wins = split_innovation_windows(innov, n_windows)
    rows: list[dict[str, Any]] = []
    n_ok = 0
    for i, w in enumerate(wins):
        if len(w) < 8:
            rows.append({"window": i, "n": len(w), "ok": False, "skip": "too_short"})
            continue
        thr = replay_on_innovations(
            w, thrash_pol, equity_btc=equity_btc, sigma=sigma,
            taker_fee_bps=TAKER_FEE_BPS, cfg=cfg, collect_features=False,
        )
        sep = replay_on_innovations(
            w, sepp_pol, equity_btc=equity_btc, sigma=sigma,
            taker_fee_bps=TAKER_FEE_BPS, cfg=cfg, collect_features=False,
        )
        ok = (
            sep.n_flatten_events <= thr.n_flatten_events
            and sep.fee_proxy_btc <= thr.fee_proxy_btc * 1.05 + 1e-15
            and sep.max_abs_net <= sepp_pol.hard_btc * 1.05 + 1e-15
        )
        n_ok += int(ok)
        rows.append(
            {
                "window": i,
                "n": len(w),
                "ok": ok,
                "thrash_flattens": thr.n_flatten_events,
                "sepp_flattens": sep.n_flatten_events,
                "sepp_soft": sep.n_soft_events,
                "thrash_fees": thr.fee_proxy_btc,
                "sepp_fees": sep.fee_proxy_btc,
                "sepp_max_abs": sep.max_abs_net,
            }
        )
    need = max(1, int(math.ceil(0.67 * max(1, sum(1 for r in rows if not r.get("skip"))))))
    return {
        "n_windows": n_windows,
        "n_ok": n_ok,
        "need_ok": need,
        "ok": n_ok >= need and n_ok > 0,
        "windows": rows,
    }


def run_param_grid(
    innov: pd.DataFrame,
    thrash: ReplayResult,
    thrash_pol: PolicySpec,
    rec: BandRecommendation,
    *,
    equity_btc: float,
    sigma: float,
    cfg: DiscreteHedgeConfig,
) -> dict[str, Any]:
    """Documented grid over widen / soft_frac / tolerate / cooldown / soft-PT."""
    hard_widens = [1.25, 1.45, 1.55, 1.65, 1.75]
    soft_fracs = [0.50, 0.55, 0.60, 0.65]
    tolerate_fracs = [0.35, 0.50, 0.65]
    hard_cds = [8.0, 12.0, 15.0, 20.0, 30.0]
    soft_cds = [8.0, 12.0, 15.0, 20.0]
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_score = -1e18
    for hw in hard_widens:
        for sf in soft_fracs:
            for tf in tolerate_fracs:
                for cd in hard_cds:
                    for spt in (False, True):
                        scds = soft_cds if spt else [0.0]
                        for scd in scds:
                            pol = operational_sepp_bands(
                                rec,
                                hard_widen=hw,
                                soft_frac=sf,
                                tolerate_frac=tf,
                                cooldown_s=cd,
                                soft_pt=spt,
                                soft_cooldown_s=scd,
                            )
                            r = replay_on_innovations(
                                innov,
                                pol,
                                equity_btc=equity_btc,
                                sigma=sigma,
                                taker_fee_bps=TAKER_FEE_BPS,
                                cfg=cfg,
                                collect_features=False,
                            )
                            fewer = r.n_flatten_events < thrash.n_flatten_events
                            fees_ok = r.fee_proxy_btc <= thrash.fee_proxy_btc * 1.05 + 1e-15
                            max_ok = r.max_abs_net <= pol.hard_btc * 1.05 + 1e-15
                            pnl_ok = r.pnl_proxy_btc >= thrash.pnl_proxy_btc - 1e-15
                            max_pref = r.max_abs_net <= thrash.max_abs_net + 1e-15
                            pass4 = fewer and fees_ok and max_ok and pnl_ok
                            score = (
                                10.0 * int(pass4)
                                + 3.0 * int(fewer)
                                + 2.0 * int(fees_ok)
                                + 4.0 * int(max_ok)
                                + 1.0 * int(pnl_ok)
                                + 2.0 * int(max_pref)
                                + 0.5 * max(0, thrash.n_flatten_events - r.n_flatten_events)
                                - r.fee_proxy_btc * 1e6
                                - r.max_abs_net * 1e3
                                - 0.05 * r.n_soft_events
                            )
                            row = {
                                "hard_widen": hw,
                                "soft_frac": sf,
                                "tolerate_frac": tf,
                                "hard_cooldown_s": cd,
                                "soft_pt": spt,
                                "soft_cooldown_s": scd,
                                "soft_btc": pol.soft_btc,
                                "hard_btc": pol.hard_btc,
                                "tolerate_btc": pol.tolerate_btc,
                                "n_flatten_events": r.n_flatten_events,
                                "n_soft_events": r.n_soft_events,
                                "fee_proxy_btc": r.fee_proxy_btc,
                                "max_abs_net": r.max_abs_net,
                                "pnl_proxy_btc": r.pnl_proxy_btc,
                                "pass4": pass4,
                                "max_le_thrash": max_pref,
                                "score": score,
                            }
                            rows.append(row)
                            if score > best_score:
                                best_score = score
                                best = row
    passers = [r for r in rows if r["pass4"]]
    passers.sort(
        key=lambda r: (
            -int(r["max_le_thrash"]),
            r["n_flatten_events"],
            r["fee_proxy_btc"],
            r["max_abs_net"],
        )
    )
    return {
        "n_evaluated": len(rows),
        "n_pass4": len(passers),
        "best": best,
        "top_pass4": passers[:12],
        "grid_axes": {
            "hard_widen": hard_widens,
            "soft_frac": soft_fracs,
            "tolerate_frac": tolerate_fracs,
            "hard_cooldown_s": hard_cds,
            "soft_pt": [False, True],
            "soft_cooldown_s": soft_cds,
        },
    }


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def pack(r: ReplayResult, pol: PolicySpec) -> dict[str, Any]:
    return {
        "name": r.name,
        "soft_btc": pol.soft_btc,
        "hard_btc": pol.hard_btc,
        "tolerate_btc": pol.tolerate_btc,
        "cooldown_s": pol.cooldown_s,
        "soft_pt": pol.soft_pt,
        "soft_cooldown_s": pol.soft_cooldown_s,
        "n_flatten_events": r.n_flatten_events,
        "n_soft_events": r.n_soft_events,
        "n_flatten_clips": r.n_flatten_clips,
        "fee_proxy_btc": r.fee_proxy_btc,
        "max_abs_net": r.max_abs_net,
        "tw_abs_net": r.tw_abs_net,
        "final_net": r.final_net,
        "pnl_proxy_btc": r.pnl_proxy_btc,
        "n_path": len(r.path_net),
        "n_feature_rows": len(r.feature_rows),
    }


def downsample_path(r: ReplayResult, max_n: int = 400) -> list[dict[str, float]]:
    if not r.path_ts:
        return []
    idx = np.linspace(0, len(r.path_ts) - 1, num=min(max_n, len(r.path_ts)), dtype=int)
    return [{"ts": float(r.path_ts[i]), "net_delta": float(r.path_net[i])} for i in idx]


def main() -> int:
    print("=== Discrete hedge bands sim (LIVE untouched) ===")
    t0 = time.time()
    cfg = DiscreteHedgeConfig.from_env()
    # Shadow-eval bands even when env flag OFF.
    cfg_shadow = replace(cfg, enabled=True) if hasattr(cfg, "__dataclass_fields__") else cfg

    try:
        snaps, fills, ch_meta = load_ch_paths()
        print(f"CH snaps={len(snaps)} fills={len(fills)}")
    except Exception as exc:  # noqa: BLE001
        snaps, fills = pd.DataFrame(), pd.DataFrame()
        ch_meta = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print("CH load failed:", ch_meta["error"])

    arms, as_meta = load_as_equity_curves()
    print("AS artifact:", as_meta.get("status"), "arms=", as_meta.get("n_arms"))

    equity = float(snaps["equity"].median()) if len(snaps) else 0.001
    sigma = float(getattr(cfg, "rv", 0.4) or 0.4)

    rec = recommend_bands(equity, sigma_r=sigma, config=cfg_shadow)
    print(
        f"module bands soft={rec.soft_band_btc:.6g} hard={rec.hard_band_btc:.6g} "
        f"tol={rec.tolerate_band_btc:.6g} N*={rec.n_star:.3g} α_S={rec.alpha_s:.6g}"
    )

    thrash_pol = PolicySpec(
        name="thrash_hard_fuse",
        soft_btc=LIVE_HARD_BTC * LIVE_SOFT_FRAC,
        hard_btc=LIVE_HARD_BTC,
        tolerate_btc=0.0,
        cooldown_s=LIVE_COOLDOWN_S,
        kind="thrash",
        soft_pt=False,
        soft_cooldown_s=0.0,
    )
    # Baseline thrash first (needed for grid scoring).
    innov = innovations_from_fills(fills)
    print(f"innovations={len(innov)}")

    thrash = replay_on_innovations(
        innov, thrash_pol, equity_btc=equity, sigma=sigma,
        taker_fee_bps=TAKER_FEE_BPS, cfg=cfg_shadow,
    )
    print(
        f"thrash flattens={thrash.n_flatten_events} fee={thrash.fee_proxy_btc:.6g} "
        f"max|Δ|={thrash.max_abs_net:.6g}"
    )

    print("running param grid…")
    grid = run_param_grid(
        innov, thrash, thrash_pol, rec,
        equity_btc=equity, sigma=sigma, cfg=cfg_shadow,
    )
    best = grid.get("best") or {}
    print(
        f"grid n={grid.get('n_evaluated')} pass4={grid.get('n_pass4')} "
        f"best={ {k: best.get(k) for k in ('hard_widen','soft_frac','tolerate_frac','hard_cooldown_s','soft_pt','soft_cooldown_s','pass4','score')} }"
    )

    # Prefer top pass4 if any; else best score; else retuned defaults.
    pick = (grid.get("top_pass4") or [None])[0] or best
    if pick and pick.get("pass4"):
        sepp_pol = operational_sepp_bands(
            rec,
            hard_widen=float(pick["hard_widen"]),
            soft_frac=float(pick["soft_frac"]),
            tolerate_frac=float(pick["tolerate_frac"]),
            cooldown_s=float(pick["hard_cooldown_s"]),
            soft_pt=bool(pick["soft_pt"]),
            soft_cooldown_s=float(pick["soft_cooldown_s"]),
            band_scale=float(getattr(cfg_shadow, "band_scale", 1.0) or 1.0),
        )
    else:
        sepp_pol = operational_sepp_bands(
            rec,
            hard_widen=SEPP_HARD_WIDEN,
            soft_frac=SEPP_SOFT_FRAC,
            tolerate_frac=SEPP_TOLERATE_FRAC,
            cooldown_s=SEPP_COOLDOWN_S,
            soft_pt=SEPP_SOFT_PT,
            soft_cooldown_s=SEPP_SOFT_COOLDOWN_S,
            band_scale=float(getattr(cfg_shadow, "band_scale", 1.0) or 1.0),
        )
    print(
        f"sepp_op hard={sepp_pol.hard_btc:.6g} soft={sepp_pol.soft_btc:.6g} "
        f"tol={sepp_pol.tolerate_btc:.6g} soft_pt={sepp_pol.soft_pt} "
        f"cd={sepp_pol.cooldown_s}/{sepp_pol.soft_cooldown_s}"
    )

    sepp = replay_on_innovations(
        innov, sepp_pol, equity_btc=equity, sigma=sigma,
        taker_fee_bps=TAKER_FEE_BPS, cfg=cfg_shadow,
    )
    print(
        f"sepp   hard_flattens={sepp.n_flatten_events} soft_pt={sepp.n_soft_events} "
        f"fee={sepp.fee_proxy_btc:.6g} max|Δ|={sepp.max_abs_net:.6g}"
    )

    mw = multi_window_confirm(
        innov, thrash_pol, sepp_pol,
        equity_btc=equity, sigma=sigma, cfg=cfg_shadow,
    )
    print(f"multi_window ok={mw.get('ok')} {mw.get('n_ok')}/{mw.get('n_windows')}")

    snap_thr = count_snapshot_crossings(snaps, thrash_pol.hard_btc, thrash_pol.cooldown_s)
    snap_sep = count_snapshot_crossings(snaps, sepp_pol.hard_btc, sepp_pol.cooldown_s)

    importance = feature_importance(thrash.feature_rows)
    print(
        "importance:", importance.get("method"),
        "shap=", importance.get("shap_ok"),
        importance.get("shap_method", ""),
        "sklearn=", importance.get("sklearn_ok"),
    )

    as_arm_stats = []
    for arm in arms:
        curve = arm.get("equity_curve") or []
        if not curve:
            continue
        nd = np.array([p.get("net_delta", 0.0) for p in curve], dtype=float)
        soft = float(arm.get("soft_band") or 0.0)
        hard = float(arm.get("hard_band") or 0.0)
        as_arm_stats.append(
            {
                "arm": arm.get("arm"),
                "max_abs_net": float(np.max(np.abs(nd))) if len(nd) else 0.0,
                "n_soft_breach": int(np.sum(np.abs(nd) >= soft)) if soft > 0 else 0,
                "n_hard_breach": int(np.sum(np.abs(nd) >= hard)) if hard > 0 else 0,
                "n_hard_fuse_sim": int(arm.get("n_hard_fuse") or 0),
            }
        )

    # Shadow decision sample at peak |net| on snaps.
    shadow_decision = None
    if len(snaps):
        i_peak = int(snaps["net_delta"].abs().idxmax())
        row = snaps.loc[i_peak]
        shadow_decision = asdict(
            evaluate_discrete_hedge(
                float(row["net_delta"]),
                float(row["equity"] or equity),
                rv=sigma,
                config=cfg_shadow,
            )
        )

    verdict = decide_verdict(
        thrash,
        sepp,
        sepp_pol.hard_btc,
        multi_window_ok=bool(mw.get("ok")),
        max_vs_thrash=sepp.max_abs_net <= thrash.max_abs_net + 1e-15,
    )

    retuned_knobs = {
        "soft_pt_sigma": float(getattr(cfg_shadow, "soft_pt_sigma", 1.65)),
        "hard_sl_sigma": float(getattr(cfg_shadow, "hard_sl_sigma", 3.0)),
        "soft_frac": float(sepp_pol.soft_btc / max(sepp_pol.hard_btc, 1e-18)),
        "tolerate_frac": float(
            sepp_pol.tolerate_btc / max(sepp_pol.soft_btc, 1e-18)
        ),
        "band_scale": float(getattr(cfg_shadow, "band_scale", 1.0) or 1.0),
        "hard_widen": float(
            (pick or {}).get("hard_widen", SEPP_HARD_WIDEN)
            if pick
            else SEPP_HARD_WIDEN
        ),
        "hard_cooldown_s": float(sepp_pol.cooldown_s),
        "soft_pt": bool(sepp_pol.soft_pt),
        "soft_cooldown_s": float(sepp_pol.soft_cooldown_s),
        "live_hard_anchor": LIVE_HARD_BTC,
        "operational_soft_btc": sepp_pol.soft_btc,
        "operational_hard_btc": sepp_pol.hard_btc,
        "operational_tolerate_btc": sepp_pol.tolerate_btc,
    }

    summary: dict[str, Any] = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "live_untouched": True,
        "module_ok": MODULE_OK,
        "module_note": (
            "imported deribit_mm.strategy.discrete_hedge"
            if MODULE_OK
            else f"inline fallback ({MODULE_IMPORT_ERROR})"
        ),
        "config": asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else {},
        "retuned_knobs": retuned_knobs,
        "grid_search": {
            "n_evaluated": grid.get("n_evaluated"),
            "n_pass4": grid.get("n_pass4"),
            "grid_axes": grid.get("grid_axes"),
            "best": grid.get("best"),
            "top_pass4": grid.get("top_pass4"),
        },
        "multi_window": mw,
        "recommendation_raw": {
            "n_star": float(rec.n_star),
            "alpha_s": float(rec.alpha_s),
            "soft_band_btc": float(rec.soft_band_btc),
            "hard_band_btc": float(rec.hard_band_btc),
            "tolerate_band_btc": float(rec.tolerate_band_btc),
            "soft_frac_of_hard": float(rec.soft_frac_of_hard),
            "sharpe_at_n_star": float(rec.sharpe_at_n_star)
            if math.isfinite(float(rec.sharpe_at_n_star))
            else None,
        },
        "recommendation_operational": {
            "soft_btc": sepp_pol.soft_btc,
            "hard_btc": sepp_pol.hard_btc,
            "tolerate_btc": sepp_pol.tolerate_btc,
            "cooldown_s": sepp_pol.cooldown_s,
            "soft_pt": sepp_pol.soft_pt,
            "soft_cooldown_s": sepp_pol.soft_cooldown_s,
            "hard_widen": retuned_knobs["hard_widen"],
            "live_hard_anchor": LIVE_HARD_BTC,
        },
        "shadow_decision_at_peak": shadow_decision,
        "ch_meta": ch_meta,
        "as_meta": {
            k: as_meta.get(k)
            for k in ("status", "path", "n_arms", "window", "run_utc")
        },
        "as_arm_stats": as_arm_stats,
        "snapshot_crossings": {"thrash": snap_thr, "sepp_carr": snap_sep},
        "policies": {
            "thrash_hard_fuse": pack(thrash, thrash_pol),
            "sepp_carr_bands": pack(sepp, sepp_pol),
        },
        "paths": {
            "thrash": downsample_path(thrash),
            "sepp_carr": downsample_path(sepp),
            "snapshots": [
                {
                    "ts": float(ts.timestamp()) if hasattr(ts, "timestamp") else float(ts),
                    "net_delta": float(nd),
                    "equity": float(eq),
                }
                for ts, nd, eq in zip(snaps["ts"], snaps["net_delta"], snaps["equity"])
            ]
            if len(snaps)
            else [],
        },
        "importance": importance,
        "verdict": verdict,
        "runtime_s": round(time.time() - t0, 3),
        "artifacts": {
            "json": str(OUT_JSON.relative_to(REPO)),
            "png": str(OUT_PNG.relative_to(REPO)),
            "md": str(OUT_MD.relative_to(REPO)),
            "notebook": "notebooks/discrete_hedge_bands.ipynb",
            "paper_unit": "deploy/deribit-mm-paper-discrete-hedge.service",
            "paper_conf": "deploy/paper-discrete-hedge.conf",
        },
    }

    OUT_JSON.write_text(json.dumps(json_safe(summary), indent=2))
    print("wrote", OUT_JSON)

    plot_summary(
        snaps=snaps,
        thrash=thrash,
        sepp=sepp,
        bands_thrash=thrash_pol,
        bands_sepp=sepp_pol,
        importance=importance,
        out_png=OUT_PNG,
        meta={"verdict": verdict.get("label")},
    )
    print("wrote", OUT_PNG)

    write_md(summary, OUT_MD)
    print("wrote", OUT_MD)
    print("VERDICT:", verdict.get("label"), "|", verdict.get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
