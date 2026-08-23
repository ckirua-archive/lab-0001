#!/usr/bin/env python3
"""Cartea eta/kappa rolling OLS vs fixed defaults — equity A/B sim.

Calibrates Cartea MO-alpha eta+/eta- (kappa via R^2 grid) on Deribit CH
prints + mids, then A/B holdout MM sim: fixed defaults vs causal rolling OLS.

Writes:
  research/CARTEA_ETA_KAPPA_OLS.md
  research/cartea_eta_kappa_ols_summary.json
  research/cartea_eta_kappa_ols_summary.png

LIVE unchanged. No ClickHouse MCP — native ``~/.env`` client only.
OLS module defaults OFF; this script enables it for the OLS arm only.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_cartea_eta_kappa_ols_sim.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

from deribit_mm.strategy.mo_alpha import (  # noqa: E402
    DEFAULT_ETA_NEG,
    DEFAULT_ETA_POS,
    DEFAULT_KAPPA,
    MoAlphaConfig,
    MoAlphaTracker,
)
from deribit_mm.strategy.mo_alpha_ols import (  # noqa: E402
    MoAlphaOlsConfig,
    MoAlphaOlsTracker,
    build_mo_bins,
    rolling_ols_schedule,
)

import run_as_features_equity_sim as feat  # noqa: E402
import run_layer_step_binance_mid as _LS  # noqa: E402

WINDOW_HOURS = 4.0
HOLDOUT_FRAC = 0.5
MULTI_WINDOW_HOURS = (2.0, 3.0, 4.0)
FILL_FLOOR_FRAC = 0.75
INV_TW_MULT = 1.20
MAX_ABS_MULT = 1.20

JSON_OUT = REPO / "research" / "cartea_eta_kappa_ols_summary.json"
PNG_OUT = REPO / "research" / "cartea_eta_kappa_ols_summary.png"
MD_OUT = REPO / "research" / "CARTEA_ETA_KAPPA_OLS.md"


def _spot_mid_panel(books: pd.DataFrame, trades: pd.DataFrame) -> dict[str, np.ndarray]:
    """Prefer BTC-PERPETUAL; else densest instrument for OLS features."""
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    spot = "BTC-PERPETUAL" if "BTC-PERPETUAL" in names else names[0]
    b = books[books["instrument"] == spot].sort_values("ts_ms")
    t = trades[trades["instrument"] == spot].sort_values("ts_ms")
    return build_mo_bins(
        b["ts_ms"].to_numpy(dtype=np.int64),
        b["mid"].to_numpy(dtype=float),
        t["ts_ms"].to_numpy(dtype=np.int64) if len(t) else np.array([], dtype=np.int64),
        t["side"].astype(str).tolist() if len(t) else [],
        dt_s=MoAlphaOlsConfig().dt_s,
        horizon_s=MoAlphaOlsConfig().horizon_s,
    ) | {"instrument": spot}


def _fit_stats(fits) -> dict:
    if not fits:
        return {"n": 0, "n_ok": 0}
    ok = [f for f in fits if f.ok]
    return {
        "n": len(fits),
        "n_ok": sum(1 for f in fits if f.ok),
        "kappa_mean": float(np.mean([f.kappa for f in fits])),
        "kappa_med": float(np.median([f.kappa for f in fits])),
        "eta_pos_mean": float(np.mean([f.eta_pos for f in fits])),
        "eta_neg_mean": float(np.mean([f.eta_neg for f in fits])),
        "r2_mean": float(np.mean([f.r2 for f in ok])) if ok else 0.0,
        "r2_med": float(np.median([f.r2 for f in ok])) if ok else 0.0,
        "last": asdict(fits[-1]) if fits else None,
    }


def _schedule_series(fits) -> list[dict]:
    out = []
    for f in fits:
        out.append(
            {
                "t1_s": float(f.t1_s),
                "kappa": float(f.kappa),
                "eta_pos": float(f.eta_pos),
                "eta_neg": float(f.eta_neg),
                "r2": float(f.r2),
                "n_obs": int(f.n_obs),
                "ok": bool(f.ok),
                "reason": f.reason,
            }
        )
    return out


def run_arms_on_window(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    holdout_frac: float = HOLDOUT_FRAC,
    label: str = "main",
) -> dict:
    b_train, t_train, b_hold, t_hold = _LS._split_holdout(books, trades, holdout_frac)
    t_cut_ms = int(b_hold["ts_ms"].min()) if len(b_hold) else int(books["ts_ms"].max())
    holdout_start_s = t_cut_ms / 1000.0

    # OLS panel on full window (causal schedule uses only past at each refit)
    full_books = pd.concat([b_train, b_hold], ignore_index=True) if len(b_train) else b_hold
    full_trades = pd.concat([t_train, t_hold], ignore_index=True) if len(t_train) else t_hold
    panel = _spot_mid_panel(full_books, full_trades)
    spot = panel.pop("instrument")

    ols_cfg = replace(
        MoAlphaOlsConfig.from_env(),
        enabled=True,
        window_mode="rolling",
        lookback_s=1800.0,
        refit_every_s=60.0,
    )
    fits = rolling_ols_schedule(
        panel, config=ols_cfg, holdout_start_s=holdout_start_s
    )

    fixed_cfg = replace(
        MoAlphaConfig.from_env(),
        enabled=True,
        kappa=DEFAULT_KAPPA,
        eta_pos=DEFAULT_ETA_POS,
        eta_neg=DEFAULT_ETA_NEG,
    )
    fixed_tr = MoAlphaTracker(fixed_cfg)
    ols_tr = MoAlphaOlsTracker(
        replace(fixed_cfg),
        ols_config=ols_cfg,
        schedule=fits,
    )

    print(f"  [{label}] spot={spot} holdout books={len(b_hold):,} trades={len(t_hold):,} "
          f"ols_fits={len(fits)} ok={sum(1 for f in fits if f.ok)}")

    arm_fixed = feat.run_arm(
        "cartea_fixed",
        b_hold,
        t_hold,
        use_mo_alpha=True,
        mo_tracker=fixed_tr,
    )
    arm_ols = feat.run_arm(
        "cartea_ols_rolling",
        b_hold,
        t_hold,
        use_mo_alpha=True,
        mo_tracker=ols_tr,
    )
    return {
        "label": label,
        "spot": spot,
        "holdout_start_s": holdout_start_s,
        "holdout_books": len(b_hold),
        "holdout_trades": len(t_hold),
        "ols_cfg": {
            "dt_s": ols_cfg.dt_s,
            "horizon_s": ols_cfg.horizon_s,
            "lookback_s": ols_cfg.lookback_s,
            "refit_every_s": ols_cfg.refit_every_s,
            "kappa_grid": list(ols_cfg.kappa_grid),
            "window_mode": ols_cfg.window_mode,
            "ridge": ols_cfg.ridge,
        },
        "ols_stats": _fit_stats(fits),
        "ols_schedule": _schedule_series(fits),
        "arms": [arm_fixed, arm_ols],
    }


def decide_verdict(fixed: dict, ols: dict, *, multi_window_ok: bool) -> dict:
    adj_f = float(fixed.get("markout_adj_pnl_usd", float("nan")))
    adj_o = float(ols.get("markout_adj_pnl_usd", float("nan")))
    fills_f = float(fixed.get("n_fills", 0) or 0)
    fills_o = float(ols.get("n_fills", 0) or 0)
    inv_f = float(fixed.get("inventory_tw_abs", 0.0) or 0.0)
    inv_o = float(ols.get("inventory_tw_abs", 0.0) or 0.0)
    max_f = float(fixed.get("max_abs_net_delta", 0.0) or 0.0)
    max_o = float(ols.get("max_abs_net_delta", 0.0) or 0.0)

    markout_better = bool(np.isfinite(adj_o) and np.isfinite(adj_f) and adj_o > adj_f)
    markout_not_worse = bool(np.isfinite(adj_o) and np.isfinite(adj_f) and adj_o >= adj_f)
    fills_ok = fills_o >= FILL_FLOOR_FRAC * max(fills_f, 1.0)
    inv_ok = inv_o <= INV_TW_MULT * max(inv_f, 1e-12)
    max_ok = max_o <= MAX_ABS_MULT * max(max_f, 1e-12)

    gate = {
        "markout_adj_better": markout_better,
        "markout_adj_not_worse": markout_not_worse,
        "fills_not_collapsing": fills_ok,
        "inv_tw_sane": inv_ok,
        "max_abs_sane": max_ok,
        "multi_window": bool(multi_window_ok),
    }
    hard = ("markout_adj_better", "fills_not_collapsing", "inv_tw_sane", "max_abs_sane")
    n_hard = sum(1 for k in hard if gate[k])

    winner = "cartea_ols_rolling" if adj_o > adj_f else "cartea_fixed"
    if markout_better and fills_ok and inv_ok and max_ok and multi_window_ok:
        label = "PASS"
        reason = (
            f"Rolling OLS beats fixed on markout-adj ({adj_o:.4f} > {adj_f:.4f}), "
            f"fills/inv/max|d| sane, multi-window confirmed. Winner={winner}."
        )
    elif markout_better and fills_ok and (inv_ok or max_ok):
        label = "CONDITIONAL"
        reason = (
            f"OLS markout-adj better ({adj_o:.4f} > {adj_f:.4f}) and fills OK, "
            f"but inv/max|d|/multi-window incomplete "
            f"(hard {n_hard}/4, multi={multi_window_ok}). Winner={winner}."
        )
    elif markout_not_worse and fills_ok and inv_ok and max_ok:
        label = "CONDITIONAL"
        reason = (
            f"OLS markout-adj not worse ({adj_o:.4f} vs {adj_f:.4f}) with sane "
            f"fills/inv, but no strict improvement — keep fixed defaults. Winner={winner}."
        )
    else:
        label = "FAIL"
        reason = (
            f"Rolling OLS does not clear gates vs fixed "
            f"(adj {adj_o:.4f} vs {adj_f:.4f}; fills {fills_o:.0f}/{fills_f:.0f}; "
            f"hard {n_hard}/4). Prefer fixed Cartea. Winner={winner}."
        )
    return {
        "label": label,
        "reason": reason,
        "winner": winner,
        "gate": gate,
        "delta_markout_adj": float(adj_o - adj_f) if np.isfinite(adj_o) and np.isfinite(adj_f) else None,
        "delta_fills": float(fills_o - fills_f),
    }


def multi_window_confirm(dmeta_hours: float) -> dict:
    """Re-run A/B on shorter trailing windows; require majority OLS markout >= fixed."""
    results = []
    n_ok = 0
    for wh in MULTI_WINDOW_HOURS:
        if wh > dmeta_hours + 1e-9:
            continue
        try:
            books, trades, _ = _LS.load_deribit(float(wh))
            if len(books) < 100 or len(trades) < 50:
                results.append({"hours": wh, "ok": False, "reason": "thin"})
                continue
            pack = run_arms_on_window(books, trades, holdout_frac=HOLDOUT_FRAC, label=f"w{wh:g}h")
            by = {a["arm"]: a for a in pack["arms"]}
            fx, ol = by["cartea_fixed"], by["cartea_ols_rolling"]
            adj_ok = float(ol["markout_adj_pnl_usd"]) >= float(fx["markout_adj_pnl_usd"])
            fills_ok = float(ol["n_fills"]) >= FILL_FLOOR_FRAC * max(float(fx["n_fills"]), 1.0)
            ok = bool(adj_ok and fills_ok)
            if ok:
                n_ok += 1
            results.append(
                {
                    "hours": wh,
                    "ok": ok,
                    "adj_fixed": float(fx["markout_adj_pnl_usd"]),
                    "adj_ols": float(ol["markout_adj_pnl_usd"]),
                    "fills_fixed": int(fx["n_fills"]),
                    "fills_ols": int(ol["n_fills"]),
                }
            )
        except Exception as exc:  # noqa: BLE001 — research robustness
            results.append({"hours": wh, "ok": False, "reason": str(exc)})
    n_win = len([r for r in results if "adj_fixed" in r])
    # Require at least 2 evaluated windows and majority OLS not-worse on markout+fills.
    need = max(2, (n_win + 1) // 2)
    return {
        "ok": bool(n_win >= 2 and n_ok >= need),
        "n_ok": n_ok,
        "n_windows": n_win,
        "windows": results,
        "rule": "majority of evaluated windows: OLS markout-adj >= fixed and fills >= 0.75x",
    }


def plot_summary(payload: dict, out_png: Path) -> None:
    arms = payload["main"]["arms"]
    by = {a["arm"]: a for a in arms}
    sched = payload["main"].get("ols_schedule") or []
    colors = {"cartea_fixed": "#8e44ad", "cartea_ols_rolling": "#16a085"}

    fig = plt.figure(figsize=(12.5, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["equity_usd"] for p in curve]
        ax0.plot(xs, ys, lw=1.8, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax0.axhline(0.0, color="#999", lw=0.8, ls=":")
    ax0.set_title("Equity / mark-to-mid (holdout) — fixed Cartea vs rolling OLS eta/kappa")
    ax0.set_xlabel("hours from holdout start")
    ax0.set_ylabel("USD")
    ax0.legend(loc="best", fontsize=9)
    ax0.grid(True, alpha=0.25)

    ax1 = fig.add_subplot(gs[1, 0])
    for a in arms:
        curve = a.get("equity_curve") or []
        if not curve:
            continue
        t0 = curve[0]["ts_ms"]
        xs = [(p["ts_ms"] - t0) / 3600_000 for p in curve]
        ys = [p["n_fills"] for p in curve]
        ax1.plot(xs, ys, lw=1.4, color=colors.get(a["arm"], "#333"), label=a["arm"])
    ax1.set_title("Cumulative fills")
    ax1.set_xlabel("hours")
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 1])
    labels = [a["arm"] for a in arms]
    adjs = [float(a.get("markout_adj_pnl_usd", 0.0)) for a in arms]
    ax2.bar(labels, adjs, color=[colors.get(a, "#333") for a in labels])
    ax2.axhline(0.0, color="#999", lw=0.8)
    ax2.set_title("Markout-adj PnL (USD)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[2, 0])
    if sched:
        t0 = sched[0]["t1_s"]
        xs = [(s["t1_s"] - t0) / 3600.0 for s in sched]
        ax3.plot(xs, [s["kappa"] for s in sched], lw=1.4, color="#2980b9", label="kappa")
        ax3.set_ylabel("kappa (1/s)", color="#2980b9")
        ax3b = ax3.twinx()
        ax3b.plot(xs, [s["eta_pos"] for s in sched], lw=1.2, color="#27ae60", label="eta+")
        ax3b.plot(xs, [s["eta_neg"] for s in sched], lw=1.2, color="#c0392b", label="eta-", ls="--")
        ax3b.set_ylabel("eta")
        ax3.set_title("Rolling OLS kappa / eta path")
        ax3.set_xlabel("hours from first fit")
        ax3.grid(True, alpha=0.25)
    else:
        ax3.text(0.5, 0.5, "no OLS schedule", ha="center", va="center")
        ax3.set_axis_off()

    ax4 = fig.add_subplot(gs[2, 1])
    if sched:
        t0 = sched[0]["t1_s"]
        xs = [(s["t1_s"] - t0) / 3600.0 for s in sched]
        ax4.plot(xs, [s["r2"] for s in sched], lw=1.4, color="#8e44ad")
        ax4.set_title("In-sample R^2 of OLS fits")
        ax4.set_xlabel("hours from first fit")
        ax4.set_ylabel("R^2")
        ax4.grid(True, alpha=0.25)
    else:
        ax4.set_axis_off()

    v = payload.get("verdict", {})
    fig.suptitle(
        f"Cartea eta/kappa OLS | {v.get('label', '?')} | winner={v.get('winner', '?')}",
        fontsize=12,
    )
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_md(payload: dict, out_md: Path) -> None:
    meta = payload["meta"]
    main = payload["main"]
    by = {a["arm"]: a for a in main["arms"]}
    fx, ol = by["cartea_fixed"], by["cartea_ols_rolling"]
    v = payload["verdict"]
    gate = v.get("gate", {})
    mw = payload.get("multi_window", {})
    ols = main.get("ols_stats", {})

    lines = [
        "# Cartea eta/kappa rolling OLS vs fixed defaults",
        "",
        f"**Run:** {meta.get('run_utc')} (script `research/run_cartea_eta_kappa_ols_sim.py`).",
        "",
        "**LIVE unchanged** — `DERIBIT_MM_MO_ALPHA_OLS` defaults **OFF**; no paper/LIVE restart.",
        "No ClickHouse MCP (native `~/.env` client).",
        "",
        "## Equations (Cartea + OLS)",
        "",
        "Latent MO alpha (discrete AR(1), `mo_alpha.alpha_step`):",
        "",
        "```text",
        "alpha_{t+dt} = exp(-kappa * dt) * alpha_t + eta+ * n_buy_t - eta- * n_sell_t",
        "```",
        "",
        "OLS calibration (latent alpha unobserved) — unit-jump filters + short-horizon mid return:",
        "",
        "```text",
        "f+_t = exp(-kappa * dt) * f+_{t-1} + n_buy_t",
        "f-_t = exp(-kappa * dt) * f-_{t-1} + n_sell_t",
        "r_{t->t+h} (bps) = eta+ * f+_t - eta- * f-_t + eps",
        "```",
        "",
        f"- Bin `dt={main['ols_cfg']['dt_s']}s`, forward horizon `h={main['ols_cfg']['horizon_s']}s`.",
        f"- kappa grid `{main['ols_cfg']['kappa_grid']}` by max in-sample R^2; eta+/- ridge OLS.",
        f"- Window `{main['ols_cfg']['window_mode']}`, lookback `{main['ols_cfg']['lookback_s']}s`, "
        f"refit every `{main['ols_cfg']['refit_every_s']}s` (causal).",
        "",
        "## Data",
        "",
        f"- {meta.get('source')}",
        f"- Full window: `{meta.get('t0')}` → `{meta.get('t1')}` ({meta.get('window_hours')}h)",
        f"- Holdout frac={HOLDOUT_FRAC}; holdout books={main.get('holdout_books'):,} "
        f"trades={main.get('holdout_trades'):,}",
        f"- OLS spot instrument: `{main.get('spot')}`",
        "",
        "## Arms (holdout)",
        "",
        "| arm | final equity | max DD | markout-adj | fills | inv_TW | max\\|net\\| | fuse |",
        "|-----|--------------|--------|-------------|-------|--------|-----------|------|",
    ]
    for a in main["arms"]:
        lines.append(
            f"| `{a['arm']}` | {a.get('final_equity_usd', float('nan')):.4f} | "
            f"{a.get('max_drawdown_usd', float('nan')):.4f} | "
            f"{a.get('markout_adj_pnl_usd', float('nan')):.4f} | "
            f"{a.get('n_fills')} | {a.get('inventory_tw_abs', 0):.6g} | "
            f"{a.get('max_abs_net_delta', 0):.6g} | {a.get('hard_fuse_rate', 0):.4f} |"
        )
    lines += [
        "",
        f"**Winner (markout-adj):** `{v.get('winner')}` "
        f"(delta adj={v.get('delta_markout_adj')}).",
        "",
        "## OLS diagnostics",
        "",
        f"- fits={ols.get('n')} ok={ols.get('n_ok')} | "
        f"kappa mean/med={ols.get('kappa_mean'):.3f}/{ols.get('kappa_med'):.3f} | "
        f"eta+ mean={ols.get('eta_pos_mean'):.3f} eta- mean={ols.get('eta_neg_mean'):.3f} | "
        f"R^2 mean/med={ols.get('r2_mean'):.4f}/{ols.get('r2_med'):.4f}",
        "",
        "## Gate",
        "",
        f"**Verdict: {v.get('label')}** — {v.get('reason')}",
        "",
        f"- markout-adj better: `{gate.get('markout_adj_better')}`",
        f"- fills not collapsing (>= {FILL_FLOOR_FRAC:g}x fixed): `{gate.get('fills_not_collapsing')}`",
        f"- inv_TW <= {INV_TW_MULT:g}x fixed: `{gate.get('inv_tw_sane')}`",
        f"- max\\|net\\| <= {MAX_ABS_MULT:g}x fixed: `{gate.get('max_abs_sane')}`",
        f"- multi-window: `{gate.get('multi_window')}` "
        f"({mw.get('n_ok')}/{mw.get('n_windows')} — {mw.get('rule')})",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{JSON_OUT.name}`",
        f"- PNG: `{PNG_OUT.name}`",
        f"- Notebook: `notebooks/cartea_eta_kappa_ols.ipynb`",
        f"- Module: `deribit_mm/strategy/mo_alpha_ols.py` (default OFF)",
        f"- Tests: `tests/test_mo_alpha_ols.py`",
        "",
        "## Next deploy (paper-cartea A/B — not tonight)",
        "",
        "1. Keep LIVE `MO_ALPHA=0` / no OLS.",
        "2. On paper-cartea soak only: shadow-log OLS fits; compare journal markout vs fixed env knobs.",
        "3. If multi-day PASS: dual paper units (`paper-cartea` fixed vs `paper-cartea-ols`) "
        "with `DERIBIT_MM_MO_ALPHA_OLS=1` on the OLS unit only.",
        "4. Promote only if OLS beats fixed on markout-adj + participation; then consider LIVE.",
        "",
        "## Explicit non-goals",
        "",
        "- No LIVE / paper systemd restart from this script",
        "- No enabling `DERIBIT_MM_MO_ALPHA_OLS` on LIVE",
        "",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    print("=== Cartea eta/kappa rolling OLS A/B (LIVE untouched) ===")
    books, trades, dmeta = _LS.load_deribit(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"window {t0} → {t1} load={dmeta['load_s']:.1f}s"
    )

    main_pack = run_arms_on_window(books, trades, holdout_frac=HOLDOUT_FRAC, label="main")
    by = {a["arm"]: a for a in main_pack["arms"]}

    print("multi-window confirm…")
    mw = multi_window_confirm(float(dmeta.get("window_hours", WINDOW_HOURS)))
    print(f"multi_window ok={mw.get('ok')} {mw.get('n_ok')}/{mw.get('n_windows')}")

    verdict = decide_verdict(
        by["cartea_fixed"],
        by["cartea_ols_rolling"],
        multi_window_ok=bool(mw.get("ok")),
    )
    print("VERDICT:", verdict["label"], "|", verdict["reason"])

    meta = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": dmeta.get("source"),
        "t0": str(t0),
        "t1": str(t1),
        "window_hours": dmeta.get("window_hours", WINDOW_HOURS),
        "holdout_frac": HOLDOUT_FRAC,
        "fixed_defaults": {
            "kappa": DEFAULT_KAPPA,
            "eta_pos": DEFAULT_ETA_POS,
            "eta_neg": DEFAULT_ETA_NEG,
        },
        "equity_curves_are_time_series": True,
        "same_window_as": "AS_FEATURES_EQUITY_SIM (4h CH trailing / holdout 0.5)",
    }
    # Slim arms for JSON (drop huge raw if any)
    slim_arms = []
    for a in main_pack["arms"]:
        slim = {k: v for k, v in a.items() if k != "fills_by_layer" or True}
        slim_arms.append(slim)
    main_pack = dict(main_pack)
    main_pack["arms"] = slim_arms

    payload = {
        "meta": meta,
        "main": main_pack,
        "multi_window": mw,
        "verdict": verdict,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    plot_summary(payload, PNG_OUT)
    write_md(payload, MD_OUT)
    print(f"Wrote {JSON_OUT}")
    print(f"Wrote {PNG_OUT}")
    print(f"Wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
