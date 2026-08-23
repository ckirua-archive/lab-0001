#!/usr/bin/env python3
"""Sim-only Binance B1 gate: α=0.5 blend + EWMA basis skew vs A0/A1.

Does **not** touch LIVE. See research/BINANCE_BASIS_HVN_FEATURES.md § Next A/B.

PASS B1 vs A1 iff holdout:
  1. markout_adj_pnl ≥ A1
  2. fills ≥ 0.7 × A1
  3. inv_TW ≤ 1.2 × A1
  4. fuse rate unchanged (0)

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_binance_b1_sim.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

import run_layer_step_binance_mid as base  # noqa: E402

from deribit_mm.strategy.basis_features import (  # noqa: E402
    BasisEwma,
    BasisFeatureConfig,
    compute_basis_snapshot,
)
from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy.sim_fair_mid import asof_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

# Freeze from BINANCE_BASIS_HVN_FEATURES / layer-step winner
LAYER_STEP = 1.0
B1_SCALES = (0.05, 0.1)
EWMA_HALFLIFE_S = 30.0
WINDOW_HOURS = 24.0


def run_mm_sim_b1(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    fair_alpha: float,
    basis_skew_scale: float,
    equity_btc: float = base.AS_EQUITY,
    layer_step_bps: float = LAYER_STEP,
    requote_ms: int = base.REQUOTE_MS,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    max_layers: int = base.AS_LAYERS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """AS grid sim with optional Binance fair + EWMA basis skew via basis_features."""

    def _slack(mid: float) -> float:
        if base.FILL_SLACK_MODE == "off":
            return 0.0
        return default_fee_floor_slack_ticks(
            mid,
            base.TICK_SIZE,
            half_spread_bps=base.FILL_SLACK_BPS,
            pad_ticks=base.FILL_SLACK_PAD_TICKS,
        )

    soft, hard = base._scaled_bands(equity_btc)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))

    fees = FeeSchedule()
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=max(1, int(max_layers)),
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
    )
    eng = MarketMakerEngine(cfg)
    metas = {
        n: InstrumentMeta(
            instrument_name=n, tick_size=base.TICK_SIZE, contract_size=base.CONTRACT_SIZE
        )
        for n in names
    }
    eng.ensure_symbols(names)
    for n in names:
        seed = float(books.loc[books["instrument"] == n, "mid"].iloc[0])
        for _ in range(cfg.bb_window + 5):
            eng._bb[n].update(seed)

    events: list[tuple] = []
    for r in books.itertuples(index=False):
        events.append(
            (int(r.ts_ms), 0, str(r.instrument), float(r.bid), float(r.ask), float(r.mid))
        )
    for r in trades.itertuples(index=False):
        events.append(
            (int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), str(r.side))
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    q_asks: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    last_mid = {
        n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names
    }
    last_reason = {n: "" for n in names}
    last_mode = "ok"
    fills: list[base.GridFill] = []
    path = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_bn_used = 0
    skew_abs_sum = 0.0
    skew_n = 0

    use_basis = float(fair_alpha) > 0.0 or abs(float(basis_skew_scale)) > 0.0
    basis_cfg = BasisFeatureConfig(
        enabled=use_basis,
        fair_alpha=float(fair_alpha),
        basis_skew_scale=float(basis_skew_scale),
        ewma_halflife_s=EWMA_HALFLIFE_S,
        microprice_alpha=0.0,
        imbalance_skew_scale=0.0,
    )
    ewma = BasisEwma(halflife_s=EWMA_HALFLIFE_S)
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )

    def net_delta() -> float:
        return float(sum(pos.values()))

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        if kind == 0:
            _, _, _, bid, ask, mid = ev
            last_mid[name] = mid
            if ts - last_quote_ts[name] >= requote_ms:
                n_quote_attempts += 1
                now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                mids = {n: last_mid[n] for n in names}
                vol_spot = float(last_mid.get(base.VOL_SPOT_NAME, mid))
                eng.update_vol_from_mids(spot=vol_spot, mids=mids, now=now)
                net = net_delta()
                intent = eng.compute_quotes(
                    metas[name],
                    bid=bid,
                    ask=ask,
                    spot=mid,
                    equity_btc=equity_btc,
                    position_size=pos[name],
                    n_instruments=n_inst,
                    portfolio_net_delta_btc=net,
                    now=now,
                )
                last_quote_ts[name] = ts
                last_reason[name] = intent.reason
                last_mode = intent.reason
                if intent.reason in ("max_net_delta",) or intent.flatten_required:
                    n_hard_fuse += 1
                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                else:
                    sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                    lim_l = max(0.0, equity_btc / n_inst - max(0.0, pos[name]))
                    lim_s = max(0.0, equity_btc / n_inst + min(0.0, pos[name]))
                    bn = None
                    if has_bn and use_basis:
                        bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                        if bn is not None:
                            n_bn_used += 1
                    if use_basis and bn is not None:
                        snap = compute_basis_snapshot(
                            mid,
                            binance_mid=bn,
                            ewma=ewma,
                            ts_ms=int(ts),
                            config=basis_cfg,
                        )
                        fair = float(snap.fair_mid)
                        if snap.skew_bps is not None and math.isfinite(snap.skew_bps):
                            skew_abs_sum += abs(float(snap.skew_bps))
                            skew_n += 1
                    else:
                        fair = float(mid)
                    qb, qa = base._as_quote_layers(
                        mid=mid,
                        fair_mid=fair,
                        bid=bid,
                        ask=ask,
                        tick=base.TICK_SIZE,
                        local_btc=pos[name],
                        net_delta=net,
                        equity_btc=equity_btc,
                        soft_btc=soft,
                        lim_long=lim_l,
                        lim_short=lim_s,
                        n_layers=cfg.max_layers,
                        sigma=sigma,
                        fee_floor_bps=fee_floor_bps,
                        layer_step_bps=layer_step_bps,
                    )
                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            qb = []
                        if not intent.asks:
                            qa = []
                    q_bids[name], q_asks[name] = qb, qa
            net = net_delta()
            path.append(
                {
                    "ts_ms": ts,
                    "instrument": name,
                    "mid": mid,
                    "portfolio_net_delta": net,
                    "pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
                    "reason": last_reason[name],
                    "mode": last_mode,
                }
            )
        else:
            _, _, _, px, sz, side = ev
            net_before = net_delta()
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=base.TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] -= btc
                    cash += fill_usd
                    rem -= fill_usd
                    fills.append(
                        base.GridFill(
                            ts,
                            name,
                            "sell",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before > 0,
                        )
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_asks.append((layer_i, qpx, left))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                rem = float(sz)
                new_bids: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=base.TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] += btc
                    cash -= fill_usd
                    rem -= fill_usd
                    fills.append(
                        base.GridFill(
                            ts,
                            name,
                            "buy",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before < 0,
                        )
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame([f.__dict__ for f in fills])
    summary = {
        "status": "ok",
        "quote_model": "as",
        "max_layers": int(max_layers),
        "equity_btc": float(equity_btc),
        "layer_step_bps": float(layer_step_bps),
        "fair_alpha": float(fair_alpha),
        "basis_skew_scale": float(basis_skew_scale),
        "mean_abs_skew_bps": (skew_abs_sum / skew_n) if skew_n else 0.0,
        "n_bn_fair_lookups": n_bn_used,
        "soft_band": soft,
        "hard_band": hard,
        "n_names": n_inst,
        "n_fills": len(fills),
        "final_net_delta": net_delta(),
        "final_pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
        "n_quote_attempts": n_quote_attempts,
        "n_hard_fuse": n_hard_fuse,
        "hard_fuse_rate": (n_hard_fuse / n_quote_attempts) if n_quote_attempts else 0.0,
    }
    return path_df, fill_df, summary


def evaluate_b1_gate(a1: dict, b1: dict) -> dict:
    """PASS B1 vs A1 per BINANCE_BASIS_HVN_FEATURES.md."""
    pnl_ok = float(b1["markout_adj_pnl_usd"]) >= float(a1["markout_adj_pnl_usd"])
    fills_ok = float(b1["n_fills"]) >= 0.7 * float(a1["n_fills"])
    inv_ok = float(b1["inventory_tw_abs"]) <= 1.2 * float(a1["inventory_tw_abs"])
    fuse_ok = abs(float(b1["hard_fuse_rate"]) - float(a1["hard_fuse_rate"])) < 1e-12
    # Also require fuse stays ~0 as written criterion "unchanged (0)"
    fuse_zero = float(b1["hard_fuse_rate"]) == 0.0 and float(a1["hard_fuse_rate"]) == 0.0
    passed = bool(pnl_ok and fills_ok and inv_ok and fuse_ok and fuse_zero)
    reasons = [
        f"adj_pnl B1 {b1['markout_adj_pnl_usd']:.4f} "
        f"{'≥' if pnl_ok else '<'} A1 {a1['markout_adj_pnl_usd']:.4f}",
        f"fills B1 {b1['n_fills']} {'≥' if fills_ok else '<'} 0.7×A1 "
        f"{0.7 * float(a1['n_fills']):.1f}",
        f"inv_TW B1 {b1['inventory_tw_abs']:.6g} "
        f"{'≤' if inv_ok else '>'} 1.2×A1 {1.2 * float(a1['inventory_tw_abs']):.6g}",
        f"fuse B1={b1['hard_fuse_rate']:.4f} A1={a1['hard_fuse_rate']:.4f} "
        f"ok={fuse_ok and fuse_zero}",
    ]
    return {
        "decision": "PASS" if passed else "FAIL",
        "reason": "; ".join(reasons),
        "pnl_ok": pnl_ok,
        "fills_ok": fills_ok,
        "inv_ok": inv_ok,
        "fuse_ok": fuse_ok and fuse_zero,
        "a1": a1,
        "b1": b1,
    }


def evaluate_a1_vs_a0(a0: dict, a1: dict) -> dict:
    better = float(a1["markout_adj_pnl_usd"]) > float(a0["markout_adj_pnl_usd"])
    return {
        "a1_beats_a0_adj": better,
        "reason": (
            f"A1 adj {a1['markout_adj_pnl_usd']:.4f} "
            f"{'>' if better else '≤'} A0 {a0['markout_adj_pnl_usd']:.4f}"
        ),
    }


def _arm_label(alpha: float, scale: float) -> str:
    if alpha <= 0.0 and abs(scale) <= 0.0:
        return "A0_deribit"
    if abs(scale) <= 0.0:
        return f"A1_blend_{alpha:g}"
    return f"B1_alpha{alpha:g}_skew{scale:g}"


def main() -> int:
    print("=== Binance B1 skew sim (LIVE untouched) ===")
    t0 = time.time()
    books, trades, dmeta = base.load_deribit(WINDOW_HOURS)
    print(
        f"Deribit books={len(books)} trades={len(trades)} "
        f"load_s={dmeta.get('load_s', 0):.2f}"
    )
    bn_df, bn_meta = base.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("Binance:", bn_meta)
    if bn_meta.get("status") != "ok" or bn_df.empty:
        print("BLOCKED: need Binance mids")
        out = {
            "status": "blocked",
            "blocker": bn_meta.get("blocker", "no binance mids"),
            "decision": "CONDITIONAL",
            "paper_basis": "park",
        }
        (REPO / "research" / "binance_b1_holdout.json").write_text(
            json.dumps(out, indent=2) + "\n"
        )
        (REPO / "research" / "BINANCE_B1_SIM.md").write_text(
            "# Binance B1 sim — BLOCKED\n\n"
            f"No Binance mid data: {bn_meta}\n\n"
            "**Decision:** CONDITIONAL — park `paper-basis`.\n"
        )
        return 2

    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
    bn_mid = bn_df["mid"].to_numpy(dtype=float)
    _tr, _te, books_h, trades_h = base._split_holdout(books, trades, base.AS_HOLDOUT_FRAC)
    print(f"Holdout books={len(books_h)} trades={len(trades_h)}")

    arms_spec = [
        ("A0", 0.0, 0.0),
        ("A1", 0.5, 0.0),
        ("B1_0.05", 0.5, 0.05),
        ("B1_0.1", 0.5, 0.1),
    ]
    rows: list[dict] = []
    for name, alpha, scale in arms_spec:
        print(f"  running {name} α={alpha} skew_scale={scale} ...")
        path_df, fill_df, summary = run_mm_sim_b1(
            books_h,
            trades_h,
            fair_alpha=alpha,
            basis_skew_scale=scale,
            bn_ts=bn_ts,
            bn_mid=bn_mid,
        )
        m = base.compute_grid_metrics(path_df, fill_df, books_h, summary)
        m["arm"] = name
        m["label"] = _arm_label(alpha, scale)
        rows.append(m)
        print(
            f"    adj={m['markout_adj_pnl_usd']:.4f} fills={m['n_fills']} "
            f"inv_TW={m['inventory_tw_abs']:.6g} fuse={m['hard_fuse_rate']:.4f} "
            f"|skew|≈{m.get('mean_abs_skew_bps', 0):.3f}"
        )

    by = {r["arm"]: r for r in rows}
    a0, a1 = by["A0"], by["A1"]
    a1_vs_a0 = evaluate_a1_vs_a0(a0, a1)
    gates = {}
    for key in ("B1_0.05", "B1_0.1"):
        gates[key] = evaluate_b1_gate(a1, by[key])
        print(f"GATE {key}: {gates[key]['decision']} | {gates[key]['reason']}")

    # Overall: PASS if any B1 scale PASSes; else FAIL (or CONDITIONAL if A1 still beats A0)
    any_pass = any(g["decision"] == "PASS" for g in gates.values())
    if any_pass:
        decision = "PASS"
        paper = "stand_up"
    elif a1_vs_a0["a1_beats_a0_adj"]:
        decision = "CONDITIONAL"
        paper = "park"
    else:
        decision = "FAIL"
        paper = "park"

    best_b1 = max(
        (by[k] for k in ("B1_0.05", "B1_0.1")),
        key=lambda r: float(r["markout_adj_pnl_usd"]),
    )
    best_gate = gates[best_b1["arm"]]

    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "source": "research/run_binance_b1_sim.py",
        "run_utc": run_utc,
        "live_unchanged": True,
        "freeze": {
            "quote_model": "as",
            "layers": base.AS_LAYERS,
            "layer_step_bps": LAYER_STEP,
            "equity_btc": base.AS_EQUITY,
            "gamma": base.AS_GAMMA,
            "kappa": base.AS_KAPPA,
            "ewma_halflife_s": EWMA_HALFLIFE_S,
            "holdout_frac": base.AS_HOLDOUT_FRAC,
        },
        "data": {
            "deribit": dmeta,
            "binance": bn_meta,
            "holdout_books": len(books_h),
            "holdout_trades": len(trades_h),
            "window_hours": WINDOW_HOURS,
        },
        "arms": [
            {
                "arm": r["arm"],
                "label": r["label"],
                "fair_alpha": r.get("fair_alpha"),
                "basis_skew_scale": r.get("basis_skew_scale"),
                "markout_adj_pnl_usd": round(float(r["markout_adj_pnl_usd"]), 4),
                "maker_pnl_usd": round(float(r["maker_pnl_usd"]), 4),
                "n_fills": int(r["n_fills"]),
                "fills_by_layer": r.get("fills_by_layer"),
                "inventory_tw_abs": float(r["inventory_tw_abs"]),
                "max_abs_net_delta": float(r["max_abs_net_delta"]),
                "hard_fuse_rate": float(r["hard_fuse_rate"]),
                "mean_abs_skew_bps": float(r.get("mean_abs_skew_bps") or 0.0),
                "n_bn_fair_lookups": int(r.get("n_bn_fair_lookups") or 0),
            }
            for r in rows
        ],
        "a1_vs_a0": a1_vs_a0,
        "gates": {k: {kk: vv for kk, vv in g.items() if kk not in ("a1", "b1")} for k, g in gates.items()},
        "decision": decision,
        "best_b1_arm": best_b1["arm"],
        "best_b1_gate": {k: v for k, v in best_gate.items() if k not in ("a1", "b1")},
        "paper_basis": paper,
        "elapsed_s": round(time.time() - t0, 2),
    }

    json_path = REPO / "research" / "binance_b1_holdout.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    # Summary PNG
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = [r["arm"] for r in rows]
    adj = [float(r["markout_adj_pnl_usd"]) for r in rows]
    fills_n = [int(r["n_fills"]) for r in rows]
    colors = ["#4a5568", "#2b6cb0", "#c05621", "#dd6b20"]
    axes[0].bar(labels, adj, color=colors)
    axes[0].axhline(0, color="#718096", lw=0.8)
    axes[0].set_title("Holdout markout-adj PnL")
    axes[0].set_ylabel("USD")
    axes[1].bar(labels, fills_n, color=colors)
    axes[1].set_title("Holdout fills")
    axes[1].set_ylabel("count")
    fig.suptitle(f"Binance B1 gate — {decision} (paper-basis: {paper})", fontsize=11)
    fig.tight_layout()
    png_path = REPO / "research" / "binance_b1_sim_summary.png"
    fig.savefig(png_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Markdown
    lines = [
        "# Binance B1 skew sim (sim only)",
        "",
        f"**Run:** {run_utc} (`research/run_binance_b1_sim.py`).",
        "",
        "**LIVE unchanged** — no systemd / feed / LIVE flag flips.",
        "",
        "## What B1 means",
        "",
        "From `BINANCE_BASIS_HVN_FEATURES.md`:",
        "",
        "- **A0:** Deribit mid fair (α=0), no basis skew",
        "- **A1:** α=0.5 Binance USDM fair blend, skew off (prior CONDITIONAL winner on adj PnL, fills ≈−85%)",
        "- **B1:** α=0.5 + EWMA basis skew `scale ∈ {0.05, 0.1}` "
        "(`skew_bps = scale · ewma_basis_bps`; fair × exp(−skew·bp))",
        "",
        "Code path: `basis_features.compute_basis_snapshot` / `BasisEwma` (hl=30s).",
        "",
        "## Data",
        "",
        f"- {dmeta.get('source')}",
        f"- Holdout books={len(books_h)} trades={len(trades_h)} (frac={base.AS_HOLDOUT_FRAC})",
        f"- Binance: {bn_meta}",
        "",
        "## Freeze",
        "",
        f"- `QUOTE_MODEL=as`, layers={base.AS_LAYERS}, step={LAYER_STEP}, "
        f"equity={base.AS_EQUITY}, γ={base.AS_GAMMA}, κ={base.AS_KAPPA}, T=7d",
        "",
        "## Holdout results",
        "",
        "| arm | α | skew_scale | markout_adj | maker_pnl | fills | inv_TW | max|net| | fuse | mean|skew|bps |",
        "|-----|---|------------|-------------|-----------|-------|--------|----------|------|----------------|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['arm']}` | {r.get('fair_alpha')} | {r.get('basis_skew_scale')} | "
            f"{r['markout_adj_pnl_usd']:.4f} | {r['maker_pnl_usd']:.4f} | {r['n_fills']} | "
            f"{r['inventory_tw_abs']:.6g} | {r['max_abs_net_delta']:.6g} | "
            f"{r['hard_fuse_rate']:.4f} | {float(r.get('mean_abs_skew_bps') or 0):.3f} |"
        )
    lines += [
        "",
        f"**A1 vs A0:** {a1_vs_a0['reason']}",
        "",
        "## Gate (B1 vs A1)",
        "",
    ]
    for k, g in gates.items():
        lines.append(f"- **{k}: {g['decision']}** — {g['reason']}")
    lines += [
        "",
        f"## Verdict: **{decision}**",
        "",
        f"- Best B1 arm: `{best_b1['arm']}`",
        f"- Paper unit `deribit-mm-paper-basis`: **{paper}** "
        + ("(only if PASS)" if paper == "park" else "(scaffold allowed)"),
        "",
        "## Feed requirements (runner — for tape/distributed agent)",
        "",
        "Do **not** invent a second architecture. Align to distributed stack / tape bus when present:",
        "",
        "1. **Binance USDM L1 mid** (BTCUSDT) into MM process as kwargs "
        "`binance_mid=` (+ optional bid/ask/sz) on `compute_quotes`.",
        "2. Preferred: separate **feed process** writing mid to SHM / bus that runner reads "
        "(matches gateway split); fallback research path is CH `binance.book_snapshots`.",
        "3. Engine already has `DERIBIT_MM_BASIS_FEATURES` + `basis_features` — runner must "
        "pass feed; do not flip LIVE.",
        "4. TODO for tape agent: document bus topic for Binance mid alongside Deribit prints.",
        "",
        "## Artifacts",
        "",
        f"- `{json_path.relative_to(REPO)}`",
        f"- `{png_path.relative_to(REPO)}`",
        "- this file",
        "",
        f"Elapsed {payload['elapsed_s']}s.",
        "",
    ]
    md_path = REPO / "research" / "BINANCE_B1_SIM.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"VERDICT: {decision} | paper_basis={paper}")
    print("wrote", md_path)
    print("wrote", json_path)
    print("wrote", png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
