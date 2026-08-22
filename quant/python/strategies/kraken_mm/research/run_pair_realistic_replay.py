#!/usr/bin/env python3
"""Phase 3 — realistic BTC–ETH pair replay on aligned Kraken PF tape.

Uses join_as + fee floor + kalman_sleeve_ou worsen-only skew and
markout-conditioned fill intensity (CH-calibrated).

Arms:
  no_pair          baseline MM, no pair epoch
  ols_clip         old-style: instant USD hedge clip when |r|>Br (labeled 2-3/10)
  kalman_skew_only promoted kalman_sleeve_ou worsen-only quote skew
  fixed_beta_ou    fixed β=1.068 + same OU κ worsen-only skew (no Kalman)

Usage::
    cd /home/dev/dev/lab/quant/python/strategies
    PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m kraken_mm.research.run_pair_realistic_replay
    PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m kraken_mm.research.run_pair_realistic_replay --pages 800
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.pair_realistic.fill_model import (  # noqa: E402
    fill_accept_prob,
    load_calibration,
    signed_markout_bps,
    trade_through_fill,
)
from kraken_mm.research.pair_realistic.quote_model import (  # noqa: E402
    BTC_SYMBOL,
    ETH_SYMBOL,
    PairQuoteConfig,
    build_epoch_from_inventory,
    compute_pair_quotes,
)
from kraken_mm.research.pair_realistic.tape import (  # noqa: E402
    align_pf_tapes,
    load_pf_tapes,
    trades_in_window,
)
from kraken_mm.research.run_pair_inventory_bakeoff import (  # noqa: E402
    CLIP_USD,
    MAKER_FEE_BPS,
    _apply_hedge_clip,
)
from kraken_mm.strategy.pair_residual import KalmanBeta, ResidualOU  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "btc_eth_pair_inventory" / "realistic"
BP = 1e-4
MAKER_RATE = MAKER_FEE_BPS * BP
FIXED_BETA = 1.068  # bakeoff ols_beta_median
ARMS = ("no_pair", "ols_clip", "kalman_skew_only", "fixed_beta_ou")


@dataclass
class LegState:
    pos: float = 0.0
    cash: float = 0.0
    fills: list = field(default_factory=list)
    recent_m5: float = 0.0


@dataclass
class SimState:
    btc: LegState = field(default_factory=LegState)
    eth: LegState = field(default_factory=LegState)
    delta_btc_usd: float = 0.0
    delta_eth_usd: float = 0.0
    residual_usd: float = 0.0
    equity_path: list = field(default_factory=list)
    residual_path: list = field(default_factory=list)
    quote_log: list = field(default_factory=list)
    n_quotes: int = 0
    n_clip_hedges: int = 0


def _mid_at(trade_ts: list[float], trade_px: list[float], t: float) -> float:
    i = bisect.bisect_right(trade_ts, t) - 1
    return trade_px[i] if i >= 0 else trade_px[0]


def _mark_equity(st: SimState, btc_mid: float, eth_mid: float) -> float:
    return (
        st.btc.cash
        + st.eth.cash
        + st.btc.pos * btc_mid
        + st.eth.pos * eth_mid
    )


def _inventory_usd(st: SimState, btc_mid: float, eth_mid: float) -> tuple[float, float]:
    return st.btc.pos * btc_mid, st.eth.pos * eth_mid


def _concentration_score(st: SimState, btc_mid: float, eth_mid: float, beta: float) -> float:
    db, de = _inventory_usd(st, btc_mid, eth_mid)
    r = de - beta * db
    corr = db + max(1.25, abs(beta)) * de
    return abs(corr) / max(abs(r) + 1e-9, 1.0)


def _process_fills_for_leg(
    st: LegState,
    *,
    symbol: str,
    quote_bid: float,
    quote_ask: float,
    clip: float,
    trades,
    t0: float,
    t1: float,
    cal,
    rng: random.Random,
    mid_ts: list[float],
    mid_px: list[float],
) -> None:
    for tr in trades_in_window(trades, t0, t1):
        for quote_side, qpx in (("buy", quote_bid), ("sell", quote_ask)):
            if qpx <= 0:
                continue
            if not trade_through_fill(
                quote_side=quote_side, quote_px=qpx, trade_px=tr.price, trade_side=tr.side
            ):
                continue
            depth = (
                (tr.price - qpx) / tr.price * 1e4
                if quote_side == "sell"
                else (qpx - tr.price) / tr.price * 1e4
            )
            if depth < 0:
                depth = 0.0
            p = fill_accept_prob(
                instrument=symbol,
                quote_side=quote_side,
                depth_bps=depth,
                dt_s=max(0.05, t1 - t0),
                recent_m5_bps=st.recent_m5,
                cal=cal,
                rng=rng,
            )
            if rng.random() > p:
                continue
            sz = min(clip, tr.size)
            if sz <= 0:
                continue
            fee = sz * qpx * MAKER_RATE
            if quote_side == "buy":
                st.pos += sz
                st.cash -= sz * qpx + fee
                fill_side = "buy"
            else:
                st.pos -= sz
                st.cash += sz * qpx - fee
                fill_side = "sell"
            mid_now = _mid_at(mid_ts, mid_px, tr.ts)
            mid_fut = _mid_at(mid_ts, mid_px, tr.ts + 5.0)
            mo5 = signed_markout_bps(fill_side, qpx, mid_fut)
            st.recent_m5 = 0.7 * st.recent_m5 + 0.3 * mo5
            st.fills.append(
                {
                    "ts": tr.ts,
                    "instrument": symbol,
                    "side": fill_side,
                    "price": qpx,
                    "size": sz,
                    "fee": fee,
                    "mo5_bps": mo5,
                    "depth_bps": depth,
                    "accept_p": p,
                }
            )
            break


def run_arm(
    arm: str,
    tape,
    *,
    cfg: PairQuoteConfig,
    cal,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    st = SimState()
    kalman = KalmanBeta()
    ou = ResidualOU(maxlen=80)
    epoch_i = 0
    prev_btc, prev_eth = float(tape.btc_mid[0]), float(tape.eth_mid[0])

    btc_ts = [t.ts for t in tape.btc_trades]
    btc_px = [t.price for t in tape.btc_trades]
    eth_ts = [t.ts for t in tape.eth_trades]
    eth_px = [t.price for t in tape.eth_trades]

    quote_interval = cfg.quote_interval_s
    next_q = tape.t0
    last_q_btc = last_q_eth = None
    t_idx = 0

    while t_idx < len(tape.ts):
        ts = float(tape.ts[t_idx])
        btc_mid = float(tape.btc_mid[t_idx])
        eth_mid = float(tape.eth_mid[t_idx])

        if t_idx > 0:
            rb = math.log(btc_mid / prev_btc) if prev_btc > 0 else 0.0
            re = math.log(eth_mid / prev_eth) if prev_eth > 0 else 0.0
        else:
            rb = re = 0.0
        if arm == "fixed_beta_ou":
            beta = FIXED_BETA
        else:
            beta = kalman.update(rb, re) if t_idx > 0 else kalman.x

        db_usd, de_usd = _inventory_usd(st, btc_mid, eth_mid)
        st.delta_btc_usd = db_usd
        st.delta_eth_usd = de_usd
        r_pre = de_usd - beta * db_usd
        kappa = ou.push(r_pre)
        st.residual_usd = r_pre

        epoch = None
        if arm in ("kalman_skew_only", "fixed_beta_ou"):
            epoch = build_epoch_from_inventory(
                delta_btc_usd=db_usd,
                delta_eth_usd=de_usd,
                beta=beta,
                kappa_ou=kappa,
                ts=ts,
                epoch_i=epoch_i,
                cfg=cfg,
            )
            epoch_i += 1
        elif arm == "ols_clip" and abs(r_pre) > cfg.Br_usd * 1.75:
            target = math.copysign(0.5 * cfg.Br_usd, r_pre)
            nb, ne, traded = _apply_hedge_clip(
                db_usd,
                de_usd,
                beta=beta,
                target_r=target,
                max_clip=CLIP_USD,
                prefer_btc=True,
            )
            if traded > 0:
                st.n_clip_hedges += 1
                fee = traded * MAKER_RATE
                st.btc.cash -= fee * 0.5
                st.eth.cash -= fee * 0.5
                # Reflect USD inventory shift into positions (old-style instant)
                st.btc.pos += (nb - db_usd) / btc_mid if btc_mid > 0 else 0.0
                st.eth.pos += (ne - de_usd) / eth_mid if eth_mid > 0 else 0.0

        if ts >= next_q or last_q_btc is None:
            q_btc, q_eth = compute_pair_quotes(
                ts=ts,
                btc_bid=float(tape.btc_bid[t_idx]),
                btc_ask=float(tape.btc_ask[t_idx]),
                btc_mid=btc_mid,
                eth_bid=float(tape.eth_bid[t_idx]),
                eth_ask=float(tape.eth_ask[t_idx]),
                eth_mid=eth_mid,
                pos_btc=st.btc.pos,
                pos_eth=st.eth.pos,
                net_delta_usd=db_usd + de_usd,
                epoch=epoch,
                cfg=cfg,
            )
            last_q_btc, last_q_eth = q_btc, q_eth
            st.n_quotes += 1
            st.quote_log.append(
                {
                    "ts": ts,
                    "btc_bid_dist": q_btc.bid_dist_bps,
                    "btc_ask_dist": q_btc.ask_dist_bps,
                    "eth_bid_dist": q_eth.bid_dist_bps,
                    "eth_ask_dist": q_eth.ask_dist_bps,
                    "pair_skew_btc": q_btc.pair_skew_bps,
                    "pair_skew_eth": q_eth.pair_skew_bps,
                }
            )
            next_q = ts + quote_interval

        t_next = float(tape.ts[t_idx + 1]) if t_idx + 1 < len(tape.ts) else ts + 1.0
        if last_q_btc and last_q_eth:
            _process_fills_for_leg(
                st.btc,
                symbol=BTC_SYMBOL,
                quote_bid=last_q_btc.bid_px,
                quote_ask=last_q_btc.ask_px,
                clip=cfg.clip_btc,
                trades=tape.btc_trades,
                t0=ts,
                t1=t_next,
                cal=cal,
                rng=rng,
                mid_ts=btc_ts,
                mid_px=btc_px,
            )
            _process_fills_for_leg(
                st.eth,
                symbol=ETH_SYMBOL,
                quote_bid=last_q_eth.bid_px,
                quote_ask=last_q_eth.ask_px,
                clip=cfg.clip_eth,
                trades=tape.eth_trades,
                t0=ts,
                t1=t_next,
                cal=cal,
                rng=rng,
                mid_ts=eth_ts,
                mid_px=eth_px,
            )

        eq = _mark_equity(st, btc_mid, eth_mid)
        st.equity_path.append({"ts": ts, "equity": eq})
        st.residual_path.append({"ts": ts, "r": st.residual_usd, "beta": beta})

        prev_btc, prev_eth = btc_mid, eth_mid
        t_idx += 1

    eq_vals = [p["equity"] for p in st.equity_path]
    eq0 = eq_vals[0] if eq_vals else 0.0
    eq_end = eq_vals[-1] if eq_vals else 0.0
    rets = [
        (eq_vals[i] - eq_vals[i - 1]) / max(abs(eq_vals[i - 1]), 1e-9)
        for i in range(1, len(eq_vals))
    ]
    sharpe = (
        statistics.mean(rets) / statistics.stdev(rets) * math.sqrt(len(rets))
        if len(rets) > 2 and statistics.stdev(rets) > 1e-12
        else float("nan")
    )

    all_fills = st.btc.fills + st.eth.fills
    mo5 = [f["mo5_bps"] for f in all_fills if f.get("mo5_bps") is not None]
    mo5_maker = statistics.mean(mo5) if mo5 else float("nan")
    mo30 = float("nan")  # sparse on short window

    resid_vals = [p["r"] for p in st.residual_path]
    resid_vol = float(np.std(np.diff(resid_vals))) if len(resid_vals) > 2 else float("nan")

    span_h = tape.overlap_h
    n_fills = len(all_fills)
    fill_rate = n_fills / max(st.n_quotes, 1)

    betas = [p["beta"] for p in st.residual_path]
    conc = [
        _concentration_score(
            st,
            float(tape.btc_mid[i]),
            float(tape.eth_mid[i]),
            float(betas[i]) if i < len(betas) else beta,
        )
        for i in range(0, len(tape.ts), max(1, len(tape.ts) // 100))
    ]

    return {
        "arm": arm,
        "span_h": span_h,
        "n_steps": tape.n_steps,
        "n_fills": n_fills,
        "n_quotes": st.n_quotes,
        "fill_rate": fill_rate,
        "equity_start": eq0,
        "equity_end": eq_end,
        "fee_adj_pnl": eq_end - eq0,
        "sharpe": sharpe,
        "maker_m5_bps": mo5_maker,
        "maker_m30_bps": mo30,
        "resid_path_vol": resid_vol,
        "mean_abs_residual": float(np.mean(np.abs(resid_vals))) if resid_vals else float("nan"),
        "concentration_score_mean": float(np.mean(conc)) if conc else float("nan"),
        "n_clip_hedges": st.n_clip_hedges,
        "realism_score": 8 if arm in ("kalman_skew_only", "fixed_beta_ou") else (3 if arm == "ols_clip" else 6),
        "equity_path": st.equity_path[:: max(1, len(st.equity_path) // 200)],
        "residual_path": st.residual_path[:: max(1, len(st.residual_path) // 200)],
        "quote_dist_p50_btc": statistics.median([q["btc_bid_dist"] for q in st.quote_log]) if st.quote_log else float("nan"),
    }


def _load_old_kline_summary() -> dict[str, Any]:
    p = Path(__file__).resolve().parent / "out" / "btc_eth_pair_inventory" / "pair_inventory_bakeoff_summary.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text())
    row = None
    for r in raw.get("table") or raw.get("arms") or []:
        if isinstance(r, dict) and r.get("name") in ("kalman_sleeve_ou", "srb_v2"):
            row = r
            break
    return {"source": str(p), "kalman_row": row, "realism_note": "Binance 1m + synthetic inventory (2-3/10)"}


def _plot(results: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {
        "no_pair": "#888",
        "ols_clip": "#c44",
        "kalman_skew_only": "#2a8",
        "fixed_beta_ou": "#48a",
    }
    for r in results:
        arm = r["arm"]
        ts0 = r["equity_path"][0]["ts"] if r["equity_path"] else 0
        xs = [(p["ts"] - ts0) / 3600 for p in r["equity_path"]]
        ys = [p["equity"] for p in r["equity_path"]]
        axes[0, 0].plot(xs, ys, label=arm, color=colors.get(arm, "#333"))
    axes[0, 0].set_title("Fee-adj equity (PF replay)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_xlabel("hours")
    for r in results:
        arm = r["arm"]
        ts0 = r["residual_path"][0]["ts"] if r["residual_path"] else 0
        xs = [(p["ts"] - ts0) / 3600 for p in r["residual_path"]]
        ys = [p["r"] for p in r["residual_path"]]
        axes[0, 1].plot(xs, ys, label=arm, color=colors.get(arm, "#333"), alpha=0.8)
    axes[0, 1].set_title("Residual USD path")
    axes[0, 1].legend(fontsize=8)
    metrics = ["maker_m5_bps", "fill_rate", "resid_path_vol", "concentration_score_mean"]
    x = np.arange(len(results))
    for j, m in enumerate(metrics):
        ax = axes[1, j // 2] if j < 2 else axes[1, 1]
        if j >= 2:
            break
    ax = axes[1, 0]
    w = 0.25
    for i, r in enumerate(results):
        ax.bar(i - w, r.get("maker_m5_bps", 0) or 0, width=w, color=colors.get(r["arm"], "#333"), label=r["arm"] if i == 0 else "")
        ax.bar(i, (r.get("fill_rate", 0) or 0) * 100, width=w, color=colors.get(r["arm"], "#333"))
    ax.set_title("m5 bps (bars) & fill rate % (bars)")
    ax2 = axes[1, 1]
    names = [r["arm"] for r in results]
    pnls = [r.get("fee_adj_pnl", 0) for r in results]
    ax2.bar(names, pnls, color=[colors.get(n, "#333") for n in names])
    ax2.set_title("Fee-adj PnL")
    ax2.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=800)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    btc, eth, src = load_pf_tapes(pages=args.pages, refresh=args.refresh)
    tape = align_pf_tapes(btc, eth, source=src)
    cal = load_calibration(OUT / "fill_calibration.json")
    cfg = PairQuoteConfig()

    results = [run_arm(a, tape, cfg=cfg, cal=cal, seed=args.seed) for a in ARMS]
    old = _load_old_kline_summary()

    honesty = []
    kal = next(r for r in results if r["arm"] == "kalman_skew_only")
    fixed = next((r for r in results if r["arm"] == "fixed_beta_ou"), None)
    base = next(r for r in results if r["arm"] == "no_pair")
    honesty.append(
        {
            "dimension": "tape",
            "old_kline_sim": "Binance UM 1m OHLC",
            "new_realistic": f"Kraken PF trades aligned {tape.overlap_h:.1f}h",
        }
    )
    honesty.append(
        {
            "dimension": "fills",
            "old_kline_sim": "Synthetic inventory shocks + instant hedge",
            "new_realistic": "Trade-through + Poisson intensity + markout tox",
        }
    )
    honesty.append(
        {
            "dimension": "pair_skew",
            "old_kline_sim": "Direct USD position injection",
            "new_realistic": "worsen-only join_as quote shift from epoch",
        }
    )
    honesty.append(
        {
            "dimension": "realism_score",
            "old_kline_sim": "2-3/10",
            "new_realistic": "7-8/10 (BBO synthetic ±2bps gap remains)",
        }
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tape": {
            "overlap_h": tape.overlap_h,
            "n_steps": tape.n_steps,
            "gaps": list(tape.gaps),
            "source": tape.source,
        },
        "arms": results,
        "compare": {
            "kalman_vs_no_pair_fee_adj": kal["fee_adj_pnl"] - base["fee_adj_pnl"],
            "kalman_m5_vs_no_pair": (kal.get("maker_m5_bps") or 0) - (base.get("maker_m5_bps") or 0),
            "fixed_beta": (
                {
                    "fee_adj_pnl": fixed["fee_adj_pnl"],
                    "maker_m5_bps": fixed.get("maker_m5_bps"),
                    "resid_path_vol": fixed["resid_path_vol"],
                    "n_clip_hedges": fixed["n_clip_hedges"],
                    "fee_adj_vs_kalman": fixed["fee_adj_pnl"] - kal["fee_adj_pnl"],
                    "fee_adj_within_10pct": abs(
                        fixed["fee_adj_pnl"] - kal["fee_adj_pnl"]
                    ) <= 0.1 * max(abs(kal["fee_adj_pnl"]), 1e-9),
                }
                if fixed
                else None
            ),
        },
        "honesty_table": honesty,
        "old_kline_sim": old,
        "still_missing": [
            "≥24h aligned PF (current cache ~{:.1f}h)".format(tape.overlap_h),
            "Real L2 book snapshots (using mid±2bps proxy)",
            "Isolated paper units kraken-mm-paper-pair-btc/eth not yet deployed",
            "Cross-venue Deribit hedge intentionally excluded",
        ],
    }

    json_path = OUT / "realistic_replay_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _plot(results, OUT / "realistic_replay_equity.png")

    md_lines = [
        "# Realistic pair replay results",
        "",
        f"Window: **{tape.overlap_h:.2f}h** ({tape.n_steps} steps @ 1s)",
        "",
        "| arm | fee_adj_pnl | maker_m5 | fill_rate | resid_vol | conc |",
        "|-----|------------:|---------:|----------:|----------:|-----:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['arm']} | {r['fee_adj_pnl']:.4f} | {r.get('maker_m5_bps', float('nan')):.2f} | "
            f"{r['fill_rate']:.3f} | {r['resid_path_vol']:.3f} | {r['concentration_score_mean']:.2f} |"
        )
    md_lines.extend(["", "## Honesty: old vs new", ""])
    for row in honesty:
        md_lines.append(f"- **{row['dimension']}**: old=`{row['old_kline_sim']}` → new=`{row['new_realistic']}`")
    (OUT / "REALISTIC_REPLAY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    out = {"kalman": kal, "fixed_beta_ou": fixed, "compare": summary["compare"]}
    print(json.dumps(out, indent=2, default=str))
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
