#!/usr/bin/env python3
"""Profile-salad normalize + bid/ask bin-imbalance bake-off.

Extends ATR / volume-profile / Bayes research. Compares raw vs normalized
features, ranks imbalance ("TEC salad") features, and only re-sims policy
arms when a feature clears the signal bar (|corr|≥0.05 stable OOS or AUC≥0.55).

Prior hygiene winner was ``D_profile_tails`` (HYGIENE-ONLY, fee still negative).
Do not oversell; flags default OFF; no LIVE / paper promote if fee-neg.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_profile_salad_sim.py
  PYTHONPATH=. ... run_profile_salad_sim.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.research import run_atr_volume_profile_bayes_sim as base  # noqa: E402
from kraken_mm.strategy.atr_volume_profile import (  # noqa: E402
    BayesToxicConfig,
    BayesToxicGate,
    BookLevel,
    BookSnap,
    OHLCBar,
    RollingNormalizer,
    TradePrint,
    bars_as_proxy_trades,
    build_atr_series,
    clears_signal_bar,
    compute_imbalance_snapshot,
    compute_volume_node_snapshot,
    decide_overlay,
    log1p_volume,
    pearson_corr,
    ridge_logit_fit,
    ridge_logit_predict,
    roc_auc,
    salad_feature_dict,
    scale_offsets,
)
from kraken_mm.strategy.engine import (  # noqa: E402
    QuoteIntent,
    QuoteLayer,
    inventory_soft_progress,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.inventory_toxicity import (  # noqa: E402
    ToxicInventoryConfig,
    ToxicInventoryGate,
)

EQUITY_USD = base.EQUITY_USD
TICK = base.TICK
BASE_MID_FOLLOW_BPS = base.BASE_MID_FOLLOW_BPS
DENSE_OFFSETS = base.DENSE_OFFSETS
WARMUP_BARS = base.WARMUP_BARS
MAKER_FEE_BPS = base.MAKER_FEE_BPS
SOFT_FRAC = base.SOFT_FRAC
EARLY_SOFT = base.EARLY_SOFT
SYMBOLS = base.SYMBOLS
SHADOW_DIR = base.SHADOW_DIR
BPS = base.BPS

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "profile_salad_normalize_summary.json"
PNG_OUT = OUT_DIR / "profile_salad_normalize_summary.png"
MD_OUT = RESEARCH / "PROFILE_SALAD_NORMALIZE.md"
PRIOR_JSON = OUT_DIR / "atr_volume_profile_bayes_summary.json"

RAW_KEYS = (
    "atr_bps",
    "atr_z",
    "park_bps",
    "yz_bps",
    "dist_poc_bps",
    "dist_vah_bps",
    "dist_val_bps",
    "in_lvn",
    "in_va",
    "vol_pct_mid",
    "inv_prog",
)
NORM_KEYS = (
    "atr_z_roll",
    "atr_rank",
    "dist_poc_atr",
    "dist_vah_atr",
    "dist_val_atr",
    "vol_pct_z",
    "vol_pct_rank",
    "log1p_n_trades",
)
IMB_KEYS = (
    "imb_mid",
    "imb_cum",
    "imb_poc",
    "imb_hvn",
    "imb_vah",
    "imb_val",
    "imb_slope",
    "book_imb_top",
    "trade_imb",
)
ALL_FEAT_KEYS = RAW_KEYS + NORM_KEYS + IMB_KEYS


@dataclass(frozen=True)
class SaladArm:
    name: str
    use_atr: bool = False
    use_volume_nodes: bool = False
    use_profile_tails: bool = False
    use_bayes: bool = False
    use_imbalance_outers: bool = False
    use_imbalance_toxic: bool = False
    use_norm_atr: bool = False
    use_rule_toxic: bool = True
    note: str = ""


def load_shadow_books(symbol: str = "PF_XBTUSD") -> list[BookSnap]:
    path = SHADOW_DIR / "orderflow_shadow.jsonl"
    if not path.is_file():
        return []
    out: list[BookSnap] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("symbol") != symbol:
                continue
            try:
                ts = float(row.get("ts") or 0)
                if ts > 1e12:
                    ts /= 1000.0
                bids = tuple(
                    BookLevel(float(p), float(s))
                    for p, s in (row.get("bids") or [])
                    if float(p) > 0 and float(s) > 0
                )
                asks = tuple(
                    BookLevel(float(p), float(s))
                    for p, s in (row.get("asks") or [])
                    if float(p) > 0 and float(s) > 0
                )
            except (TypeError, ValueError, IndexError):
                continue
            if not bids and not asks:
                continue
            out.append(BookSnap(ts=ts, bids=bids, asks=asks))
    out.sort(key=lambda b: b.ts)
    return out


def book_asof(books: list[BookSnap], ts: float) -> BookSnap | None:
    if not books:
        return None
    lo, hi = 0, len(books) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if books[mid].ts < ts:
            best = books[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def score_feature(
    rows: list[dict[str, Any]], key: str
) -> dict[str, Any] | None:
    xs_all: list[float] = []
    ys_all: list[int] = []
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        try:
            xs_all.append(float(v))
            ys_all.append(int(r["adverse"]))
        except (TypeError, ValueError):
            continue
    if len(xs_all) < 30:
        return None
    mid = len(rows) // 2
    train = [r for r in rows[:mid] if r.get(key) is not None]
    hold = [r for r in rows[mid:] if r.get(key) is not None]
    if len(hold) < 15:
        hold = [r for r in rows if r.get(key) is not None]
        train = hold
    xs_tr = [float(r[key]) for r in train]
    ys_tr = [int(r["adverse"]) for r in train]
    xs_h = [float(r[key]) for r in hold]
    ys_h = [int(r["adverse"]) for r in hold]
    corr_h = pearson_corr(xs_h, [float(y) for y in ys_h])
    corr_tr = pearson_corr(xs_tr, [float(y) for y in ys_tr])
    auc = roc_auc(xs_h, ys_h)
    # Also AUC on |x| for signed features where magnitude matters
    auc_abs = roc_auc([abs(x) for x in xs_h], ys_h)
    best_auc = None
    for a in (auc, auc_abs):
        if a is None:
            continue
        # Flip if below 0.5 (invertible)
        a_use = a if a >= 0.5 else 1.0 - a
        if best_auc is None or a_use > best_auc:
            best_auc = a_use
    clears = clears_signal_bar(
        holdout_corr=corr_h, train_corr=corr_tr, auc=best_auc
    )
    return {
        "feature": key,
        "holdout_corr_adverse": corr_h,
        "train_corr_adverse": corr_tr,
        "abs_corr": abs(corr_h) if corr_h is not None else 0.0,
        "auc": best_auc,
        "n": len(xs_all),
        "clears_signal_bar": clears,
        "family": (
            "imbalance"
            if key in IMB_KEYS
            else "normalized"
            if key in NORM_KEYS
            else "raw"
        ),
        "note": (
            "higher→more toxic"
            if (corr_h or 0) > 0
            else "higher→less toxic"
            if (corr_h or 0) < 0
            else "flat"
        ),
    }


def compare_raw_vs_norm(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair raw features with their normalized siblings and report lift."""
    by = {r["feature"]: r for r in ranked}
    pairs = [
        ("atr_bps", "atr_z_roll"),
        ("atr_z", "atr_z_roll"),
        ("atr_bps", "atr_rank"),
        ("dist_poc_bps", "dist_poc_atr"),
        ("dist_vah_bps", "dist_vah_atr"),
        ("dist_val_bps", "dist_val_atr"),
        ("vol_pct_mid", "vol_pct_z"),
        ("vol_pct_mid", "vol_pct_rank"),
    ]
    out = []
    for raw_k, norm_k in pairs:
        raw = by.get(raw_k)
        norm = by.get(norm_k)
        if raw is None or norm is None:
            continue
        raw_abs = float(raw.get("abs_corr") or 0)
        norm_abs = float(norm.get("abs_corr") or 0)
        raw_auc = float(raw.get("auc") or 0.5)
        norm_auc = float(norm.get("auc") or 0.5)
        out.append(
            {
                "raw": raw_k,
                "normalized": norm_k,
                "raw_abs_corr": raw_abs,
                "norm_abs_corr": norm_abs,
                "corr_lift": norm_abs - raw_abs,
                "raw_auc": raw_auc,
                "norm_auc": norm_auc,
                "auc_lift": norm_auc - raw_auc,
            }
        )
    out.sort(key=lambda r: r["corr_lift"], reverse=True)
    return out


def fit_salad_logit(
    rows: list[dict[str, Any]], keys: list[str]
) -> dict[str, Any]:
    usable = [r for r in rows if all(r.get(k) is not None for k in keys)]
    if len(usable) < 40 or not keys:
        return {"status": "skipped", "reason": "insufficient", "keys": keys}
    mid = len(usable) // 2
    train, hold = usable[:mid], usable[mid:]
    if len(hold) < 15:
        return {"status": "skipped", "reason": "short_holdout", "keys": keys}

    def mat(rs: list[dict]) -> tuple[list[list[float]], list[int]]:
        # Standardize on train stats applied to both
        return (
            [[float(r[k]) for k in keys] for r in rs],
            [int(r["adverse"]) for r in rs],
        )

    Xtr_raw, ytr = mat(train)
    # train mean/std
    means = []
    scales = []
    for j in range(len(keys)):
        col = [row[j] for row in Xtr_raw]
        mu = statistics.mean(col)
        sd = statistics.pstdev(col) or 1.0
        means.append(mu)
        scales.append(sd)

    def stdize(X: list[list[float]]) -> list[list[float]]:
        return [
            [(row[j] - means[j]) / scales[j] for j in range(len(keys))] for row in X
        ]

    Xtr = stdize(Xtr_raw)
    Xh, yh = mat(hold)
    Xh = stdize(Xh)
    w, b = ridge_logit_fit(Xtr, ytr, l2=1.0)
    pred_h = ridge_logit_predict(Xh, w, b)
    auc = roc_auc(pred_h, yh)
    corr = pearson_corr(pred_h, [float(y) for y in yh])
    clears = clears_signal_bar(holdout_corr=corr, train_corr=None, auc=auc)
    return {
        "status": "ok",
        "keys": keys,
        "weights": {k: w[i] for i, k in enumerate(keys)},
        "intercept": b,
        "holdout_auc": auc,
        "holdout_corr": corr,
        "clears_signal_bar": clears,
        "n_train": len(train),
        "n_holdout": len(hold),
    }


def run_window(
    arm: SaladArm,
    bars_by: dict[str, list[OHLCBar]],
    symbols: tuple[str, ...],
    trades: list[TradePrint],
    books: list[BookSnap],
    atr_by_sym: dict[str, list[Any]],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    feature_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    specs = {s.symbol: s for s in catalog_from_symbols(list(symbols))}
    pf = symbols[0]
    pf_bars = bars_by.get(pf) or []
    if len(pf_bars) < WARMUP_BARS + 20:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    pos = {n: 0.0 for n in symbols}
    cash = 0.0
    fills: list[dict[str, Any]] = []
    markouts_5s: list[float] = []
    hard_events = 0
    band_ok = band_soft = band_hard = 0
    bars_flat = 0
    bars_total = 0
    requotes = 0
    mid_follow_churn = 0
    toxic_fill_n = 0
    max_abs_net = 0.0
    equity_path: list[float] = []
    fee_rate = float(MAKER_FEE_BPS) * BPS
    fee_paid = 0.0
    outer_anchor_n = 0
    coverage_quotes = 0
    imb_tox_n = 0

    tox = ToxicInventoryGate(
        ToxicInventoryConfig(
            enabled=arm.use_rule_toxic,
            adverse_markout_bps=2.0,
            flow_imbalance=0.70,
            soft_pressure_frac=EARLY_SOFT,
            cooldown=5,
        )
    )
    bayes = BayesToxicGate(
        BayesToxicConfig(
            enabled=arm.use_bayes,
            alpha0=2.0,
            beta0=8.0,
            threshold=0.55,
            min_obs=12,
            soft_pressure_frac=EARLY_SOFT,
            cooldown=5,
        )
    )
    atr_norm = RollingNormalizer(lookback=60)
    vol_norm = RollingNormalizer(lookback=60)

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    sticky_follow_bps = BASE_MID_FOLLOW_BPS

    idx = {n: {int(b.ts): b for b in (bars_by.get(n) or [])} for n in symbols}
    sorted_ts = {n: sorted(idx[n]) for n in symbols}
    proxy = bars_as_proxy_trades(pf_bars)
    all_prints = base.merge_trades(trades, proxy)
    atr_series = atr_by_sym.get(pf) or [None] * len(pf_bars)

    def asof_bar(name: str, ts: float) -> OHLCBar | None:
        times = sorted_ts.get(name) or []
        if not times:
            return None
        key = int(ts)
        if key in idx[name]:
            return idx[name][key]
        lo, hi = 0, len(times) - 1
        best = None
        while lo <= hi:
            mid_i = (lo + hi) // 2
            if times[mid_i] <= key:
                best = times[mid_i]
                lo = mid_i + 1
            else:
                hi = mid_i - 1
        return idx[name][best] if best is not None else None

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_eq(mids: dict[str, float]) -> float:
        return cash + sum(pos[n] * mids.get(n, 0.0) for n in symbols)

    prev_mid: float | None = None

    for i in range(WARMUP_BARS, len(pf_bars) - 1):
        bar = pf_bars[i]
        mid = float(bar.close)
        if mid <= 0:
            continue
        atr = atr_series[i] if i < len(atr_series) else None
        atr_z_roll, atr_rank = atr_norm.update(atr.atr_bps if atr else None)
        nodes = compute_volume_node_snapshot(
            all_prints,
            mid=mid,
            asof_ts=float(bar.ts),
            lookback_s=240 * 60.0,
            tick_size=TICK,
            min_trades=30,
        )
        vol_z, vol_rank = vol_norm.update(
            nodes.volume_percentile_at_mid if nodes.trusted else None
        )
        book = book_asof(books, float(bar.ts))
        imb = compute_imbalance_snapshot(
            all_prints,
            mid=mid,
            asof_ts=float(bar.ts),
            lookback_s=240 * 60.0,
            tick_size=TICK,
            min_trades=20,
            book=book,
            nodes=nodes,
        )
        decision = decide_overlay(
            atr=atr,
            nodes=nodes,
            bayes=bayes,
            imb=imb,
            atr_z_roll=atr_z_roll,
            base_mid_follow_bps=BASE_MID_FOLLOW_BPS,
            use_atr=arm.use_atr,
            use_volume_nodes=arm.use_volume_nodes,
            use_profile_tails=arm.use_profile_tails,
            use_bayes=arm.use_bayes,
            use_imbalance_outers=arm.use_imbalance_outers,
            use_imbalance_toxic=arm.use_imbalance_toxic,
            use_norm_atr=arm.use_norm_atr,
            tick_size=TICK,
        )
        follow_bps = (
            decision.mid_follow_bps
            if (arm.use_atr or arm.use_norm_atr)
            else BASE_MID_FOLLOW_BPS
        )
        use_outers = (
            arm.use_volume_nodes
            or arm.use_profile_tails
            or arm.use_imbalance_outers
        )
        if use_outers and decision.skip_outers_lvn:
            offsets: tuple[float, ...] = ()
        elif arm.use_atr or arm.use_norm_atr:
            offsets = scale_offsets(DENSE_OFFSETS, decision.width_mult)
        else:
            offsets = DENSE_OFFSETS

        mids: dict[str, float] = {pf: mid}
        for n in symbols[1:]:
            ob = asof_bar(n, bar.ts)
            if ob is not None:
                mids[n] = float(ob.close)

        net = net_delta()
        max_abs_net = max(max_abs_net, abs(net))
        bars_total += 1
        if abs(net) < 1e-12:
            bars_flat += 1
        equity_coin = (EQUITY_USD / mid) if mid > 0 else None
        inv_prog = inventory_soft_progress(net, soft)
        ret_bps = 0.0
        if prev_mid and prev_mid > 0:
            ret_bps = (mid - prev_mid) / prev_mid * 1e4
        tox.on_bar(ret_bps=ret_bps, inv_prog=inv_prog)

        atr_regime = atr.regime if atr is not None else "mid"
        bucket = bayes.bucket_key(
            atr_regime=atr_regime,
            in_lvn=bool(nodes.in_lvn),
            in_value_area=bool(nodes.in_value_area),
            dist_poc_bps=float(nodes.dist_poc_bps),
            ofi_sign=1 if (imb.trusted and imb.imb_mid > 0.1) else (
                -1 if (imb.trusted and imb.imb_mid < -0.1) else 0
            ),
        )
        bayes.on_bar(bucket=bucket, inv_prog=inv_prog, force_rule_toxic=False)

        toxic_active = bool(tox.active) or bool(decision.toxic_withdraw)
        if decision.toxic_withdraw_bid or decision.toxic_withdraw_ask:
            imb_tox_n += 1

        need_requote = True
        if sticky_mid is not None:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            need_requote = drift >= follow_bps or not sticky
            if need_requote and sticky:
                mid_follow_churn += 1

        eng = base.engine_for(
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            offsets=offsets,
            toxic_flag=arm.use_rule_toxic
            or arm.use_bayes
            or arm.use_atr
            or arm.use_norm_atr
            or arm.use_imbalance_toxic,
        )

        intents: list[tuple[str, float, QuoteIntent]] = []
        if need_requote:
            sticky = []
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                stink_bid = stink_ask = None
                if n == pf and use_outers and not decision.skip_outers_lvn:
                    stink_bid = decision.outer_bid_px
                    stink_ask = decision.outer_ask_px
                    if stink_bid or stink_ask:
                        outer_anchor_n += 1
                # Side-selective imbalance toxic: drop bid or ask outers.
                if arm.use_imbalance_toxic and n == pf:
                    if decision.toxic_withdraw_bid:
                        stink_bid = None
                    if decision.toxic_withdraw_ask:
                        stink_ask = None
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    stink_bid_px=stink_bid,
                    stink_ask_px=stink_ask,
                    toxic_active=toxic_active,
                )
                # Side withdraw: strip quotes on toxic side when imbalance arm on.
                if arm.use_imbalance_toxic and n == pf and not intent.no_trade:
                    if decision.toxic_withdraw_bid:
                        intent.bids = []
                    if decision.toxic_withdraw_ask:
                        intent.asks = []
                intents.append((n, m, intent))
                requotes += 1
                coverage_quotes += 1
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
                if n == pf and not intent.no_trade:
                    sticky = list(intent.bids) + list(intent.asks)
                    sticky_mid = mid
                    sticky_follow_bps = follow_bps
        else:
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    toxic_active=toxic_active,
                )
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
            syn = QuoteIntent(symbol=pf)
            syn.bids = [ly for ly in sticky if ly.side == "buy"]
            syn.asks = [ly for ly in sticky if ly.side == "sell"]
            intents.append((pf, mid, syn))
            _ = sticky_follow_bps

        feats = salad_feature_dict(
            atr=atr,
            nodes=nodes if nodes.trusted else None,
            imb=imb if imb.trusted else None,
            atr_z_roll=atr_z_roll,
            atr_rank=atr_rank,
            vol_pct_z=vol_z,
            vol_pct_rank=vol_rank,
            inv_prog=inv_prog,
        )
        feats["log1p_n_trades"] = log1p_volume(float(nodes.n_trades))

        nxt = pf_bars[i + 1]
        for n, m, intent in intents:
            if getattr(intent, "no_trade", False) or getattr(
                intent, "flatten_required", False
            ):
                continue
            if n != pf:
                continue
            j5 = min(i + 1 + 5, len(pf_bars) - 1)
            m5 = pf_bars[j5].close
            filled_layers: list[QuoteLayer] = []
            for ly in sorted(intent.bids, key=lambda x: -x.price):
                if nxt.low <= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash -= notional + fee
                    pos[n] += ly.size
                    mo5 = (m5 - ly.price) / ly.price * 1e4
                    fills.append(
                        {"ts": nxt.ts, "side": "buy", "px": ly.price, "sz": ly.size}
                    )
                    markouts_5s.append(mo5)
                    adverse = mo5 < 0
                    if adverse:
                        toxic_fill_n += 1
                    tox.on_fill(side="buy", notional=notional, markout_bps=mo5)
                    bayes.on_outcome(bucket, adverse=adverse)
                    filled_layers.append(ly)
                    if feature_rows is not None and arm.name == "A_hygiene_base":
                        row = {
                            "ts": bar.ts,
                            "adverse": int(adverse),
                            "mo5": mo5,
                            "side": 1,
                            **feats,
                        }
                        feature_rows.append(row)
            for ly in sorted(intent.asks, key=lambda x: x.price):
                if nxt.high >= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash += notional - fee
                    pos[n] -= ly.size
                    mo5 = (ly.price - m5) / ly.price * 1e4
                    fills.append(
                        {"ts": nxt.ts, "side": "sell", "px": ly.price, "sz": ly.size}
                    )
                    markouts_5s.append(mo5)
                    adverse = mo5 < 0
                    if adverse:
                        toxic_fill_n += 1
                    tox.on_fill(side="sell", notional=notional, markout_bps=mo5)
                    bayes.on_outcome(bucket, adverse=adverse)
                    filled_layers.append(ly)
                    if feature_rows is not None and arm.name == "A_hygiene_base":
                        row = {
                            "ts": bar.ts,
                            "adverse": int(adverse),
                            "mo5": mo5,
                            "side": -1,
                            **feats,
                        }
                        feature_rows.append(row)
            if filled_layers and sticky:
                rem = []
                for ly in sticky:
                    if any(
                        f.side == ly.side
                        and abs(f.price - ly.price) < 1e-9
                        and abs(f.size - ly.size) < 1e-12
                        for f in filled_layers
                    ):
                        continue
                    rem.append(ly)
                sticky = rem

        equity_path.append(mark_eq(mids))
        prev_mid = mid

    final_mids = {pf: float(pf_bars[-1].close)}
    for n in symbols[1:]:
        if bars_by.get(n):
            final_mids[n] = float(bars_by[n][-1].close)
    fee_adj_eq = mark_eq(final_mids)
    n_bars = max(1, bars_total)
    n_fills = len(fills)
    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "n_bars": n_bars,
        "n_fills": n_fills,
        "fee_adj_equity": fee_adj_eq,
        "fee_paid": fee_paid,
        "max_abs_net": max_abs_net,
        "hard_events": hard_events,
        "time_in_band_ok": band_ok / max(1, band_ok + band_soft + band_hard),
        "time_flat": bars_flat / n_bars,
        "toxic_fill_rate": (toxic_fill_n / n_fills) if n_fills else 0.0,
        "requotes": requotes,
        "mid_follow_churn": mid_follow_churn,
        "coverage": coverage_quotes / n_bars,
        "markout_5s_mean": base._mean(markouts_5s),
        "outer_anchor_n": outer_anchor_n,
        "imb_tox_n": imb_tox_n,
        "equity_end": equity_path[-1] if equity_path else fee_adj_eq,
        "flags": {
            "atr": arm.use_atr,
            "volume_nodes": arm.use_volume_nodes,
            "profile_tails": arm.use_profile_tails,
            "bayes": arm.use_bayes,
            "imbalance_outers": arm.use_imbalance_outers,
            "imbalance_toxic": arm.use_imbalance_toxic,
            "norm_atr": arm.use_norm_atr,
        },
    }


def aggregate_arms(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        by.setdefault(r["arm"], []).append(r)

    def agg(arm: str, xs: list[dict]) -> dict[str, Any]:
        return {
            "arm": arm,
            "fee_adj_equity_mean": base._mean([float(x["fee_adj_equity"]) for x in xs]),
            "markout_5s_mean": base._mean(
                [
                    float(x["markout_5s_mean"])
                    for x in xs
                    if x.get("markout_5s_mean") is not None
                ]
            ),
            "n_fills_mean": base._mean([float(x["n_fills"]) for x in xs]),
            "max_abs_net_mean": base._mean([float(x["max_abs_net"]) for x in xs]),
            "hard_events_sum": sum(int(x["hard_events"]) for x in xs),
            "time_flat_mean": base._mean([float(x["time_flat"]) for x in xs]),
            "toxic_fill_rate_mean": base._mean(
                [float(x["toxic_fill_rate"]) for x in xs]
            ),
            "coverage_mean": base._mean([float(x.get("coverage") or 0) for x in xs]),
            "outer_anchor_sum": sum(int(x.get("outer_anchor_n") or 0) for x in xs),
            "imb_tox_sum": sum(int(x.get("imb_tox_n") or 0) for x in xs),
            "note": xs[0].get("note"),
        }

    return {a: agg(a, xs) for a, xs in by.items()}


def load_prior_d() -> dict[str, Any] | None:
    if not PRIOR_JSON.is_file():
        return None
    try:
        payload = json.loads(PRIOR_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    arms = (payload.get("verdict") or {}).get("arms") or {}
    return arms.get("D_profile_tails")


def verdict_salad(
    *,
    clearing: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
    prior_d: dict[str, Any] | None,
    sims_run: bool,
) -> dict[str, Any]:
    if not clearing:
        return {
            "verdict": "FAIL",
            "winner": None,
            "label": None,
            "reason": (
                "FAIL on information extraction: no normalized/imbalance feature "
                "cleared |corr|≥0.05 stable OOS or AUC≥0.55; flags stay OFF"
            ),
            "vs_prior_d": None,
            "arms": summary,
        }
    if not sims_run or not summary:
        return {
            "verdict": "FAIL",
            "winner": None,
            "label": None,
            "reason": (
                f"{len(clearing)} feature(s) cleared signal bar but sim skipped/"
                "empty — keep flags OFF"
            ),
            "vs_prior_d": None,
            "arms": summary,
        }

    base_a = summary.get("A_hygiene_base")
    prior_ref = summary.get("D_profile_tails") or prior_d
    candidates = [
        s
        for name, s in summary.items()
        if name
        in (
            "G_imb_outers",
            "H_imb_toxic",
            "I_norm_atr",
            "J_salad_combo",
            "E_bayes_salad",
        )
    ]
    if not candidates:
        return {
            "verdict": "FAIL",
            "winner": None,
            "label": None,
            "reason": "signal cleared but no salad arms in summary",
            "vs_prior_d": None,
            "arms": summary,
        }

    def hyg_key(s: dict[str, Any]) -> tuple:
        return (
            float(s.get("time_flat_mean") or 0.0),
            -float(s.get("max_abs_net_mean") or 1e9),
            -float(s.get("toxic_fill_rate_mean") or 1.0),
            float(s.get("fee_adj_equity_mean") or -1e9),
        )

    winner_row = max(candidates, key=hyg_key)
    winner = winner_row["arm"]
    ref = prior_ref or base_a
    if ref is None:
        return {
            "verdict": "FAIL",
            "winner": winner,
            "label": None,
            "reason": "missing hygiene/prior reference",
            "vs_prior_d": None,
            "arms": summary,
        }

    d_flat = float(winner_row["time_flat_mean"] or 0) - float(
        ref.get("time_flat_mean") or 0
    )
    d_net = float(ref.get("max_abs_net_mean") or 0) - float(
        winner_row.get("max_abs_net_mean") or 0
    )
    d_tox = float(ref.get("toxic_fill_rate_mean") or 0) - float(
        winner_row.get("toxic_fill_rate_mean") or 0
    )
    d_eq = float(winner_row.get("fee_adj_equity_mean") or 0) - float(
        ref.get("fee_adj_equity_mean") or 0
    )
    eq = float(winner_row.get("fee_adj_equity_mean") or 0)
    # Must beat prior D on the same hygiene composite (not a single weak metric).
    clearly_better = hyg_key(winner_row) > hyg_key(ref) and d_eq > -0.05 and (
        d_flat > 0.005 or (d_net > 1e-5 and d_tox > 0.005)
    )
    vs = {
        "ref": "D_profile_tails" if prior_ref else "A_hygiene_base",
        "d_time_flat": d_flat,
        "d_max_abs_net": d_net,
        "d_toxic_fill_rate": d_tox,
        "d_fee_adj_equity": d_eq,
    }
    if eq >= 0 and clearly_better:
        return {
            "verdict": "PASS",
            "winner": winner,
            "label": "EDGE_OR_HYGIENE",
            "reason": (
                f"{winner} clears signal + non-neg fee-adj ({eq:.4f}) and beats "
                f"prior hygiene ref on inventory (Δflat={d_flat:+.3%} Δfee={d_eq:+.4f})"
            ),
            "vs_prior_d": vs,
            "arms": summary,
        }
    if clearly_better and eq < 0:
        # Only HYGIENE-ONLY if clearly better than prior D
        if prior_ref is not None and clearly_better:
            return {
                "verdict": "HYGIENE-ONLY",
                "winner": winner,
                "label": "HYGIENE-ONLY",
                "reason": (
                    f"{winner} beats prior D_profile_tails on hygiene "
                    f"(Δflat={d_flat:+.3%} Δnet={d_net:+.6g} Δtox={d_tox:+.3%}) "
                    f"but fee-adj still {eq:.4f} — NOT edge; do not promote"
                ),
                "vs_prior_d": vs,
                "arms": summary,
            }
        return {
            "verdict": "FAIL",
            "winner": winner,
            "label": None,
            "reason": (
                f"{winner} does not clearly beat prior D_profile_tails "
                f"(Δflat={d_flat:+.3%} Δfee={d_eq:+.4f}); keep prior hygiene-only"
            ),
            "vs_prior_d": vs,
            "arms": summary,
        }
    return {
        "verdict": "FAIL",
        "winner": winner,
        "label": None,
        "reason": (
            f"{winner} failed to improve vs prior hygiene "
            f"(Δflat={d_flat:+.3%} Δfee={d_eq:+.4f}); information did not translate"
        ),
        "vs_prior_d": vs,
        "arms": summary,
    }


def plot_summary(
    *,
    lifts: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    arms: list[dict[str, Any]],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    # Lift bars
    if lifts:
        labels = [f"{r['raw'][:8]}→{r['normalized'][:10]}" for r in lifts[:8]]
        axes[0].barh(labels, [r["corr_lift"] for r in lifts[:8]], color="#2f4b7c")
        axes[0].axvline(0, color="#333", lw=0.8)
        axes[0].set_title("Norm corr lift vs raw")
        axes[0].invert_yaxis()
    else:
        axes[0].set_title("Norm corr lift (none)")
    # Imbalance ranking
    imb = [r for r in ranked if r.get("family") == "imbalance"][:8]
    if imb:
        axes[1].barh(
            [r["feature"] for r in imb],
            [r["abs_corr"] for r in imb],
            color="#c45c26",
        )
        axes[1].axvline(0.05, color="#888", ls="--", lw=0.8)
        axes[1].set_title("Imbalance |corr| vs adverse")
        axes[1].invert_yaxis()
    else:
        axes[1].set_title("Imbalance ranking (none)")
    # Arms
    if arms:
        axes[2].bar(
            [a["arm"] for a in arms],
            [float(a.get("time_flat_mean") or 0) for a in arms],
            color="#00897b",
        )
        axes[2].tick_params(axis="x", rotation=40)
        axes[2].set_title("Time flat (sim arms)")
    else:
        axes[2].set_title("Sim arms skipped")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_md(
    path: Path,
    *,
    verdict: dict[str, Any],
    sizing: dict[str, Any],
    sources: dict[str, str],
    ranked: list[dict[str, Any]],
    lifts: list[dict[str, Any]],
    logit: dict[str, Any],
    promote: dict[str, Any],
    prior_d: dict[str, Any] | None,
) -> None:
    lines = [
        "# Profile salad normalize + bid/ask imbalance",
        "",
        f"**Verdict: {verdict.get('verdict')}**"
        + (f" — winner=`{verdict.get('winner')}`" if verdict.get("winner") else "")
        + (f" — label=`{verdict.get('label')}`" if verdict.get("label") else ""),
        "",
        verdict.get("reason") or "",
        "",
        "Extends prior ATR/volume-profile/Bayes (`ATR_VOLUME_PROFILE_BAYES.md`, "
        "HYGIENE-ONLY / `D_profile_tails`). Fee-adj still expected negative — "
        "do not oversell.",
        "",
        "## Sizing freeze",
        "",
        f"- Equity reference: `${sizing['equity_usd']:.2f}`",
        f"- Lean clip: `{sizing['lean_clip']}` hard=`{sizing['hard']}` "
        f"soft=`{sizing['soft']:.6g}` pos=`{sizing['max_pos']}`",
        "",
        "## Data",
        "",
    ]
    for sym, src in sources.items():
        lines.append(f"- `{sym}`: {src}")
    lines.extend(
        [
            "",
            "## Raw vs normalized lift (holdout |corr| / AUC)",
            "",
            "| Raw | Normalized | raw\\|corr\\| | norm\\|corr\\| | Δcorr | raw AUC | norm AUC | ΔAUC |",
            "|-----|------------|------------:|------------:|------:|--------:|---------:|-----:|",
        ]
    )
    for r in lifts[:12]:
        lines.append(
            "| `{raw}` | `{norm}` | {ra:.3f} | {na:.3f} | {dl:+.3f} | {rau:.3f} | "
            "{nau:.3f} | {dau:+.3f} |".format(
                raw=r["raw"],
                norm=r["normalized"],
                ra=r["raw_abs_corr"],
                na=r["norm_abs_corr"],
                dl=r["corr_lift"],
                rau=r["raw_auc"],
                nau=r["norm_auc"],
                dau=r["auc_lift"],
            )
        )
    if not lifts:
        lines.append("| — | — | — | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "## Feature ranking (raw + norm + imbalance)",
            "",
            "| Rank | Feature | Family | |corr| | AUC | clears? | note |",
            "|-----:|---------|--------|------:|----:|:-------:|------|",
        ]
    )
    for i, fr in enumerate(ranked[:18], 1):
        lines.append(
            "| {i} | `{f}` | {fam} | {a:.3f} | {auc} | {cl} | {note} |".format(
                i=i,
                f=fr["feature"],
                fam=fr.get("family"),
                a=fr["abs_corr"],
                auc="—" if fr.get("auc") is None else f"{fr['auc']:.3f}",
                cl="Y" if fr.get("clears_signal_bar") else "N",
                note=fr.get("note"),
            )
        )
    lines.extend(
        [
            "",
            "## Ridge-logit salad stack",
            "",
            f"- status: `{logit.get('status')}`",
            f"- holdout AUC: `{logit.get('holdout_auc')}`",
            f"- holdout corr: `{logit.get('holdout_corr')}`",
            f"- clears signal bar: `{logit.get('clears_signal_bar')}`",
            f"- keys: `{', '.join(logit.get('keys') or [])}`",
            "",
            "## Arm table vs prior D_profile_tails",
            "",
        ]
    )
    if prior_d:
        lines.append(
            f"- Prior D_profile_tails: flat={float(prior_d.get('time_flat_mean') or 0):.2%} "
            f"max|net|={float(prior_d.get('max_abs_net_mean') or 0):.6g} "
            f"tox={float(prior_d.get('toxic_fill_rate_mean') or 0):.1%} "
            f"fee_eq={float(prior_d.get('fee_adj_equity_mean') or 0):.4f}"
        )
    vs = verdict.get("vs_prior_d")
    if vs:
        lines.append(
            f"- Winner vs `{vs.get('ref')}`: Δflat={vs['d_time_flat']:+.3%} "
            f"Δmax|net|={vs['d_max_abs_net']:+.6g} Δtox={vs['d_toxic_fill_rate']:+.3%} "
            f"Δfee_eq={vs['d_fee_adj_equity']:+.4f}"
        )
    arms = verdict.get("arms") or {}
    lines.extend(
        [
            "",
            "| Arm | Time flat | max\\|net\\| | Toxic fill% | MO 5s | Fee-adj eq | Hard |",
            "|-----|----------:|-----------:|------------:|------:|-----------:|-----:|",
        ]
    )
    for name, s in arms.items():
        lines.append(
            "| {arm} | {tf:.2%} | {mx:.6g} | {tox:.1%} | {m5} | {eq:.4f} | {hd} |".format(
                arm=name,
                tf=float(s.get("time_flat_mean") or 0.0),
                mx=float(s.get("max_abs_net_mean") or 0.0),
                tox=float(s.get("toxic_fill_rate_mean") or 0.0),
                m5=(
                    "—"
                    if s.get("markout_5s_mean") is None
                    else f"{s['markout_5s_mean']:.2f}"
                ),
                eq=float(s.get("fee_adj_equity_mean") or 0.0),
                hd=int(s.get("hard_events_sum") or 0),
            )
        )
    if not arms:
        lines.append("| — | sim skipped (no signal) | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "## Promote recommendation",
            "",
            f"- Verdict: **{verdict.get('verdict')}**",
            f"- {promote.get('summary', '')}",
            "",
            "### Documented knobs (default OFF — do not apply to LIVE)",
            "",
            "```",
        ]
    )
    for k, v in (promote.get("env") or {}).items():
        lines.append(f"{k}={v}")
    lines.extend(
        [
            "```",
            "",
            f"- LIVE drop-in changed: **{promote.get('live_drop_in_changed', False)}**",
            f"- Paper soak: **{promote.get('paper_soak', 'OFF')}**",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT.relative_to(REPO)}`",
            f"- `{PNG_OUT.relative_to(REPO)}`",
            f"- `notebooks/kraken_profile_salad_normalize.ipynb`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--trade-pages", type=int, default=80)
    args = ap.parse_args()

    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    n_windows = 1 if args.smoke else max(1, int(args.windows))
    trade_pages = 15 if args.smoke else max(10, int(args.trade_pages))

    sizing_lean = scale_knobs(EQUITY_USD, clip_follows=False)
    lean_clip = float(sizing_lean.clip_coin)
    hard = float(sizing_lean.max_net_delta_coin)
    max_pos = float(sizing_lean.max_position_coin)
    soft = hard * SOFT_FRAC

    print(
        f"sizing equity={EQUITY_USD} lean_clip={lean_clip} "
        f"hard={hard} soft={soft} pos={max_pos}"
    )

    sources: dict[str, str] = {}
    bars_by: dict[str, list[OHLCBar]] = {}
    for sym in symbols:
        try:
            bars, src = base.fetch_ohlc(sym)
            if args.smoke:
                bars = bars[-max(220, len(bars) // 8) :]
            bars_by[sym] = bars
            sources[sym] = f"{src} n={len(bars)}"
            print(f"loaded {sym}: {sources[sym]}")
        except Exception as exc:
            sources[sym] = f"FAILED:{exc}"
            print(f"skip {sym}: {exc}")

    if symbols[0] not in bars_by:
        print("FATAL: no PF tape", file=sys.stderr)
        return 2

    print(f"fetching trades pages={trade_pages}…")
    tick_trades = base.fetch_trades_v3(symbols[0], max_pages=trade_pages)
    shadow = base.load_shadow_trades(symbols[0])
    trades = base.merge_trades(tick_trades, shadow)
    books = load_shadow_books(symbols[0])
    sources["trades"] = (
        f"v3_history n={len(tick_trades)} + shadow n={len(shadow)} "
        f"merged={len(trades)} (+ OHLC typical-price proxy in-sim)"
    )
    sources["books"] = f"shadow L2 snaps n={len(books)} symbol={symbols[0]}"
    print(sources["trades"])
    print(sources["books"])

    pf_windows = base.split_windows(bars_by[symbols[0]], n_windows)
    feature_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    t0 = time.time()

    # Pass-0: collect features on hygiene baseline only
    base_arm = SaladArm(
        name="A_hygiene_base",
        note="dense + mid-follow + rule toxic (hygiene baseline)",
    )
    for wi, pf_slice in enumerate(pf_windows):
        t_lo, t_hi = pf_slice[0].ts, pf_slice[-1].ts
        slice_by = {symbols[0]: pf_slice}
        for sym in symbols[1:]:
            if sym not in bars_by:
                continue
            slice_by[sym] = [b for b in bars_by[sym] if t_lo <= b.ts <= t_hi]
        atr_slice = {symbols[0]: build_atr_series(pf_slice)}
        trade_slice = [t for t in trades if t_lo - 3600 <= t.ts < t_hi + 1]
        book_slice = [b for b in books if t_lo - 60 <= b.ts < t_hi + 1]
        print(f"feature window {wi+1}/{len(pf_windows)} bars={len(pf_slice)}")
        row = run_window(
            base_arm,
            slice_by,
            symbols,
            trade_slice,
            book_slice,
            atr_slice,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=lean_clip,
            feature_rows=feature_rows,
        )
        row["window"] = wi
        window_rows.append(row)
        print(
            f"  A_hygiene_base: flat={row.get('time_flat')} "
            f"tox={row.get('toxic_fill_rate')} eq={row.get('fee_adj_equity')} "
            f"feats={len(feature_rows)}"
        )

    ranked: list[dict[str, Any]] = []
    for k in ALL_FEAT_KEYS:
        sc = score_feature(feature_rows, k)
        if sc is not None:
            ranked.append(sc)
    ranked.sort(key=lambda r: (r["clears_signal_bar"], r["abs_corr"]), reverse=True)
    lifts = compare_raw_vs_norm(ranked)
    clearing = [r for r in ranked if r.get("clears_signal_bar")]

    # Logit on top clearing + strong imbalance / norm keys
    logit_keys = [r["feature"] for r in clearing[:6]]
    if len(logit_keys) < 3:
        # Fallback stack for diagnostic even if bar not cleared
        logit_keys = [
            r["feature"]
            for r in ranked
            if r["feature"]
            in (
                "imb_mid",
                "imb_cum",
                "imb_slope",
                "book_imb_top",
                "atr_z_roll",
                "dist_poc_atr",
                "vol_pct_z",
                "vol_pct_mid",
                "inv_prog",
            )
        ][:6]
    logit = fit_salad_logit(feature_rows, logit_keys)
    if logit.get("clears_signal_bar") and "ridge_logit" not in [
        c["feature"] for c in clearing
    ]:
        clearing.append(
            {
                "feature": "ridge_logit_salad",
                "abs_corr": abs(float(logit.get("holdout_corr") or 0)),
                "auc": logit.get("holdout_auc"),
                "clears_signal_bar": True,
                "family": "salad",
                "note": "composite",
            }
        )

    print(
        f"features n={len(feature_rows)} ranked={len(ranked)} "
        f"clearing={len(clearing)} logit_auc={logit.get('holdout_auc')}"
    )
    for r in ranked[:8]:
        print(
            f"  {r['feature']}: |corr|={r['abs_corr']:.3f} auc={r.get('auc')} "
            f"clear={r['clears_signal_bar']}"
        )

    sims_run = False
    prior_d = load_prior_d()

    if clearing:
        # Always include A + prior D reference + clearing-driven arms
        arms: list[SaladArm] = [
            SaladArm(
                name="A_hygiene_base",
                note="dense + mid-follow + rule toxic",
            ),
            SaladArm(
                name="D_profile_tails",
                use_profile_tails=True,
                note="prior hygiene winner (VAH/VAL outers)",
            ),
        ]
        feat_names = {r["feature"] for r in clearing}
        if any(k.startswith("imb_") or k in ("book_imb_top", "trade_imb") for k in feat_names):
            arms.append(
                SaladArm(
                    name="G_imb_outers",
                    use_imbalance_outers=True,
                    note="A + imbalance-anchored outers",
                )
            )
            arms.append(
                SaladArm(
                    name="H_imb_toxic",
                    use_imbalance_toxic=True,
                    note="A + imbalance-toxic side withdraw",
                )
            )
        if any(
            k in feat_names
            for k in ("atr_z_roll", "atr_rank", "atr_bps", "atr_z")
        ) or "ridge_logit_salad" in feat_names:
            arms.append(
                SaladArm(
                    name="I_norm_atr",
                    use_norm_atr=True,
                    note="A + rolling-z normalized ATR width",
                )
            )
        if logit.get("clears_signal_bar"):
            arms.append(
                SaladArm(
                    name="E_bayes_salad",
                    use_bayes=True,
                    note="A + Bayes toxic with imb ofi_sign bucket",
                )
            )
        # Combo of salad policy pieces present
        salad_parts = [a.name for a in arms if a.name.startswith(("G_", "H_", "I_"))]
        if len(salad_parts) >= 2:
            arms.append(
                SaladArm(
                    name="J_salad_combo",
                    use_imbalance_outers="G_imb_outers" in salad_parts,
                    use_imbalance_toxic="H_imb_toxic" in salad_parts,
                    use_norm_atr="I_norm_atr" in salad_parts,
                    note=f"A + {','.join(salad_parts)}",
                )
            )

        # Re-sim (fresh windows; do not reuse polluted feature_rows arm rows)
        window_rows = []
        for wi, pf_slice in enumerate(pf_windows):
            t_lo, t_hi = pf_slice[0].ts, pf_slice[-1].ts
            slice_by = {symbols[0]: pf_slice}
            for sym in symbols[1:]:
                if sym not in bars_by:
                    continue
                slice_by[sym] = [b for b in bars_by[sym] if t_lo <= b.ts <= t_hi]
            atr_slice = {symbols[0]: build_atr_series(pf_slice)}
            trade_slice = [t for t in trades if t_lo - 3600 <= t.ts < t_hi + 1]
            book_slice = [b for b in books if t_lo - 60 <= b.ts < t_hi + 1]
            print(f"sim window {wi+1}/{len(pf_windows)}")
            for arm in arms:
                row = run_window(
                    arm,
                    slice_by,
                    symbols,
                    trade_slice,
                    book_slice,
                    atr_slice,
                    hard=hard,
                    soft=soft,
                    max_pos=max_pos,
                    clip=lean_clip,
                    feature_rows=None,
                )
                row["window"] = wi
                window_rows.append(row)
                print(
                    f"  {arm.name}: flat={row.get('time_flat')} "
                    f"tox={row.get('toxic_fill_rate')} "
                    f"maxnet={row.get('max_abs_net')} eq={row.get('fee_adj_equity')}"
                )
        sims_run = True
    else:
        print("no feature cleared signal bar → skip policy re-sim")

    summary = aggregate_arms(window_rows) if sims_run else aggregate_arms(window_rows)
    # If only feature pass ran, still keep A in summary
    if not sims_run:
        summary = aggregate_arms(window_rows)

    verd = verdict_salad(
        clearing=clearing,
        summary=summary,
        prior_d=prior_d,
        sims_run=sims_run and bool(clearing),
    )
    plot_summary(
        lifts=lifts,
        ranked=ranked,
        arms=list((verd.get("arms") or {}).values()),
        path=PNG_OUT,
    )

    env_recipe = {
        "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
        "KRAKEN_MM_CLIP_COIN": str(lean_clip),
        "KRAKEN_MM_MAX_LAYERS": "5",
        "KRAKEN_MM_DENSE_OFFSETS": "1",
        "KRAKEN_MM_LAYER_OFFSET_BPS": "0,8,20,40,80",
        "KRAKEN_MM_INV_OUTER_FIRST": "1",
        "KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS": str(BASE_MID_FOLLOW_BPS),
        "KRAKEN_MM_TOXIC_INV_WITHDRAW": "1",
        "KRAKEN_MM_ATR_WIDTH": "0",
        "KRAKEN_MM_VOLUME_NODE_OUTERS": "0",
        "KRAKEN_MM_PROFILE_TAIL_OUTERS": "0",
        "KRAKEN_MM_BAYES_TOXIC_GATE": "0",
        "KRAKEN_MM_IMBALANCE_OUTERS": "0",
        "KRAKEN_MM_IMBALANCE_TOXIC": "0",
        "KRAKEN_MM_NORM_ATR_WIDTH": "0",
        "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
        "KRAKEN_MM_WICK_STINK": "0",
    }
    v = verd.get("verdict")
    if v == "PASS" and verd.get("winner"):
        w = verd["winner"]
        env_recipe["KRAKEN_MM_IMBALANCE_OUTERS"] = (
            "1" if w in ("G_imb_outers", "J_salad_combo") else "0"
        )
        env_recipe["KRAKEN_MM_IMBALANCE_TOXIC"] = (
            "1" if w in ("H_imb_toxic", "J_salad_combo") else "0"
        )
        env_recipe["KRAKEN_MM_NORM_ATR_WIDTH"] = (
            "1" if w in ("I_norm_atr", "J_salad_combo") else "0"
        )
        promote = {
            "summary": (
                "PASS on research bar only — still no LIVE without operator review."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OPTIONAL",
        }
    elif v == "HYGIENE-ONLY":
        promote = {
            "summary": (
                "HYGIENE-ONLY and clearly better than prior D_profile_tails on "
                "inventory metrics, but fee-adj still negative — NOT edge. "
                "Flags documented default OFF; no paper soak / LIVE."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }
    else:
        promote = {
            "summary": (
                "FAIL: keep prior hygiene documentation; salad normalize / "
                "imbalance overlays stay default OFF; no paper soak / LIVE."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - t0,
        "philosophy": "profile_salad_normalize_imbalance",
        "prior_verdict_ref": "HYGIENE-ONLY / D_profile_tails",
        "sizing": {
            "equity_usd": EQUITY_USD,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "sources": sources,
        "windows": n_windows,
        "n_feature_rows": len(feature_rows),
        "feature_ranking": ranked,
        "raw_vs_normalized_lift": lifts,
        "clearing_features": clearing,
        "ridge_logit": logit,
        "sims_run": sims_run,
        "window_rows": window_rows,
        "prior_d_profile_tails": prior_d,
        "verdict": verd,
        "promote": promote,
        "signal_bar": {"abs_corr": 0.05, "auc": 0.55},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_md(
        MD_OUT,
        verdict=verd,
        sizing=payload["sizing"],
        sources=sources,
        ranked=ranked,
        lifts=lifts,
        logit=logit,
        promote=promote,
        prior_d=prior_d,
    )
    print(f"verdict={v} winner={verd.get('winner')} label={verd.get('label')}")
    print(f"wrote {JSON_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
