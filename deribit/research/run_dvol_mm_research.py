#!/usr/bin/env python3
"""DVOL market-making feasibility research runner.

Phase 1 feasibility (instruments, book, fees, margin, CH history)
Phase 2 causal models (OU on DVOL, HAR-RV, IV-RV premium)
Phase 3 hypothetical MM sim + real-tape adverse-selection markout + baselines

Background research only. Places no orders. Reads private account endpoints
read-only for a margin feasibility check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "dvol_mm"))

import dvol_data as D  # noqa: E402
import dvol_model as M  # noqa: E402
import dvol_sim as S  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def _env() -> dict:
    env = {}
    p = Path.home() / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


# --------------------------------------------------------------------------
# Phase 1
# --------------------------------------------------------------------------
def phase1_instruments() -> dict:
    insts = D.find_dvol_instruments()
    out = {"n_dvol_instruments": len(insts), "instruments": []}
    for i in insts:
        out["instruments"].append(
            {
                "instrument_name": i["instrument_name"],
                "kind": i.get("kind"),
                "instrument_type": i.get("instrument_type"),
                "settlement_currency": i.get("settlement_currency"),
                "base_currency": i.get("base_currency"),
                "price_index": i.get("price_index"),
                "tick_size": i.get("tick_size"),
                "contract_size": i.get("contract_size"),
                "min_trade_amount": i.get("min_trade_amount"),
                "maker_commission": i.get("maker_commission"),
                "taker_commission": i.get("taker_commission"),
                "max_leverage": i.get("max_leverage"),
                "max_non_default_leverage": i.get("max_non_default_leverage"),
                "settlement_period": i.get("settlement_period"),
                "created_utc": datetime.fromtimestamp(
                    i["creation_timestamp"] / 1000, timezone.utc
                ).isoformat(),
                "expires_utc": datetime.fromtimestamp(
                    i["expiration_timestamp"] / 1000, timezone.utc
                ).isoformat(),
                "days_listed": (time.time() * 1000 - i["creation_timestamp"]) / 86400000.0,
                "days_to_expiry": (i["expiration_timestamp"] - time.time() * 1000) / 86400000.0,
            }
        )
    # prove DVOL is absent from the per-currency BTC/ETH lists (why it is easy to miss)
    out["dvol_under_btc_eth_kinds"] = {}
    for cur in ("BTC", "ETH"):
        for kind in ("future", "option"):
            try:
                res = D._get(
                    "get_instruments", {"currency": cur, "kind": kind, "expired": "false"}
                )
                names = [x["instrument_name"] for x in (res.get("result") or [])]
                out["dvol_under_btc_eth_kinds"][f"{cur}/{kind}"] = {
                    "n": len(names),
                    "dvol": [n for n in names if "DVOL" in n.upper()],
                }
            except Exception as exc:
                out["dvol_under_btc_eth_kinds"][f"{cur}/{kind}"] = {"error": repr(exc)}
    return out


def phase1_book(sample_path: Path) -> dict:
    stats = D.load_book_samples(sample_path)
    out = {}
    for ins, st in stats.items():
        if not st.spread_pts:
            out[ins] = {"n": st.n, "errors": st.errors, "note": "no two-sided samples"}
            continue
        sp = np.array(st.spread_pts)
        rel = np.array(st.spread_rel)
        out[ins] = {
            "n_samples": st.n,
            "n_two_sided": st.two_sided,
            "errors": st.errors,
            "distinct_l1_pairs": len(st.distinct_l1),
            "book_static": len(st.distinct_l1) <= 2,
            "spread_pts_median": float(np.median(sp)),
            "spread_pts_min": float(sp.min()),
            "spread_pts_max": float(sp.max()),
            "spread_pct_of_mid_median": float(np.median(rel)),
            "spread_ticks_median": float(np.median(sp) / D.TICK),
            "best_bid_amt_median": float(np.median(st.bid_amt)),
            "best_ask_amt_median": float(np.median(st.ask_amt)),
            "n_bid_levels_median": float(np.median(st.n_bid_levels)),
            "n_ask_levels_median": float(np.median(st.n_ask_levels)),
            "mid_median": float(np.median(st.mid)),
            "index_median": float(np.median(st.index)) if st.index else None,
            "mark_median": float(np.median(st.mark)) if st.mark else None,
            "mid_vs_index_pts": (float(np.median(st.mid)) - float(np.median(st.index)))
            if st.index
            else None,
        }
    return out


def phase1_tape() -> dict:
    out = {}
    for ins in D.DVOL_INSTRUMENTS:
        tr = D.dvol_trades(ins)
        rec = {
            "n_trades_lifetime": len(tr),
            "trades": [
                {
                    "utc": datetime.fromtimestamp(t["timestamp"] / 1000, timezone.utc).isoformat(),
                    "ts": t["timestamp"],
                    "price": t["price"],
                    "amount": t["amount"],
                    "direction": t.get("direction"),
                }
                for t in tr
            ],
        }
        if tr:
            amts = np.array([t["amount"] for t in tr])
            pxs = np.array([t["price"] for t in tr])
            buys = sum(t["amount"] for t in tr if t.get("direction") == "buy")
            rec.update(
                {
                    "total_volume_contracts": float(amts.sum()),
                    "total_notional_usd": float((amts * pxs).sum()),
                    "mean_size": float(amts.mean()),
                    "median_size": float(np.median(amts)),
                    "price_min": float(pxs.min()),
                    "price_max": float(pxs.max()),
                    "buy_volume_frac": float(buys / amts.sum()),
                    "n_distinct_utc_days": len(
                        {
                            datetime.fromtimestamp(t["timestamp"] / 1000, timezone.utc).date()
                            for t in tr
                        }
                    ),
                }
            )
        out[ins] = rec
    return out


def phase1_ch_history() -> dict:
    out = {}
    try:
        q = (
            "SELECT index_name, count() n, toDateTime64(min(received_at_ms)/1000,3) t0, "
            "toDateTime64(max(received_at_ms)/1000,3) t1, uniqExact(volatility) uq, "
            "min(volatility) vmin, max(volatility) vmax "
            "FROM deribit_btc.volatility_indexes GROUP BY index_name FORMAT JSONEachRow"
        )
        rows = [json.loads(l) for l in D.ch_query(q).strip().splitlines() if l.strip()]
        out["volatility_indexes"] = rows
    except Exception as exc:
        out["volatility_indexes_error"] = repr(exc)

    # the decisive distinction: index tape exists, tradable-instrument data does not
    for label, sql in (
        (
            "dvol_rows_in_book_snapshots",
            "SELECT count() FROM deribit_btc.book_snapshots WHERE instrument_key ILIKE '%DVOL%'",
        ),
        (
            "dvol_rows_in_trades",
            "SELECT count() FROM deribit_btc.trades WHERE instrument_key ILIKE '%DVOL%'",
        ),
        (
            "dvol_rows_in_instruments",
            "SELECT count() FROM deribit_btc.instruments WHERE instrument_name ILIKE '%DVOL%'",
        ),
    ):
        try:
            out[label] = int(D.ch_query(sql).strip())
        except Exception as exc:
            out[label] = f"error {exc!r}"
    return out


def phase1_margin() -> dict:
    env = _env()
    key = env.get("DERIBIT_API_KEY", "")
    sec = env.get("DERIBIT_API_SECRET", "")
    out = {"checked": False, "orders_placed": False}
    if not key or not sec:
        out["error"] = "no API credentials in ~/.env"
        return out
    try:
        auth = D._get(
            "auth",
            {"grant_type": "client_credentials", "client_id": key, "client_secret": sec},
        )
        tok = (auth.get("result") or {}).get("access_token")
        if not tok:
            out["error"] = f"auth failed {auth.get('error')}"
            return out
        for cur in ("BTC", "USDC"):
            url = (
                "https://www.deribit.com/api/v2/private/get_account_summary?"
                + urllib.parse.urlencode({"currency": cur, "extended": "true"})
            )
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                r = (json.loads(resp.read().decode()).get("result")) or {}
            out[cur] = {
                k: r.get(k)
                for k in (
                    "equity",
                    "balance",
                    "available_funds",
                    "margin_balance",
                    "initial_margin",
                    "maintenance_margin",
                    "margin_model",
                    "cross_collateral_enabled",
                    "type",
                )
            }
        out["checked"] = True
    except Exception as exc:
        out["error"] = repr(exc)
    return out


# --------------------------------------------------------------------------
# Real-tape adverse selection (NOT hypothetical)
# --------------------------------------------------------------------------
def _index_at(ts: np.ndarray, close: np.ndarray, target_ms: float,
              tol_ms: float = 20 * 60 * 1000) -> float | None:
    """Index level at a wall-clock timestamp.

    The DVOL chart endpoint returns irregular (roughly 1-second) bars with multi-
    hour gaps, so horizons must be resolved by timestamp, never by bar offset.
    Returns None when the nearest sample is further away than `tol_ms`.
    """
    if ts.size == 0:
        return None
    i = int(np.searchsorted(ts, target_ms))
    cands = [j for j in (i - 1, i) if 0 <= j < ts.size]
    if not cands:
        return None
    j = min(cands, key=lambda k: abs(ts[k] - target_ms))
    if abs(ts[j] - target_ms) > tol_ms:
        return None
    return float(close[j])


def real_tape_markout(tape: dict, index_bars: list[list]) -> dict:
    """If our MM had been the passive counterparty to every real print, what then?

    Uses the real DVOL index path, so this measures actual adverse selection in
    the only order flow this instrument has ever seen. n is tiny (8 prints in one
    session), so this is descriptive, not statistically meaningful.
    """
    ts = np.array([b[0] for b in index_bars], dtype=float)
    close = np.array([b[4] for b in index_bars], dtype=float)
    res = {"horizons_min": [5, 30, 60, 240], "per_instrument": {},
           "index_bars": int(ts.size),
           "index_span_days": float((ts[-1] - ts[0]) / 86400000.0) if ts.size > 1 else 0.0}
    for ins, rec in tape.items():
        trades = rec.get("trades") or []
        if not trades:
            res["per_instrument"][ins] = {"n": 0}
            continue
        rows = []
        for t in trades:
            # aggressor buy -> MM is the seller
            mm_side = "sell" if t["direction"] == "buy" else "buy"
            sgn = -1.0 if mm_side == "sell" else 1.0
            row = {
                "utc": t["utc"],
                "px": t["price"],
                "size": t["amount"],
                "mm_side": mm_side,
                "index_at_trade": _index_at(ts, close, t["ts"]),
            }
            for h in res["horizons_min"]:
                lvl = _index_at(ts, close, t["ts"] + h * 60_000)
                row[f"mk_{h}m_usd"] = (
                    sgn * (lvl - t["price"]) * t["amount"] if lvl is not None else None
                )
            row["mk_final_usd"] = sgn * (float(close[-1]) - t["price"]) * t["amount"]
            rows.append(row)
        agg = {"n": len(rows), "trades": rows}
        for h in res["horizons_min"]:
            v = np.array([r[f"mk_{h}m_usd"] for r in rows if r[f"mk_{h}m_usd"] is not None])
            agg[f"n_mk_{h}m"] = int(v.size)
            agg[f"total_mk_{h}m_usd"] = float(v.sum()) if v.size else None
            agg[f"mean_mk_{h}m_usd"] = float(v.mean()) if v.size else None
        vf = np.array([r["mk_final_usd"] for r in rows])
        agg["total_mk_final_usd"] = float(vf.sum())
        notional = sum(r["px"] * r["size"] for r in rows)
        agg["notional_usd"] = notional
        agg["maker_fees_usd"] = notional * D.MAKER_FEE
        # half-spread credit an MM would have earned taking the other side
        for hs in (0.1, 0.5, 1.0, 4.4):
            credit = sum(r["size"] for r in rows) * hs
            if agg.get("total_mk_60m_usd") is not None:
                agg[f"net_with_half_spread_{hs}pts_at_60m_usd"] = (
                    agg["total_mk_60m_usd"] + credit - agg["maker_fees_usd"]
                )
            agg[f"net_with_half_spread_{hs}pts_final_usd"] = (
                agg["total_mk_final_usd"] + credit - agg["maker_fees_usd"]
            )
        res["per_instrument"][ins] = agg
    return res


# --------------------------------------------------------------------------
# Phase 2
# --------------------------------------------------------------------------
def phase2_models(daily: list[list], hourly: list[list], perp: list[tuple]) -> dict:
    out = {}
    d_close = np.array([b[4] for b in daily], dtype=float)
    h_close = np.array([b[4] for b in hourly], dtype=float)

    # OU on daily DVOL
    fit_d = M.fit_ou(d_close, dt=1.0)
    out["ou_daily"] = fit_d.__dict__ if fit_d else None
    # OU on hourly DVOL
    fit_h = M.fit_ou(h_close, dt=1.0)
    out["ou_hourly"] = fit_h.__dict__ if fit_h else None

    out["dvol_daily_stats"] = {
        "n": int(d_close.size),
        "last": float(d_close[-1]),
        "mean": float(d_close.mean()),
        "std": float(d_close.std(ddof=1)),
        "min": float(d_close.min()),
        "max": float(d_close.max()),
    }

    # walk-forward OU at several horizons (days)
    wf = {}
    for h in (1, 3, 5, 10):
        r, _ = M.walk_forward_ou(d_close, horizon=h, min_train=120, dt=1.0)
        wf[f"ou_daily_h{h}"] = r.to_dict() if r else None
    out["walk_forward"] = wf

    # HAR-RV on BTC perp
    if perp:
        pts = np.array([p[1] for p in perp], dtype=float)
        rv_h = M.realized_vol(pts, bars_per_day=24.0, window_bars=24)
        # daily-sampled RV for HAR
        step = 24
        rv_d = rv_h[::step]
        rv_d = rv_d[np.isfinite(rv_d)]
        out["rv_stats"] = {
            "n_daily": int(rv_d.size),
            "last_rv24_pct": float(rv_h[-1]) if np.isfinite(rv_h[-1]) else None,
            "mean": float(np.nanmean(rv_d)) if rv_d.size else None,
        }
        harwf = {}
        for h in (1, 5):
            r, _ = M.walk_forward_har(rv_d, horizon=h, min_train=60)
            harwf[f"har_h{h}"] = r.to_dict() if r else None
        out["har_walk_forward"] = harwf
        fh = M.fit_har(*(lambda X, ok: (X, np.concatenate([rv_d[1:], [np.nan]])))(
            *M.har_features(rv_d, 1, 5, 22)
        ))
        out["har_full_fit"] = fh.__dict__ if fh else None
        # IV - RV premium
        if rv_d.size and np.isfinite(rv_h[-1]):
            out["iv_rv_premium_pp"] = float(d_close[-1] - rv_h[-1])
    return out


def fair_value_now(daily: list[list], days_to_expiry: float) -> dict:
    """E[DVOL at expiry] from a causal OU fit -- the correct MM anchor."""
    d_close = np.array([b[4] for b in daily], dtype=float)
    fit = M.fit_ou(d_close, dt=1.0)
    if fit is None:
        return {"error": "OU fit failed"}
    spot = float(d_close[-1])
    fv = M.ou_forecast(spot, fit, days_to_expiry)
    sd = M.ou_forecast_sd(fit, days_to_expiry)
    return {
        "spot_index": spot,
        "days_to_expiry": days_to_expiry,
        "ou_theta": fit.theta,
        "ou_half_life_days": fit.half_life,
        "fair_value_expiry": fv,
        "forecast_sd_pts": sd,
        "fv_minus_spot_pts": fv - spot,
    }


# --------------------------------------------------------------------------
# Phase 3
# --------------------------------------------------------------------------
def phase3_capacity(tape: dict, equity_usd: float) -> dict:
    front = tape.get(D.FRONT, {})
    vol = front.get("total_volume_contracts", 0.0) or 0.0
    notional = front.get("total_notional_usd", 0.0) or 0.0
    avg_px = notional / vol if vol else 42.5
    days = 30.3
    grid = []
    for hs in (0.1, 0.5, 1.0, 4.4):
        for cap in (0.25, 0.5, 1.0):
            c = S.flow_capacity_ceiling(
                total_volume_contracts=vol,
                avg_price=avg_px,
                days_listed=days,
                n_trades=front.get("n_trades_lifetime", 0),
                half_spread_pts=hs,
                capture_frac=cap,
                equity_usd=equity_usd,
            )
            grid.append(c.to_dict())
    return {
        "note": "IGNORES adverse selection -- upper bound only. See real_tape_markout.",
        "avg_price": avg_px,
        "total_volume_contracts": vol,
        "days_listed": days,
        "grid": grid,
    }


def phase3_equity_constrained(tape: dict, markout: dict, equity_usd: float,
                              max_leverage: float, fv: dict) -> dict:
    """What this account could actually have captured from the real tape.

    The favourable markout on the real prints is dominated by ~99 contracts of
    one-way buying; a $20 account cannot carry a position that size, so the
    achievable share of that flow is what matters.
    """
    front = tape.get(D.FRONT, {})
    vol = front.get("total_volume_contracts") or 0.0
    notional = front.get("total_notional_usd") or 0.0
    avg_px = notional / vol if vol else 42.5
    max_notional = equity_usd * max_leverage
    max_contracts = max_notional / avg_px if avg_px else 0.0
    mk = markout["per_instrument"].get(D.FRONT, {})
    total_mk = mk.get("total_mk_final_usd") or 0.0
    largest_print = max((t["size"] for t in mk.get("trades") or []), default=0.0)
    capture_frac = min(1.0, max_contracts / vol) if vol else 0.0

    out = {
        "equity_usd": equity_usd,
        "max_leverage_used": max_leverage,
        "max_notional_usd": max_notional,
        "max_contracts": max_contracts,
        "avg_trade_price": avg_px,
        "lifetime_volume_contracts": vol,
        "largest_single_print_contracts": largest_print,
        "capture_frac_of_lifetime_volume": capture_frac,
        "capture_frac_of_largest_print": (max_contracts / largest_print)
        if largest_print
        else None,
        "days_listed": 30.3,
        "min_trade_notional_usd": D.MIN_TRADE_AMOUNT * avg_px,
        "initial_margin_per_min_lot_usd": D.MIN_TRADE_AMOUNT * avg_px / max_leverage,
        "max_min_lots_affordable": max_contracts / D.MIN_TRADE_AMOUNT,
    }
    for hs in (0.1, 0.5, 1.0):
        credit = max_contracts * hs
        scaled_mk = total_mk * capture_frac
        fees = max_contracts * avg_px * D.MAKER_FEE
        net = scaled_mk + credit - fees
        out[f"net_30d_usd_half_spread_{hs}pts"] = net
        out[f"net_per_day_usd_half_spread_{hs}pts"] = net / 30.3
        out[f"pct_equity_per_day_half_spread_{hs}pts"] = net / 30.3 / equity_usd * 100.0

    # risk side: one lot held to expiry carries the full OU forecast sd
    sd = fv.get("forecast_sd_pts")
    if sd:
        out["settlement_sd_pts"] = sd
        out["risk_usd_1sd_on_min_lot"] = sd * D.MIN_TRADE_AMOUNT
        out["reward_per_min_lot_fill_0.5pt_usd"] = 0.5 * D.MIN_TRADE_AMOUNT
        out["reward_to_risk_ratio"] = (0.5 * D.MIN_TRADE_AMOUNT) / (sd * D.MIN_TRADE_AMOUNT)
        out["risk_usd_1sd_at_max_size"] = sd * max_contracts
        out["max_size_risk_pct_of_equity"] = sd * max_contracts / equity_usd * 100.0
    return out


def phase3_sim(bars: list[list], fv: dict, equity_usd: float) -> dict:
    """Hypothetical MM sim on the gap-free hourly DVOL index path."""
    ts = np.array([b[0] for b in bars], dtype=float)
    close = np.array([b[4] for b in bars], dtype=float)
    hours = (ts - ts[0]) / 3600000.0

    # causal forecast anchor: expanding-window OU on the hourly path,
    # forecasting the level at the end of the window (settlement proxy)
    fc = np.full(close.size, np.nan)
    min_train = 200
    fit = None
    for t in range(min_train, close.size):
        if (t - min_train) % 120 == 0:
            fit = M.fit_ou(close[: t + 1], dt=1.0)
        if fit is None:
            continue
        h_left = max(1.0, (close.size - 1 - t))
        fc[t] = M.ou_forecast(close[t], fit, h_left)

    # holdout split
    n = close.size
    splits = {
        "train": (0, int(n * 0.5)),
        "validate": (int(n * 0.5), int(n * 0.75)),
        "holdout": (int(n * 0.75), n),
    }

    arms = []
    scenarios = [
        ("real_flow_8_per_day", 8.0),
        ("optimistic_50_per_day", 50.0),
        ("fantasy_500_per_day", 500.0),
    ]
    widths = [(0.5, "tight_0.5pt"), (1.0, "mid_1.0pt")]

    for split_name, (a, b) in splits.items():
        seg_close, seg_hours, seg_fc = close[a:b], hours[a:b], fc[a:b]
        if seg_close.size < 60:
            continue
        for scen_name, rate in scenarios:
            for hw, wname in widths:
                # multi-seed to avoid a single lucky Poisson draw
                nets, fills_l, mk1_l, mk24_l, maxinv_l, tib_l = [], [], [], [], [], []
                for seed in range(12):
                    cfg = S.SimConfig(
                        name=f"{split_name}/{scen_name}/{wname}",
                        half_width_pts=hw,
                        quote_size=D.MIN_TRADE_AMOUNT,
                        arrivals_per_day=rate,
                        max_abs_inventory=1.0,
                        inv_skew_pts_per_unit=0.5,
                        queue_participation=0.5,
                        require_inside_touch=True,
                        seed=seed,
                    )
                    r = S.simulate_mm(
                        seg_close,
                        seg_hours,
                        cfg,
                        forecast_path=seg_fc,
                        resting_bid=35.2,
                        resting_ask=44.0,
                        settle_value=float(seg_close[-1]),
                    )
                    nets.append(r.net_pnl_usd)
                    fills_l.append(r.n_fills)
                    mk1_l.append(r.markout_1h_usd)
                    mk24_l.append(r.markout_24h_usd)
                    maxinv_l.append(r.max_abs_inventory)
                    tib_l.append(r.time_in_band)
                arms.append(
                    {
                        "split": split_name,
                        "scenario": scen_name,
                        "width": wname,
                        "arrivals_per_day": rate,
                        "half_width_pts": hw,
                        "n_seeds": 12,
                        "mean_net_usd": float(np.mean(nets)),
                        "median_net_usd": float(np.median(nets)),
                        "std_net_usd": float(np.std(nets)),
                        "worst_net_usd": float(np.min(nets)),
                        "best_net_usd": float(np.max(nets)),
                        "frac_seeds_positive": float(np.mean(np.array(nets) > 0)),
                        "mean_fills": float(np.mean(fills_l)),
                        "mean_markout_1h_usd": float(np.mean(mk1_l)),
                        "mean_markout_24h_usd": float(np.mean(mk24_l)),
                        "mean_max_abs_inventory": float(np.mean(maxinv_l)),
                        "mean_time_in_band": float(np.mean(tib_l)),
                        "mean_net_pct_equity": float(np.mean(nets)) / equity_usd * 100.0,
                        "hypothetical": True,
                    }
                )
    return {
        "note": "HYPOTHETICAL: synthetic Poisson flow on a synthesised book. "
        "No DVOL instrument book/trade history exists to replay.",
        "fair_value_now": fv,
        "baseline_do_nothing_usd": 0.0,
        "arms": arms,
    }


def phase3_options_fallback() -> dict:
    """Index-only fallback: can we replicate DVOL exposure with options?"""
    try:
        idx = D._get("get_index_price", {"index_name": "btc_usd"})
        px = float((idx.get("result") or {}).get("index_price", 0.0))
    except Exception:
        px = 0.0
    if px <= 0:
        px = 110000.0

    # find the nearest ATM straddle actually quoted, to use a real premium
    prem_btc = None
    detail = {}
    try:
        res = D._get("get_instruments", {"currency": "BTC", "kind": "option", "expired": "false"})
        opts = res.get("result") or []
        now_ms = time.time() * 1000
        cand = [
            o
            for o in opts
            if 3 * 86400000 < (o["expiration_timestamp"] - now_ms) < 45 * 86400000
        ]
        if cand:
            exp = min({o["expiration_timestamp"] for o in cand})
            same = [o for o in cand if o["expiration_timestamp"] == exp]
            strikes = sorted({o["strike"] for o in same})
            k = min(strikes, key=lambda s: abs(s - px))
            legs = [o for o in same if o["strike"] == k]
            tot = 0.0
            for o in legs:
                bk = D.order_book(o["instrument_name"], depth=1)
                bb, ba = bk.get("best_bid_price"), bk.get("best_ask_price")
                mid = (
                    (bb + ba) / 2.0
                    if bb and ba
                    else (bk.get("mark_price") or 0.0)
                )
                tot += float(mid or 0.0)
                detail[o["instrument_name"]] = {
                    "best_bid": bb,
                    "best_ask": ba,
                    "mark": bk.get("mark_price"),
                    "mark_iv": bk.get("mark_iv"),
                }
            prem_btc = tot
            detail["strike"] = k
            detail["expiry_utc"] = datetime.fromtimestamp(exp / 1000, timezone.utc).isoformat()
            detail["days_to_expiry"] = (exp - now_ms) / 86400000.0
    except Exception as exc:
        detail["error"] = repr(exc)

    if not prem_btc or prem_btc <= 0:
        prem_btc = 0.045  # ~4.5% of spot for a near-dated ATM straddle

    # ATM straddle vega ~ 2 * 0.4 * S * sqrt(T) per 1.0 vol (per 1 vol pp => /100)
    T = max(detail.get("days_to_expiry", 21.0), 1.0) / 365.0
    vega_pp = 2.0 * 0.4 * px * math.sqrt(T) / 100.0

    out = {"underlying_px": px, "straddle_detail": detail, "vega_per_vol_pp_usd": vega_pp}
    for nh in (0, 6, 24):
        c = S.straddle_fee_reality(
            underlying_px=px,
            straddle_premium_btc=prem_btc,
            n_hedges=nh,
            vega_per_vol_pp_usd=vega_pp,
        )
        out[f"hedges_{nh}"] = c.to_dict()
    return out


# --------------------------------------------------------------------------
def make_plots(summary: dict, daily: list[list], minute_bars: list[list]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []

    # 1) DVOL history + fair value + real prints + book
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    d_ts = [datetime.fromtimestamp(b[0] / 1000, timezone.utc) for b in daily]
    d_cl = [b[4] for b in daily]
    ax = axes[0]
    ax.plot(d_ts, d_cl, lw=1.1, color="#1f77b4", label="DVOL index (daily close)")
    ou = summary["phase2"].get("ou_daily") or {}
    if ou.get("theta"):
        ax.axhline(ou["theta"], color="#d62728", ls="--", lw=1,
                   label=f"OU theta={ou['theta']:.1f} (HL={ou['half_life']:.1f}d)")
    ax.set_title("BTC DVOL index -- 1y daily (tradable future exists but barely trades)")
    ax.set_ylabel("DVOL")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    # gap-free hourly series limited to the last few days; the 1-second series
    # has multi-hour holes that would render as straight-line artefacts
    cutoff = (time.time() - 5 * 86400) * 1000
    recent = [b for b in minute_bars if b[0] >= cutoff]
    m_ts = [datetime.fromtimestamp(b[0] / 1000, timezone.utc) for b in recent]
    m_cl = [b[4] for b in recent]
    ax.plot(m_ts, m_cl, lw=1.0, color="#1f77b4", label="DVOL index (hourly)")
    bk = summary["phase1"]["book"].get(D.FRONT, {})
    tape = summary["phase1"]["tape"].get(D.FRONT, {})
    if bk.get("spread_pts_median"):
        bid = bk["mid_median"] - bk["spread_pts_median"] / 2
        ask = bk["mid_median"] + bk["spread_pts_median"] / 2
        ax.axhline(bid, color="#2ca02c", ls="-", lw=1.2, label=f"resting bid {bid:.1f}")
        ax.axhline(ask, color="#d62728", ls="-", lw=1.2, label=f"resting ask {ask:.1f}")
        ax.axhspan(bid, ask, color="grey", alpha=0.12,
                   label=f"book spread {bk['spread_pct_of_mid_median']:.0f}% of mid")
    for t in tape.get("trades", []):
        dt = datetime.fromisoformat(t["utc"])
        ax.plot(dt, t["price"], "o", ms=4 + min(8, t["amount"] / 8),
                color="#ff7f0e", mec="k", mew=0.4, zorder=5)
    ax.plot([], [], "o", color="#ff7f0e", mec="k", label="real prints (8 lifetime)")
    ax.set_title(f"{D.FRONT}: frozen book vs index, and every trade it has ever had")
    ax.set_ylabel("DVOL / price")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    p = OUT / "dvol_mm_market_reality.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(str(p))

    # 2) sim results + capacity + markout + equity-constrained reality
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    arms = [a for a in summary["phase3"]["sim"]["arms"] if a["split"] == "holdout"]
    ax = axes[0]
    if arms:
        labels = [f"{a['scenario'][:14]}\n{a['width']}" for a in arms]
        vals = [a["mean_net_usd"] for a in arms]
        cols = ["#2ca02c" if v > 0 else "#d62728" for v in vals]
        ax.bar(range(len(vals)), vals, color=cols)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
        ax.axhline(0, color="k", lw=1, label="do-nothing baseline")
        ax.set_title("HYPOTHETICAL sim net USD (holdout)")
        ax.set_ylabel("net USD")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    grid = summary["phase3"]["capacity"]["grid"]
    hss = sorted({g["half_spread_pts"] for g in grid})
    for cap in sorted({g["capture_frac"] for g in grid}):
        ys = [
            next(g["net_usd_per_day"] for g in grid
                 if g["half_spread_pts"] == hs and g["capture_frac"] == cap)
            for hs in hss
        ]
        ax.plot(hss, ys, "o-", label=f"capture {cap:.0%}")
    ax.set_xlabel("half-spread (DVOL pts)")
    ax.set_ylabel("net USD / day")
    ax.set_title("Flow ceiling (no adverse selection)\nREAL volume = $4.4k/30d")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    mk = summary["phase3"]["real_tape_markout"]["per_instrument"].get(D.FRONT, {})
    hs_keys = [0.1, 0.5, 1.0, 4.4]
    ys = [mk.get(f"net_with_half_spread_{h}pts_at_60m_usd", 0.0) for h in hs_keys]
    ys2 = [mk.get(f"net_with_half_spread_{h}pts_final_usd", 0.0) for h in hs_keys]
    x = np.arange(len(hs_keys))
    ax.bar(x - 0.2, ys, 0.4, label="markout +60m", color="#1f77b4")
    ax.bar(x + 0.2, ys2, 0.4, label="markout final", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}pt" for h in hs_keys])
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("half-spread earned")
    ax.set_ylabel("net USD")
    ax.set_title("REAL tape, UNCONSTRAINED size\n(needs 99+ contracts = $4.2k notional)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[3]
    ec = summary["phase3"]["equity_constrained"]
    hs_l = [0.1, 0.5, 1.0]
    net30 = [ec[f"net_30d_usd_half_spread_{h}pts"] for h in hs_l]
    x = np.arange(len(hs_l))
    ax.bar(x, net30, 0.5, color="#2ca02c", label="net per 30d (achievable)")
    risk = ec.get("risk_usd_1sd_at_max_size")
    if risk:
        ax.axhline(-risk, color="#d62728", ls="--", lw=1.5,
                   label=f"-1sd settle risk at max size (${risk:.1f} = "
                         f"{ec['max_size_risk_pct_of_equity']:.0f}% of equity)")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}pt" for h in hs_l])
    ax.set_xlabel("half-spread earned")
    ax.set_ylabel("USD")
    ax.set_title(f"EQUITY-CONSTRAINED (${ec['equity_usd']:.2f}, {ec['max_leverage_used']:.0f}x)\n"
                 f"max {ec['max_contracts']:.2f} contracts = "
                 f"{ec['capture_frac_of_lifetime_volume']:.1%} of all flow")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = OUT / "dvol_mm_sim_summary.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(str(p))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(OUT / "dvol_mm_book_samples.jsonl"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    summary: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "no_orders_placed": True}

    print("[phase1] instruments...", flush=True)
    p1 = {"instruments": phase1_instruments()}
    print("[phase1] book samples...", flush=True)
    p1["book"] = phase1_book(Path(args.samples))
    print("[phase1] tape...", flush=True)
    p1["tape"] = phase1_tape()
    print("[phase1] clickhouse...", flush=True)
    p1["clickhouse"] = phase1_ch_history()
    print("[phase1] margin (read-only)...", flush=True)
    p1["account"] = phase1_margin()
    summary["phase1"] = p1

    print("[data] pulling DVOL/RV history...", flush=True)
    daily = D.dvol_index_ohlc(days=400, resolution="1D")
    fine = D.dvol_index_ohlc(days=4, resolution="1")  # ~1-second bars, gappy
    hourly = D.dvol_index_ohlc(days=30, resolution="60")
    perp = D.btc_perp_closes(days=400, resolution="60")

    # merged series for timestamp-based markout: hourly gives gap-free coverage,
    # the fine series adds resolution around the only session that ever traded
    merged = {int(b[0]): b for b in hourly}
    merged.update({int(b[0]): b for b in fine})
    markout_bars = [merged[k] for k in sorted(merged)]

    summary["data_coverage"] = {
        "dvol_daily_bars": len(daily),
        "dvol_fine_bars_1s": len(fine),
        "dvol_hourly_bars": len(hourly),
        "dvol_markout_bars_merged": len(markout_bars),
        "btc_perp_hourly_bars": len(perp),
        "note": "resolution='1' returns ~1-second bars with multi-hour gaps; "
        "markout horizons are resolved by timestamp, not bar offset",
    }

    print("[phase2] models...", flush=True)
    summary["phase2"] = phase2_models(daily, hourly, perp)

    front_meta = next(
        (i for i in p1["instruments"]["instruments"] if i["instrument_name"] == D.FRONT), None
    )
    dte = front_meta["days_to_expiry"] if front_meta else 5.0
    fv = fair_value_now(daily, dte)
    summary["phase2"]["fair_value_front"] = fv

    equity_usd = 20.51
    acct = p1.get("account", {})
    if isinstance(acct.get("USDC"), dict) and acct["USDC"].get("equity"):
        equity_usd = float(acct["USDC"]["equity"])
    summary["equity_usd_used"] = equity_usd

    print("[phase3] capacity + real-tape markout + sim...", flush=True)
    max_lev = float(front_meta.get("max_non_default_leverage") or 5) if front_meta else 5.0
    mko = real_tape_markout(p1["tape"], markout_bars)
    p3 = {
        "capacity": phase3_capacity(p1["tape"], equity_usd),
        "real_tape_markout": mko,
        "equity_constrained": phase3_equity_constrained(
            p1["tape"], mko, equity_usd, max_lev, fv
        ),
        # the hourly series is gap-free, so the hypothetical sim runs on it
        "sim": phase3_sim(hourly, fv, equity_usd),
        "options_fallback": phase3_options_fallback(),
    }
    summary["phase3"] = p3

    if not args.no_plots:
        print("[plots]...", flush=True)
        try:
            summary["plots"] = make_plots(summary, daily, hourly)
        except Exception as exc:
            summary["plots_error"] = repr(exc)

    p = OUT / "dvol_mm_summary.json"
    p.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[done] {p}")


if __name__ == "__main__":
    main()
