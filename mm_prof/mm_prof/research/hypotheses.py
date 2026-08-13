"""Hypothesis evaluators H1–H11 + H1B (NumPy/Numba; Polars I/O only)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from mm_prof.research.forward import (
    DEFAULT_ROUNDTRIP_BPS,
    event_grid,
    forward_return,
    horizon_us,
    mid_at_or_after,
    mid_before,
    realized_vol,
    signed_reversion,
    window_aggressor_imbalance,
    window_range_frac,
)
from mm_prof.research.load import (
    ResearchData,
    filter_bar_delta,
    list_bar_specs,
    load_stack_events,
)
from mm_prof.research.stats import (
    EvalResult,
    bucket_conditional,
    decide_status,
    information_coefficient,
    mean_edge_vs_baseline,
    quantile_buckets,
    summarize,
    walk_forward_mask,
)

US_DAY = 86_400_000_000
GRID_5M = 5 * 60 * 1_000_000
GRID_1M = 60 * 1_000_000


def _as_str_arr(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(str)


def _wf(
    data: ResearchData,
    event_ts: np.ndarray,
    *,
    n_train_days: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train/held-out split pinned to ResearchData absolute T_hold when set."""
    return walk_forward_mask(
        event_ts,
        n_train_days=n_train_days,
        holdout_cut_us=data.holdout_cut_us,
        holdout_calendar_days=data.holdout_calendar_days,
    )


def _prior_session_at(sessions: dict[str, np.ndarray], t0: np.ndarray) -> dict[str, np.ndarray]:
    """For each t0, index of most recent closed session (session_end <= t0)."""
    ends = sessions["session_end"].astype(np.int64)
    order = np.argsort(ends, kind="mergesort")
    ends_s = ends[order]
    t0 = np.asarray(t0, dtype=np.int64)
    # rightmost end <= t0 → searchsorted side right - 1
    pos = np.searchsorted(ends_s, t0, side="right") - 1
    idx = np.full(t0.shape, -1, dtype=np.int64)
    ok = pos >= 0
    idx[ok] = order[pos[ok]]
    return {
        "idx": idx,
        "ok": ok & (idx >= 0),
    }


def _current_session_at(sessions: dict[str, np.ndarray], t0: np.ndarray) -> dict[str, np.ndarray]:
    starts = sessions["session_start"].astype(np.int64)
    ends = sessions["session_end"].astype(np.int64)
    t0 = np.asarray(t0, dtype=np.int64)
    idx = np.full(t0.shape, -1, dtype=np.int64)
    # Prefer Asia/London/CME/NY uniqueness: take first matching session containing t0
    for i in range(starts.shape[0]):
        m = (t0 >= starts[i]) & (t0 < ends[i]) & (idx < 0)
        idx[m] = i
    return {"idx": idx, "ok": idx >= 0}


def _dist_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in d.items()}


def eval_h1(data: ResearchData) -> EvalResult:
    ts, px, qty, side = data.trade_ts, data.trade_px, data.trade_qty, data.trade_side
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    prior = _prior_session_at(data.sessions, t0)
    mid = mid_before(ts, px, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    vah = data.sessions["vah"][idx]
    val = data.sessions["val"][idx]
    width = vah - val
    ok &= width > 0
    z = np.full(t0.shape, np.nan)
    z[ok] = (mid[ok] - val[ok]) / width[ok]
    buckets = np.full(t0.shape[0], "na", dtype=object)
    buckets[ok & (z < 0)] = "below_val"
    buckets[ok & (z >= 0) & (z < 0.25)] = "lower_va"
    buckets[ok & (z >= 0.25) & (z <= 0.75)] = "mid_va"
    buckets[ok & (z > 0.75) & (z <= 1.0)] = "upper_va"
    buckets[ok & (z > 1.0)] = "above_vah"

    horizons = ["5m", "15m", "1h"]
    metrics: dict[str, Any] = {"horizons": {}}
    best_effect = 0.0
    best_h = "5m"
    best_oos: bool | None = None
    in_ok = False

    for h in horizons:
        hus = horizon_us(h)
        imb = window_aggressor_imbalance(ts, qty, side, t0, hus)
        r = forward_return(ts, px, t0, hus)
        cond_imb = bucket_conditional(
            buckets,
            imb,
            ["below_val", "lower_va", "mid_va", "upper_va", "above_vah"],
        )
        cond_r = bucket_conditional(
            buckets,
            r,
            ["below_val", "lower_va", "mid_va", "upper_va", "above_vah"],
        )
        below = imb[buckets == "below_val"]
        above = imb[buckets == "above_vah"]
        # Claim: opposite-signed aggressor imbalance
        mb, ma = summarize(below).mean, summarize(above).mean
        opposite = np.isfinite(mb) and np.isfinite(ma) and (mb * ma < 0)
        # MM lean toward VA center: below_val → lean long (fade sell pressure?), use signed return to center
        lean_sign = np.where(z < 0.5, 1.0, -1.0)  # below mid-VA expect bounce up
        edge = signed_reversion(r, -lean_sign)  # positive if moves toward VA center
        # Naive baseline: always lean flat / zero edge vs random ±1
        rng = np.random.default_rng(0)
        naive = signed_reversion(r, rng.choice(np.array([-1.0, 1.0]), size=r.shape))
        train, test, wf = _wf(data, t0[ok])
        # Map masks onto full arrays carefully
        full_train = np.zeros_like(ok)
        full_test = np.zeros_like(ok)
        ok_idx = np.flatnonzero(ok)
        if ok_idx.size:
            full_train[ok_idx] = train
            full_test[ok_idx] = test
        cmp_is = mean_edge_vs_baseline(edge[full_train], naive[full_train])
        cmp_oos = mean_edge_vs_baseline(edge[full_test], naive[full_test])
        effect = float(cmp_is["lift_net_mean"]) if np.isfinite(cmp_is["lift_net_mean"]) else 0.0
        oos_pos = bool(
            np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0
        )
        metrics["horizons"][h] = {
            "imbalance_by_bucket": _dist_dict(cond_imb),
            "return_by_bucket": _dist_dict(cond_r),
            "below_vs_above_imbalance_means": [mb, ma],
            "opposite_signed": opposite,
            "in_sample": cmp_is,
            "oos": cmp_oos,
            "walk_forward": wf,
            "ic_z_vs_imb": information_coefficient(z[ok], imb[ok]),
        }
        if opposite and effect > best_effect:
            best_effect = effect
            best_h = h
            best_oos = oos_pos
            in_ok = True

    # Also require opposite-signed on best horizon
    status, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int(ok.sum()),
        min_n=50,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "H1",
        status,
        why if not in_ok else f"VA location imbalance/reversion; {why}",
        best_effect,
        best_h,
        "low (session join + 5m grid)",
        metrics,
        best_oos,
    )


def eval_h2(data: ResearchData) -> EvalResult:
    ts, px, qty = data.trade_ts, data.trade_px, data.trade_qty
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    prior = _prior_session_at(data.sessions, t0)
    mid = mid_before(ts, px, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    poc = data.sessions["poc"][idx]
    d = np.full(t0.shape, np.nan)
    d[ok] = (mid[ok] - poc[ok]) / poc[ok]
    # participation: 15m volume / median session volume rate
    look_us = horizon_us("15m")
    left = np.searchsorted(ts, t0 - look_us, side="left")
    right = np.searchsorted(ts, t0, side="left")
    vol15 = np.array([qty[left[i] : right[i]].sum() for i in range(t0.shape[0])], dtype=np.float64)
    sess_vol = data.sessions["total_volume"][idx]
    sess_dur = (data.sessions["session_end"][idx] - data.sessions["session_start"][idx]).astype(np.float64)
    rate = sess_vol / np.maximum(sess_dur, 1.0) * look_us
    part = vol15 / np.maximum(rate, 1e-12)
    # terciles on ok sample
    part_ok = part[ok]
    q1, q2 = np.quantile(part_ok, [1 / 3, 2 / 3]) if part_ok.size else (np.nan, np.nan)
    low = ok & (part <= q1)
    high = ok & (part >= q2)
    large = ok & (np.abs(d) >= np.nanquantile(np.abs(d[ok]), 0.66))

    metrics: dict[str, Any] = {"horizons": {}}
    best_effect = 0.0
    best_h = "15m"
    best_oos: bool | None = None
    in_ok = False
    for h in ["15m", "1h"]:
        hus = horizon_us(h)
        r = forward_return(ts, px, t0, hus)
        rev = signed_reversion(r, d)  # toward POC
        # control: reversion to session vwap of prior
        vwap = data.sessions["vwap"][idx]
        d_vwap = (mid - vwap) / vwap
        rev_vwap = signed_reversion(r, d_vwap)
        low_large = rev[low & large]
        high_large = rev[high & large]
        premium = summarize(low_large).mean - summarize(high_large).mean
        train, test, wf = _wf(data, t0[ok])
        ok_idx = np.flatnonzero(ok)
        mask_ll = low & large
        # Compare low-part edge vs vwap control on same events
        cmp_is = mean_edge_vs_baseline(rev[mask_ll], rev_vwap[mask_ll])
        # OOS on test days within mask_ll
        full_test = np.zeros_like(ok)
        if ok_idx.size:
            full_test[ok_idx[test]] = True
        cmp_oos = mean_edge_vs_baseline(rev[mask_ll & full_test], rev_vwap[mask_ll & full_test])
        effect = float(premium) if np.isfinite(premium) else 0.0
        oos_pos = bool(np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0)
        metrics["horizons"][h] = {
            "low_part_large_d": summarize(low_large).to_dict(),
            "high_part_large_d": summarize(high_large).to_dict(),
            "low_minus_high_premium": premium,
            "vs_vwap_control_is": cmp_is,
            "vs_vwap_control_oos": cmp_oos,
            "walk_forward": wf,
            "abs_d_quantiles": summarize(np.abs(d[ok])).to_dict(),
        }
        claim = np.isfinite(premium) and premium > 0 and cmp_is["lift_net_mean"] > 0
        if np.isfinite(premium) and abs(premium) >= abs(best_effect):
            best_effect = float(premium)
            best_h = h
            best_oos = oos_pos
        if claim:
            in_ok = True
            best_effect = float(premium)
            best_h = h
            best_oos = oos_pos

    status, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int((low & large).sum()),
        min_n=20,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H2", status, why, best_effect, best_h, "low (session + participation)", metrics, best_oos)


def eval_h3(data: ResearchData) -> EvalResult:
    ts, px = data.trade_ts, data.trade_px
    # Build per-profile HVN/LVN thresholds
    profiles = data.profiles
    pids = _as_str_arr(profiles["profile_id"])
    uniq = np.unique(pids)
    # Map profile_id -> (prices, volumes, med, q20, q80)
    store: dict[str, tuple[np.ndarray, np.ndarray, float, float, float]] = {}
    for pid in uniq:
        m = pids == pid
        vol = profiles["volume"][m]
        pr = profiles["price"][m]
        med = float(np.median(vol)) if vol.size else np.nan
        if not np.isfinite(med) or med <= 0:
            continue
        vn = vol / med
        store[str(pid)] = (pr, vol, med, float(np.quantile(vn, 0.2)), float(np.quantile(vn, 0.8)))

    # Align sessions to profile_id == session_id
    sess = data.sessions
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    prior = _prior_session_at(sess, t0)
    mid = mid_before(ts, px, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    labels = np.full(t0.shape[0], "mid", dtype=object)
    va_width = (sess["vah"][idx] - sess["val"][idx]) / np.maximum(sess["poc"][idx], 1e-9)
    vwap_std = sess["vwap_std"][idx]

    for i in np.flatnonzero(ok):
        pid = str(sess["session_id"][idx[i]])
        if pid not in store:
            continue
        pr, vol, med, q20, q80 = store[pid]
        j = int(np.argmin(np.abs(pr - mid[i])))
        vn = vol[j] / med
        if vn >= q80:
            labels[i] = "HVN"
        elif vn <= q20:
            labels[i] = "LVN"

    metrics: dict[str, Any] = {"horizons": {}}
    best_effect = 0.0
    best_h = "5m"
    best_oos: bool | None = None
    in_ok = False
    for h in ["1m", "5m", "15m"]:
        hus = horizon_us(h)
        rng = window_range_frac(ts, px, t0, hus)
        abs_r = np.abs(forward_return(ts, px, t0, hus))
        cond = bucket_conditional(labels, rng, ["HVN", "mid", "LVN"])
        hvn = rng[labels == "HVN"]
        lvn = rng[labels == "LVN"]
        lift = summarize(lvn).mean - summarize(hvn).mean
        # control: high vwap_std / high VA width should also widen range
        high_vol_reg = ok & (vwap_std >= np.nanmedian(vwap_std[ok]))
        base_lift = summarize(rng[high_vol_reg]).mean - summarize(rng[ok & ~high_vol_reg]).mean
        train, test, wf = _wf(data, t0[ok])
        ok_idx = np.flatnonzero(ok)
        full_test = np.zeros_like(ok)
        if ok_idx.size:
            full_test[ok_idx[test]] = True
        oos_lift = summarize(rng[(labels == "LVN") & full_test]).mean - summarize(
            rng[(labels == "HVN") & full_test]
        ).mean
        metrics["horizons"][h] = {
            "range_by_node": _dist_dict(cond),
            "abs_return_by_node": _dist_dict(bucket_conditional(labels, abs_r, ["HVN", "mid", "LVN"])),
            "lvn_minus_hvn": lift,
            "vol_regime_baseline_lift": base_lift,
            "oos_lvn_minus_hvn": oos_lift,
            "walk_forward": wf,
        }
        claim = np.isfinite(lift) and lift > 0 and (not np.isfinite(base_lift) or lift > 0.5 * abs(base_lift))
        if np.isfinite(lift) and abs(lift) >= abs(best_effect):
            best_effect = float(lift)
            best_h = h
            best_oos = bool(np.isfinite(oos_lift) and oos_lift > 0)
        if claim:
            in_ok = True
            best_effect = float(lift)
            best_h = h
            best_oos = bool(np.isfinite(oos_lift) and oos_lift > 0)

    status, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int(((labels == "HVN") | (labels == "LVN")).sum()),
        min_n=40,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H3", status, why, best_effect, best_h, "medium (histogram nearest-bin)", metrics, best_oos)


def eval_h4(data: ResearchData) -> EvalResult:
    ts, px = data.trade_ts, data.trade_px
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    cur = _current_session_at(data.sessions, t0)
    mid = mid_before(ts, px, t0)
    idx = cur["idx"]
    ok = cur["ok"] & np.isfinite(mid)
    vwap = data.sessions["vwap"][idx]
    vstd = data.sessions["vwap_std"][idx]
    ok &= vstd > 0
    z = np.full(t0.shape, np.nan)
    z[ok] = (mid[ok] - vwap[ok]) / vstd[ok]
    # rolling mean/std control over same session duration so far is expensive;
    # use trailing 1h mean/std of mid samples on 1m grid as control.
    look = horizon_us("1h")
    # Precompute 1m mids
    grid1 = event_grid(int(ts[0]), int(ts[-1]), GRID_1M)
    mids1 = mid_at_or_after(ts, px, grid1)
    z_roll = np.full(t0.shape, np.nan)
    for i in np.flatnonzero(ok):
        lo = t0[i] - look
        m = (grid1 >= lo) & (grid1 < t0[i]) & np.isfinite(mids1)
        sample = mids1[m]
        if sample.size < 10:
            continue
        mu, sg = float(sample.mean()), float(sample.std())
        if sg <= 1e-12:
            continue
        z_roll[i] = (mid[i] - mu) / sg

    metrics: dict[str, Any] = {"horizons": {}}
    best_effect = 0.0
    best_h = "15m"
    best_oos: bool | None = None
    in_ok = False
    for h in ["5m", "15m", "1h"]:
        hus = horizon_us(h)
        r = forward_return(ts, px, t0, hus)
        rev = signed_reversion(r, z)
        rev_roll = signed_reversion(r, z_roll)
        ic_v = information_coefficient(z[ok], -np.sign(z[ok]) * r[ok])
        ic_r = information_coefficient(z_roll[ok], -np.sign(z_roll[ok]) * r[ok])
        buckets = quantile_buckets(z, 5)
        cond = {}
        for b in range(5):
            cond[f"q{b}"] = summarize(rev[buckets == b]).to_dict()
        train, test, wf = _wf(data, t0[ok])
        ok_idx = np.flatnonzero(ok)
        full_train = np.zeros_like(ok)
        full_test = np.zeros_like(ok)
        if ok_idx.size:
            full_train[ok_idx] = train
            full_test[ok_idx] = test
        # Restrict to |z| large
        strong = ok & (np.abs(z) >= 1.0)
        cmp_is = mean_edge_vs_baseline(rev[strong & full_train], rev_roll[strong & full_train])
        cmp_oos = mean_edge_vs_baseline(rev[strong & full_test], rev_roll[strong & full_test])
        incr = (ic_v - ic_r) if np.isfinite(ic_v) and np.isfinite(ic_r) else float("nan")
        metrics["horizons"][h] = {
            "rev_by_z_quantile": cond,
            "ic_vwap": ic_v,
            "ic_roll": ic_r,
            "incremental_ic": incr,
            "in_sample": cmp_is,
            "oos": cmp_oos,
            "walk_forward": wf,
            "rev_dist": summarize(rev[strong]).to_dict(),
        }
        claim = (
            np.isfinite(incr)
            and incr > 0
            and np.isfinite(cmp_is["edge_net_mean"])
            and cmp_is["edge_net_mean"] > 0
        )
        if claim:
            in_ok = True
            best_effect = float(cmp_is["lift_net_mean"]) if np.isfinite(cmp_is["lift_net_mean"]) else float(incr)
            best_h = h
            best_oos = bool(np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0)

    status, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int((ok & (np.abs(z) >= 1.0)).sum()),
        min_n=40,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H4", status, why, best_effect, best_h, "low (session VWAP z)", metrics, best_oos)


def eval_h5(data: ResearchData) -> EvalResult:
    zones = data.zones
    ts = data.trade_ts
    create = zones["create_ts"].astype(np.int64)
    fill = zones["fill_ts"].astype(np.int64)
    status = _as_str_arr(zones["fill_status"])
    ztype = _as_str_arr(zones["zone_type"])
    types = ["npoc", "gap", "tail"]
    horizons = {
        "1h": horizon_us("1h"),
        "4h": horizon_us("4h"),
        "1d": US_DAY,
        "5d": 5 * US_DAY,
    }
    metrics: dict[str, Any] = {"by_type": {}}
    rates = []
    for zt in types:
        m = ztype == zt
        row: dict[str, Any] = {"n": int(m.sum())}
        for name, hus in horizons.items():
            filled = np.zeros(m.sum(), dtype=bool)
            ttf = np.full(m.sum(), np.nan)
            ii = 0
            for i in np.flatnonzero(m):
                c = create[i]
                f = fill[i]
                st = status[i]
                if f >= 0 and f <= c + hus and st in ("partial", "full"):
                    filled[ii] = True
                    ttf[ii] = (f - c) / 1e6
                elif f >= 0 and f <= c + hus:
                    filled[ii] = True
                    ttf[ii] = (f - c) / 1e6
                ii += 1
            row[name] = {
                "fill_any_rate": float(filled.mean()) if filled.size else float("nan"),
                "time_to_fill_sec": summarize(ttf).to_dict(),
            }
            rates.append(row[name]["fill_any_rate"])
        # full fill rate overall
        full = status[m] == "full"
        row["full_rate"] = float(full.mean()) if full.size else float("nan")
        row["fill_fraction"] = summarize(zones["fill_fraction"][m]).to_dict()
        metrics["by_type"][zt] = row

    # Placebo: random price levels matched to zone mid distance — approximate with
    # shuffle of create→fill delays within type-agnostic pool.
    finite_rates = [r for r in rates if np.isfinite(r)]
    distinct = False
    if len(finite_rates) >= 2:
        distinct = (max(finite_rates) - min(finite_rates)) > 0.15
    # Compare to overall mean as "pool-all" heuristic
    overall = float(np.nanmean(finite_rates)) if finite_rates else float("nan")
    metrics["overall_mean_fill_rate"] = overall
    metrics["type_spread"] = float(max(finite_rates) - min(finite_rates)) if finite_rates else float("nan")

    # Walk-forward: early vs late creates
    train, test, wf = _wf(data, create)
    metrics["walk_forward"] = wf
    early_rates = {}
    late_rates = {}
    for zt in types:
        m = ztype == zt
        for split_name, mask in (("early", train), ("late", test)):
            mm = m & mask
            if mm.sum() == 0:
                rate = float("nan")
            else:
                rate = float(((status[mm] == "full") | (status[mm] == "partial")).mean())
            (early_rates if split_name == "early" else late_rates)[zt] = rate
    metrics["oos_fullish_rates"] = {"train": early_rates, "test": late_rates}

    in_ok = distinct and np.isfinite(overall)
    # OOS: type ordering stability (argsort rates)
    order_tr = tuple(sorted(early_rates, key=lambda k: early_rates[k] or -1))
    order_te = tuple(sorted(late_rates, key=lambda k: late_rates[k] or -1))
    oos_ok = order_tr == order_te and all(np.isfinite(v) for v in late_rates.values())
    effect = float(metrics["type_spread"]) if np.isfinite(metrics["type_spread"]) else 0.0
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=oos_ok if in_ok else False,
        effect=effect,
        min_effect=0.10,
        n=int(ztype.shape[0]),
        min_n=20,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "H5",
        status_s,
        why,
        effect,
        "1h–1d",
        "low (zone table)",
        metrics,
        oos_ok if in_ok else False,
    )


def eval_h6(data: ResearchData) -> EvalResult:
    ts, px = data.trade_ts, data.trade_px
    zones = data.zones
    create = zones["create_ts"].astype(np.int64)
    fill = zones["fill_ts"].astype(np.int64)
    status = _as_str_arr(zones["fill_status"])
    clo = zones["price_low"]
    chi = zones["price_high"]
    cmid = 0.5 * (clo + chi)
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    mid = mid_before(ts, px, t0)
    prior = _prior_session_at(data.sessions, t0)
    cur = _current_session_at(data.sessions, t0)
    metrics: dict[str, Any] = {"D_bps": {}}
    best_effect = 0.0
    best_h = "15m"
    best_oos: bool | None = None
    in_ok = False

    for D_bps in (10, 25, 50):
        D = D_bps * 1e-4
        # nearest active zone
        dz = np.full(t0.shape, np.nan)
        zc = np.full(t0.shape, np.nan)
        for i in range(t0.shape[0]):
            if not np.isfinite(mid[i]):
                continue
            active = (create <= t0[i]) & ((status == "untested") | (status == "partial"))
            # still unfilled at t0
            active &= (fill < 0) | (fill > t0[i])
            if not np.any(active):
                continue
            centers = cmid[active]
            dist = (centers - mid[i]) / mid[i]
            j = int(np.argmin(np.abs(dist)))
            if abs(dist[j]) <= D:
                dz[i] = dist[j]
                zc[i] = centers[j]
        m = np.isfinite(dz)
        if m.sum() < 10:
            metrics["D_bps"][str(D_bps)] = {"n": int(m.sum()), "skip": True}
            continue
        # controls
        idx = prior["idx"]
        okp = prior["ok"]
        vah = data.sessions["vah"][idx]
        val = data.sessions["val"][idx]
        poc = data.sessions["poc"][idx]
        z_va = np.full(t0.shape, np.nan)
        w = vah - val
        good = m & okp & (w > 0)
        z_va[good] = (mid[good] - val[good]) / w[good]
        d_poc = (mid - poc) / poc
        idx_c = cur["idx"]
        vwap = data.sessions["vwap"][idx_c]
        vstd = data.sessions["vwap_std"][idx_c]
        z_vwap = np.full(t0.shape, np.nan)
        goodc = m & cur["ok"] & (vstd > 0)
        z_vwap[goodc] = (mid[goodc] - vwap[goodc]) / vstd[goodc]

        sub: dict[str, Any] = {"n": int(m.sum()), "horizons": {}}
        for h in ["15m", "1h"]:
            hus = horizon_us(h)
            r = forward_return(ts, px, t0, hus)
            toward = r * np.sign(zc - mid)  # positive toward zone
            # residual vs linear controls via OLS on available rows
            y = toward[m]
            X_parts = [np.ones(m.sum()), dz[m]]
            names = ["const", "dz"]
            for name, arr in (("z_va", z_va), ("d_poc", d_poc), ("z_vwap", z_vwap)):
                col = arr[m]
                if np.isfinite(col).sum() >= 10:
                    # fill nan with 0 for OLS simplicity after demeaning finite
                    col2 = col.copy()
                    col2[~np.isfinite(col2)] = 0.0
                    X_parts.append(col2)
                    names.append(name)
            X = np.column_stack(X_parts)
            yv = y[np.isfinite(y)]
            Xv = X[np.isfinite(y)]
            coef = np.full(X.shape[1], np.nan)
            if Xv.shape[0] >= Xv.shape[1] + 5:
                try:
                    coef, _, _, _ = np.linalg.lstsq(Xv, yv, rcond=None)
                except np.linalg.LinAlgError:
                    pass
            # naive: sign toward zone without residualization
            train, test, wf = _wf(data, t0[m])
            m_idx = np.flatnonzero(m)
            edge = toward.copy()
            # baseline: VA reversion only
            base = signed_reversion(r, z_va - 0.5)
            cmp_is = mean_edge_vs_baseline(edge[m_idx[train]], base[m_idx[train]])
            cmp_oos = mean_edge_vs_baseline(edge[m_idx[test]], base[m_idx[test]])
            dz_coef = float(coef[1]) if coef.size > 1 else float("nan")
            sub["horizons"][h] = {
                "toward_zone": summarize(toward[m]).to_dict(),
                "ols_coef": dict(zip(names, [float(c) for c in coef])),
                "dz_coef": dz_coef,
                "in_sample": cmp_is,
                "oos": cmp_oos,
                "walk_forward": wf,
            }
            claim = np.isfinite(dz_coef) and abs(dz_coef) > 0 and cmp_is["lift_net_mean"] > 0
            lift_v = float(cmp_is["lift_net_mean"]) if np.isfinite(cmp_is["lift_net_mean"]) else 0.0
            if abs(lift_v) >= abs(best_effect):
                best_effect = lift_v
                best_h = h
                best_oos = bool(np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0)
            if claim:
                in_ok = True
                best_effect = lift_v
                best_h = h
                best_oos = bool(np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0)
        metrics["D_bps"][str(D_bps)] = sub

    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int(np.isfinite(mid).sum()),
        min_n=30,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H6", status_s, why, best_effect, best_h, "medium (nearest zone scan)", metrics, best_oos)


def _bar_mid_proxy(data: ResearchData, bars: dict[str, np.ndarray]) -> np.ndarray:
    """Approximate bar close mid via trade at bar_end."""
    return mid_at_or_after(data.trade_ts, data.trade_px, bars["bar_end"].astype(np.int64))


def eval_h7(data: ResearchData) -> EvalResult:
    metrics: dict[str, Any] = {"bar_specs": {}}
    best_effect = 0.0
    best_h = "5bars"
    best_oos: bool | None = None
    in_ok = False
    best_label = ""

    for bar_type, bar_size in list_bar_specs(data.bar_delta):
        bars = filter_bar_delta(data.bar_delta, bar_type, bar_size)
        mid = _bar_mid_proxy(data, bars)
        cum = bars["cum_delta"].astype(np.float64)
        bdelta = bars["bar_delta"].astype(np.float64)
        n = mid.shape[0]
        spec_key = f"{bar_type}:{bar_size}"
        spec_metrics: dict[str, Any] = {}
        for N in (10, 20, 50):
            if n <= N + 20:
                continue
            # divergence events
            long_div = np.zeros(n, dtype=bool)
            short_div = np.zeros(n, dtype=bool)
            strength = np.full(n, np.nan)
            for i in range(N, n):
                w_mid = mid[i - N : i + 1]
                w_cd = cum[i - N : i + 1]
                if not np.all(np.isfinite(w_mid)):
                    continue
                if mid[i] >= np.max(w_mid[:-1]) - 1e-12:
                    if cum[i] < np.max(w_cd[:-1]):
                        long_div[i] = True
                        # percentile gap
                        pr = (w_mid.argsort().argsort()[-1] + 1) / (N + 1)
                        cr = (w_cd.argsort().argsort()[-1] + 1) / (N + 1)
                        strength[i] = pr - cr
                if mid[i] <= np.min(w_mid[:-1]) + 1e-12:
                    if cum[i] > np.min(w_cd[:-1]):
                        short_div[i] = True
                        pr = 1.0 - (w_mid.argsort().argsort()[0] + 1) / (N + 1)
                        cr = 1.0 - (w_cd.argsort().argsort()[0] + 1) / (N + 1)
                        strength[i] = pr - cr
            events = long_div | short_div
            if events.sum() < 15:
                continue
            for M in (3, 5, 10):
                # forward return over M bars
                fwd = np.full(n, np.nan)
                for i in np.flatnonzero(events):
                    j = i + M
                    if j >= n or not np.isfinite(mid[i]) or not np.isfinite(mid[j]) or mid[i] == 0:
                        continue
                    fwd[i] = (mid[j] - mid[i]) / mid[i]
                # fade: opposite extreme direction
                fade = np.full(n, np.nan)
                fade[long_div] = -fwd[long_div]
                fade[short_div] = fwd[short_div]
                # baselines
                price_only = np.full(n, np.nan)
                # price extreme only: same extremes without delta condition
                # approximate with sign of bar move
                price_only[events] = -np.sign(bdelta[events]) * fwd[events]
                delta_only = np.full(n, np.nan)
                delta_only[events] = -np.sign(bdelta[events]) * fwd[events]
                ev_ts = bars["bar_end"][events].astype(np.int64)
                train, test, wf = _wf(data, ev_ts)
                ev_idx = np.flatnonzero(events)
                cmp_is = mean_edge_vs_baseline(fade[ev_idx[train]], price_only[ev_idx[train]])
                cmp_oos = mean_edge_vs_baseline(fade[ev_idx[test]], price_only[ev_idx[test]])
                key = f"N{N}_M{M}"
                spec_metrics[key] = {
                    "n_events": int(events.sum()),
                    "fade": summarize(fade[events]).to_dict(),
                    "in_sample": cmp_is,
                    "oos": cmp_oos,
                    "walk_forward": wf,
                    "mean_strength": float(np.nanmean(strength[events])),
                }
                # Param-grid selection uses train (IS) lift only — held-out untouched.
                claim = (
                    np.isfinite(cmp_is["edge_net_mean"])
                    and cmp_is["edge_net_mean"] > 0
                    and cmp_is["lift_net_mean"] > 0
                )
                if claim:
                    in_ok = True
                    eff = float(cmp_is["lift_net_mean"])
                    if abs(eff) >= abs(best_effect):
                        best_effect = eff
                        best_h = f"{spec_key}/{key}"
                        best_oos = bool(
                            np.isfinite(cmp_oos["lift_net_mean"])
                            and cmp_oos["lift_net_mean"] > 0
                        )
                        best_label = best_h
        metrics["bar_specs"][spec_key] = spec_metrics

    # Count events from first available cell for sample-size honesty
    n_events = 0
    for spec in metrics["bar_specs"].values():
        for cell in spec.values():
            n_events = max(n_events, int(cell.get("n_events", 0)))
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=n_events,
        min_n=30,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "H7",
        status_s,
        why if not best_label else f"{why}; best={best_label}",
        best_effect,
        best_h,
        "medium (bar scan N×M×specs)",
        metrics,
        best_oos,
    )


def eval_h8(data: ResearchData) -> EvalResult:
    """OI regime interaction on H7-style divergence (reuse tick:500 if present)."""
    specs = list_bar_specs(data.bar_delta)
    if not specs:
        return EvalResult("H8", "insufficient_data", "no bar_delta", 0.0, "n/a", "n/a", {}, None)
    # Prefer tick:500
    bar_type, bar_size = ("tick", "500") if ("tick", "500") in specs else specs[0]
    bars = filter_bar_delta(data.bar_delta, bar_type, bar_size)
    mid = _bar_mid_proxy(data, bars)
    cum = bars["cum_delta"].astype(np.float64)
    n = mid.shape[0]
    N = 20
    long_div = np.zeros(n, dtype=bool)
    short_div = np.zeros(n, dtype=bool)
    for i in range(N, n):
        w_mid = mid[i - N : i + 1]
        w_cd = cum[i - N : i + 1]
        if not np.all(np.isfinite(w_mid)):
            continue
        if mid[i] >= np.max(w_mid[:-1]) - 1e-12 and cum[i] < np.max(w_cd[:-1]):
            long_div[i] = True
        if mid[i] <= np.min(w_mid[:-1]) + 1e-12 and cum[i] > np.min(w_cd[:-1]):
            short_div[i] = True
    events = long_div | short_div
    M = 5
    fwd = np.full(n, np.nan)
    for i in np.flatnonzero(events):
        j = i + M
        if j < n and np.isfinite(mid[i]) and np.isfinite(mid[j]) and mid[i] != 0:
            fwd[i] = (mid[j] - mid[i]) / mid[i]
    fade = np.full(n, np.nan)
    fade[long_div] = -fwd[long_div]
    fade[short_div] = fwd[short_div]

    oi_ts = data.oi["ts"].astype(np.int64)
    oi_v = data.oi["sum_open_interest"].astype(np.float64)
    order = np.argsort(oi_ts)
    oi_ts = oi_ts[order]
    oi_v = oi_v[order]
    d_oi = np.diff(oi_v, prepend=oi_v[0])
    # as-of join
    ev_ts = bars["bar_end"].astype(np.int64)
    oi_idx = np.searchsorted(oi_ts, ev_ts, side="right") - 1
    regime = np.full(n, "OI_flat", dtype=object)
    valid = oi_idx >= 1
    eps = np.nanstd(d_oi) * 0.1 if np.isfinite(np.nanstd(d_oi)) else 0.0
    up = valid & (d_oi[oi_idx] > eps)
    down = valid & (d_oi[oi_idx] < -eps)
    regime[up] = "OI_up"
    regime[down] = "OI_down"

    metrics: dict[str, Any] = {"bar_spec": f"{bar_type}:{bar_size}", "regimes": {}}
    uncond = summarize(fade[events]).mean
    lifts = {}
    for reg in ("OI_up", "OI_down", "OI_flat"):
        m = events & (regime == reg)
        metrics["regimes"][reg] = summarize(fade[m]).to_dict()
        lifts[reg] = summarize(fade[m]).mean - uncond if m.sum() else float("nan")
    metrics["unconditional_mean"] = uncond
    metrics["lift_vs_uncond"] = lifts

    train, test, wf = _wf(data, ev_ts[events])
    metrics["walk_forward"] = wf
    # Interaction: OI_up vs OI_down mean gap
    gap = abs((lifts.get("OI_up") or 0) - (lifts.get("OI_down") or 0))
    # OOS gap
    ev_idx = np.flatnonzero(events)
    oos_gap = float("nan")
    if ev_idx.size and test.size == ev_idx.size:
        te = ev_idx[test]
        mu_up = summarize(fade[te][regime[te] == "OI_up"]).mean
        mu_dn = summarize(fade[te][regime[te] == "OI_down"]).mean
        if np.isfinite(mu_up) and np.isfinite(mu_dn):
            oos_gap = abs(mu_up - mu_dn)
    metrics["oos_up_down_gap"] = oos_gap

    in_ok = np.isfinite(gap) and gap > 1e-5 and max(abs(v) for v in lifts.values() if np.isfinite(v) or True) > 0
    # stronger: at least one regime lift > 0 materially
    finite_lifts = [v for v in lifts.values() if np.isfinite(v)]
    in_ok = bool(finite_lifts) and (max(finite_lifts) - min(finite_lifts) > 1e-4)
    oos_ok = bool(np.isfinite(oos_gap) and oos_gap > 1e-5)
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=oos_ok if in_ok else False,
        effect=float(max(finite_lifts) - min(finite_lifts)) if finite_lifts else 0.0,
        min_effect=1e-4,
        n=int(events.sum()),
        min_n=40,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "H8",
        status_s,
        why,
        float(max(finite_lifts) - min(finite_lifts)) if finite_lifts else 0.0,
        f"{bar_type}:{bar_size}/N20_M5",
        "medium (OI as-of + divergence)",
        metrics,
        oos_ok if in_ok else False,
    )


def eval_h9(data: ResearchData) -> EvalResult:
    ts, px = data.trade_ts, data.trade_px
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    prior = _prior_session_at(data.sessions, t0)
    mid = mid_before(ts, px, t0)
    idx = prior["idx"]
    ok = prior["ok"] & np.isfinite(mid)
    vah = data.sessions["vah"][idx]
    val = data.sessions["val"][idx]
    metrics: dict[str, Any] = {"eps_bps": {}}
    best_effect = 0.0
    best_h = "15m"
    best_oos: bool | None = None
    in_ok = False

    oi_ts = data.oi["ts"].astype(np.int64)
    oi_v = data.oi["sum_open_interest"].astype(np.float64)
    order = np.argsort(oi_ts)
    oi_ts, oi_v = oi_ts[order], oi_v[order]
    # trailing quantile of OI
    R = 48  # ~4h if 5m OI prints? metrics are ~5m → 48≈4h
    oi_ext = np.zeros(oi_v.shape[0], dtype=bool)
    for i in range(R, oi_v.shape[0]):
        window = oi_v[i - R : i + 1]
        q90 = np.quantile(window, 0.9)
        q10 = np.quantile(window, 0.1)
        oi_ext[i] = oi_v[i] >= q90 or oi_v[i] <= q10
    oi_idx = np.searchsorted(oi_ts, t0, side="right") - 1
    oi_flag = (oi_idx >= 0) & oi_ext[np.clip(oi_idx, 0, oi_ext.shape[0] - 1)]
    oi_flag &= oi_idx >= R

    for eps_bps in (5, 10, 20):
        eps = eps_bps * 1e-4
        at_bound = ok & (
            (np.abs(mid - vah) / mid <= eps) | (np.abs(mid - val) / mid <= eps)
        )
        signal = at_bound & oi_flag
        sub: dict[str, Any] = {"n_signal": int(signal.sum()), "horizons": {}}
        for h in ["15m", "1h"]:
            hus = horizon_us(h)
            rng = window_range_frac(ts, px, t0, hus)
            abs_r = np.abs(forward_return(ts, px, t0, hus))
            # compare P90
            def p90(x):
                x = x[np.isfinite(x)]
                return float(np.quantile(x, 0.9)) if x.size else float("nan")

            sig_p90 = p90(rng[signal])
            bound_p90 = p90(rng[at_bound])
            oi_only = oi_flag & ok & ~at_bound
            oi_p90 = p90(rng[oi_only])
            lift_vs_bound = sig_p90 - bound_p90
            lift_vs_oi = sig_p90 - oi_p90
            train, test, wf = _wf(data, t0[ok])
            ok_idx = np.flatnonzero(ok)
            full_test = np.zeros_like(ok)
            if ok_idx.size:
                full_test[ok_idx[test]] = True
            oos_lift = p90(rng[signal & full_test]) - p90(rng[at_bound & full_test])
            sub["horizons"][h] = {
                "range_p90_signal": sig_p90,
                "range_p90_bound_only": bound_p90,
                "range_p90_oi_only": oi_p90,
                "lift_vs_bound": lift_vs_bound,
                "lift_vs_oi": lift_vs_oi,
                "abs_r_signal": summarize(abs_r[signal]).to_dict(),
                "oos_lift_vs_bound": oos_lift,
                "walk_forward": wf,
            }
            claim = (
                np.isfinite(lift_vs_bound)
                and lift_vs_bound > 0
                and np.isfinite(lift_vs_oi)
                and lift_vs_oi > 0
            )
            if np.isfinite(lift_vs_bound) and abs(lift_vs_bound) >= abs(best_effect):
                best_effect = float(lift_vs_bound)
                best_h = h
                best_oos = bool(np.isfinite(oos_lift) and oos_lift > 0)
            if claim:
                in_ok = True
                best_effect = float(lift_vs_bound)
                best_h = h
                best_oos = bool(np.isfinite(oos_lift) and oos_lift > 0)
        metrics["eps_bps"][str(eps_bps)] = sub

    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int(ok.sum()),
        min_n=40,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H9", status_s, why, best_effect, best_h, "low (OI + VA bound)", metrics, best_oos)


def eval_h10(data: ResearchData) -> EvalResult:
    ts, px = data.trade_ts, data.trade_px
    sess = data.sessions
    # Event = session starts (use each session as forecast origin with prior session width)
    starts = sess["session_start"].astype(np.int64)
    ends = sess["session_end"].astype(np.int64)
    order = np.argsort(starts)
    metrics: dict[str, Any] = {"targets": {}}
    widths = []
    fwd_vols = []
    roll_vols = []
    t_events = []
    for i in order:
        # prior closed session before this start
        prior_candidates = np.flatnonzero(ends <= starts[i])
        if prior_candidates.size == 0:
            continue
        p = prior_candidates[np.argmax(ends[prior_candidates])]
        poc = sess["poc"][p]
        if not np.isfinite(poc) or poc <= 0:
            continue
        w = (sess["vah"][p] - sess["val"][p]) / poc
        # forward realized vol over this session
        rv = realized_vol(ts, px, np.array([starts[i]]), int(ends[i] - starts[i]))
        # rolling vol baseline: lookback = prior session duration
        look = int(ends[p] - starts[p])
        base_t0 = starts[i]
        # realized vol over lookback ending at start
        # approximate via realized_vol from start-look
        rv_roll = realized_vol(ts, px, np.array([base_t0 - look]), look)
        if not np.isfinite(rv[0]) or not np.isfinite(w):
            continue
        widths.append(w)
        fwd_vols.append(float(rv[0]))
        roll_vols.append(float(rv_roll[0]) if np.isfinite(rv_roll[0]) else np.nan)
        t_events.append(int(starts[i]))

    widths = np.asarray(widths, dtype=np.float64)
    fwd_vols = np.asarray(fwd_vols, dtype=np.float64)
    roll_vols = np.asarray(roll_vols, dtype=np.float64)
    t_events = np.asarray(t_events, dtype=np.int64)
    metrics["n_sessions"] = int(widths.size)
    metrics["ic_width_fwd"] = information_coefficient(widths, fwd_vols)
    metrics["ic_roll_fwd"] = information_coefficient(roll_vols, fwd_vols)
    # MSE
    def mse(pred, y):
        m = np.isfinite(pred) & np.isfinite(y)
        if m.sum() < 3:
            return float("nan")
        # scale pred to y via simple regression
        X = np.column_stack([np.ones(m.sum()), pred[m]])
        coef, _, _, _ = np.linalg.lstsq(X, y[m], rcond=None)
        yhat = X @ coef
        return float(np.mean((y[m] - yhat) ** 2))

    metrics["mse_width"] = mse(widths, fwd_vols)
    metrics["mse_roll"] = mse(roll_vols, fwd_vols)
    # nested: w + roll
    m = np.isfinite(widths) & np.isfinite(roll_vols) & np.isfinite(fwd_vols)
    coef_w = float("nan")
    if m.sum() >= 5:
        X = np.column_stack([np.ones(m.sum()), widths[m], roll_vols[m]])
        coef, _, _, _ = np.linalg.lstsq(X, fwd_vols[m], rcond=None)
        coef_w = float(coef[1])
        metrics["nested_coefs"] = {"const": float(coef[0]), "width": float(coef[1]), "roll": float(coef[2])}
    metrics["width_dist"] = summarize(widths).to_dict()
    metrics["fwd_vol_dist"] = summarize(fwd_vols).to_dict()

    train, test, wf = _wf(data, t_events)
    metrics["walk_forward"] = wf
    ic_is = information_coefficient(widths[train], fwd_vols[train]) if train.size else float("nan")
    ic_oos = information_coefficient(widths[test], fwd_vols[test]) if test.size else float("nan")
    metrics["ic_is"] = ic_is
    metrics["ic_oos"] = ic_oos

    better_mse = (
        np.isfinite(metrics["mse_width"])
        and np.isfinite(metrics["mse_roll"])
        and metrics["mse_width"] < metrics["mse_roll"]
    )
    in_ok = (np.isfinite(ic_is) and ic_is > 0 and better_mse) or (
        np.isfinite(coef_w) and abs(coef_w) > 0 and np.isfinite(ic_is) and ic_is > 0
    )
    oos_ok = bool(np.isfinite(ic_oos) and ic_oos > 0)
    effect = float(ic_is) if np.isfinite(ic_is) else 0.0
    status_s, why = decide_status(
        in_sample_ok=bool(in_ok),
        oos_ok=oos_ok if in_ok else False,
        effect=effect,
        min_effect=0.05,
        n=int(widths.size),
        min_n=8,
        n_days=data.n_calendar_days,
    )
    # Also evaluate 1h / 4h from session opens
    for h in ["1h", "4h"]:
        hus = horizon_us(h)
        rv_h = realized_vol(ts, px, starts, hus)
        metrics["targets"][h] = {
            "ic_width": information_coefficient(
                (sess["vah"] - sess["val"]) / np.maximum(sess["poc"], 1e-9),
                rv_h,
            ),
            "fwd": summarize(rv_h).to_dict(),
        }

    return EvalResult("H10", status_s, why, effect, "next_session", "low (session width)", metrics, oos_ok if in_ok else False)


def eval_h11(data: ResearchData) -> EvalResult:
    metrics: dict[str, Any] = {"bar_specs": {}}
    best_effect = 0.0
    best_h = "n/a"
    best_oos: bool | None = None
    in_ok = False

    # Full bar-type/size grid from materialised bar_delta
    specs = list_bar_specs(data.bar_delta)
    # Also try tick:1000 from imbalance even if not in bar_delta — need bar_delta for continuation
    for bar_type, bar_size in specs:
        for min_stack in (3, 5):
            stacks = load_stack_events(data, bar_type, bar_size, min_stack_length=min_stack)
            if stacks.get("bar_end") is None or stacks["bar_end"].size < 20:
                continue
            bars = filter_bar_delta(data.bar_delta, bar_type, bar_size)
            mid = _bar_mid_proxy(data, bars)
            bar_index = bars["bar_index"].astype(np.int64)
            # map stack bar_index → position
            pos = {int(bar_index[i]): i for i in range(bar_index.shape[0])}
            direction = _as_str_arr(stacks["stack_direction"])
            s_bar = stacks["bar_index"].astype(np.int64)
            n_stacks = s_bar.shape[0]
            sel = np.arange(0, n_stacks)
            absorbed = np.zeros(sel.shape[0], dtype=bool)
            fade = np.full(sel.shape[0], np.nan)
            raw_fade = np.full(sel.shape[0], np.nan)
            ev_ts = stacks["bar_end"].astype(np.int64)[sel]
            J, delta_bps, M = 3, 5.0, 5
            for k, si in enumerate(sel):
                bi = int(s_bar[si])
                if bi not in pos:
                    continue
                i0 = pos[bi]
                if i0 + max(J, M) >= mid.shape[0] or not np.isfinite(mid[i0]):
                    continue
                direc = direction[si]
                # absorption: fail to make new extreme over next J bars
                window = mid[i0 + 1 : i0 + 1 + J]
                if window.size < J:
                    continue
                thr = mid[i0] * (delta_bps * 1e-4)
                if direc == "buy":
                    failed = np.max(window) < mid[i0] + thr
                    sign = -1.0
                else:
                    failed = np.min(window) > mid[i0] - thr
                    sign = 1.0
                j = i0 + M
                if not np.isfinite(mid[j]) or mid[i0] == 0:
                    continue
                ret = (mid[j] - mid[i0]) / mid[i0]
                raw_fade[k] = sign * ret
                if failed:
                    absorbed[k] = True
                    fade[k] = sign * ret

            key = f"{bar_type}:{bar_size}|min_stack={min_stack}"
            cmp_is = mean_edge_vs_baseline(fade[absorbed], raw_fade[np.isfinite(raw_fade)])
            train, test, wf = _wf(data, ev_ts[np.isfinite(raw_fade)])
            finite = np.isfinite(raw_fade)
            abs_idx = np.flatnonzero(absorbed)
            # OOS among absorbed
            # Map train/test from finite events — approximate using ev_ts masks
            tr, te, wf2 = _wf(data, ev_ts[absorbed]) if absorbed.any() else (
                np.array([], dtype=bool),
                np.array([], dtype=bool),
                {},
            )
            if absorbed.any() and tr.size:
                cmp_oos = mean_edge_vs_baseline(fade[abs_idx[tr]], raw_fade[abs_idx[tr]] * 0 + summarize(raw_fade[finite]).mean)
                # simpler OOS: mean fade absorbed on test
                oos_mean = summarize(fade[abs_idx[te]]).mean if te.size else float("nan")
            else:
                cmp_oos = {"lift_net_mean": float("nan"), "edge_net_mean": float("nan")}
                oos_mean = float("nan")
            metrics["bar_specs"][key] = {
                "n_stacks_sampled": int(sel.shape[0]),
                "n_absorbed": int(absorbed.sum()),
                "fade_absorbed": summarize(fade[absorbed]).to_dict(),
                "fade_raw": summarize(raw_fade[finite]).to_dict(),
                "in_sample": cmp_is,
                "oos_mean_absorbed": oos_mean,
                "walk_forward": wf2 or wf,
            }
            claim = (
                np.isfinite(cmp_is["edge_net_mean"])
                and cmp_is["edge_net_mean"] > 0
                and np.isfinite(cmp_is["lift_net_mean"])
                and cmp_is["lift_net_mean"] > 0
            )
            if claim:
                in_ok = True
                eff = float(cmp_is["lift_net_mean"])
                if abs(eff) >= abs(best_effect):
                    best_effect = eff
                    best_h = key
                    best_oos = bool(np.isfinite(oos_mean) and oos_mean > 0)

    n_abs = 0
    for cell in metrics["bar_specs"].values():
        n_abs = max(n_abs, int(cell.get("n_absorbed", 0)), int(cell.get("n_stacks_sampled", 0)))
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=n_abs,
        min_n=20,
        n_days=data.n_calendar_days,
    )
    return EvalResult("H11", status_s, why, best_effect, best_h, "high (imbalance stack scan)", metrics, best_oos)


def _fit_normal(price: np.ndarray, vol: np.ndarray) -> dict[str, float]:
    w = vol / vol.sum()
    mu = float(np.sum(w * price))
    var = float(np.sum(w * (price - mu) ** 2))
    return {"mu": mu, "sigma": float(np.sqrt(max(var, 1e-12)))}


def _weighted_loglik_normal(price, vol, mu, sigma) -> float:
    from math import log, pi

    s2 = sigma * sigma
    ll = -0.5 * (np.log(2 * pi * s2) + (price - mu) ** 2 / s2)
    return float(np.sum(vol * ll) / vol.sum())


def eval_h1b1(data: ResearchData) -> EvalResult:
    """Distribution fit order on session histograms."""
    from scipy import stats
    from sklearn.mixture import GaussianMixture

    profiles = data.profiles
    pids = _as_str_arr(profiles["profile_id"])
    if "window_type" in profiles:
        wt = _as_str_arr(profiles["window_type"])
        sess_only = (wt == "session") | (wt == "")
    else:
        sess_only = np.ones(pids.shape[0], dtype=bool)
    # Prefer true session profiles; fall back to ids matching session_metrics
    sess_ids = set(_as_str_arr(data.sessions["session_id"]).tolist())
    uniq = np.unique(pids[sess_only]) if np.any(sess_only) else np.unique(pids)
    uniq = np.array([p for p in uniq if str(p) in sess_ids or not sess_ids], dtype=object)
    if uniq.size == 0:
        uniq = np.unique(pids[sess_only]) if np.any(sess_only) else np.unique(pids)
    rows = []
    for pid in uniq:
        m = (pids == pid) & sess_only
        price = profiles["price"][m].astype(np.float64)
        vol = profiles["volume"][m].astype(np.float64)
        if vol.sum() <= 0 or price.size < 10:
            continue
        # expand to weighted sample for sklearn/scipy (cap size)
        w = vol / vol.sum()
        n_s = min(2000, max(100, int(price.size)))
        idx = np.random.default_rng(abs(hash(str(pid))) % (2**32)).choice(price.size, size=n_s, p=w)
        sample = price[idx].reshape(-1, 1)

        norm = _fit_normal(price, vol)
        ll_norm = _weighted_loglik_normal(price, vol, norm["mu"], norm["sigma"])

        # skew-normal MLE on sample
        try:
            a, loc, scale = stats.skewnorm.fit(sample.ravel())
            ll_skew = float(np.mean(stats.skewnorm.logpdf(price, a, loc, scale)))
            # volume-weighted
            ll_skew = float(np.sum(w * stats.skewnorm.logpdf(price, a, loc, scale)))
        except Exception:
            a, loc, scale, ll_skew = np.nan, np.nan, np.nan, -1e18

        try:
            df, loc_t, scale_t = stats.t.fit(sample.ravel())
            ll_t = float(np.sum(w * stats.t.logpdf(price, df, loc_t, scale_t)))
        except Exception:
            df, loc_t, scale_t, ll_t = np.nan, np.nan, np.nan, -1e18

        best_gmm_ll = -1e18
        best_k = 1
        for k in (2, 3, 4):
            try:
                gmm = GaussianMixture(n_components=k, random_state=0, max_iter=100)
                gmm.fit(sample)
                # weighted mean loglik on discrete support
                logp = gmm.score_samples(price.reshape(-1, 1))
                ll = float(np.sum(w * logp))
                if ll > best_gmm_ll:
                    best_gmm_ll = ll
                    best_k = k
            except Exception:
                continue

        lls = {"normal": ll_norm, "skewnorm": ll_skew, "student_t": ll_t, "gmm": best_gmm_ll}
        winner = max(lls, key=lls.get)
        # VA width vs sigma
        # match session
        sess_ids = _as_str_arr(data.sessions["session_id"])
        sm = np.flatnonzero(sess_ids == str(pid))
        va_sigma_err = float("nan")
        if sm.size:
            j = int(sm[0])
            half = 0.5 * (data.sessions["vah"][j] - data.sessions["val"][j])
            # under normal, 70% ≈ ±1.04σ → half-width ≈ 1.04σ
            if norm["sigma"] > 0:
                va_sigma_err = abs(half / norm["sigma"] - 1.04)
        rows.append({"profile_id": str(pid), "winner": winner, "lls": lls, "gmm_k": best_k, "va_sigma_err": va_sigma_err})

    winners = [r["winner"] for r in rows]
    from collections import Counter

    counts = Counter(winners)
    metrics = {
        "n_profiles": len(rows),
        "winner_counts": dict(counts),
        "mean_va_sigma_err_normal": float(np.nanmean([r["va_sigma_err"] for r in rows])),
        "profiles_sample": rows[:5],
    }
    normal_dom = counts.get("normal", 0) >= 0.6 * max(len(rows), 1)
    gmm_improves = counts.get("gmm", 0) > 0
    # Falsify if normal wins most AND GMM never helps — then kill selection value
    # Survive (near_miss) if non-normal often wins
    in_ok = (not normal_dom) or gmm_improves
    # OOS: odd/even profiles
    if len(rows) >= 4:
        odd = Counter(r["winner"] for r in rows[0::2])
        even = Counter(r["winner"] for r in rows[1::2])
        oos_ok = odd.most_common(1)[0][0] == even.most_common(1)[0][0]
    else:
        oos_ok = False
    effect = 1.0 - counts.get("normal", 0) / max(len(rows), 1)
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=oos_ok if in_ok else False,
        effect=float(effect),
        min_effect=0.2,
        n=len(rows),
        min_n=6,
        n_days=data.n_calendar_days,
    )
    if normal_dom and not gmm_improves:
        status_s, why = "kill", "normal dominates BIC/LL; selection adds little"
    return EvalResult(
        "H1B.1",
        status_s,
        why,
        float(effect),
        "session",
        "high (per-session MLE/GMM)",
        metrics,
        oos_ok if in_ok else False,
    )


def eval_h1b2(data: ResearchData) -> EvalResult:
    """Bayesian session update: prior from same session_name → posterior mean vs VWAP/POC."""
    ts, px = data.trade_ts, data.trade_px
    sess = data.sessions
    profiles = data.profiles
    pids = _as_str_arr(profiles["profile_id"])
    names = _as_str_arr(sess["session_name"])
    metrics: dict[str, Any] = {"sessions": []}
    ics_mu = []
    ics_vwap = []
    ics_poc = []
    calib = []
    t_events = []

    for i in range(sess["session_id"].shape[0]):
        name = names[i]
        sid = str(sess["session_id"][i])
        start = int(sess["session_start"][i])
        end = int(sess["session_end"][i])
        # prior: pooled volumes from earlier same-name sessions
        prior_idx = [j for j in range(i) if names[j] == name]
        if not prior_idx:
            continue
        # prior mean/var from session vwaps
        mu0 = float(np.mean(sess["vwap"][prior_idx]))
        # prior variance from vwap_std^2 mean
        var0 = float(np.mean(sess["vwap_std"][prior_idx] ** 2))
        if not np.isfinite(var0) or var0 <= 0:
            var0 = float(sess["vwap_std"][i] ** 2) if sess["vwap_std"][i] > 0 else 1.0
        # sequential updates every 15m within session using trade mids
        grid = event_grid(start, end, horizon_us("15m"))
        if grid.size < 3:
            continue
        # Normal-Inverse-Gamma style shrink: posterior mean = precision-weighted
        # Use running volume-weighted mid as likelihood mean with growing precision
        errs_mu, errs_vwap, errs_poc = [], [], []
        hits_90 = []
        kappa0 = 1.0
        mu = mu0
        kappa = kappa0
        for t in grid[:-1]:
            # observations in last 15m
            left = np.searchsorted(ts, t - horizon_us("15m"), side="left")
            right = np.searchsorted(ts, t, side="left")
            if right <= left:
                continue
            obs = px[left:right]
            qty = data.trade_qty[left:right]
            if qty.sum() <= 0:
                continue
            xbar = float(np.sum(obs * qty) / qty.sum())
            n_eff = float(np.clip(qty.sum() / np.median(qty), 1.0, 1000.0))
            mu = (kappa * mu + n_eff * xbar) / (kappa + n_eff)
            kappa = kappa + n_eff
            sigma = float(np.sqrt(var0 * kappa0 / max(kappa, 1e-9)))
            # score 15m ahead residual
            r = forward_return(ts, px, np.array([t]), horizon_us("15m"))[0]
            if not np.isfinite(r):
                continue
            mid0 = mid_at_or_after(ts, px, t)
            if not np.isfinite(mid0) or mid0 <= 0:
                continue
            # residual vs FV: ideally unpredictable → we measure |mid_fwd - mu| vs anchors
            mid1 = mid_at_or_after(ts, px, t + horizon_us("15m"))
            if not np.isfinite(mid1):
                continue
            errs_mu.append(abs(mid1 - mu) / mid0)
            errs_vwap.append(abs(mid1 - float(sess["vwap"][i])) / mid0)
            errs_poc.append(abs(mid1 - float(sess["poc"][i])) / mid0)
            # 90% band calib under N(mu, sigma)
            lo, hi = mu - 1.64485 * sigma, mu + 1.64485 * sigma
            hits_90.append(1.0 if lo <= mid1 <= hi else 0.0)
            t_events.append(t)
        if len(errs_mu) < 3:
            continue
        ics_mu.append(float(np.mean(errs_mu)))
        ics_vwap.append(float(np.mean(errs_vwap)))
        ics_poc.append(float(np.mean(errs_poc)))
        calib.append(float(np.mean(hits_90)))
        metrics["sessions"].append(
            {
                "session_id": sid,
                "rmse_mu": float(np.mean(errs_mu)),
                "rmse_vwap": float(np.mean(errs_vwap)),
                "rmse_poc": float(np.mean(errs_poc)),
                "cov90": float(np.mean(hits_90)),
            }
        )

    metrics["mean_abs_err"] = {
        "posterior_mu": float(np.mean(ics_mu)) if ics_mu else float("nan"),
        "vwap": float(np.mean(ics_vwap)) if ics_vwap else float("nan"),
        "poc": float(np.mean(ics_poc)) if ics_poc else float("nan"),
    }
    metrics["mean_cov90"] = float(np.mean(calib)) if calib else float("nan")
    beat_vwap = (
        np.isfinite(metrics["mean_abs_err"]["posterior_mu"])
        and metrics["mean_abs_err"]["posterior_mu"] < metrics["mean_abs_err"]["vwap"]
    )
    beat_poc = (
        np.isfinite(metrics["mean_abs_err"]["posterior_mu"])
        and metrics["mean_abs_err"]["posterior_mu"] < metrics["mean_abs_err"]["poc"]
    )
    calib_ok = np.isfinite(metrics["mean_cov90"]) and abs(metrics["mean_cov90"] - 0.9) < 0.35
    in_ok = bool((beat_vwap or beat_poc) and calib_ok)
    # walk-forward by time of t_events
    t_arr = np.asarray(t_events, dtype=np.int64)
    # Use session-level errors for OOS: first half sessions vs second
    n = len(metrics["sessions"])
    oos_ok = False
    if n >= 4:
        midn = n // 2
        early = metrics["sessions"][:midn]
        late = metrics["sessions"][midn:]
        e_mu = np.mean([s["rmse_mu"] for s in early])
        e_vw = np.mean([s["rmse_vwap"] for s in early])
        l_mu = np.mean([s["rmse_mu"] for s in late])
        l_vw = np.mean([s["rmse_vwap"] for s in late])
        oos_ok = (e_mu < e_vw) and (l_mu < l_vw)
    metrics["walk_forward"] = {"n_sessions_scored": n, "oos_beats_vwap_both_halves": oos_ok}

    effect = 0.0
    if beat_vwap:
        effect = float(metrics["mean_abs_err"]["vwap"] - metrics["mean_abs_err"]["posterior_mu"])
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=oos_ok if in_ok else False,
        effect=effect,
        min_effect=1e-5,
        n=n,
        min_n=4,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "H1B.2",
        status_s,
        why,
        effect,
        "15m within session",
        "medium (conjugate update)",
        metrics,
        oos_ok if in_ok else False,
    )




def eval_depth_conditioning(data: ResearchData) -> EvalResult:
    """Depth imbalance conditioning on short-horizon aggressor flow / returns.

    Uses derived ``depth_features.imbalance_near`` as-of joined to a 5m event grid.
    Not a Phase-1 lettered hypothesis; dedicated consumption of bookDepth.
    """
    from mm_prof.flow.depth import asof_depth_imbalance

    if not data.depth or data.depth.get("ts") is None or data.depth["ts"].shape[0] < 10:
        return EvalResult(
            "DEPTH",
            "insufficient_data",
            "depth_features missing or too short",
            0.0,
            "n/a",
            "low (bookDepth as-of)",
            {},
            None,
        )

    ts, px, qty, side = data.trade_ts, data.trade_px, data.trade_qty, data.trade_side
    t0 = event_grid(int(ts[0]), int(ts[-1]), GRID_5M)
    imb_depth = asof_depth_imbalance(data.depth, t0, field="imbalance_near")
    ok = np.isfinite(imb_depth)
    metrics: dict = {"depth": {}, "horizons": {}}
    best_effect = 0.0
    best_h = "5m"
    best_oos: bool | None = None
    in_ok = False

    # High bid-heavy depth (imb>0) vs ask-heavy: expect signed forward return / flow
    buckets = np.full(t0.shape[0], "na", dtype=object)
    q = quantile_buckets(imb_depth, 5)
    buckets[q == 0] = "ask_heavy"
    buckets[q == 4] = "bid_heavy"
    buckets[(q >= 1) & (q <= 3)] = "mid"

    for h in ("5m", "15m", "1h"):
        hus = horizon_us(h)
        flow = window_aggressor_imbalance(ts, qty, side, t0, hus)
        r = forward_return(ts, px, t0, hus)
        # Signal: lean with depth (bid_heavy → expect positive flow/return)
        lean = np.where(imb_depth > 0, 1.0, -1.0)
        edge = signed_reversion(r, -lean)  # positive if price moves with depth lean
        rng = np.random.default_rng(1)
        naive = signed_reversion(r, rng.choice(np.array([-1.0, 1.0]), size=r.shape))
        train, test, wf = _wf(data, t0[ok])
        full_train = np.zeros_like(ok)
        full_test = np.zeros_like(ok)
        ok_idx = np.flatnonzero(ok)
        if ok_idx.size:
            full_train[ok_idx] = train
            full_test[ok_idx] = test
        cmp_is = mean_edge_vs_baseline(edge[full_train], naive[full_train])
        cmp_oos = mean_edge_vs_baseline(edge[full_test], naive[full_test])
        ic = information_coefficient(imb_depth[ok], flow[ok])
        metrics["horizons"][h] = {
            "ic_depth_vs_flow": ic,
            "in_sample": cmp_is,
            "oos": cmp_oos,
            "walk_forward": wf,
            "flow_by_bucket": {
                k: summarize(flow[buckets == k]).to_dict()
                for k in ("ask_heavy", "mid", "bid_heavy")
            },
        }
        effect = float(cmp_is["lift_net_mean"]) if np.isfinite(cmp_is["lift_net_mean"]) else 0.0
        oos_pos = bool(np.isfinite(cmp_oos["lift_net_mean"]) and cmp_oos["lift_net_mean"] > 0)
        claim = effect > 0 and np.isfinite(ic)
        if claim and abs(effect) >= abs(best_effect):
            best_effect = effect
            best_h = h
            best_oos = oos_pos
            in_ok = True

    metrics["depth"] = {
        "n_snapshots": int(data.depth["ts"].shape[0]),
        "n_events": int(ok.sum()),
        "imbalance_near_summary": summarize(imb_depth[ok]).to_dict(),
    }
    status_s, why = decide_status(
        in_sample_ok=in_ok,
        oos_ok=best_oos if in_ok else False,
        effect=best_effect,
        min_effect=1e-5,
        n=int(ok.sum()),
        min_n=50,
        n_days=data.n_calendar_days,
    )
    return EvalResult(
        "DEPTH",
        status_s,
        why,
        best_effect,
        best_h,
        "low (bookDepth as-of join)",
        metrics,
        best_oos,
    )


EVALUATORS: list[tuple[str, Callable[[ResearchData], EvalResult]]] = [
    ("H1", eval_h1),
    ("H2", eval_h2),
    ("H3", eval_h3),
    ("H4", eval_h4),
    ("H5", eval_h5),
    ("H6", eval_h6),
    ("H7", eval_h7),
    ("H8", eval_h8),
    ("H9", eval_h9),
    ("H10", eval_h10),
    ("H11", eval_h11),
    ("H1B.1", eval_h1b1),
    ("H1B.2", eval_h1b2),
    ("DEPTH", eval_depth_conditioning),
]
