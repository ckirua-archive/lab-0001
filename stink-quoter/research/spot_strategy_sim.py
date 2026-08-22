#!/usr/bin/env python3
"""Spot stink-quoter strategy simulation campaign (research only).

Compares the deployed spot live knobs vs futures-style entry_pack, fee-hurdle
skip/half/full, mild EV skip, and timeout 15 vs 30 on the best available local
2026Q1 trade tape. No live restart / deploy changes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from stink_quoter.data import DATA_GAPS, KrakenData
from stink_quoter.live.engine import vol5_lb48_lvn_params
from stink_quoter.live.exchange import default_live_pairs, research_to_execution_pair
from stink_quoter.strategy import build_dense_bars
from stink_quoter.strategy.multipair import (
    MultipairResult,
    spot_arm_context_features,
    run_multipair_backtest,
)
from stink_quoter.strategy.profile_multipair_deep import (
    _slice_metrics_from_positions,
    _try_load,
)
from stink_quoter.strategy.stink import StinkParams

RESEARCH = Path(__file__).resolve().parent
OUT_JSON = RESEARCH / "out" / "spot_strategy_sim.json"
OUT_MD = RESEARCH / "SPOT_STRATEGY_SIM.md"
OUT_NB = RESEARCH / "notebooks" / "spot_strategy_sim.ipynb"

# Live USDC book → research USD tape proxies (Kraken historical dumps).
LIVE_RESEARCH_PAIRS: tuple[str, ...] = (
    "XBTUSD",
    "ETHUSD",
    "SOLUSD",
    "XRPUSD",
    "ADAUSD",
    "LINKUSD",
    "XDGUSD",
    "BCHUSD",
    "AVAXUSD",
)

FEATURE_NAMES: tuple[str, ...] = (
    "depth",
    "rv_ratio",
    "flow_share",
    "log_flow_ratio",
    "dd",
    "us_hour",
    "side_short",
    "log_flow_vol",
)

# Chronological Q1 split (only 2026 quarter with local side-aware trades).
TRAIN_START, TRAIN_END = "2026-01-01", "2026-03-01"
HOLDOUT_START, HOLDOUT_END = "2026-03-01", "2026-04-01"
FULL_START, FULL_END = "2026-01-01", "2026-04-01"

BASE_FEE_BPS = 2.0  # research haircut; 2 each side ≈ 4 bps RT
STRESS_FEE_BPS = 2.5  # +25% fee stress


@dataclass(frozen=True)
class RidgeModel:
    intercept: float
    coef: tuple[float, ...]
    l2: float
    validation_mae: float

    def predict(self, row: Mapping[str, Any]) -> float:
        x = _feature_vector(row)
        return float(self.intercept + x @ np.asarray(self.coef, dtype=np.float64))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "intercept": self.intercept,
            "coef": list(self.coef),
            "l2": self.l2,
            "validation_mae": self.validation_mae,
        }


def _ts(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp())


def _feature_vector(row: Mapping[str, Any]) -> np.ndarray:
    out = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    for i, name in enumerate(FEATURE_NAMES):
        v = row.get(name, 0.0)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            fv = 0.0
        if not np.isfinite(fv):
            fv = 0.0
        out[i] = fv
    return out


def _fit_fixed(X: np.ndarray, y: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xs = (X - mu) / sd
    yc = y - y.mean()
    coef_s = np.linalg.solve(xs.T @ xs + float(l2) * np.eye(X.shape[1]), xs.T @ yc)
    coef = coef_s / sd
    return float(y.mean() - (mu / sd) @ coef_s), coef


def fit_ridge(rows: list[dict[str, Any]], target: str = "gross_bps") -> RidgeModel | None:
    if len(rows) < 40:
        return None
    rows = sorted(rows, key=lambda r: int(r["fill_ts"]))
    X = np.vstack([_feature_vector(r) for r in rows])
    y = np.asarray([float(r[target]) for r in rows], dtype=np.float64)
    cut = max(20, int(0.75 * len(rows)))
    best = (float("inf"), 10.0, 0.0, np.zeros(X.shape[1]))
    for l2 in (0.1, 1.0, 10.0, 100.0):
        a, b = _fit_fixed(X[:cut], y[:cut], l2)
        pred = a + X[cut:] @ b
        mae = float(np.mean(np.abs(pred - y[cut:]))) if cut < len(rows) else 0.0
        if mae < best[0]:
            best = (mae, l2, a, b)
    # Refit on all train rows with chosen l2.
    a, b = _fit_fixed(X, y, best[1])
    return RidgeModel(intercept=a, coef=tuple(float(x) for x in b), l2=float(best[1]), validation_mae=float(best[0]))


def base_live_params(*, fee_bps: float) -> StinkParams:
    """Deployed spot knobs from vol5_lb48_lvn_params (+ research fee haircut)."""
    return vol5_lb48_lvn_params(equity_usd=100.0).with_updates(
        fee_bps=float(fee_bps),
        max_base_qty=None,
    )


def variant_params(name: str, *, fee_bps: float) -> StinkParams:
    p = base_live_params(fee_bps=fee_bps)
    if name == "current_live":
        return p
    if name == "entry_pack":
        # Futures live entry_pack analogue: flow off + slightly deeper LVN band.
        return p.with_updates(sell_flow_arm=False, profile_min_depth=0.012)
    if name == "timeout_30":
        return p.with_updates(exit_horizon_m=30)
    if name == "entry_pack_timeout_30":
        return p.with_updates(
            sell_flow_arm=False,
            profile_min_depth=0.012,
            exit_horizon_m=30,
        )
    raise KeyError(name)


def discover_live_config() -> dict[str, Any]:
    p = vol5_lb48_lvn_params(equity_usd=100.0)
    unit = Path("/home/dev/.config/systemd/user/stink-quoter-live.service")
    unit_text = unit.read_text() if unit.exists() else ""
    return {
        "profile": "vol5_lb48_lvn",
        "execution_pairs": default_live_pairs(quote="USDC"),
        "research_proxy_pairs": list(LIVE_RESEARCH_PAIRS),
        "equity_usd": p.equity_usd,
        "risk_bps": p.risk_bps,
        "max_notional": p.max_notional,
        "max_positions": p.max_positions,
        "max_daily_loss_usd": 15.0,
        "max_open_orders": 10,
        "placement_mode": p.placement_mode,
        "volume_v": p.volume_v,
        "profile_lookback_bars": p.profile_lookback_bars,
        "profile_min_depth": p.profile_min_depth,
        "profile_max_depth": p.profile_max_depth,
        "sell_flow_arm": p.sell_flow_arm,
        "sell_share_5m_min": p.sell_share_5m_min,
        "sell_vol_ratio_min": p.sell_vol_ratio_min,
        "min_dd_to_arm": p.min_dd_to_arm,
        "rv_quantile": p.rv_quantile,
        "exit_mode": p.exit_mode,
        "exit_trail_activate_bps": p.exit_trail_activate_bps,
        "exit_trail_bps": p.exit_trail_bps,
        "exit_horizon_m": p.exit_horizon_m,
        "fee_bps_in_params": p.fee_bps,
        "fee_note": (
            "Live params keep fee_bps=0 (exchange bills real maker/taker). "
            "Research scores with fee_bps=2 (≈4 bps RT) and fee stress +25% (=2.5)."
        ),
        "systemd_unit": str(unit),
        "systemd_exec_has_vol5": "vol5_lb48_lvn" in unit_text,
        "pair_map_example": {
            r: research_to_execution_pair(r, quote="USDC") for r in LIVE_RESEARCH_PAIRS
        },
    }


def inventory_data() -> dict[str, Any]:
    kd = KrakenData()
    zips = sorted(kd.trades_zip_dir.glob("*.zip"))
    q2026 = [p.name for p in zips if "2026Q" in p.name]
    return {
        "local_root": str(kd.local_root),
        "trade_zips": [p.name for p in zips],
        "local_2026_quarters": q2026,
        "missing_2026_quarters": [q for q in ("2026Q2", "2026Q3", "2026Q4") if not any(q in n for n in q2026)],
        "s3_ohlcvt_complete_ends": "2025-12-31 (no 2026 candles in complete parquet)",
        "s3_quarterly_trades_2026": "none found under trades/quarterly/",
        "usable_window": f"{FULL_START} → {FULL_END}",
        "data_gaps": list(DATA_GAPS),
        "fill_model_note": (
            "Spot sim has no L2 queue model. Optimistic=bar_low touch; "
            "live_like proxy=sell_aggression (low≤limit and sell_vol>buy_vol). "
            "Futures-style delayed live_like fill profile is not available on spot."
        ),
    }


def _fees_and_gross(res: MultipairResult, fee_bps: float) -> dict[str, float]:
    fee = float(fee_bps) * 1e-4
    fees = 0.0
    gross = 0.0
    for c in res.positions:
        notional_in = float(c.fill_px) * float(c.size)
        notional_out = float(c.exit_px) * float(c.size) if np.isfinite(c.exit_px) else notional_in
        f = fee * (notional_in + notional_out)
        fees += f
        gross += float(c.pnl_usd) + f
    net = float(res.net_pnl_usd)
    return {
        "fees_usd": float(fees),
        "gross_pnl_usd": float(gross),
        "net_pnl_usd": net,
        "fee_to_gross": float(fees / gross) if gross > 1e-12 else float("nan"),
    }


def enrich_metrics(res: MultipairResult, *, fee_bps: float) -> dict[str, Any]:
    base = {
        "fills": int(res.fills),
        "win_rate": float(res.win_rate),
        "avg_pnl_bps": float(res.avg_pnl_bps),
        "sharpe_like": float(res.sharpe_like),
        "max_dd_usd": float(res.max_dd_usd),
        "avg_notional": float(res.avg_notional),
        "avg_hold_m": float(res.avg_hold_m),
    }
    base.update(_fees_and_gross(res, fee_bps))
    return base


def build_states(
    pairs: list[str],
    loaded: dict[str, Any],
    params: StinkParams,
    *,
    btc_mid: float,
) -> list[Any]:
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.multipair import (
        prepare_pair,
        scaled_profile_bin_size,
        scaled_volume_v,
    )
    from stink_quoter.strategy.profile import compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features

    states = []
    for pair in pairs:
        bars = loaded[pair]["bars"]
        tr = loaded[pair]["trades"]
        mid = loaded[pair]["mid"]
        bin_sz = scaled_profile_bin_size(pair_mid=mid, btc_mid=btc_mid)
        vol_v = scaled_volume_v(pair_mid=mid, btc_mid=btc_mid, base_v=5.0)
        pp = params.with_updates(
            placement_mode="lvn",
            info_bar_kind="volume",
            tick_n=200,
            volume_v=vol_v,
            profile_lookback_bars=48,
            profile_bin_mode="fixed",
            profile_bin_size=bin_sz,
        )
        info = build_info_bars(tr, kind="volume", volume_v=vol_v, tick_n=200)
        feat = _compute_features(bars, pp)
        limits = compute_profile_limits(
            info,
            bars.ts,
            bars.close,
            feat.ref_high,
            mode="lvn",
            lookback_bars=48,
            bin_size=bin_sz,
            bin_mode="fixed",
            atr_mult=0.25,
            top_hvn=3,
            min_depth=float(pp.profile_min_depth),
            max_depth=float(pp.profile_max_depth),
            below_hvn_offset_bps=5.0,
            ref_lookback_bars=pp.lookback_w,
        )
        states.append(prepare_pair(pair, bars, pp, profile_limits=limits))
    return states


def run_variant(
    name: str,
    pairs: list[str],
    loaded: dict[str, Any],
    *,
    btc_mid: float,
    fee_bps: float,
    fill_mode: str,
    entry_size_mult: Callable[[Mapping[str, Any]], float] | None = None,
    params_override: StinkParams | None = None,
) -> tuple[MultipairResult, dict[str, Any]]:
    params = params_override or variant_params(name, fee_bps=fee_bps)
    states = build_states(pairs, loaded, params, btc_mid=btc_mid)
    res = run_multipair_backtest(
        states,
        params,
        fill_mode=fill_mode,
        entry_size_mult=entry_size_mult,
    )
    return res, enrich_metrics(res, fee_bps=fee_bps)


def collect_arm_rows(
    res: MultipairResult,
    states_by_pair: dict[str, Any],
    *,
    fee_bps: float,
) -> list[dict[str, Any]]:
    fee = float(fee_bps) * 1e-4
    rows: list[dict[str, Any]] = []
    for c in res.positions:
        st = states_by_pair.get(c.pair)
        if st is None:
            continue
        j = int(c.fill_i)
        if j < 0 or j >= len(st.bars):
            continue
        mid = float(st.bars.close[j])
        ref = float(st.feat.ref_high[j])
        ctx = spot_arm_context_features(st, j=j, depth=float(c.depth), mid=mid, ref=ref)
        notional_in = float(c.fill_px) * float(c.size)
        notional_out = float(c.exit_px) * float(c.size) if np.isfinite(c.exit_px) else notional_in
        fees = fee * (notional_in + notional_out)
        gross = float(c.pnl_usd) + fees
        gross_bps = float(gross / max(notional_in, 1e-12) * 1e4)
        row = dict(ctx)
        row.update(
            {
                "fill_ts": int(c.fill_ts),
                "net_pnl_usd": float(c.pnl_usd),
                "gross_pnl_usd": float(gross),
                "gross_bps": gross_bps,
                "fees_usd": float(fees),
            }
        )
        rows.append(row)
    return rows


def make_hurdle_fn(
    model: RidgeModel,
    *,
    skip_below: float,
    full_above: float,
) -> Callable[[Mapping[str, Any]], float]:
    def _fn(ctx: Mapping[str, Any]) -> float:
        pred = model.predict(ctx)
        if pred < skip_below:
            return 0.0
        if pred < full_above:
            return 0.5
        return 1.0

    return _fn


def make_ev_skip_fn(model: RidgeModel, *, skip_below: float) -> Callable[[Mapping[str, Any]], float]:
    def _fn(ctx: Mapping[str, Any]) -> float:
        return 0.0 if model.predict(ctx) < skip_below else 1.0

    return _fn


def window_slice(m_full: dict[str, Any], res: MultipairResult, start: str, end: str) -> dict[str, Any]:
    sl = _slice_metrics_from_positions(res, start_ts=_ts(start), end_ts=_ts(end))
    # Approximate fees/gross for window from positions subset.
    fee_bps = float(m_full.get("_fee_bps", BASE_FEE_BPS))
    fee = fee_bps * 1e-4
    pos = [
        c
        for c in res.positions
        if int(c.fill_ts) >= _ts(start) and int(c.fill_ts) < _ts(end)
    ]
    fees = 0.0
    gross = 0.0
    for c in pos:
        ni = float(c.fill_px) * float(c.size)
        no = float(c.exit_px) * float(c.size) if np.isfinite(c.exit_px) else ni
        f = fee * (ni + no)
        fees += f
        gross += float(c.pnl_usd) + f
    sl["fees_usd"] = float(fees)
    sl["gross_pnl_usd"] = float(gross)
    sl["fee_to_gross"] = float(fees / gross) if gross > 1e-12 else float("nan")
    return sl


PROFILES = (
    ("optimistic", "bar_low", BASE_FEE_BPS),
    ("live_like", "sell_aggression", BASE_FEE_BPS),
    ("fee_stress", "sell_aggression", STRESS_FEE_BPS),
)


def run() -> dict[str, Any]:
    t0 = time.time()
    live_cfg = discover_live_config()
    data_inv = inventory_data()
    print("=== Spot strategy sim campaign (research only) ===", flush=True)
    print(f"live pairs: {live_cfg['execution_pairs']}", flush=True)
    print(f"data: {data_inv['usable_window']} local Quarters={data_inv['local_2026_quarters']}", flush=True)
    print(f"missing: {data_inv['missing_2026_quarters']}", flush=True)

    loaded: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for pair in LIVE_RESEARCH_PAIRS:
        t1 = time.perf_counter()
        tr, resolved, err = _try_load(pair, FULL_START, FULL_END)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair}: {err}", flush=True)
            continue
        bars = build_dense_bars(tr, interval=1)
        mid = float(bars.close[len(bars) // 2])
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}
        print(
            f"  OK {resolved}: trades={len(tr):,} bars={len(bars):,} mid≈{mid:.4g} "
            f"({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )
    if "XBTUSD" not in loaded:
        raise RuntimeError("XBTUSD required")
    pairs = [p for p in LIVE_RESEARCH_PAIRS if p in loaded]
    btc_mid = float(loaded["XBTUSD"]["mid"])

    # --- Baseline / structural variants across fill profiles ---
    structural = (
        "current_live",
        "entry_pack",
        "timeout_30",
        "entry_pack_timeout_30",
    )
    results: dict[str, Any] = {}
    train_rows_by_variant: dict[str, list[dict[str, Any]]] = {}

    for vname in structural:
        results[vname] = {"kind": "structural", "by_profile": {}}
        for pname, fmode, fee in PROFILES:
            print(f"\n-- {vname} / {pname} fee={fee} fill={fmode} --", flush=True)
            t1 = time.perf_counter()
            res, mets = run_variant(
                vname, pairs, loaded, btc_mid=btc_mid, fee_bps=fee, fill_mode=fmode
            )
            mets["_fee_bps"] = fee
            train_m = window_slice(mets, res, TRAIN_START, TRAIN_END)
            hold_m = window_slice(mets, res, HOLDOUT_START, HOLDOUT_END)
            results[vname]["by_profile"][pname] = {
                "fill_mode": fmode,
                "fee_bps": fee,
                "full": {k: v for k, v in mets.items() if not str(k).startswith("_")},
                "train": train_m,
                "holdout": hold_m,
            }
            print(
                f"  full net=${mets['net_pnl_usd']:.2f} DD={mets['max_dd_usd']:.2f} "
                f"fills={mets['fills']} fees=${mets['fees_usd']:.2f} "
                f"| holdout net=${hold_m['net_pnl_usd']:.2f} "
                f"({time.perf_counter() - t1:.1f}s)",
                flush=True,
            )
            if pname == "optimistic":
                # Collect train arm rows for fee-hurdle under optimistic current/entry_pack.
                params = variant_params(vname, fee_bps=fee)
                states = build_states(pairs, loaded, params, btc_mid=btc_mid)
                by_pair = {s.pair: s for s in states}
                rows = collect_arm_rows(res, by_pair, fee_bps=fee)
                train_rows = [r for r in rows if _ts(TRAIN_START) <= int(r["fill_ts"]) < _ts(TRAIN_END)]
                train_rows_by_variant[vname] = train_rows

    # --- Fee hurdle + mild EV skip on current_live and entry_pack substrates ---
    expected_fee_rt = 2.0 * BASE_FEE_BPS  # both sides
    reserve_bps = 3.0
    safety_bps = 1.0
    skip_floor = expected_fee_rt + reserve_bps + safety_bps  # ~8 bps
    full_floor = skip_floor + 0.25 * expected_fee_rt  # mild full step

    models: dict[str, Any] = {}
    for substrate in ("current_live", "entry_pack"):
        rows = train_rows_by_variant.get(substrate, [])
        model = fit_ridge(rows, target="gross_bps")
        if model is None:
            print(f"fee_hurdle skip: insufficient train rows on {substrate}", flush=True)
            continue
        models[substrate] = model.to_dict()
        # Mild quantile nudge from train predictions if available.
        preds = np.asarray([model.predict(r) for r in rows], dtype=np.float64)
        skip_below = float(max(skip_floor, np.quantile(preds, 0.35))) if len(preds) else skip_floor
        full_above = float(max(full_floor, np.quantile(preds, 0.60))) if len(preds) else full_floor
        if full_above <= skip_below:
            full_above = skip_below + 2.0

        for rule_name, fn, meta in (
            (
                f"fee_hurdle_on_{substrate}",
                make_hurdle_fn(model, skip_below=skip_below, full_above=full_above),
                {
                    "skip_below_bps": skip_below,
                    "full_above_bps": full_above,
                    "expected_fee_rt_bps": expected_fee_rt,
                    "reserve_bps": reserve_bps,
                    "safety_bps": safety_bps,
                },
            ),
            (
                f"ev_skip_on_{substrate}",
                make_ev_skip_fn(model, skip_below=expected_fee_rt),
                {"skip_below_bps": expected_fee_rt, "rule": "skip if pred_gross < RT fee"},
            ),
        ):
            results[rule_name] = {
                "kind": "filter",
                "substrate": substrate,
                "meta": meta,
                "by_profile": {},
            }
            for pname, fmode, fee in PROFILES:
                print(f"\n-- {rule_name} / {pname} --", flush=True)
                t1 = time.perf_counter()
                res, mets = run_variant(
                    substrate,
                    pairs,
                    loaded,
                    btc_mid=btc_mid,
                    fee_bps=fee,
                    fill_mode=fmode,
                    entry_size_mult=fn,
                )
                mets["_fee_bps"] = fee
                train_m = window_slice(mets, res, TRAIN_START, TRAIN_END)
                hold_m = window_slice(mets, res, HOLDOUT_START, HOLDOUT_END)
                results[rule_name]["by_profile"][pname] = {
                    "fill_mode": fmode,
                    "fee_bps": fee,
                    "full": {k: v for k, v in mets.items() if not str(k).startswith("_")},
                    "train": train_m,
                    "holdout": hold_m,
                }
                print(
                    f"  holdout net=${hold_m['net_pnl_usd']:.2f} DD={hold_m['max_dd_usd']:.2f} "
                    f"fills={hold_m['fills']} ({time.perf_counter() - t1:.1f}s)",
                    flush=True,
                )

    # --- Rolling monthly windows (optimistic fee2) on key variants ---
    months = (
        ("2026-01", "2026-01-01", "2026-02-01"),
        ("2026-02", "2026-02-01", "2026-03-01"),
        ("2026-03", "2026-03-01", "2026-04-01"),
    )
    rolling: dict[str, Any] = {}
    roll_keys = [
        k
        for k in results
        if k in ("current_live", "entry_pack", "timeout_30")
        or k.startswith("fee_hurdle_")
        or k.startswith("ev_skip_")
    ]
    for vname in roll_keys:
        # Reconstruct size_mult if needed
        fn = None
        substrate = vname
        if vname.startswith("fee_hurdle_on_"):
            substrate = vname.replace("fee_hurdle_on_", "")
            meta = results[vname]["meta"]
            model = RidgeModel(
                intercept=models[substrate]["intercept"],
                coef=tuple(models[substrate]["coef"]),
                l2=models[substrate]["l2"],
                validation_mae=models[substrate]["validation_mae"],
            )
            fn = make_hurdle_fn(
                model,
                skip_below=float(meta["skip_below_bps"]),
                full_above=float(meta["full_above_bps"]),
            )
        elif vname.startswith("ev_skip_on_"):
            substrate = vname.replace("ev_skip_on_", "")
            meta = results[vname]["meta"]
            model = RidgeModel(
                intercept=models[substrate]["intercept"],
                coef=tuple(models[substrate]["coef"]),
                l2=models[substrate]["l2"],
                validation_mae=models[substrate]["validation_mae"],
            )
            fn = make_ev_skip_fn(model, skip_below=float(meta["skip_below_bps"]))
        res, mets = run_variant(
            substrate if vname.startswith(("fee_hurdle_", "ev_skip_")) else vname,
            pairs,
            loaded,
            btc_mid=btc_mid,
            fee_bps=BASE_FEE_BPS,
            fill_mode="bar_low",
            entry_size_mult=fn,
        )
        mets["_fee_bps"] = BASE_FEE_BPS
        rolling[vname] = {
            label: window_slice(mets, res, a, b) for label, a, b in months
        }

    # --- Leaderboard / recommendation ---
    def holdout_pair(vname: str) -> tuple[float, float, float, float]:
        bp = results[vname]["by_profile"]
        opt = bp["optimistic"]["holdout"]
        ll = bp["live_like"]["holdout"]
        return (
            float(opt["net_pnl_usd"]),
            float(opt["max_dd_usd"]),
            float(ll["net_pnl_usd"]),
            float(ll["max_dd_usd"]),
        )

    baseline = "current_live"
    b_opt, b_dd, b_ll, b_lldd = holdout_pair(baseline)
    leaderboard = []
    for vname in results:
        o, odd, ll, lldd = holdout_pair(vname)
        dual = (o > b_opt and ll > b_ll) if vname != baseline else False
        # Prefer better DD when nets are close
        score = (ll - b_ll) + 0.35 * (o - b_opt) + 0.15 * ((lldd - b_lldd) + (odd - b_dd))
        leaderboard.append(
            {
                "variant": vname,
                "holdout_optimistic_net": o,
                "holdout_optimistic_dd": odd,
                "holdout_live_like_net": ll,
                "holdout_live_like_dd": lldd,
                "holdout_fee_stress_net": float(
                    results[vname]["by_profile"]["fee_stress"]["holdout"]["net_pnl_usd"]
                ),
                "dual_beats_current": dual,
                "score": float(score),
                "fills_opt_holdout": int(results[vname]["by_profile"]["optimistic"]["holdout"]["fills"]),
                "fills_ll_holdout": int(results[vname]["by_profile"]["live_like"]["holdout"]["fills"]),
            }
        )
    leaderboard.sort(key=lambda r: (r["dual_beats_current"], r["score"], r["holdout_live_like_net"]), reverse=True)

    dual_winners = [r for r in leaderboard if r["dual_beats_current"]]
    if dual_winners:
        recommended = dual_winners[0]["variant"]
        action = "switch"
        confidence = "medium"
        rationale = (
            f"{recommended} dual-beats current_live on holdout optimistic and live_like proxies."
        )
    else:
        recommended = baseline
        action = "keep_current"
        confidence = "medium-low"
        rationale = (
            "No challenger dual-beats current on holdout optimistic + live_like. "
            "Keep deployed spot knobs."
        )
    # Downgrade confidence for missing Q2/Q3.
    if data_inv["missing_2026_quarters"]:
        confidence = "low" if action == "switch" else "medium-low"
        rationale += (
            f" Data limited to local {data_inv['local_2026_quarters']} "
            f"(missing {data_inv['missing_2026_quarters']})."
        )

    recommendation = {
        "action": action,
        "recommended_variant": recommended,
        "confidence": confidence,
        "rationale": rationale,
        "dual_beat_required": True,
        "live_change_authorized": False,
        "note": "Research-only; do not restart spot live until user authorizes a pick.",
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_window": {
            "full": [FULL_START, FULL_END],
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [HOLDOUT_START, HOLDOUT_END],
        },
        "live_config": live_cfg,
        "data_inventory": data_inv,
        "pairs_loaded": pairs,
        "skipped_pairs": skipped,
        "profiles": {
            pname: {"fill_mode": fmode, "fee_bps": fee} for pname, fmode, fee in PROFILES
        },
        "models": models,
        "results": results,
        "rolling_optimistic": rolling,
        "leaderboard": leaderboard,
        "recommendation": recommendation,
        "elapsed_s": time.time() - t0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_json_default))
    write_md(payload)
    write_notebook(payload)
    print("\n=== Recommendation ===", flush=True)
    print(json.dumps(recommendation, indent=2), flush=True)
    print(f"wrote {OUT_JSON}\n{OUT_MD}\n{OUT_NB}", flush=True)
    return payload


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _fmt_row(m: Mapping[str, Any]) -> str:
    return (
        f"{float(m.get('net_pnl_usd', 0)):.2f} / {float(m.get('max_dd_usd', 0)):.2f} / "
        f"{int(m.get('fills', 0))} / fees={float(m.get('fees_usd', 0)):.2f}"
    )


def write_md(payload: dict[str, Any]) -> None:
    rec = payload["recommendation"]
    live = payload["live_config"]
    data = payload["data_inventory"]
    lines = [
        "# Spot strategy simulation campaign",
        "",
        f"**Generated:** {payload['generated_at']}  ",
        f"**Data window:** {payload['data_window']['full'][0]} → {payload['data_window']['full'][1]} "
        f"(train {payload['data_window']['train'][0]}→{payload['data_window']['train'][1]}, "
        f"holdout {payload['data_window']['holdout'][0]}→{payload['data_window']['holdout'][1]})  ",
        f"**Recommendation:** `{rec['action']}` → **{rec['recommended_variant']}** "
        f"(confidence={rec['confidence']})  ",
        f"**Live change:** none (research-only)  ",
        "",
        "## Verdict",
        "",
        rec["rationale"],
        "",
        "## Current spot live knobs",
        "",
        f"- Profile: `{live['profile']}`",
        f"- Execution pairs: {', '.join(live['execution_pairs'])}",
        f"- Research proxies: {', '.join(live['research_proxy_pairs'])}",
        f"- Bankroll / risk: equity=${live['equity_usd']:g}, risk_bps={live['risk_bps']:g}, "
        f"max_notional={live['max_notional']}, max_pos={live['max_positions']}, "
        f"max_daily_loss=${live['max_daily_loss_usd']:g}",
        f"- Depth band: min={live['profile_min_depth']}, max={live['profile_max_depth']}",
        f"- Flow: sell_flow_arm={live['sell_flow_arm']}, share≥{live['sell_share_5m_min']}, "
        f"ratio≥{live['sell_vol_ratio_min']}, min_dd_to_arm={live['min_dd_to_arm']}",
        f"- Exit: {live['exit_mode']} +{live['exit_trail_activate_bps']:g}/−{live['exit_trail_bps']:g}, "
        f"timeout={live['exit_horizon_m']}m",
        f"- Fees: {live['fee_note']}",
        "",
        "## Data inventory",
        "",
        f"- Usable window: **{data['usable_window']}** (local `{data['local_2026_quarters']}`)",
        f"- Missing: `{data['missing_2026_quarters']}` — **Q2/Q3 2026 not available** locally or on S3 quarterly",
        f"- S3 OHLCVT complete ends: {data['s3_ohlcvt_complete_ends']}",
        f"- Fill assumptions: {data['fill_model_note']}",
        "",
        "## Holdout leaderboard",
        "",
        "| variant | opt net/DD/fills | live_like net/DD/fills | fee_stress net | dual-beat |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in payload["leaderboard"]:
        v = row["variant"]
        opt = payload["results"][v]["by_profile"]["optimistic"]["holdout"]
        ll = payload["results"][v]["by_profile"]["live_like"]["holdout"]
        lines.append(
            f"| `{v}` | {_fmt_row(opt)} | {_fmt_row(ll)} | "
            f"{row['holdout_fee_stress_net']:.2f} | "
            f"{'yes' if row['dual_beats_current'] else ''} |"
        )
    lines += [
        "",
        "## Full-window snapshot (optimistic fee2)",
        "",
        "| variant | net | DD | fills | fees | fee/gross |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v in payload["results"]:
        m = payload["results"][v]["by_profile"]["optimistic"]["full"]
        fg = m.get("fee_to_gross")
        fg_s = "n/a" if fg is None or (isinstance(fg, float) and not np.isfinite(fg)) else f"{100*fg:.1f}%"
        lines.append(
            f"| `{v}` | {m['net_pnl_usd']:.2f} | {m['max_dd_usd']:.2f} | {m['fills']} | "
            f"{m['fees_usd']:.2f} | {fg_s} |"
        )
    lines += [
        "",
        "## Comparison set",
        "",
        "- `current_live` — deployed vol5_lb48_lvn (flow on, depth 1–3%, trail +8/−4, timeout 15m)",
        "- `entry_pack` — futures-style analogue: sell_flow_arm off, min_depth 0.012",
        "- `timeout_30` / `entry_pack_timeout_30` — cheap timeout ablation",
        "- `fee_hurdle_on_*` — train-frozen ridge on causal arm features; skip / half / full",
        "- `ev_skip_on_*` — mild cleaner: skip if predicted gross < round-trip fee",
        "",
        "## Go-live",
        "",
        f"- **Action:** `{rec['action']}`",
        f"- **Variant:** `{rec['recommended_variant']}`",
        f"- **Confidence:** {rec['confidence']}",
        f"- {rec['note']}",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def write_notebook(payload: dict[str, Any]) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    rec = payload["recommendation"]
    cells = [
        nbf.v4.new_markdown_cell(
            "# Spot strategy simulation campaign\n\n"
            f"**Action:** `{rec['action']}` → **{rec['recommended_variant']}** "
            f"(confidence={rec['confidence']})\n\n"
            f"{rec['rationale']}\n\n"
            "Research-only artifact. No live restart."
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\n"
            "p = json.loads((Path('..')/'out'/'spot_strategy_sim.json').read_text())\n"
            "p['recommendation'], p['data_window'], p['live_config']['execution_pairs']"
        ),
        nbf.v4.new_code_cell("p['data_inventory']"),
        nbf.v4.new_code_cell("p['leaderboard']"),
        nbf.v4.new_code_cell(
            "{k: v['by_profile']['optimistic']['holdout'] for k,v in p['results'].items()}"
        ),
        nbf.v4.new_code_cell(
            "{k: v['by_profile']['live_like']['holdout'] for k,v in p['results'].items()}"
        ),
        nbf.v4.new_code_cell("p['rolling_optimistic']"),
        nbf.v4.new_code_cell("p['models']"),
    ]
    values = [
        {
            "recommendation": payload["recommendation"],
            "data_window": payload["data_window"],
            "pairs": payload["live_config"]["execution_pairs"],
        },
        payload["data_inventory"],
        payload["leaderboard"],
        {k: v["by_profile"]["optimistic"]["holdout"] for k, v in payload["results"].items()},
        {k: v["by_profile"]["live_like"]["holdout"] for k, v in payload["results"].items()},
        payload["rolling_optimistic"],
        payload["models"],
    ]
    for i, (cell, value) in enumerate(zip(cells[1:], values), 1):
        cell.execution_count = i
        cell.outputs = [
            nbf.v4.new_output(
                "execute_result",
                data={"text/plain": json.dumps(value, indent=2, default=_json_default)},
                metadata={},
                execution_count=i,
            )
        ]
    nb.cells = cells
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT_NB)


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
