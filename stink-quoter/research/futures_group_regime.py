#!/usr/bin/env python3
"""Group-regime futures research: vol/liquidity packs + group depth/flow knobs.

Offline only — does not touch live systemd / env / pairs.
Train-select group knobs; holdout-score books under calibrated + live_like.
See FUTURES_RESEARCH_PROCESS.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import prepare_fut_pair, resolve_fill_profile, run_futures_backtest

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_group_regime.json"
OUT_EQUITY = OUT_DIR / "futures_group_regime_equity.npz"
OUT_MD = RESEARCH / "FUTURES_GROUP_REGIME.md"
OUT_NB = RESEARCH / "notebooks" / "futures_group_regime.ipynb"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

EXPAND_6: tuple[str, ...] = (
    "PF_DOGEUSD",
    "PF_AVAXUSD",
    "PF_UNIUSD",
    "PF_BCHUSD",
    "PF_XMRUSD",
    "PF_XLMUSD",
)
UNIVERSE_16: tuple[str, ...] = tuple(DEFAULT_LIVE_PF) + EXPAND_6

# Time-boxed depth packs (min_depth per group); max stays 0.03 unless noted.
DEPTH_PACKS: tuple[dict[str, float], ...] = (
    {"majors": 0.01, "mid": 0.01, "thin": 0.01},  # flat control
    {"majors": 0.008, "mid": 0.01, "thin": 0.015},
    {"majors": 0.01, "mid": 0.012, "thin": 0.015},
    {"majors": 0.01, "mid": 0.015, "thin": 0.02},
    {"majors": 0.008, "mid": 0.012, "thin": 0.02},
    {"majors": 0.012, "mid": 0.015, "thin": 0.02},
)
MAX_DEPTH_DEFAULT = 0.03
# Optional thinner-band max for thin names only (paired with best depth pack).
THIN_MAX_DEPTH_OPTS: tuple[float, ...] = (0.03, 0.04)

# Vol-scale alternative: min_depth = clip(k * σ, lo, hi)
VOL_K_GRID: tuple[float, ...] = (8.0, 12.0, 15.0, 18.0, 22.0)
VOL_DEPTH_CLIP = (0.008, 0.02)

MAKER_TOUCH_SENS = (0.5, 0.7, 0.9)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _parse_ts(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(ts.shape[0])
    if n <= max_points:
        return ts.astype(np.int64), eq.astype(np.float64)
    idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    return ts[idx].astype(np.int64), eq[idx].astype(np.float64)


def _run(
    states,
    params,
    *,
    fill_profile: str = "calibrated",
    params_by_pair: dict[str, Any] | None = None,
    maker_touch_p: float | None = None,
):
    pp = params.with_updates(max_positions=1)
    kw: dict[str, Any] = {
        "mode": "both",
        "costs": default_cost_model(),
        "leverage": 1.0,
        "max_positions_global": 1,
        "fill_profile": fill_profile,
        "params_by_pair": params_by_pair,
    }
    if maker_touch_p is not None:
        kw["fill_profile"] = resolve_fill_profile(fill_profile, maker_touch_p=maker_touch_p)
    return run_futures_backtest(states, pp, **kw)


def _symbol_metrics(bars, *, start_ts: int, end_ts: int) -> dict[str, float]:
    close = np.asarray(bars.close, dtype=np.float64)
    vol = np.asarray(bars.volume, dtype=np.float64)
    ts = np.asarray(bars.ts, dtype=np.int64)
    m = (ts >= int(start_ts)) & (ts < int(end_ts))
    close = close[m]
    vol = vol[m]
    ts = ts[m]
    if close.size < 50:
        return {
            "sigma_1m": float("nan"),
            "adv_proxy_usd": float("nan"),
            "median_abs_ret": float("nan"),
            "n_bars": float(close.size),
        }
    rets = np.diff(np.log(np.clip(close, 1e-12, None)))
    rets = rets[np.isfinite(rets)]
    sigma = float(np.std(rets)) if rets.size else float("nan")
    med_abs = float(np.median(np.abs(rets))) if rets.size else float("nan")
    notional = close * np.nan_to_num(vol, nan=0.0)
    n_days = max(1.0, (float(ts[-1] - ts[0]) / 86400.0)) if ts.size > 1 else 1.0
    adv = float(np.nansum(notional) / n_days)
    return {
        "sigma_1m": sigma,
        "adv_proxy_usd": adv,
        "median_abs_ret": med_abs,
        "n_bars": float(close.size),
        "n_days": float(n_days),
    }


def _tertile_labels(values: dict[str, float], *, high_is_majors: bool) -> dict[str, str]:
    """Assign majors / mid / thin by tertiles of a score."""
    items = [(s, v) for s, v in values.items() if np.isfinite(v)]
    items.sort(key=lambda kv: kv[1], reverse=high_is_majors)
    n = len(items)
    if n == 0:
        return {}
    # ~equal thirds; leftovers go to mid then thin.
    n_maj = max(1, n // 3)
    n_thin = max(1, n // 3)
    n_mid = n - n_maj - n_thin
    if n_mid < 1 and n >= 3:
        n_mid = 1
        n_thin = n - n_maj - n_mid
    out: dict[str, str] = {}
    for i, (sym, _) in enumerate(items):
        if i < n_maj:
            out[sym] = "majors"
        elif i < n_maj + n_mid:
            out[sym] = "mid"
        else:
            out[sym] = "thin"
    return out


def build_groupings(metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    adv = {s: float(m["adv_proxy_usd"]) for s, m in metrics.items()}
    sig = {s: float(m["sigma_1m"]) for s, m in metrics.items()}
    # Composite: liquidity ↑ good for majors; vol ↑ pushes toward thin.
    # rank(adv) - rank(sigma) style via z-scores.
    def _z(d: dict[str, float]) -> dict[str, float]:
        vals = np.asarray([d[s] for s in d], dtype=np.float64)
        mu, sd = float(np.nanmean(vals)), float(np.nanstd(vals))
        if not np.isfinite(sd) or sd < 1e-18:
            return {s: 0.0 for s in d}
        return {s: (float(d[s]) - mu) / sd for s in d}

    z_adv, z_sig = _z(adv), _z(sig)
    composite = {s: z_adv[s] - z_sig[s] for s in metrics}

    schemes = {
        "adv_tertiles": {
            "rule": "train ADV proxy tertiles (high→majors, low→thin)",
            "membership": _tertile_labels(adv, high_is_majors=True),
            "score": adv,
            "score_name": "adv_proxy_usd",
        },
        "sigma_tertiles": {
            "rule": "train 1m σ tertiles (low→majors, high→thin)",
            "membership": _tertile_labels(sig, high_is_majors=False),
            "score": sig,
            "score_name": "sigma_1m",
        },
        "liq_vol_composite": {
            "rule": "train z(ADV)−z(σ) tertiles (high→majors)",
            "membership": _tertile_labels(composite, high_is_majors=True),
            "score": composite,
            "score_name": "z_adv_minus_z_sigma",
        },
    }
    return schemes


class StateCache:
    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._bars: dict[str, tuple[Any, Any]] = {}
        self._cache: dict[tuple[str, float, float], Any] = {}

    def load_bars(self, symbol: str):
        if symbol not in self._bars:
            proxy = default_spot_proxy(symbol)
            if proxy:
                PF_TO_SPOT[symbol] = proxy
            bars, funding = load_pf_dense_bars(symbol, start=TRAIN_START, end=HOLDOUT_END)
            self._bars[symbol] = (bars, funding)
        return self._bars[symbol]

    def get(self, symbol: str, *, min_depth: float, max_depth: float = MAX_DEPTH_DEFAULT):
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._cache:
            return self._cache[key]
        bars, funding = self.load_bars(symbol)
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth),
            profile_max_depth=float(max_depth),
        )
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            pp,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._cache[key] = st
        return st

    def book_states(
        self,
        symbols: list[str],
        *,
        min_depth: dict[str, float] | float,
        max_depth: dict[str, float] | float = MAX_DEPTH_DEFAULT,
    ):
        states = []
        for sym in symbols:
            dmin = (
                float(min_depth[sym])
                if isinstance(min_depth, dict)
                else float(min_depth)
            )
            dmax = (
                float(max_depth[sym])
                if isinstance(max_depth, dict)
                else float(max_depth)
            )
            states.append(self.get(sym, min_depth=dmin, max_depth=dmax))
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def _group_depth_map(
    symbols: list[str],
    membership: dict[str, str],
    pack: dict[str, float],
) -> dict[str, float]:
    return {
        s: float(pack.get(membership.get(s, "mid"), pack.get("mid", 0.01)))
        for s in symbols
    }


def _group_max_map(
    symbols: list[str],
    membership: dict[str, str],
    *,
    thin_max: float,
    default_max: float = MAX_DEPTH_DEFAULT,
) -> dict[str, float]:
    return {
        s: float(thin_max if membership.get(s) == "thin" else default_max)
        for s in symbols
    }


def _params_by_pair_for(
    symbols: list[str],
    membership: dict[str, str],
    base_params,
    *,
    flow_mode: str,
    exit_mode: str,
) -> dict[str, Any] | None:
    """Build per-pair overlays. None if identical to base (shared trail)."""
    need: dict[str, Any] = {}
    for sym in symbols:
        g = membership.get(sym, "mid")
        overlays: dict[str, Any] = {}
        if flow_mode == "thin_off" and g == "thin":
            overlays["sell_flow_arm"] = False
        elif flow_mode == "mid_thin_off" and g in ("mid", "thin"):
            overlays["sell_flow_arm"] = False
        elif flow_mode == "all_off":
            overlays["sell_flow_arm"] = False
        elif flow_mode == "thin_looser" and g == "thin":
            overlays["sell_share_5m_min"] = 0.55
            overlays["sell_vol_ratio_min"] = 1.5
        # exit_mode: shared 30 default; majors_15 uses 15m only for majors
        if exit_mode == "majors_15" and g == "majors":
            overlays["exit_horizon_m"] = 15
        elif exit_mode == "all_15":
            overlays["exit_horizon_m"] = 15
        if overlays:
            need[sym] = base_params.with_updates(**overlays)
    return need or None


def score_book(
    cache: StateCache,
    params,
    *,
    label: str,
    symbols: list[str],
    min_depth: dict[str, float] | float,
    max_depth: dict[str, float] | float = MAX_DEPTH_DEFAULT,
    params_by_pair: dict[str, Any] | None = None,
    fill_profiles: tuple[str, ...] = ("calibrated", "live_like"),
    save_equity: bool = False,
    maker_touch_p: float | None = None,
) -> dict[str, Any]:
    train, hold = cache.book_states(symbols, min_depth=min_depth, max_depth=max_depth)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, sts in (("train", train), ("holdout", hold)):
        for fp in fill_profiles:
            res = _run(
                sts,
                params,
                fill_profile=fp,
                params_by_pair=params_by_pair,
                maker_touch_p=maker_touch_p,
            )
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"  {label}/{split_name}/{fp}: fills={m['fills']} "
                f"net=${m['net_pnl_usd']:.2f} maxDD={m['max_dd_usd']:.2f} "
                f"fees=${m['fees_usd']:.2f}",
                flush=True,
            )
    equity: dict[str, Any] = {}
    if save_equity:
        for split_name, sts in (("train", train), ("holdout", hold)):
            res = _run(
                sts, params, fill_profile="calibrated", params_by_pair=params_by_pair
            )
            ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
            equity[split_name] = {
                "ts": ts,
                "equity_usd": eq,
                "final": float(eq[-1]) if len(eq) else 0.0,
            }
    return {
        "label": label,
        "symbols": list(symbols),
        "n": len(symbols),
        "min_depth": (
            {k: float(v) for k, v in min_depth.items()}
            if isinstance(min_depth, dict)
            else float(min_depth)
        ),
        "max_depth": (
            {k: float(v) for k, v in max_depth.items()}
            if isinstance(max_depth, dict)
            else float(max_depth)
        ),
        "params_by_pair_keys": sorted(params_by_pair or {}),
        "scores": scores,
        "equity": equity,
    }


def train_select_depth_pack(
    cache: StateCache,
    params,
    *,
    symbols: list[str],
    membership: dict[str, str],
    packs: tuple[dict[str, float], ...] = DEPTH_PACKS,
) -> dict[str, Any]:
    rows = []
    for pack in packs:
        dmap = _group_depth_map(symbols, membership, pack)
        train, _ = cache.book_states(symbols, min_depth=dmap)
        res = _run(train, params, fill_profile="calibrated")
        m = _metrics(res)
        row = {
            "pack": dict(pack),
            "train_net": m["net_pnl_usd"],
            "train_maxdd": m["max_dd_usd"],
            "train_fills": m["fills"],
            "train_fees": m["fees_usd"],
        }
        rows.append(row)
        print(
            f"  depth_pack {pack}: train net=${m['net_pnl_usd']:.2f} "
            f"DD={m['max_dd_usd']:.2f} fills={m['fills']}",
            flush=True,
        )
    # Prefer higher train net; tie-break better (higher) maxDD.
    rows.sort(key=lambda r: (r["train_net"], r["train_maxdd"]), reverse=True)
    return {"winner": rows[0], "ranked": rows}


def train_select_vol_k(
    cache: StateCache,
    params,
    *,
    symbols: list[str],
    sigma: dict[str, float],
) -> dict[str, Any]:
    rows = []
    lo, hi = VOL_DEPTH_CLIP
    for k in VOL_K_GRID:
        dmap = {
            s: float(np.clip(k * float(sigma.get(s, 0.001)), lo, hi)) for s in symbols
        }
        train, _ = cache.book_states(symbols, min_depth=dmap)
        res = _run(train, params, fill_profile="calibrated")
        m = _metrics(res)
        row = {
            "k": float(k),
            "min_depth": dmap,
            "train_net": m["net_pnl_usd"],
            "train_maxdd": m["max_dd_usd"],
            "train_fills": m["fills"],
            "train_fees": m["fees_usd"],
        }
        rows.append(row)
        print(
            f"  vol_k={k:g}: train net=${m['net_pnl_usd']:.2f} "
            f"DD={m['max_dd_usd']:.2f} fills={m['fills']}",
            flush=True,
        )
    rows.sort(key=lambda r: (r["train_net"], r["train_maxdd"]), reverse=True)
    return {"winner": rows[0], "ranked": rows}


def train_select_flow_exit(
    cache: StateCache,
    params,
    *,
    symbols: list[str],
    membership: dict[str, str],
    depth_map: dict[str, float],
    max_map: dict[str, float] | float,
) -> dict[str, Any]:
    flow_modes = ("baseline", "thin_off", "mid_thin_off", "thin_looser", "all_off")
    exit_modes = ("all_30", "majors_15")  # all_15 only if cheap later
    rows = []
    for flow in flow_modes:
        for exit_m in exit_modes:
            pbp = _params_by_pair_for(
                symbols, membership, params, flow_mode=flow, exit_mode=exit_m
            )
            train, _ = cache.book_states(
                symbols, min_depth=depth_map, max_depth=max_map
            )
            res = _run(train, params, fill_profile="calibrated", params_by_pair=pbp)
            m = _metrics(res)
            row = {
                "flow_mode": flow,
                "exit_mode": exit_m,
                "train_net": m["net_pnl_usd"],
                "train_maxdd": m["max_dd_usd"],
                "train_fills": m["fills"],
                "train_fees": m["fees_usd"],
                "n_overlays": len(pbp or {}),
            }
            rows.append(row)
            print(
                f"  flow={flow} exit={exit_m}: train net=${m['net_pnl_usd']:.2f} "
                f"DD={m['max_dd_usd']:.2f} fills={m['fills']}",
                flush=True,
            )
    rows.sort(key=lambda r: (r["train_net"], r["train_maxdd"]), reverse=True)
    return {"winner": rows[0], "ranked": rows}


def train_loo_marginal(
    cache: StateCache,
    params,
    *,
    symbols: list[str],
    min_depth: dict[str, float] | float,
    max_depth: dict[str, float] | float = MAX_DEPTH_DEFAULT,
    params_by_pair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    train, _ = cache.book_states(symbols, min_depth=min_depth, max_depth=max_depth)
    base = _run(train, params, fill_profile="calibrated", params_by_pair=params_by_pair)
    base_net = float(base.net_pnl_usd)
    out: dict[str, Any] = {"base_net": base_net, "by_symbol": {}}
    by = {st.pair: st for st in train}
    for drop in symbols:
        keep_syms = [s for s in symbols if s != drop]
        keep = [by[s] for s in keep_syms]
        pbp = None
        if params_by_pair:
            pbp = {k: v for k, v in params_by_pair.items() if k in keep_syms}
        res = _run(keep, params, fill_profile="calibrated", params_by_pair=pbp or None)
        marg = base_net - float(res.net_pnl_usd)
        out["by_symbol"][drop] = {
            "net_without": float(res.net_pnl_usd),
            "fills_without": int(res.fills),
            "marginal_net": float(marg),
        }
        print(
            f"  LOO drop {drop}: without=${res.net_pnl_usd:.2f} marg≈${marg:.2f}",
            flush=True,
        )
    return out


def _gate(cand_scores, base_scores, *, fp: str) -> dict[str, Any]:
    return harness.promotion_decision(cand_scores, base_scores, fill_profile=fp)


def _ho(book: dict[str, Any], fp: str) -> dict[str, Any]:
    return ((book.get("scores") or {}).get("holdout") or {}).get(fp) or {}


def write_md(payload: dict[str, Any]) -> str:
    gname = payload["primary_scheme"]
    scheme = payload["groupings"][gname]
    mem = scheme["membership"]
    books = {b["label"]: b for b in payload["books"]}
    base = books["live10_baseline"]
    best = books.get(payload["best_pack_label"]) or books["live10_baseline"]

    def _cell(book, split, fp):
        b = ((book.get("scores") or {}).get(split) or {}).get(fp) or {}
        if b.get("status") != "ok":
            return "—"
        return (
            f"{b['net_pnl_usd']:.2f} / {b['max_dd_usd']:.2f} / "
            f"{b['sharpe_like']:.2f} / {b['fills']} / {b['fees_usd']:.2f}"
        )

    lines = [
        "# Futures group regime",
        "",
        "**Scope:** partition live10 + expand6 by vol/liquidity; group-tuned depth "
        "(shared trail +8/−4, max_pos=1). Offline only — no live deploy.",
        "",
        f"- **Train:** {TRAIN_START} → {TRAIN_END}",
        f"- **Holdout:** {TRAIN_END} → {HOLDOUT_END}",
        "- **Params:** equity $100, max_pos=1, trail +8/−4, **exit_horizon_m=30**, "
        "LVN depth baseline [0.01, 0.03]",
        "- **Fill profiles:** `calibrated` + `live_like` (always)",
        f"- **Primary grouping:** `{gname}` — {scheme['rule']}",
        "",
        "## Groups",
        "",
        f"Metrics on **train** window: 1m log-return σ, ADV proxy "
        f"(Σ close×volume / days), median |ret|.",
        "",
        "| symbol | group | σ_1m | ADV proxy $/day | med\\|ret\\| | live? |",
        "|--------|-------|-----:|----------------:|----------:|:-----:|",
    ]
    metrics = payload["metrics"]
    for sym in payload["universe"]:
        m = metrics.get(sym) or {}
        g = mem.get(sym, "?")
        live = "Y" if sym in DEFAULT_LIVE_PF else ""
        lines.append(
            f"| {sym} | {g} | {m.get('sigma_1m', float('nan')):.6f} | "
            f"{m.get('adv_proxy_usd', float('nan')):,.0f} | "
            f"{m.get('median_abs_ret', float('nan')):.6f} | {live} |"
        )

    by_g: dict[str, list[str]] = {"majors": [], "mid": [], "thin": []}
    for sym, g in mem.items():
        by_g.setdefault(g, []).append(sym)
    lines += ["", "### Membership summary", ""]
    for g in ("majors", "mid", "thin"):
        lines.append(f"- **{g}:** {', '.join(by_g.get(g) or []) or '(none)'}")

    lines += [
        "",
        "## Alternative groupings tried",
        "",
        "| scheme | majors | mid | thin |",
        "|--------|--------|-----|------|",
    ]
    for name, sch in payload["groupings"].items():
        mm = sch["membership"]
        bags: dict[str, list[str]] = {"majors": [], "mid": [], "thin": []}
        for s, g in mm.items():
            bags.setdefault(g, []).append(s.replace("PF_", "").replace("USD", ""))
        mark = " **(primary)**" if name == gname else ""
        lines.append(
            f"| `{name}`{mark} | {', '.join(bags['majors'])} | "
            f"{', '.join(bags['mid'])} | {', '.join(bags['thin'])} |"
        )

    sel = payload["selection"]
    lines += [
        "",
        "## Train-selected knobs",
        "",
        f"- **Depth pack (primary scheme):** {sel['depth_pack']['winner']['pack']} "
        f"(train net ${sel['depth_pack']['winner']['train_net']:.2f})",
        f"- **Vol-scaled k (alt):** k={sel['vol_scale']['winner']['k']} "
        f"(train net ${sel['vol_scale']['winner']['train_net']:.2f})",
        f"- **Flow/exit (on best depth):** flow=`{sel['flow_exit']['winner']['flow_mode']}`, "
        f"exit=`{sel['flow_exit']['winner']['exit_mode']}` "
        f"(train net ${sel['flow_exit']['winner']['train_net']:.2f})",
        f"- **Thin max_depth:** {sel.get('thin_max_depth', MAX_DEPTH_DEFAULT)}",
        "",
        "## Book comparison",
        "",
        "Cells: `net / maxDD / sharpe / fills / fees`.",
        "",
        "| book | n | calibrated train | calibrated holdout | live_like holdout |",
        "|------|--:|------------------|--------------------|-------------------|",
    ]
    for book in payload["books"]:
        lines.append(
            f"| {book['label']} | {book['n']} | {_cell(book, 'train', 'calibrated')} | "
            f"{_cell(book, 'holdout', 'calibrated')} | "
            f"{_cell(book, 'holdout', 'live_like')} |"
        )

    base_cal = _ho(base, "calibrated")
    best_cal = _ho(best, "calibrated")
    base_ll = _ho(base, "live_like")
    best_ll = _ho(best, "live_like")
    gate_cal = payload["gates"]["calibrated"]
    gate_ll = payload["gates"]["live_like"]

    lines += [
        "",
        "## Holdout vs live10 baseline",
        "",
        f"- **Best pack:** `{payload['best_pack_label']}`",
        f"- **Calibrated baseline:** net ${base_cal.get('net_pnl_usd', float('nan')):.2f} / "
        f"maxDD ${base_cal.get('max_dd_usd', float('nan')):.2f} / "
        f"fees ${base_cal.get('fees_usd', float('nan')):.2f} / "
        f"fills {base_cal.get('fills', 0)}",
        f"- **Calibrated best:** net ${best_cal.get('net_pnl_usd', float('nan')):.2f} / "
        f"maxDD ${best_cal.get('max_dd_usd', float('nan')):.2f} / "
        f"fees ${best_cal.get('fees_usd', float('nan')):.2f} / "
        f"fills {best_cal.get('fills', 0)}",
        f"- **Δ cal net / maxDD:** "
        f"${best_cal.get('net_pnl_usd', 0) - base_cal.get('net_pnl_usd', 0):+.2f} / "
        f"${best_cal.get('max_dd_usd', 0) - base_cal.get('max_dd_usd', 0):+.2f}",
        f"- **Calibrated gate:** {'PASS' if gate_cal.get('promote') else 'FAIL'} — "
        f"{gate_cal.get('reason')}",
        f"- **live_like baseline:** ${base_ll.get('net_pnl_usd', float('nan')):.2f} / "
        f"{base_ll.get('max_dd_usd', float('nan')):.2f}",
        f"- **live_like best:** ${best_ll.get('net_pnl_usd', float('nan')):.2f} / "
        f"{best_ll.get('max_dd_usd', float('nan')):.2f}",
        f"- **live_like gate:** {'PASS' if gate_ll.get('promote') else 'FAIL'} — "
        f"{gate_ll.get('reason')}",
        f"- **Live promote:** **{payload['verdict_live']}**",
        "",
    ]

    if payload.get("sensitivity"):
        lines += [
            "## Sensitivity (maker_touch_p ∈ {0.5, 0.7, 0.9}, calibrated)",
            "",
            "| pack | p | holdout net | maxDD | fills | fees | vs baseline gate |",
            "|------|--:|------------:|------:|------:|-----:|:----------------:|",
        ]
        for row in payload["sensitivity"]:
            lines.append(
                f"| {row['label']} | {row['maker_touch_p']} | "
                f"{row['holdout_net']:.2f} | {row['holdout_maxdd']:.2f} | "
                f"{row['fills']} | {row['fees']:.2f} | "
                f"{'Y' if row['gate_pass'] else 'N'} |"
            )

    loo = payload.get("loo") or {}
    if loo.get("by_symbol"):
        lines += [
            "",
            "## LOO marginal (train, calibrated, on expanded+group pack)",
            "",
            "| symbol | marginal_net | net_without |",
            "|--------|-------------:|------------:|",
        ]
        for sym, row in sorted(
            loo["by_symbol"].items(),
            key=lambda kv: float(kv[1]["marginal_net"]),
        ):
            lines.append(
                f"| {sym} | {row['marginal_net']:.2f} | {row['net_without']:.2f} |"
            )

    lines += [
        "",
        "## Verdict",
        "",
        payload.get("interpretation") or "(see run)",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd /home/dev/dev/lab/stink-quoter",
        "PYTHONPATH=/home/dev/dev/lab/stink-quoter \\",
        "  /home/dev/.venvs/dev/bin/python research/futures_group_regime.py",
        "```",
        "",
        f"- JSON: [`out/{OUT_JSON.name}`](out/{OUT_JSON.name})",
        f"- Equity NPZ: [`out/{OUT_EQUITY.name}`](out/{OUT_EQUITY.name})",
        f"- Notebook: [`notebooks/{OUT_NB.name}`](notebooks/{OUT_NB.name})",
        "",
        f"_Generated {payload.get('generated_at', '')}_",
        "",
    ]
    return "\n".join(lines)


def build_interpretation(payload: dict[str, Any]) -> str:
    books = {b["label"]: b for b in payload["books"]}
    base = books["live10_baseline"]
    best = books[payload["best_pack_label"]]
    bc, bl = _ho(base, "calibrated"), _ho(base, "live_like")
    hc, hl = _ho(best, "calibrated"), _ho(best, "live_like")
    d_cal = float(hc["net_pnl_usd"]) - float(bc["net_pnl_usd"])
    d_ll = float(hl["net_pnl_usd"]) - float(bl["net_pnl_usd"])
    g_cal = payload["gates"]["calibrated"].get("promote")
    g_ll = payload["gates"]["live_like"].get("promote")
    parts = [
        f"Best pack `{payload['best_pack_label']}` under grouping "
        f"`{payload['primary_scheme']}`: calibrated holdout "
        f"${hc['net_pnl_usd']:.2f}/{hc['max_dd_usd']:.2f} "
        f"(Δnet ${d_cal:+.2f} vs live10 ${bc['net_pnl_usd']:.2f}/{bc['max_dd_usd']:.2f}); "
        f"live_like ${hl['net_pnl_usd']:.2f}/{hl['max_dd_usd']:.2f} "
        f"(Δnet ${d_ll:+.2f} vs ${bl['net_pnl_usd']:.2f}/{bl['max_dd_usd']:.2f})."
    ]
    if g_cal and g_ll:
        parts.append(
            "Both calibrated and live_like holdout gates PASS vs live10 — "
            "still require paper soak + N≥30 fill refit before any live pairs/depth change."
        )
    elif g_cal and not g_ll:
        parts.append(
            "Calibrated gate alone is not enough: live_like fails → "
            "**NO LIVE PROMOTE** (research-only)."
        )
    else:
        parts.append(
            "Holdout gates do not clear vs live10 under the required fill profiles → "
            "**NO LIVE PROMOTE**; keep live on current 10 + 30m timeout."
        )
    if payload.get("alt_scheme_note"):
        parts.append(payload["alt_scheme_note"])
    return " ".join(parts)


def _nb_md(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")],
    }


def _nb_code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")],
    }


def write_notebook(payload: dict[str, Any]) -> None:
    """Write a results notebook that loads JSON/NPZ (no re-sim; no nbformat dep)."""
    cells: list[dict[str, Any]] = [
        _nb_md(
            "# Futures group regime\n\n"
            "Offline group-tuned depth / flow packs vs live10 baseline.\n\n"
            "- Params: equity $100, max_pos=1, trail +8/−4, **exit_horizon_m=30**\n"
            "- Primary: `fill_profile=calibrated` (+ `live_like`)\n"
            "- Windows: train 2026-01-01→02-15 / holdout 02-15→04-01\n"
            "- Artifacts: [`FUTURES_GROUP_REGIME.md`](../FUTURES_GROUP_REGIME.md), "
            "[`out/futures_group_regime.json`](../out/futures_group_regime.json)\n\n"
            "**Live deploy unchanged** — research only.\n"
        ),
        _nb_code(
            "from pathlib import Path\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import display\n\n"
            "ROOT = Path('..').resolve()\n"
            "OUT = ROOT / 'out'\n"
            "payload = json.loads((OUT / 'futures_group_regime.json').read_text())\n"
            "eq = np.load(OUT / 'futures_group_regime_equity.npz')\n\n"
            "print('generated:', payload['generated_at'])\n"
            "print('elapsed_s:', payload['elapsed_s'])\n"
            "print('primary_scheme:', payload['primary_scheme'])\n"
            "print('best_pack:', payload['best_pack_label'])\n"
            "print('verdict_live:', payload['verdict_live'])\n"
            "print()\n"
            "print(payload['interpretation'])\n"
        ),
        _nb_md("## Group membership + metrics\n"),
        _nb_code(
            "scheme = payload['groupings'][payload['primary_scheme']]\n"
            "rows = []\n"
            "for sym in payload['universe']:\n"
            "    m = payload['metrics'][sym]\n"
            "    rows.append({\n"
            "        'symbol': sym,\n"
            "        'group': scheme['membership'].get(sym),\n"
            "        'sigma_1m': m['sigma_1m'],\n"
            "        'adv_proxy_usd': m['adv_proxy_usd'],\n"
            "        'median_abs_ret': m['median_abs_ret'],\n"
            "        'live': sym in payload['live10'],\n"
            "    })\n"
            "df_g = pd.DataFrame(rows).sort_values(\n"
            "    ['group', 'adv_proxy_usd'], ascending=[True, False]\n"
            ")\n"
            "display(df_g)\n"
        ),
        _nb_md("## Book scorecard\n"),
        _nb_code(
            "rows = []\n"
            "for book in payload['books']:\n"
            "    for split in ('train', 'holdout'):\n"
            "        for fp in ('calibrated', 'live_like'):\n"
            "            m = book['scores'][split].get(fp) or {}\n"
            "            if m.get('status') != 'ok':\n"
            "                continue\n"
            "            rows.append({\n"
            "                'book': book['label'],\n"
            "                'n': book['n'],\n"
            "                'split': split,\n"
            "                'fill': fp,\n"
            "                'net': m['net_pnl_usd'],\n"
            "                'maxDD': m['max_dd_usd'],\n"
            "                'sharpe': m['sharpe_like'],\n"
            "                'fills': m['fills'],\n"
            "                'fees': m['fees_usd'],\n"
            "            })\n"
            "df = pd.DataFrame(rows)\n"
            "piv = df[df.split=='holdout'].pivot_table(\n"
            "    index='book', columns='fill',\n"
            "    values=['net', 'maxDD', 'fees', 'fills']\n"
            ")\n"
            "display(piv)\n"
            "display(\n"
            "    df[df.split=='holdout'].sort_values(\n"
            "        ['fill', 'net'], ascending=[True, False]\n"
            "    )\n"
            ")\n"
        ),
        _nb_md("## Equity: baseline vs best (calibrated)\n"),
        _nb_code(
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)\n"
            "for ax, split in zip(axes, ('train', 'holdout')):\n"
            "    for label, color in (\n"
            "        ('live10_baseline', 'C0'),\n"
            "        (payload['best_pack_label'], 'C1'),\n"
            "    ):\n"
            "        key = f'{label}__{split}'\n"
            "        ts_k, eq_k = f'{key}_ts', f'{key}_eq'\n"
            "        if ts_k in eq.files:\n"
            "            ts = eq[ts_k]\n"
            "            y = eq[eq_k]\n"
            "            t = pd.to_datetime(ts, unit='s', utc=True)\n"
            "            ax.plot(t, y, label=label, color=color)\n"
            "    ax.set_title(split)\n"
            "    ax.legend()\n"
            "    ax.set_ylabel('equity $')\n"
            "    ax.grid(True, alpha=0.3)\n"
            "fig.autofmt_xdate()\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        _nb_md("## Fees / TC drag (holdout)\n"),
        _nb_code(
            "h = df[df.split=='holdout'].copy()\n"
            "h['fee_per_fill'] = h['fees'] / h['fills'].clip(lower=1)\n"
            "display(\n"
            "    h.pivot_table(\n"
            "        index='book', columns='fill',\n"
            "        values=['fees', 'fills', 'fee_per_fill', 'net'],\n"
            "    )\n"
            ")\n"
        ),
    ]
    if payload.get("sensitivity"):
        cells.append(_nb_md("## Maker-touch sensitivity\n"))
        cells.append(
            _nb_code("sens = pd.DataFrame(payload['sensitivity'])\n" "display(sens)\n")
        )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote notebook → {OUT_NB}", flush=True)


def run(*, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    universe = list(UNIVERSE_16)
    live10 = list(DEFAULT_LIVE_PF)
    expand = list(EXPAND_6)

    print("=== Load bars + metrics ===", flush=True)
    # Match experiments._load_states btc_mid (mid-index, not median) for profile scale parity.
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = (
        float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    )
    cache = StateCache(params, btc_mid=btc_mid)

    train_ts0, train_ts1 = _parse_ts(TRAIN_START), _parse_ts(TRAIN_END)
    metrics: dict[str, dict[str, float]] = {}
    for sym in universe:
        bars, _ = cache.load_bars(sym)
        metrics[sym] = _symbol_metrics(bars, start_ts=train_ts0, end_ts=train_ts1)
        print(
            f"  {sym}: σ={metrics[sym]['sigma_1m']:.6f} "
            f"ADV≈${metrics[sym]['adv_proxy_usd']:,.0f}",
            flush=True,
        )

    groupings = build_groupings(metrics)
    # Primary = ADV tertiles; if that fails gates we still score composite + vol-scale.
    primary = "adv_tertiles"
    mem = groupings[primary]["membership"]
    print(f"=== Primary grouping {primary}: {mem} ===", flush=True)

    # --- Train-select knobs on expanded 16 ---
    print("=== Train-select depth packs (expanded16) ===", flush=True)
    depth_sel = train_select_depth_pack(
        cache, params, symbols=universe, membership=mem
    )
    best_pack = depth_sel["winner"]["pack"]
    depth_map = _group_depth_map(universe, mem, best_pack)

    # Thin max_depth cheap probe on train
    print("=== Train-select thin max_depth ===", flush=True)
    thin_max_rows = []
    for tmax in THIN_MAX_DEPTH_OPTS:
        mx = _group_max_map(universe, mem, thin_max=tmax)
        train, _ = cache.book_states(universe, min_depth=depth_map, max_depth=mx)
        res = _run(train, params, fill_profile="calibrated")
        m = _metrics(res)
        thin_max_rows.append(
            {
                "thin_max": tmax,
                "train_net": m["net_pnl_usd"],
                "train_maxdd": m["max_dd_usd"],
                "train_fills": m["fills"],
            }
        )
        print(f"  thin_max={tmax}: train net=${m['net_pnl_usd']:.2f}", flush=True)
    thin_max_rows.sort(key=lambda r: (r["train_net"], r["train_maxdd"]), reverse=True)
    thin_max = float(thin_max_rows[0]["thin_max"])
    max_map = _group_max_map(universe, mem, thin_max=thin_max)

    print("=== Train-select vol-scaled depth (alt) ===", flush=True)
    sigma = {s: float(metrics[s]["sigma_1m"]) for s in universe}
    vol_sel = train_select_vol_k(cache, params, symbols=universe, sigma=sigma)

    print("=== Train-select flow/exit on best group depth ===", flush=True)
    flow_sel = train_select_flow_exit(
        cache,
        params,
        symbols=universe,
        membership=mem,
        depth_map=depth_map,
        max_map=max_map,
    )
    flow_w = flow_sel["winner"]
    pbp_best = _params_by_pair_for(
        universe,
        mem,
        params,
        flow_mode=flow_w["flow_mode"],
        exit_mode=flow_w["exit_mode"],
    )

    # Majors / mid+majors packs from membership
    majors = [s for s in universe if mem.get(s) == "majors"]
    mid = [s for s in universe if mem.get(s) == "mid"]
    thin = [s for s in universe if mem.get(s) == "thin"]
    majors_mid = majors + mid

    # Flat depth helpers
    flat = 0.01

    books: list[dict[str, Any]] = []

    def add_book(label, symbols, min_d, max_d=MAX_DEPTH_DEFAULT, pbp=None, equity=False):
        print(f"=== Score book {label} (n={len(symbols)}) ===", flush=True)
        b = score_book(
            cache,
            params,
            label=label,
            symbols=list(symbols),
            min_depth=min_d,
            max_depth=max_d,
            params_by_pair=pbp,
            save_equity=equity,
        )
        books.append(b)
        return b

    # Required designs
    add_book("live10_baseline", live10, flat, equity=True)
    live10_dmap = {s: depth_map[s] for s in live10}
    live10_mx = {s: max_map[s] for s in live10}
    add_book("live10_group_depth", live10, live10_dmap, live10_mx, equity=True)
    add_book("expanded16_flat", universe, flat, equity=True)
    add_book(
        "expanded16_group_depth",
        universe,
        depth_map,
        max_map,
        equity=True,
    )
    add_book(
        "expanded16_group_tuned",
        universe,
        depth_map,
        max_map,
        pbp=pbp_best,
        equity=True,
    )
    # Vol-scaled alternative on expanded
    vol_d = vol_sel["winner"]["min_depth"]
    add_book("expanded16_vol_scaled", universe, vol_d, equity=True)
    add_book("majors_only", majors, {s: depth_map[s] for s in majors}, equity=True)
    add_book(
        "majors_mid",
        majors_mid,
        {s: depth_map[s] for s in majors_mid},
        {s: max_map[s] for s in majors_mid},
        equity=True,
    )

    # LOO on expanded group-depth (train) → drop chronic losers
    print("=== LOO on expanded16_group_depth ===", flush=True)
    loo = train_loo_marginal(
        cache, params, symbols=universe, min_depth=depth_map, max_depth=max_map
    )
    losers = [
        s
        for s, row in loo["by_symbol"].items()
        if float(row["marginal_net"]) < -0.25
    ]
    drop_syms = [s for s in universe if s not in losers]
    if losers:
        add_book(
            "expanded_drop_loo_losers",
            drop_syms,
            {s: depth_map[s] for s in drop_syms},
            {s: max_map[s] for s in drop_syms},
            equity=True,
        )
    else:
        print("  no LOO losers below -0.25 marginal", flush=True)

    # Alt scheme: if no primary pack clears calibrated gate, try other groupings.
    base_scores = books[0]["scores"]
    primary_cands = [
        b
        for b in books
        if b["label"]
        in (
            "live10_group_depth",
            "expanded16_group_depth",
            "expanded16_group_tuned",
            "expanded16_vol_scaled",
            "majors_only",
            "majors_mid",
            "expanded_drop_loo_losers",
            "expanded16_flat",
        )
    ]
    alt_note = ""
    alt_scheme = "liq_vol_composite"
    any_primary_cal = any(
        _gate(b["scores"], base_scores, fp="calibrated").get("promote")
        for b in primary_cands
    )
    if not any_primary_cal:
        print(f"=== Alt grouping {alt_scheme} depth retune ===", flush=True)
        mem2 = groupings[alt_scheme]["membership"]
        depth_sel2 = train_select_depth_pack(
            cache, params, symbols=universe, membership=mem2
        )
        pack2 = depth_sel2["winner"]["pack"]
        dmap2 = _group_depth_map(universe, mem2, pack2)
        b_alt = add_book(
            "expanded16_alt_composite_depth",
            universe,
            dmap2,
            equity=True,
        )
        # Also live10 under alt
        add_book(
            "live10_alt_composite_depth",
            live10,
            {s: dmap2[s] for s in live10},
            equity=False,
        )
        alt_note = (
            f"No primary ADV pack cleared calibrated gate; also scored "
            f"`{alt_scheme}` depth pack {pack2} "
            f"(holdout cal ${_ho(b_alt, 'calibrated').get('net_pnl_usd', float('nan')):.2f})."
        )
        # sigma scheme light check: only expanded depth
        print("=== Alt grouping sigma_tertiles depth retune ===", flush=True)
        mem3 = groupings["sigma_tertiles"]["membership"]
        depth_sel3 = train_select_depth_pack(
            cache, params, symbols=universe, membership=mem3
        )
        pack3 = depth_sel3["winner"]["pack"]
        dmap3 = _group_depth_map(universe, mem3, pack3)
        add_book(
            "expanded16_alt_sigma_depth",
            universe,
            dmap3,
            equity=True,
        )
    else:
        # Still document alternatives lightly via vol-scale already scored;
        # optional alt books from prior run may exist when primary already passes.
        alt_note = (
            "Primary ADV grouping produced at least one calibrated-gate pack "
            "(flat expand); composite/σ depth retunes skipped."
        )

    # Pick overall best: dual-gate > calibrated-gate > else max cal holdout net
    cands = [b for b in books if b["label"] != "live10_baseline"]
    base_scores = books[0]["scores"]

    def rank_key(b):
        ho = _ho(b, "calibrated")
        return (float(ho.get("net_pnl_usd", -1e9)), float(ho.get("max_dd_usd", -1e9)))

    dual, cal_only = [], []
    for b in cands:
        gc = _gate(b["scores"], base_scores, fp="calibrated")
        gl = _gate(b["scores"], base_scores, fp="live_like")
        if gc.get("promote") and gl.get("promote"):
            dual.append(b)
        elif gc.get("promote"):
            cal_only.append(b)
    if dual:
        best = max(dual, key=rank_key)
        selection_tier = "dual"
    elif cal_only:
        best = max(cal_only, key=rank_key)
        selection_tier = "calibrated_only"
    else:
        best = max(cands, key=rank_key)
        selection_tier = "none"

    gate_cal = _gate(best["scores"], base_scores, fp="calibrated")
    gate_ll = _gate(best["scores"], base_scores, fp="live_like")
    both = bool(gate_cal.get("promote") and gate_ll.get("promote"))
    only_cal = bool(gate_cal.get("promote") and not gate_ll.get("promote"))
    if both:
        verdict_live = (
            "SIM INTEREST (both gates) — NO LIVE PROMOTE without paper soak"
        )
    elif only_cal:
        verdict_live = "NO LIVE PROMOTE (calibrated-only pass; live_like fails)"
    else:
        verdict_live = "NO LIVE PROMOTE"

    # Sensitivity for near-promote (calibrated pass or within $2 of baseline net)
    near = []
    base_net = float(_ho(books[0], "calibrated")["net_pnl_usd"])
    for b in cands:
        ho = _ho(b, "calibrated")
        if ho.get("status") != "ok":
            continue
        if _gate(b["scores"], base_scores, fp="calibrated").get("promote") or (
            float(ho["net_pnl_usd"]) >= base_net - 2.0
            and float(ho["max_dd_usd"])
            >= float(_ho(books[0], "calibrated")["max_dd_usd"]) - 0.5
        ):
            near.append(b)
    # Always include best
    if best not in near:
        near.append(best)
    # Cap sensitivity work
    near = near[:4] if not quick else near[:2]

    sensitivity = []
    print("=== Sensitivity maker_touch_p ===", flush=True)
    for b in near:
        # Rebuild states from stored depth maps
        symbols = b["symbols"]
        min_d = b["min_depth"]
        max_d = b.get("max_depth", MAX_DEPTH_DEFAULT)
        # Reconstruct pbp from label heuristics
        pbp = None
        if b["label"] == "expanded16_group_tuned":
            pbp = pbp_best
        train, hold = cache.book_states(symbols, min_depth=min_d, max_depth=max_d)
        for p_touch in MAKER_TOUCH_SENS:
            res = _run(
                hold,
                params,
                fill_profile="calibrated",
                params_by_pair=pbp,
                maker_touch_p=p_touch,
            )
            m = _metrics(res)
            # Baseline at same p
            base_hold = cache.book_states(live10, min_depth=flat)[1]
            bres = _run(
                base_hold,
                params,
                fill_profile="calibrated",
                maker_touch_p=p_touch,
            )
            bm = _metrics(bres)
            net_ok = m["net_pnl_usd"] > bm["net_pnl_usd"]
            dd_ok = m["max_dd_usd"] > bm["max_dd_usd"]
            sensitivity.append(
                {
                    "label": b["label"],
                    "maker_touch_p": p_touch,
                    "holdout_net": m["net_pnl_usd"],
                    "holdout_maxdd": m["max_dd_usd"],
                    "fills": m["fills"],
                    "fees": m["fees_usd"],
                    "baseline_net": bm["net_pnl_usd"],
                    "baseline_maxdd": bm["max_dd_usd"],
                    "gate_pass": bool(net_ok and dd_ok),
                }
            )
            print(
                f"  {b['label']} p={p_touch}: net=${m['net_pnl_usd']:.2f} "
                f"vs base ${bm['net_pnl_usd']:.2f} gate={'Y' if net_ok and dd_ok else 'N'}",
                flush=True,
            )

    # Equity NPZ
    eq_payload: dict[str, np.ndarray] = {}
    for b in books:
        for split, block in (b.get("equity") or {}).items():
            if not block:
                continue
            eq_payload[f"{b['label']}__{split}_ts"] = np.asarray(block["ts"])
            eq_payload[f"{b['label']}__{split}_eq"] = np.asarray(block["equity_usd"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if eq_payload:
        np.savez_compressed(OUT_EQUITY, **eq_payload)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "params": {
            "equity_usd": 100.0,
            "max_positions": 1,
            "exit_trail_activate_bps": 8.0,
            "exit_trail_bps": 4.0,
            "exit_horizon_m": 30,
            "profile_min_depth": 0.01,
            "profile_max_depth": 0.03,
        },
        "live10": live10,
        "expand6": expand,
        "universe": universe,
        "metrics": metrics,
        "groupings": groupings,
        "primary_scheme": primary,
        "selection": {
            "depth_pack": depth_sel,
            "vol_scale": {
                "winner": {
                    "k": vol_sel["winner"]["k"],
                    "train_net": vol_sel["winner"]["train_net"],
                    "train_maxdd": vol_sel["winner"]["train_maxdd"],
                    "train_fills": vol_sel["winner"]["train_fills"],
                },
                "ranked": [
                    {
                        "k": r["k"],
                        "train_net": r["train_net"],
                        "train_maxdd": r["train_maxdd"],
                        "train_fills": r["train_fills"],
                    }
                    for r in vol_sel["ranked"]
                ],
            },
            "flow_exit": flow_sel,
            "thin_max_depth": thin_max,
            "thin_max_ranked": thin_max_rows,
            "best_depth_map": depth_map,
            "best_max_map": max_map,
            "flow_exit_winner": flow_w,
        },
        "loo": loo,
        "loo_losers": losers,
        "books": [
            {
                **{k: v for k, v in b.items() if k != "equity"},
                "has_equity": bool(b.get("equity")),
            }
            for b in books
        ],
        "best_pack_label": best["label"],
        "selection_tier": selection_tier,
        "gates": {"calibrated": gate_cal, "live_like": gate_ll},
        "verdict_live": verdict_live,
        "sensitivity": sensitivity,
        "alt_scheme_note": alt_note,
    }
    payload["interpretation"] = build_interpretation(payload)

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    OUT_MD.write_text(write_md(payload))
    print(f"Wrote {OUT_MD}", flush=True)
    write_notebook(payload)

    # Ledger row
    harness.append_ledger_row(
        exp="group_regime",
        note=(
            f"best={best['label']}; scheme={primary}; "
            f"cal_ho=${_ho(best, 'calibrated')['net_pnl_usd']:.2f}; "
            f"ll_ho=${_ho(best, 'live_like')['net_pnl_usd']:.2f}; "
            f"{verdict_live}"
        ),
        scores=best["scores"],
        gate={
            **gate_cal,
            "promote": both,  # dual-gate for live intent
            "reason": verdict_live,
        },
        artifact=f"{OUT_MD.name} / out/{OUT_JSON.name}",
    )

    print(
        f"DONE elapsed={payload['elapsed_s']}s best={best['label']} "
        f"verdict={verdict_live}",
        flush=True,
    )
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Trim sensitivity set")
    args = ap.parse_args()
    run(quick=bool(args.quick))


if __name__ == "__main__":
    main()
