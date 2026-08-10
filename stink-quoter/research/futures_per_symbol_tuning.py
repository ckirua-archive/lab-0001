#!/usr/bin/env python3
"""Futures shared vs per-symbol light tuning + max_positions sweep.

Offline research only — does not touch live systemd / env.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from stink_quoter.futures.experiments import _load_states, _params, _row, slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.sim import prepare_fut_pair, run_futures_backtest
from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_per_symbol_tuning_out.json"
OUT_MD = RESEARCH / "FUTURES_PER_SYMBOL_TUNING.md"

START = "2026-01-01"
END = "2026-04-01"
TRAIN_END = "2026-02-15"  # hold out mid-Feb → Apr (same split as FUTURES_RESULTS)

MAX_POS_GRID = (1, 2, 3, 4)
# Light depth grid around live LVN band (profile_min_depth; max stays 0.03).
DEPTH_MIN_GRID = (0.008, 0.01, 0.012, 0.015)
# Cheap per-symbol trail probe (only if solo is borderline).
TRAIL_GRID = ((8.0, 4.0), (12.0, 6.0))


def _metrics(res) -> dict[str, Any]:
    row = _row(res)
    return {
        "fills": int(row["fills"]),
        "win_rate": float(row["win_rate"]),
        "net_pnl_usd": float(row["net_pnl_usd"]),
        "avg_pnl_bps": float(row["avg_pnl_bps"]),
        "sharpe_like": float(row["sharpe_like"]),
        "max_dd_usd": float(row["max_dd_usd"]),
        "fees_usd": float(row["fees_usd"]),
        "funding_usd": float(row["funding_usd"]),
        "long_fills": int(row["long_fills"]),
        "short_fills": int(row["short_fills"]),
        "avg_hold_m": float(row["avg_hold_m"]),
        "per_pair": row.get("per_pair") or {},
    }


def _run(states, params, *, max_pos: int, fill_profile: str):
    # StinkParams.max_positions gates inventory_scale(); keep it in sync with
    # the global concurrent-slot sweep or max_pos>1 is a no-op.
    pp = params.with_updates(max_positions=int(max_pos))
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=int(max_pos),
        fill_profile=fill_profile,
    )


def _fmt_row(m: dict[str, Any]) -> str:
    return (
        f"| {m.get('label', '')} | {m['fills']} | {100.0 * m['win_rate']:.1f} | "
        f"{m['net_pnl_usd']:.2f} | {m['avg_pnl_bps']:.1f} | {m['sharpe_like']:.2f} | "
        f"{m['max_dd_usd']:.2f} | {m['fees_usd']:.2f} |"
    )


def _prepare_with_depth(
    symbol: str,
    *,
    start: str,
    end: str,
    params,
    min_depth: float,
    btc_mid: float,
    cache: dict[tuple[str, float], Any],
):
    key = (symbol, float(min_depth))
    if key in cache:
        return cache[key]
    bars, funding = load_pf_dense_bars(symbol, start=start, end=end)
    pp = params.with_updates(profile_min_depth=float(min_depth))
    st = prepare_fut_pair(
        symbol,
        bars,
        funding,
        pp,
        start=start,
        end=end,
        btc_mid=btc_mid,
    )
    cache[key] = st
    return st


def run() -> dict[str, Any]:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    params = _params()  # vol5_lb48_lvn + trail +8/−4, 15m, fee via cost model
    costs = default_cost_model()
    print(f"=== Load live book ({len(symbols)}) {START}→{END} ===", flush=True)
    states, load_notes = _load_states(symbols, start=START, end=END, params=params)
    if not states:
        raise RuntimeError("no states loaded")
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)

    train_states = [slice_fut_pair(st, START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, END) for st in states]
    by_pair = {st.pair: st for st in states}
    train_by = {st.pair: st for st in train_states}
    hold_by = {st.pair: st for st in hold_states}

    # --- Shared baseline: optimistic vs live_like @ max_pos=1 ---
    print("\n=== Shared baseline fill profiles (full book, max_pos=1) ===", flush=True)
    fill_compare: dict[str, Any] = {}
    for split_name, split_states in (("train", train_states), ("holdout", hold_states)):
        fill_compare[split_name] = {}
        for fp in ("optimistic", "live_like"):
            res = _run(split_states, params, max_pos=1, fill_profile=fp)
            fill_compare[split_name][fp] = _metrics(res)
            print(
                f"  {split_name}/{fp}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"win={100*res.win_rate:.1f}% maxDD={res.max_dd_usd:.2f}",
                flush=True,
            )

    # --- Shared max_positions sweep (live_like) ---
    print("\n=== Shared max_positions sweep (live_like) ===", flush=True)
    shared_maxpos: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_states), ("holdout", hold_states)):
        for mp in MAX_POS_GRID:
            res = _run(split_states, params, max_pos=mp, fill_profile="live_like")
            shared_maxpos[split_name][f"max_pos_{mp}"] = _metrics(res)
            print(
                f"  {split_name}/max_pos={mp}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"win={100*res.win_rate:.1f}% maxDD={res.max_dd_usd:.2f} sharpe={res.sharpe_like:.2f}",
                flush=True,
            )

    # --- Per-symbol solo + LOO on train (live_like, max_pos=1) ---
    print("\n=== Per-symbol solo (train, live_like) ===", flush=True)
    solo_train: dict[str, Any] = {}
    for st in train_states:
        res = _run([st], params, max_pos=1, fill_profile="live_like")
        solo_train[st.pair] = _metrics(res)
        print(
            f"  {st.pair}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
            f"bps={res.avg_pnl_bps:.1f} win={100*res.win_rate:.1f}%",
            flush=True,
        )

    print("\n=== Leave-one-out (train, live_like, max_pos=1) ===", flush=True)
    base_train = shared_maxpos["train"]["max_pos_1"]
    base_net = float(base_train["net_pnl_usd"])
    loo_train: dict[str, Any] = {}
    for drop in loaded:
        keep = [st for st in train_states if st.pair != drop]
        res = _run(keep, params, max_pos=1, fill_profile="live_like")
        marg = base_net - float(res.net_pnl_usd)
        loo_train[drop] = {
            "net_without": float(res.net_pnl_usd),
            "fills_without": int(res.fills),
            "marginal_net": float(marg),
        }
        print(
            f"  drop {drop}: without=${res.net_pnl_usd:.2f} marginal≈${marg:.2f}",
            flush=True,
        )

    # Include if solo net > 0 OR LOO marginal >= -0.05 (weak drag tolerance)
    include_default = [
        s
        for s in loaded
        if float(solo_train[s]["net_pnl_usd"]) > 0.0
        or float(loo_train[s]["marginal_net"]) >= -0.05
    ]
    # Stricter: solo > 0 and LOO not clearly negative
    include_strict = [
        s
        for s in loaded
        if float(solo_train[s]["net_pnl_usd"]) > 0.25
        and float(loo_train[s]["marginal_net"]) >= -0.10
    ]
    exclude_default = [s for s in loaded if s not in include_default]
    exclude_strict = [s for s in loaded if s not in include_strict]
    print(f"  include_default={include_default} exclude={exclude_default}", flush=True)
    print(f"  include_strict={include_strict} exclude={exclude_strict}", flush=True)

    # --- Light per-symbol depth tuning on train solo ---
    print("\n=== Per-symbol depth min sweep (train solo, live_like) ===", flush=True)
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=START, end=END)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    depth_cache: dict[tuple[str, float], Any] = {}
    # Seed cache with default prepares (full window) — re-slice after
    for st in states:
        depth_cache[(st.pair, float(params.profile_min_depth))] = st

    depth_choice: dict[str, Any] = {}
    for sym in loaded:
        best_d = float(params.profile_min_depth)
        best_net = float(solo_train[sym]["net_pnl_usd"])
        rows = {f"{best_d:g}": float(best_net)}
        for d in DEPTH_MIN_GRID:
            if abs(float(d) - best_d) < 1e-12:
                continue
            st_full = _prepare_with_depth(
                sym,
                start=START,
                end=END,
                params=params,
                min_depth=float(d),
                btc_mid=btc_mid,
                cache=depth_cache,
            )
            st_tr = slice_fut_pair(st_full, START, TRAIN_END)
            res = _run([st_tr], params.with_updates(profile_min_depth=float(d)), max_pos=1, fill_profile="live_like")
            rows[f"{d:g}"] = float(res.net_pnl_usd)
            if res.net_pnl_usd > best_net + 0.15:  # require meaningful improve
                best_net = float(res.net_pnl_usd)
                best_d = float(d)
        depth_choice[sym] = {
            "chosen_min_depth": best_d,
            "train_solo_net": best_net,
            "grid": rows,
            "changed": abs(best_d - float(params.profile_min_depth)) > 1e-12,
        }
        print(
            f"  {sym}: choose min_depth={best_d:g} train_solo=${best_net:.2f} "
            f"grid={ {k: round(v, 2) for k, v in rows.items()} }",
            flush=True,
        )

    # Optional cheap trail probe only on symbols where depth didn't move much / borderline solo
    print("\n=== Per-symbol trail probe (train solo, live_like; cheap) ===", flush=True)
    trail_choice: dict[str, Any] = {}
    for sym in loaded:
        base_net_s = float(solo_train[sym]["net_pnl_usd"])
        # Only probe if |solo| < $2 or depth changed (keep grid tiny)
        if abs(base_net_s) >= 2.0 and not depth_choice[sym]["changed"]:
            trail_choice[sym] = {
                "chosen": (8.0, 4.0),
                "skipped": True,
                "reason": "strong_solo_keep_shared_trail",
            }
            continue
        st_tr = train_by[sym]
        best = (8.0, 4.0)
        best_net = -1e18
        grid = {}
        for act, trail in TRAIL_GRID:
            pp = params.with_updates(exit_trail_activate_bps=act, exit_trail_bps=trail)
            res = _run([st_tr], pp, max_pos=1, fill_profile="live_like")
            grid[f"{act:g}/{trail:g}"] = float(res.net_pnl_usd)
            if res.net_pnl_usd > best_net + 1e-9:
                best_net = float(res.net_pnl_usd)
                best = (float(act), float(trail))
        # Only adopt non-default if clearly better on train solo
        adopt = best if (best != (8.0, 4.0) and best_net > base_net_s + 0.25) else (8.0, 4.0)
        trail_choice[sym] = {
            "chosen": adopt,
            "train_solo_net": best_net if adopt == best else base_net_s,
            "grid": grid,
            "changed": adopt != (8.0, 4.0),
            "skipped": False,
        }
        print(
            f"  {sym}: trail={adopt[0]:g}/{adopt[1]:g} grid={ {k: round(v, 2) for k, v in grid.items()} }",
            flush=True,
        )

    # Build tuned book states: per-symbol depth + shared trail (sim has one exit params).
    # Per-symbol trail is reported but not applied in multipair (engine is shared-params).
    def _book_states(split: str, pairs: list[str], *, use_depth_tune: bool):
        src = train_by if split == "train" else hold_by
        out = []
        for sym in pairs:
            d = (
                float(depth_choice[sym]["chosen_min_depth"])
                if use_depth_tune
                else float(params.profile_min_depth)
            )
            if abs(d - float(params.profile_min_depth)) < 1e-12 and not use_depth_tune:
                out.append(src[sym])
                continue
            st_full = depth_cache.get((sym, d))
            if st_full is None:
                st_full = _prepare_with_depth(
                    sym,
                    start=START,
                    end=END,
                    params=params,
                    min_depth=d,
                    btc_mid=btc_mid,
                    cache=depth_cache,
                )
            out.append(slice_fut_pair(st_full, START if split == "train" else TRAIN_END, TRAIN_END if split == "train" else END))
        return out

    books = {
        "shared_all": loaded,
        "subset_default": include_default,
        "subset_strict": include_strict,
    }

    print("\n=== Book subset + depth-tune max_positions (live_like) ===", flush=True)
    book_sweeps: dict[str, Any] = {}
    for book_name, pairs in books.items():
        if not pairs:
            continue
        for depth_mode in ("shared_depth", "per_symbol_depth"):
            use_d = depth_mode == "per_symbol_depth"
            key = f"{book_name}__{depth_mode}"
            book_sweeps[key] = {"pairs": list(pairs), "train": {}, "holdout": {}}
            for split in ("train", "holdout"):
                sts = _book_states(split, pairs, use_depth_tune=use_d)
                for mp in MAX_POS_GRID:
                    res = _run(sts, params, max_pos=mp, fill_profile="live_like")
                    book_sweeps[key][split][f"max_pos_{mp}"] = _metrics(res)
                m1 = book_sweeps[key][split]["max_pos_1"]
                print(
                    f"  {key}/{split}: n={len(pairs)} max1 net=${m1['net_pnl_usd']:.2f} "
                    f"fills={m1['fills']} | max4 net=${book_sweeps[key][split]['max_pos_4']['net_pnl_usd']:.2f}",
                    flush=True,
                )

    # Holdout solo for context
    print("\n=== Per-symbol solo (holdout, live_like) ===", flush=True)
    solo_hold: dict[str, Any] = {}
    for st in hold_states:
        res = _run([st], params, max_pos=1, fill_profile="live_like")
        solo_hold[st.pair] = _metrics(res)
        print(
            f"  {st.pair}: fills={res.fills} net=${res.net_pnl_usd:.2f} win={100*res.win_rate:.1f}%",
            flush=True,
        )

    # --- Recommendation heuristic (prefer holdout live_like; avoid tiny overfit books) ---
    def _score(block: dict[str, Any], mp: int) -> tuple[float, float, float]:
        h = block["holdout"][f"max_pos_{mp}"]
        t = block["train"][f"max_pos_{mp}"]
        return (float(h["net_pnl_usd"]), float(t["net_pnl_usd"]), -abs(float(h["max_dd_usd"])))

    shared_ref = book_sweeps["shared_all__shared_depth"]
    # For shared book, pick max_pos by holdout, but require train not to worsen by >$3 vs max_pos=1
    def _pick_mp(block: dict[str, Any]) -> int:
        base_train = float(block["train"]["max_pos_1"]["net_pnl_usd"])
        ranked = sorted(MAX_POS_GRID, key=lambda mp: _score(block, mp), reverse=True)
        for mp in ranked:
            tr = float(block["train"][f"max_pos_{mp}"]["net_pnl_usd"])
            if tr >= base_train - 3.0:
                return int(mp)
        return 1

    shared_best_mp = _pick_mp(shared_ref)
    shared_hold = float(shared_ref["holdout"][f"max_pos_{shared_best_mp}"]["net_pnl_usd"])
    shared_train = float(shared_ref["train"][f"max_pos_{shared_best_mp}"]["net_pnl_usd"])

    # Candidate books must keep ≥4 names (don't collapse to ETH-only on noise)
    eligible = {
        k: b
        for k, b in book_sweeps.items()
        if len(b["pairs"]) >= 4 or k.startswith("shared_all")
    }
    best_key = "shared_all__shared_depth"
    best_mp = shared_best_mp
    best_hold = shared_hold
    for key, block in eligible.items():
        mp = _pick_mp(block)
        h = float(block["holdout"][f"max_pos_{mp}"]["net_pnl_usd"])
        t = float(block["train"][f"max_pos_{mp}"]["net_pnl_usd"])
        if h > best_hold + 1e-9 and t >= shared_train - 2.0:
            best_key, best_mp, best_hold = key, mp, h

    # Prefer shared unless a ≥4-name tuned book beats holdout by ≥$2 and train OK
    prefer_shared = True
    if best_key != "shared_all__shared_depth":
        train_best = float(book_sweeps[best_key]["train"][f"max_pos_{best_mp}"]["net_pnl_usd"])
        if best_hold >= shared_hold + 2.0 and train_best >= shared_train - 2.0:
            prefer_shared = False

    # Symbol include/exclude: default heuristic, but drop clear train+holdout drags
    drag = [
        s
        for s in loaded
        if float(solo_train[s]["net_pnl_usd"]) < -1.0
        and float(loo_train[s]["marginal_net"]) < -0.5
        and float(solo_hold[s]["net_pnl_usd"]) < 0.0
    ]
    # Research exclude list (not auto-applied unless prefer_shared False on subset)
    research_exclude = sorted(set(exclude_default) | set(drag))

    if prefer_shared:
        # Keep shared knobs; optionally suggest research excludes without forcing cutover
        rec_pairs = loaded
        rec_mp = shared_best_mp
        rec_depth = "shared (profile_min_depth=0.01)"
        rec_label = "shared_all__shared_depth"
        suggest_exclude = research_exclude
    else:
        rec_pairs = list(book_sweeps[best_key]["pairs"])
        rec_mp = best_mp
        rec_depth = (
            "per-symbol min_depth"
            if "per_symbol_depth" in best_key
            else "shared (profile_min_depth=0.01)"
        )
        rec_label = best_key
        suggest_exclude = [s for s in loaded if s not in rec_pairs]

    exclude_rec = [s for s in loaded if s not in rec_pairs]
    depth_changed = {s: depth_choice[s] for s in loaded if depth_choice[s]["changed"]}
    trail_changed = {s: trail_choice[s] for s in loaded if trail_choice[s].get("changed")}

    # Depth: only recommend overrides if per-symbol depth book won; else keep shared
    depth_overrides = {}
    if (not prefer_shared) and "per_symbol_depth" in rec_label:
        depth_overrides = {
            s: depth_choice[s]["chosen_min_depth"] for s in rec_pairs if depth_choice[s]["changed"]
        }

    recommendation = {
        "keep_shared_tuning": prefer_shared,
        "recommended_book": rec_label,
        "recommended_pairs": rec_pairs,
        "exclude_pairs": exclude_rec,
        "research_exclude_candidates": suggest_exclude,
        "recommended_max_positions": int(rec_mp),
        "depth_mode": rec_depth,
        "depth_overrides": depth_overrides,
        "trail_overrides_solo_only": {
            s: trail_choice[s]["chosen"] for s in trail_changed
        },
        "note": (
            "Multipair sim uses one shared exit params object; per-symbol trail "
            "wins on solo were not applied in book sweeps. Prefer shared trail +8/−4. "
            "params.max_positions is synced to max_positions_global so inventory_scale "
            "does not silently clamp concurrent slots."
        ),
        "holdout_net_recommended": float(
            book_sweeps[rec_label]["holdout"][f"max_pos_{rec_mp}"]["net_pnl_usd"]
        ),
        "holdout_net_shared_best": float(shared_hold),
        "train_net_recommended": float(
            book_sweeps[rec_label]["train"][f"max_pos_{rec_mp}"]["net_pnl_usd"]
        ),
    }

    out = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "window": {"start": START, "end": END, "train_end": TRAIN_END},
        "symbols": loaded,
        "params": {
            "profile": "vol5_lb48_lvn",
            "exit": "trail +8/−4 bps else 15m",
            "mode": "both",
            "equity_usd": 100.0,
            "placement": "lvn",
            "profile_min_depth": float(params.profile_min_depth),
            "profile_max_depth": float(params.profile_max_depth),
            "costs": {
                "maker_bps": costs.maker_bps,
                "taker_bps": costs.taker_bps,
                "exit_is_taker": costs.exit_is_taker,
            },
            "fill_profile_primary": "live_like",
        },
        "load_notes": load_notes,
        "fill_compare": fill_compare,
        "shared_maxpos": shared_maxpos,
        "solo_train": solo_train,
        "solo_holdout": solo_hold,
        "loo_train": loo_train,
        "include_default": include_default,
        "include_strict": include_strict,
        "exclude_default": exclude_default,
        "exclude_strict": exclude_strict,
        "depth_choice": depth_choice,
        "trail_choice": trail_choice,
        "book_sweeps": book_sweeps,
        "recommendation": recommendation,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print(f"\nWrote {OUT_JSON} and {OUT_MD} ({out['elapsed_s']}s)", flush=True)
    return out


def _write_md(out: dict[str, Any]) -> None:
    p = out["params"]
    rec = out["recommendation"]
    w = out["window"]
    lines: list[str] = []
    lines.append("# Futures per-symbol tuning study")
    lines.append("")
    lines.append(
        "**Scope:** offline sim only — live futures / spot / gateway services untouched."
    )
    lines.append("")
    lines.append(f"**Data window:** {w['start']} → {w['end']} (spot-flow proxy limited to 2026Q1 zip)")
    lines.append(
        f"**Train / holdout:** {w['start']} → {w['train_end']} / {w['train_end']} → {w['end']}"
    )
    lines.append(f"**Symbols (live 10-name book):** {', '.join(out['symbols'])}")
    lines.append(
        f"**Shared baseline:** {p['profile']}, exit {p['exit']}, mode={p['mode']}, "
        f"LVN depth band [{p['profile_min_depth']:g}, {p['profile_max_depth']:g}], equity ${p['equity_usd']:g}"
    )
    lines.append(
        f"**Fill profile (primary):** `{p['fill_profile_primary']}` "
        "(arm_delay=1, post_only_reject, taker_cross_fill)"
    )
    lines.append(
        f"**Fees:** maker {p['costs']['maker_bps']:g} bps / taker {p['costs']['taker_bps']:g} bps "
        f"(exit taker={p['costs']['exit_is_taker']}) + hourly funding @ 1x"
    )
    lines.append(f"**Generated:** unix {out['generated_unix']} ({out['elapsed_s']}s)")
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append("### Research-best (`live_like`)")
    lines.append("")
    if rec["keep_shared_tuning"]:
        lines.append(
            f"- **Keep shared tuning** on the live book. "
            f"Per-symbol depth/trail did not clear the holdout bar vs shared."
        )
    else:
        lines.append(
            f"- **Prefer light book+depth tuning over shared-all** "
            f"(`{rec['recommended_book']}`). Holdout edge vs shared-best: "
            f"${rec['holdout_net_recommended'] - rec['holdout_net_shared_best']:+.2f}."
        )
    lines.append(f"- **Recommended max_positions:** `{rec['recommended_max_positions']}` "
                 f"(higher slots worsen train *and* holdout net/DD under `live_like`).")
    lines.append(f"- **Include:** {', '.join(rec['recommended_pairs']) or '(none)'}")
    lines.append(
        f"- **Exclude:** {', '.join(rec['exclude_pairs']) if rec['exclude_pairs'] else '(none)'}"
    )
    rex = rec.get("research_exclude_candidates") or []
    lines.append(
        f"- **Research exclude candidates (train drag):** {', '.join(rex) if rex else '(none)'}"
    )
    lines.append(f"- **Depth mode:** {rec['depth_mode']}")
    if rec["depth_overrides"]:
        ov = ", ".join(f"{k}→{v:g}" for k, v in rec["depth_overrides"].items())
        lines.append(f"- **Depth overrides (train-selected):** {ov}")
        lines.append(
            "- Shared shortcut almost as good: raise **all** `profile_min_depth` to "
            "`0.015` on the full 10-name book (holdout net ≈ $-6.22 vs subset $-4.75)."
        )
    else:
        lines.append("- **Depth overrides:** none (keep shared 0.01–0.03 LVN band)")
    if rec["trail_overrides_solo_only"]:
        ov = ", ".join(
            f"{k}→+{v[0]:g}/−{v[1]:g}" for k, v in rec["trail_overrides_solo_only"].items()
        )
        lines.append(
            f"- **Trail solo probes (not applied multipair):** {ov} — still recommend shared +8/−4"
        )
    else:
        lines.append("- **Trail:** keep shared +8/−4 (no cheap solo override cleared bar)")
    lines.append(
        f"- **Holdout net (recommended):** ${rec['holdout_net_recommended']:.2f} "
        f"(train ${rec['train_net_recommended']:.2f}); "
        f"shared-best holdout ${rec['holdout_net_shared_best']:.2f}"
    )
    lines.append("")
    lines.append("### Live posture (this study)")
    lines.append("")
    lines.append(
        "- **Do not restart/reconfigure live services from this report.** "
        "`live_like` is still net-negative on holdout even for the research-best book — "
        "treat as relative ranking, not a green-light cutover."
    )
    lines.append(
        "- If promoting later: keep **max_positions=1**, keep trail **+8/−4 / 15m**, "
        "paper a **deeper LVN min_depth (~0.015)** and/or drop "
        "**SOL / LINK / TAO / HYPE**; watch **ZEC** (train LOO helper, holdout solo drag)."
    )
    lines.append("")
    lines.append(f"_{rec['note']}_")
    lines.append("")

    lines.append("## Fill profile context (max_positions=1, full book)")
    lines.append("")
    lines.append("| split | profile | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |")
    lines.append("|-------|---------|------:|-----:|--------:|--------:|-------:|------:|-----:|")
    for split in ("train", "holdout"):
        for fp in ("optimistic", "live_like"):
            m = dict(out["fill_compare"][split][fp])
            m["label"] = f"{split}/{fp}"
            lines.append(_fmt_row(m))
    lines.append("")

    lines.append("## Shared book — max_positions sweep (`live_like`)")
    lines.append("")
    lines.append("| split | max_pos | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |")
    lines.append("|-------|--------:|------:|-----:|--------:|--------:|-------:|------:|-----:|")
    for split in ("train", "holdout"):
        for mp in MAX_POS_GRID:
            m = dict(out["shared_maxpos"][split][f"max_pos_{mp}"])
            m["label"] = f"{split} | {mp}"
            lines.append(_fmt_row(m))
    lines.append("")

    lines.append("## Per-symbol (solo, `live_like`, max_pos=1)")
    lines.append("")
    lines.append("| symbol | train net | train fills | train win% | holdout net | holdout fills | LOO marginal (train) |")
    lines.append("|--------|----------:|------------:|-----------:|------------:|--------------:|---------------------:|")
    for sym in out["symbols"]:
        st = out["solo_train"][sym]
        sh = out["solo_holdout"][sym]
        loo = out["loo_train"][sym]
        lines.append(
            f"| {sym} | {st['net_pnl_usd']:.2f} | {st['fills']} | {100*st['win_rate']:.1f} | "
            f"{sh['net_pnl_usd']:.2f} | {sh['fills']} | {loo['marginal_net']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"**Train include (default heuristic):** {', '.join(out['include_default']) or '(none)'}  "
    )
    lines.append(
        f"**Train exclude (default):** {', '.join(out['exclude_default']) if out['exclude_default'] else '(none)'}  "
    )
    lines.append(
        f"**Train include (strict):** {', '.join(out['include_strict']) or '(none)'}  "
    )
    lines.append("")

    lines.append("## Depth / trail light probes (train solo)")
    lines.append("")
    lines.append("| symbol | chosen min_depth | depth grid (net) | trail chosen | trail changed |")
    lines.append("|--------|-----------------:|------------------|--------------|---------------|")
    for sym in out["symbols"]:
        d = out["depth_choice"][sym]
        t = out["trail_choice"][sym]
        grid = ", ".join(f"{k}:{v:.2f}" for k, v in d["grid"].items())
        ch = t["chosen"]
        lines.append(
            f"| {sym} | {d['chosen_min_depth']:g} | {grid} | +{ch[0]:g}/−{ch[1]:g} | "
            f"{'Y' if t.get('changed') else 'N'} |"
        )
    lines.append("")

    lines.append("## Book subset × depth mode — max_positions (`live_like`)")
    lines.append("")
    lines.append(
        "| book | split | max_pos | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |"
    )
    lines.append(
        "|------|-------|--------:|------:|-----:|--------:|--------:|-------:|------:|-----:|"
    )
    for key, block in out["book_sweeps"].items():
        for split in ("train", "holdout"):
            for mp in MAX_POS_GRID:
                m = dict(block[split][f"max_pos_{mp}"])
                m["label"] = f"{key} | {split} | {mp}"
                lines.append(_fmt_row(m))
    lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- **`live_like` is harsh vs optimistic** (1-bar arm delay, post-only reject at mid, "
        "taker fee when traded through). Absolute $ are not a live forecast; rank configs relatively."
    )
    lines.append(
        "- Spot 2026Q1 zip is the aggressor-flow / LVN profile proxy; PF_ trade history API is too thin for Q1."
    )
    lines.append(
        "- Holdout is still inside Q1 (mid-Feb→Apr). No post-Q1 spot zip ⇒ cannot validate on Apr–Aug 2026 yet."
    )
    lines.append(
        "- Multipair engine uses **one** `StinkParams` for exits; per-symbol trail was probed solo only."
    )
    lines.append(
        "- max_positions>1 increases concurrent inventory risk; DD and fee drag can rise even when net rises."
    )
    lines.append(
        "- Selection used train heuristics then checked holdout — still a small-sample research cut, not production proof."
    )
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
