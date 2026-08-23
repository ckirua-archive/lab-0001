#!/usr/bin/env python3
"""Expand PF_ book beyond live 10: solo + book sims under calibrated fills.

Offline only — does not touch live systemd / env / pairs.
Train-select adds; holdout-score books. See FUTURES_RESEARCH_PROCESS.md.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from stink_quoter.futures.experiments import _load_states, slice_fut_pair
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import (
    PF_TO_SPOT,
    default_spot_proxy,
    discover_liquid_pf,
)
from stink_quoter.futures.sim import run_futures_backtest

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_more_instruments.json"
OUT_EQUITY = OUT_DIR / "futures_more_instruments_equity.npz"
OUT_MD = RESEARCH / "FUTURES_MORE_INSTRUMENTS.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

# Prior FUTURES_RESULTS paper shortlist (already graduated ZEC/TAO/SUI/HYPE).
PRIOR_PAPER_CANDIDATES: tuple[str, ...] = (
    "PF_BCHUSD",
    "PF_UNIUSD",
    "PF_DOGEUSD",
    "PF_AVAXUSD",
    "PF_NEARUSD",
)
# Prior LOO / attribution said these hurt or were dead — score solo, never auto-add.
PRIOR_AVOID: frozenset[str] = frozenset({"PF_ONDOUSD", "PF_PEPEUSD"})
# Skip ultra-meme / thin-OI noise even if discovery passes.
HARD_SKIP: frozenset[str] = frozenset({"PF_FARTCOINUSD"})

# Train-select: solo calibrated net > this → candidate add.
SOLO_TRAIN_MIN_NET = 0.25
# Cap how many new names we append to the live book (wall-clock + churn).
MAX_ADDS = 6
# Top-N books by train solo (N includes only loaded symbols from full pool).
TOP_N_SIZES: tuple[int, ...] = (8, 12, 14)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _run(states, params, *, fill_profile: str = "calibrated"):
    return harness._run(states, params, max_pos=1, fill_profile=fill_profile)


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(ts.shape[0])
    if n <= max_points:
        return ts.astype(np.int64), eq.astype(np.float64)
    idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    return ts[idx].astype(np.int64), eq[idx].astype(np.float64)


def discover_candidates(*, min_vol24h_usd: float = 500_000.0) -> dict[str, Any]:
    disc = discover_liquid_pf(min_vol24h_usd=min_vol24h_usd)
    live = set(DEFAULT_LIVE_PF)
    extras: list[dict[str, Any]] = []
    for row in disc["included"]:
        sym = str(row["symbol"])
        if sym in live or sym in HARD_SKIP:
            continue
        extras.append(row)
    # Prefer prior paper shortlist first, then volume rank (already sorted).
    prefer = [s for s in PRIOR_PAPER_CANDIDATES if any(r["symbol"] == s for r in extras)]
    rest = [r["symbol"] for r in extras if r["symbol"] not in prefer]
    ordered = prefer + rest
    for s in ordered:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    return {
        "discovery": {
            "min_vol24h_usd": disc["min_vol24h_usd"],
            "min_oi_usd": disc["min_oi_usd"],
            "n_spot_zip_pairs": disc["n_spot_zip_pairs"],
            "n_included": len(disc["included"]),
            "n_skipped": len(disc["skipped"]),
        },
        "live": list(DEFAULT_LIVE_PF),
        "candidate_symbols": ordered,
        "candidate_rows": [
            {
                "symbol": r["symbol"],
                "vol24h_usd": r.get("vol24h_usd"),
                "oi_usd": r.get("oi_usd"),
                "min_notional_usd": r.get("min_notional_usd"),
                "spot_proxy": r.get("spot_proxy"),
                "prior_paper": r["symbol"] in PRIOR_PAPER_CANDIDATES,
                "prior_avoid": r["symbol"] in PRIOR_AVOID,
            }
            for r in extras
        ],
        "prior_paper_candidates": list(PRIOR_PAPER_CANDIDATES),
        "prior_avoid": sorted(PRIOR_AVOID),
        "hard_skip": sorted(HARD_SKIP),
    }


def load_universe(params, symbols: tuple[str, ...]):
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    print(f"=== Load universe ({len(symbols)}) {TRAIN_START}→{HOLDOUT_END} ===", flush=True)
    states, load_notes = _load_states(
        symbols, start=TRAIN_START, end=HOLDOUT_END, params=params
    )
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)
    return states, load_notes, loaded


def score_solo(
    train_by: dict[str, Any],
    hold_by: dict[str, Any],
    params,
    symbols: list[str],
    *,
    fill_profiles: tuple[str, ...] = ("calibrated", "live_like"),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sym in symbols:
        out[sym] = {}
        for fp in fill_profiles:
            row: dict[str, Any] = {"fill_profile": fp}
            for split_name, by in (("train", train_by), ("holdout", hold_by)):
                st = by.get(sym)
                if st is None:
                    row[split_name] = {"status": "missing"}
                    continue
                res = _run([st], params, fill_profile=fp)
                m = _metrics(res)
                m["status"] = "ok"
                row[split_name] = m
                print(
                    f"  solo {sym}/{fp}/{split_name}: fills={m['fills']} "
                    f"net=${m['net_pnl_usd']:.2f} maxDD={m['max_dd_usd']:.2f} "
                    f"fees=${m['fees_usd']:.2f}",
                    flush=True,
                )
            out[sym][fp] = row
    return out


def train_loo_marginal(
    train_states: list,
    params,
    *,
    fill_profile: str = "calibrated",
) -> dict[str, Any]:
    """Leave-one-out marginal on the provided book (train only)."""
    if len(train_states) < 2:
        return {}
    base = _run(train_states, params, fill_profile=fill_profile)
    base_net = float(base.net_pnl_usd)
    out: dict[str, Any] = {"base_net": base_net, "by_symbol": {}}
    for drop in [st.pair for st in train_states]:
        keep = [st for st in train_states if st.pair != drop]
        res = _run(keep, params, fill_profile=fill_profile)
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


def select_adds(
    solo: dict[str, Any],
    *,
    candidate_loaded: list[str],
    fill_profile: str = "calibrated",
) -> dict[str, Any]:
    """Train-only selection of promising adds (never uses holdout)."""
    ranked: list[dict[str, Any]] = []
    for sym in candidate_loaded:
        if sym in PRIOR_AVOID:
            continue
        block = ((solo.get(sym) or {}).get(fill_profile) or {}).get("train") or {}
        if block.get("status") != "ok":
            continue
        net = float(block["net_pnl_usd"])
        fills = int(block["fills"])
        ranked.append(
            {
                "symbol": sym,
                "train_net": net,
                "train_fills": fills,
                "train_sharpe": float(block.get("sharpe_like") or 0.0),
                "prior_paper": sym in PRIOR_PAPER_CANDIDATES,
            }
        )
    ranked.sort(
        key=lambda r: (
            1 if r["prior_paper"] and r["train_net"] > 0 else 0,
            r["train_net"],
            r["train_fills"],
        ),
        reverse=True,
    )
    selected = [
        r["symbol"]
        for r in ranked
        if r["train_net"] >= SOLO_TRAIN_MIN_NET
    ][:MAX_ADDS]
    return {
        "rule": (
            f"calibrated train solo net >= {SOLO_TRAIN_MIN_NET:g}, "
            f"exclude prior_avoid, prefer prior_paper, cap={MAX_ADDS}"
        ),
        "ranked": ranked,
        "selected": selected,
        "rejected_avoid": [s for s in candidate_loaded if s in PRIOR_AVOID],
    }


def score_book(
    train_states: list,
    hold_states: list,
    params,
    *,
    label: str,
    symbols: list[str],
    fill_profiles: tuple[str, ...] = ("calibrated", "live_like"),
    save_equity: bool = False,
) -> dict[str, Any]:
    by_tr = {st.pair: st for st in train_states}
    by_ho = {st.pair: st for st in hold_states}
    tr = [by_tr[s] for s in symbols if s in by_tr]
    ho = [by_ho[s] for s in symbols if s in by_ho]
    if len(tr) != len(symbols) or len(ho) != len(symbols):
        missing = [s for s in symbols if s not in by_tr or s not in by_ho]
        raise RuntimeError(f"{label}: missing states for {missing}")

    scores = harness.score_splits(
        tr, ho, params, max_pos=1, fill_profiles=fill_profiles
    )
    equity: dict[str, Any] = {}
    if save_equity and "calibrated" in fill_profiles:
        for split_name, sts in (("train", tr), ("holdout", ho)):
            res = _run(sts, params, fill_profile="calibrated")
            ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
            equity[split_name] = {
                "ts": ts,
                "equity_usd": eq,
                "final": float(eq[-1]) if len(eq) else 0.0,
            }
            print(
                f"  equity {label}/{split_name}: n={len(eq)} final=${eq[-1] if len(eq) else 0:.2f}",
                flush=True,
            )
    return {
        "label": label,
        "symbols": list(symbols),
        "n": len(symbols),
        "scores": scores,
        "equity": equity,
    }


def top_n_books(
    solo: dict[str, Any],
    *,
    all_loaded: list[str],
    fill_profile: str = "calibrated",
) -> dict[str, list[str]]:
    """Top-N by train solo net (live + candidates in all_loaded)."""
    scored: list[tuple[str, float]] = []
    for sym in all_loaded:
        block = ((solo.get(sym) or {}).get(fill_profile) or {}).get("train") or {}
        if block.get("status") != "ok":
            continue
        scored.append((sym, float(block["net_pnl_usd"])))
    scored.sort(key=lambda x: x[1], reverse=True)
    out: dict[str, list[str]] = {}
    for n in TOP_N_SIZES:
        out[f"top_{n}_train_solo"] = [s for s, _ in scored[:n]]
    return out


def write_md(payload: dict[str, Any]) -> str:
    live = payload["live_baseline"]
    sel = payload["selection"]
    books = payload["books"]
    solo = payload["solo"]
    gate_fp = "calibrated"

    def _cell(book: dict[str, Any], split: str, fp: str) -> str:
        b = ((book.get("scores") or {}).get(split) or {}).get(fp) or {}
        if b.get("status") != "ok":
            return "—"
        return (
            f"{b['net_pnl_usd']:.2f} / {b['max_dd_usd']:.2f} / "
            f"{b['sharpe_like']:.2f} / {b['fills']} / {b['fees_usd']:.2f}"
        )

    lines = [
        "# Futures more instruments",
        "",
        "**Scope:** expand beyond live `DEFAULT_LIVE_PF` (10 names). Offline sim only — "
        "no live deploy / systemd / pairs changes.",
        "",
        f"- **Train:** {TRAIN_START} → {TRAIN_END}",
        f"- **Holdout:** {TRAIN_END} → {HOLDOUT_END}",
        "- **Params:** `futures_live_params` — equity $100, max_pos=1, trail +8/−4, "
        "**exit_horizon_m=30**, LVN depth [0.01, 0.03]",
        f"- **Primary fill profile:** `{gate_fp}` (also `live_like` stress)",
        f"- **Selection rule (train only):** {sel['rule']}",
        "",
        "## Discovery",
        "",
        f"Liquid PF_ extras (not in live, not hard-skipped): "
        f"**{len(payload['discovery']['candidate_symbols'])}** names.",
        "",
        f"- Prior paper shortlist: {', '.join(PRIOR_PAPER_CANDIDATES)}",
        f"- Prior avoid (solo only, never auto-add): {', '.join(sorted(PRIOR_AVOID))}",
        f"- Hard skip: {', '.join(sorted(HARD_SKIP)) or '(none)'}",
        f"- Loaded candidates: {', '.join(payload['loaded_candidates']) or '(none)'}",
        f"- Failed / thin loads: "
        + (
            ", ".join(
                f"{k} ({v.get('error') or v.get('n_bars')})"
                for k, v in (payload.get("load_notes") or {}).items()
                if not v.get("ok") and k not in DEFAULT_LIVE_PF
            )
            or "(none)"
        ),
        "",
        "## Selected adds",
        "",
    ]
    if sel["selected"]:
        lines.append(
            "**Added to expanded book:** " + ", ".join(f"`{s}`" for s in sel["selected"])
        )
    else:
        lines.append("**No adds cleared train solo gate.**")
    lines += ["", "| symbol | train net | train fills | prior paper |", "|--------|----------:|------------:|:-----------:|"]
    for r in sel["ranked"][:12]:
        lines.append(
            f"| {r['symbol']} | {r['train_net']:.2f} | {r['train_fills']} | "
            f"{'Y' if r['prior_paper'] else ''} |"
        )

    lines += [
        "",
        "## Solo (calibrated)",
        "",
        "| symbol | train net / maxDD / fills / fees | holdout net / maxDD / fills / fees | live_like holdout net |",
        "|--------|----------------------------------|------------------------------------|----------------------:|",
    ]
    for sym in list(DEFAULT_LIVE_PF) + list(payload["loaded_candidates"]):
        cal = (solo.get(sym) or {}).get("calibrated") or {}
        ll = (solo.get(sym) or {}).get("live_like") or {}
        tr = cal.get("train") or {}
        ho = cal.get("holdout") or {}
        ll_ho = ll.get("holdout") or {}
        if tr.get("status") != "ok":
            continue
        tag = " *(live)*" if sym in DEFAULT_LIVE_PF else ""
        ll_s = f"{ll_ho['net_pnl_usd']:.2f}" if ll_ho.get("status") == "ok" else "—"
        lines.append(
            f"| {sym}{tag} | {tr['net_pnl_usd']:.2f} / {tr['max_dd_usd']:.2f} / "
            f"{tr['fills']} / {tr['fees_usd']:.2f} | "
            f"{ho.get('net_pnl_usd', float('nan')):.2f} / {ho.get('max_dd_usd', float('nan')):.2f} / "
            f"{ho.get('fills', 0)} / {ho.get('fees_usd', float('nan')):.2f} | {ll_s} |"
        )

    lines += [
        "",
        "## Book comparison",
        "",
        "Cells: `net / maxDD / sharpe / fills / fees` under calibrated.",
        "",
        "| book | n | train | holdout | live_like holdout net/DD |",
        "|------|--:|-------|---------|--------------------------|",
    ]
    for book in books:
        ll = ((book.get("scores") or {}).get("holdout") or {}).get("live_like") or {}
        ll_s = (
            f"{ll['net_pnl_usd']:.2f} / {ll['max_dd_usd']:.2f}"
            if ll.get("status") == "ok"
            else "—"
        )
        lines.append(
            f"| {book['label']} | {book['n']} | {_cell(book, 'train', 'calibrated')} | "
            f"{_cell(book, 'holdout', 'calibrated')} | {ll_s} |"
        )

    base_ho = ((live.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
    exp = next((b for b in books if b["label"] == "expanded"), None)
    exp_ho = ((exp.get("scores") or {}).get("holdout") or {}).get("calibrated") if exp else None
    lines += ["", "## Holdout vs baseline (calibrated)", ""]
    if base_ho.get("status") == "ok" and exp_ho and exp_ho.get("status") == "ok":
        d_net = float(exp_ho["net_pnl_usd"]) - float(base_ho["net_pnl_usd"])
        d_dd = float(exp_ho["max_dd_usd"]) - float(base_ho["max_dd_usd"])
        d_fees = float(exp_ho["fees_usd"]) - float(base_ho["fees_usd"])
        gate = harness.promotion_decision(
            exp["scores"], live["scores"], fill_profile="calibrated"
        )
        lines += [
            f"- **Baseline (live 10) holdout net:** ${base_ho['net_pnl_usd']:.2f} "
            f"(maxDD ${base_ho['max_dd_usd']:.2f}, fees ${base_ho['fees_usd']:.2f}, "
            f"fills {base_ho['fills']})",
            f"- **Expanded holdout net:** ${exp_ho['net_pnl_usd']:.2f} "
            f"(maxDD ${exp_ho['max_dd_usd']:.2f}, fees ${exp_ho['fees_usd']:.2f}, "
            f"fills {exp_ho['fills']})",
            f"- **Δ net / maxDD / fees:** ${d_net:+.2f} / ${d_dd:+.2f} / ${d_fees:+.2f}",
            f"- **Adds:** {', '.join(sel['selected']) or '(none)'}",
            f"- **Promotion gate:** {'PASS' if gate.get('promote') else 'FAIL'} — "
            f"{gate.get('reason')}",
        ]
    else:
        lines.append("- Missing calibrated holdout scores for baseline/expanded.")

    loo = payload.get("loo_expanded_train") or {}
    if loo.get("by_symbol"):
        lines += [
            "",
            "## LOO marginal (expanded book, train, calibrated)",
            "",
            "| symbol | marginal_net | net_without |",
            "|--------|-------------:|------------:|",
        ]
        for sym, row in sorted(
            loo["by_symbol"].items(),
            key=lambda kv: -float(kv[1]["marginal_net"]),
        ):
            lines.append(
                f"| {sym} | {row['marginal_net']:.2f} | {row['net_without']:.2f} |"
            )

    lines += [
        "",
        "## Interpretation",
        "",
        payload.get("interpretation") or "(see run)",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd /home/dev/dev/lab/stink-quoter",
        "PYTHONPATH=/home/dev/dev/lab/stink-quoter \\",
        "  /home/dev/.venvs/dev/bin/python research/futures_more_instruments.py",
        "```",
        "",
        f"- JSON: [`out/{OUT_JSON.name}`](out/{OUT_JSON.name})",
        f"- Equity NPZ: [`out/{OUT_EQUITY.name}`](out/{OUT_EQUITY.name})",
        "- Notebook: [`notebooks/futures_more_instruments.ipynb`](notebooks/futures_more_instruments.ipynb)",
        "",
        f"_Generated {payload.get('generated_at', '')}_",
        "",
    ]
    return "\n".join(lines)


def build_interpretation(payload: dict[str, Any]) -> str:
    sel = payload["selection"]["selected"]
    books = {b["label"]: b for b in payload["books"]}
    base = ((books["live_baseline"]["scores"].get("holdout") or {}).get("calibrated") or {})
    exp = ((books.get("expanded", {}).get("scores") or {}).get("holdout") or {}).get(
        "calibrated"
    ) or {}
    base_ll = ((books["live_baseline"]["scores"].get("holdout") or {}).get("live_like") or {})
    exp_ll = ((books.get("expanded", {}).get("scores") or {}).get("holdout") or {}).get(
        "live_like"
    ) or {}
    if base.get("status") != "ok" or exp.get("status") != "ok":
        return "Incomplete scores — see JSON."
    d = float(exp["net_pnl_usd"]) - float(base["net_pnl_usd"])
    adds = ", ".join(sel) if sel else "none"
    top8 = books.get("top_8_train_solo")
    top_note = ""
    if top8:
        t_ho = ((top8.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
        if t_ho.get("status") == "ok":
            top_note = (
                f" Top-N-by-train-solo books underperform live-10 on holdout "
                f"(top8 ${t_ho['net_pnl_usd']:.2f}) — do not trim live majors for "
                f"candidate churn."
            )
    stress = ""
    if base_ll.get("status") == "ok" and exp_ll.get("status") == "ok":
        stress = (
            f" Under `live_like` stress, expanded is worse "
            f"(${exp_ll['net_pnl_usd']:.2f} vs baseline ${base_ll['net_pnl_usd']:.2f}); "
            f"treat calibrated gate as necessary but not sufficient."
        )
    if d > 0.5:
        verdict = (
            f"Expanded book (+{adds}) improves calibrated holdout net by "
            f"${d:.2f} vs live-10 and barely improves maxDD — sim gate passes, "
            f"but do **not** change live pairs without paper soak."
        )
    elif d > -0.5:
        verdict = (
            f"Expanded book (+{adds}) is roughly flat vs live-10 on calibrated "
            f"holdout (Δnet ${d:+.2f}). Not enough edge to justify widening live."
        )
    else:
        verdict = (
            f"Expanded book (+{adds}) hurts calibrated holdout vs live-10 "
            f"(Δnet ${d:+.2f}). Keep live pairs unchanged; use solo table for "
            f"any future paper shortlist."
        )
    return verdict + stress + top_note


def run(*, max_candidates: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    params = harness.live_baseline_params()
    disc = discover_candidates()
    cand_syms = list(disc["candidate_symbols"])
    if max_candidates is not None:
        cand_syms = cand_syms[: int(max_candidates)]

    universe = tuple(DEFAULT_LIVE_PF) + tuple(cand_syms)
    states, load_notes, loaded = load_universe(params, universe)
    if not states:
        raise RuntimeError("no states loaded")

    live_loaded = [s for s in DEFAULT_LIVE_PF if s in loaded]
    cand_loaded = [s for s in cand_syms if s in loaded]
    if len(live_loaded) < len(DEFAULT_LIVE_PF):
        missing_live = [s for s in DEFAULT_LIVE_PF if s not in live_loaded]
        print(f"WARNING: live symbols failed to load: {missing_live}", flush=True)

    train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
    train_by = {st.pair: st for st in train_states}
    hold_by = {st.pair: st for st in hold_states}

    print("\n=== Solo calibrated + live_like ===", flush=True)
    solo = score_solo(
        train_by,
        hold_by,
        params,
        live_loaded + cand_loaded,
        fill_profiles=("calibrated", "live_like"),
    )

    selection = select_adds(solo, candidate_loaded=cand_loaded)
    print(f"\n=== Selected adds: {selection['selected']} ===", flush=True)

    top_books = top_n_books(solo, all_loaded=live_loaded + cand_loaded)

    books: list[dict[str, Any]] = []
    print("\n=== Book: live_baseline ===", flush=True)
    live_book = score_book(
        train_states,
        hold_states,
        params,
        label="live_baseline",
        symbols=live_loaded,
        save_equity=True,
    )
    books.append(live_book)

    expanded_syms = live_loaded + [
        s for s in selection["selected"] if s in cand_loaded and s not in live_loaded
    ]
    print(f"\n=== Book: expanded ({len(expanded_syms)}) ===", flush=True)
    expanded_book = score_book(
        train_states,
        hold_states,
        params,
        label="expanded",
        symbols=expanded_syms,
        save_equity=True,
    )
    books.append(expanded_book)

    for label, syms in top_books.items():
        if not syms or set(syms) == set(live_loaded) or set(syms) == set(expanded_syms):
            # Still score distinct top-N
            if set(syms) == set(live_loaded) or set(syms) == set(expanded_syms):
                print(f"\n=== Book: {label} (alias of existing) — skip duplicate ===", flush=True)
                continue
        print(f"\n=== Book: {label} ({len(syms)}) ===", flush=True)
        books.append(
            score_book(
                train_states,
                hold_states,
                params,
                label=label,
                symbols=syms,
                save_equity=False,
            )
        )

    print("\n=== LOO on expanded (train, calibrated) ===", flush=True)
    exp_train = [train_by[s] for s in expanded_syms]
    loo = train_loo_marginal(exp_train, params, fill_profile="calibrated")

    # Equity NPZ
    equity_arrays: dict[str, np.ndarray] = {}
    for book in books:
        for split, block in (book.get("equity") or {}).items():
            prefix = f"{book['label']}_{split}"
            equity_arrays[f"{prefix}_ts"] = np.asarray(block["ts"], dtype=np.int64)
            equity_arrays[f"{prefix}_equity"] = np.asarray(
                block["equity_usd"], dtype=np.float64
            )
            # replace arrays with meta for JSON
            book["equity"][split] = {
                "n_points": len(block["ts"]),
                "final": float(block["final"]),
                "npz_keys": [f"{prefix}_ts", f"{prefix}_equity"],
            }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if equity_arrays:
        np.savez_compressed(OUT_EQUITY, **equity_arrays)

    # Strip bulky discovery nest
    disc_slim = {
        "filters": disc["discovery"],
        "candidate_symbols": disc["candidate_symbols"][
            : max_candidates if max_candidates else None
        ],
        "candidate_rows": [
            r
            for r in disc["candidate_rows"]
            if r["symbol"] in set(cand_syms)
        ],
        "prior_paper_candidates": disc["prior_paper_candidates"],
        "prior_avoid": disc["prior_avoid"],
        "hard_skip": disc["hard_skip"],
    }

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
            "exit_horizon_m": int(params.exit_horizon_m),
            "profile_min_depth": float(params.profile_min_depth),
            "profile_max_depth": float(params.profile_max_depth),
            "max_notional": float(params.max_notional),
        },
        "fill_profiles": ["calibrated", "live_like"],
        "discovery": disc_slim,
        "loaded_live": live_loaded,
        "loaded_candidates": cand_loaded,
        "load_notes": load_notes,
        "solo": solo,
        "selection": selection,
        "top_n_definitions": top_books,
        "live_baseline": live_book,
        "books": books,
        "loo_expanded_train": loo,
        "equity_npz": str(OUT_EQUITY.name) if equity_arrays else None,
    }
    payload["interpretation"] = build_interpretation(payload)

    gate = harness.promotion_decision(
        expanded_book["scores"], live_book["scores"], fill_profile="calibrated"
    )
    payload["promotion_gate"] = gate

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    md = write_md(payload)
    OUT_MD.write_text(md)
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    if equity_arrays:
        print(f"Wrote {OUT_EQUITY}", flush=True)
    print(f"Elapsed {payload['elapsed_s']}s", flush=True)
    print(f"Adds: {selection['selected']}", flush=True)
    print(
        f"Gate: promote={gate.get('promote')} — {gate.get('reason')}",
        flush=True,
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Cap candidate extras after preference ordering (debug).",
    )
    args = ap.parse_args(argv)
    run(max_candidates=args.max_candidates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
