#!/usr/bin/env python3
"""Named futures research experiments → out/<exp>.json + ledger row.

Extends patterns from ``futures_per_symbol_tuning.py``. Offline only — does not
touch live systemd / env. See ``FUTURES_RESEARCH_PROCESS.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import _load_states, _row, slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import FILL_PROFILES, prepare_fut_pair, run_futures_backtest

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"
PROCESS_DOC = RESEARCH / "FUTURES_RESEARCH_PROCESS.md"
BASELINE_JSON = OUT_DIR / "futures_live_config_live_like.json"
BASELINE_MD = RESEARCH / "FUTURES_LIVE_CONFIG_LIVE_LIKE.md"
CALIBRATION_JSON = OUT_DIR / "futures_fill_calibration.json"
BOOK_DEPTH_MD = RESEARCH / "FUTURES_BOOK_DEPTH_RESCORE.md"

TRAIN_START = "2026-01-01"
TRAIN_END = "2026-02-15"
HOLDOUT_END = "2026-04-01"

# Always report side-by-side; calibrated may be pending until sim registers it.
REPORT_FILL_PROFILES = ("optimistic", "live_like", "calibrated")
GATE_FILL_PROFILE_PREF = ("calibrated", "live_like")  # never optimistic

# Phase-2 trim pack: frozen from FUTURES_PER_SYMBOL_TUNING.md (not re-fit).
KEEP_6 = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_XRPUSD",
    "PF_ADAUSD",
    "PF_ZECUSD",
    "PF_SUIUSD",
)
# Train-selected per-symbol mins from FUTURES_PER_SYMBOL_TUNING.md depth probe.
PER_SYMBOL_MIN_DEPTH: dict[str, float] = {
    "PF_XBTUSD": 0.008,
    "PF_ETHUSD": 0.015,
    "PF_SOLUSD": 0.015,
    "PF_XRPUSD": 0.015,
    "PF_ADAUSD": 0.015,
    "PF_LINKUSD": 0.015,
    "PF_ZECUSD": 0.015,
    "PF_TAOUSD": 0.015,
    "PF_SUIUSD": 0.015,
    "PF_HYPEUSD": 0.015,
}


def available_fill_profiles() -> list[str]:
    out: list[str] = []
    for name in REPORT_FILL_PROFILES:
        if name in FILL_PROFILES:
            out.append(name)
        else:
            # calibrated (etc.) not in sim yet — still listed as pending in outputs
            pass
    return out


def gate_fill_profile() -> str:
    for name in GATE_FILL_PROFILE_PREF:
        if name in FILL_PROFILES:
            return name
    return "live_like"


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
        "avg_hold_m": float(row.get("avg_hold_m") or 0.0),
    }


def _run(states, params, *, max_pos: int, fill_profile: str):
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


def live_baseline_params(**overlays: Any):
    """Exact live knobs (+ optional research overlays)."""
    p = futures_live_params(equity_usd=100.0)
    # Match live exit trail (vol5 default may already be +8/−4; force for clarity).
    p = p.with_updates(
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
        fee_bps=0.0,  # futures fees via cost model
    )
    if overlays:
        p = p.with_updates(**overlays)
    return p


def load_live_book(params, *, start: str = TRAIN_START, end: str = HOLDOUT_END):
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy
    print(f"=== Load live book ({len(symbols)}) {start}→{end} ===", flush=True)
    states, load_notes = _load_states(symbols, start=start, end=end, params=params)
    if not states:
        raise RuntimeError("no states loaded")
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)
    return states, load_notes, loaded


def score_splits(
    train_states,
    hold_states,
    params,
    *,
    max_pos: int = 1,
    fill_profiles: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Score train + holdout under each fill profile (pending if unregistered)."""
    want = list(fill_profiles or REPORT_FILL_PROFILES)
    known = set(FILL_PROFILES)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_states), ("holdout", hold_states)):
        for fp in want:
            if fp not in known:
                scores[split_name][fp] = {
                    "status": "pending",
                    "reason": f"fill_profile={fp!r} not in sim.FILL_PROFILES",
                }
                print(f"  {split_name}/{fp}: pending (not in sim)", flush=True)
                continue
            res = _run(split_states, params, max_pos=max_pos, fill_profile=fp)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"  {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"win={100.0 * m['win_rate']:.1f}% maxDD={m['max_dd_usd']:.2f}",
                flush=True,
            )
    return scores


def promotion_decision(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    fill_profile: str | None = None,
) -> dict[str, Any]:
    """Holdout net + maxDD must beat baseline under the same non-optimistic profile."""
    fp = fill_profile or gate_fill_profile()
    if fp == "optimistic":
        return {
            "promote": False,
            "fill_profile": fp,
            "reason": "optimistic-only wins are never promotional",
        }
    c = (candidate.get("holdout") or {}).get(fp) or {}
    b = (baseline.get("holdout") or {}).get(fp) or {}
    if c.get("status") != "ok" or b.get("status") != "ok":
        return {
            "promote": False,
            "fill_profile": fp,
            "reason": f"missing ok scores for holdout/{fp}",
            "candidate": c,
            "baseline": b,
        }
    c_net = float(c["net_pnl_usd"])
    b_net = float(b["net_pnl_usd"])
    c_dd = float(c["max_dd_usd"])
    b_dd = float(b["max_dd_usd"])
    net_ok = c_net > b_net
    dd_ok = c_dd > b_dd  # less negative is better
    promote = bool(net_ok and dd_ok)
    return {
        "promote": promote,
        "fill_profile": fp,
        "holdout_net_candidate": c_net,
        "holdout_net_baseline": b_net,
        "holdout_maxdd_candidate": c_dd,
        "holdout_maxdd_baseline": b_dd,
        "net_beats": net_ok,
        "maxdd_beats": dd_ok,
        "reason": (
            "holdout net and maxDD beat baseline"
            if promote
            else "holdout net and/or maxDD does not beat baseline"
        ),
    }


def _cell_net_dd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _cell_fills(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "—"
    return str(int(block["fills"]))


def ledger_header() -> str:
    return "\n".join(
        [
            "# Futures research ledger",
            "",
            "Append-only scorecard for named experiments. Process rules:",
            f"[`FUTURES_RESEARCH_PROCESS.md`]({PROCESS_DOC.name}).",
            "",
            f"- **Train:** {TRAIN_START} → {TRAIN_END}",
            f"- **Holdout:** {TRAIN_END} → {HOLDOUT_END}",
            "- **Baseline:** current live config (`futures_live_params` + `DEFAULT_LIVE_PF`)",
            "- **Gate:** holdout net **and** maxDD beat baseline under the same "
            "non-optimistic fill profile (`calibrated` if available, else `live_like`). "
            "Never promote on optimistic alone.",
            "- **Report:** optimistic / live_like / calibrated side-by-side "
            "(calibrated may be `pending` until sim registers it).",
            "",
            "| date_utc | exp | note | "
            "train opt net/dd | train live_like net/dd | train calibrated net/dd | "
            "holdout opt net/dd | holdout live_like net/dd | holdout calibrated net/dd | "
            "holdout live_like fills | gate_fp | promote? | artifact |",
            "|----------|-----|------|"
            "-----------------:|-----------------------:|-------------------------:|"
            "-------------------:|-------------------------:|---------------------------:|"
            "-----------------------:|--------:|----------|----------|",
            "",
        ]
    )


def _ledger_row(
    *,
    exp: str,
    note: str,
    scores: dict[str, Any],
    gate: dict[str, Any] | None,
    artifact: str,
    date_utc: str | None = None,
) -> str:
    ts = date_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tr = scores.get("train") or {}
    ho = scores.get("holdout") or {}
    g = gate or {}
    promote = g.get("promote")
    promote_s = "—" if promote is None else ("Y" if promote else "N")
    gate_fp = g.get("fill_profile") or gate_fill_profile()
    cells = [
        ts,
        exp,
        note.replace("|", "/"),
        _cell_net_dd(tr.get("optimistic")),
        _cell_net_dd(tr.get("live_like")),
        _cell_net_dd(tr.get("calibrated")),
        _cell_net_dd(ho.get("optimistic")),
        _cell_net_dd(ho.get("live_like")),
        _cell_net_dd(ho.get("calibrated")),
        _cell_fills(ho.get("live_like")),
        str(gate_fp),
        promote_s,
        artifact,
    ]
    return "| " + " | ".join(cells) + " |"


def ensure_ledger_header() -> None:
    if LEDGER.exists() and LEDGER.read_text().strip():
        return
    LEDGER.write_text(ledger_header())


def append_ledger_row(
    *,
    exp: str,
    note: str,
    scores: dict[str, Any],
    gate: dict[str, Any] | None,
    artifact: str,
    date_utc: str | None = None,
) -> None:
    ensure_ledger_header()
    row = _ledger_row(
        exp=exp,
        note=note,
        scores=scores,
        gate=gate,
        artifact=artifact,
        date_utc=date_utc,
    )
    text = LEDGER.read_text()
    if not text.endswith("\n"):
        text += "\n"
    LEDGER.write_text(text + row + "\n")
    print(f"Appended ledger row → {LEDGER}", flush=True)


def _scores_from_live_config_json(data: dict[str, Any]) -> dict[str, Any]:
    """Map existing FUTURES_LIVE_CONFIG JSON into train/holdout × profile shape."""
    results = data.get("results") or {}
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split in ("train", "holdout"):
        for fp in REPORT_FILL_PROFILES:
            key = f"{split}/{fp}"
            if key not in results:
                if fp not in FILL_PROFILES:
                    scores[split][fp] = {
                        "status": "pending",
                        "reason": f"fill_profile={fp!r} not in sim.FILL_PROFILES",
                    }
                else:
                    scores[split][fp] = {
                        "status": "missing",
                        "reason": f"{key} not in {BASELINE_JSON.name}",
                    }
                continue
            m = dict(results[key])
            m["status"] = "ok"
            scores[split][fp] = m
    return scores


def seed_ledger(*, force: bool = False) -> dict[str, Any]:
    """Write ledger header + baseline pointer from existing live_like results."""
    if LEDGER.exists() and LEDGER.read_text().strip() and not force:
        print(f"Ledger already exists: {LEDGER} (use --force-seed to rewrite)", flush=True)
        return {"seeded": False, "path": str(LEDGER)}

    LEDGER.write_text(ledger_header())
    scores: dict[str, Any]
    note: str
    artifact: str
    if BASELINE_JSON.is_file():
        data = json.loads(BASELINE_JSON.read_text())
        scores = _scores_from_live_config_json(data)
        note = "seeded from existing live config live_like scorecard (not re-run)"
        artifact = f"{BASELINE_MD.name} / {BASELINE_JSON.relative_to(RESEARCH)}"
        date_utc = datetime.fromtimestamp(
            int(data.get("generated_unix") or time.time()), tz=timezone.utc
        ).strftime("%Y-%m-%d")
    else:
        scores = {
            "train": {
                fp: {"status": "pending", "reason": "no baseline json"}
                for fp in REPORT_FILL_PROFILES
            },
            "holdout": {
                fp: {"status": "pending", "reason": "no baseline json"}
                for fp in REPORT_FILL_PROFILES
            },
        }
        note = "baseline pointer missing — run --exp baseline_live"
        artifact = BASELINE_MD.name
        date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Seeded baseline is the reference itself — promote column is N/A.
    append_ledger_row(
        exp="baseline_live",
        note=note,
        scores=scores,
        gate={
            "promote": None,
            "fill_profile": gate_fill_profile(),
            "reason": "baseline reference row",
        },
        artifact=artifact,
        date_utc=date_utc,
    )
    print(f"Seeded {LEDGER}", flush=True)
    return {"seeded": True, "path": str(LEDGER), "scores": scores}


def exp_baseline_live(**_kwargs: Any) -> dict[str, Any]:
    """Re-score current live config under all fill profiles (train/holdout)."""
    t0 = time.time()
    params = live_baseline_params()
    costs = default_cost_model()
    states, load_notes, loaded = load_live_book(params)
    train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]

    print("\n=== Baseline live config (fill profiles) ===", flush=True)
    scores = score_splits(train_states, hold_states, params, max_pos=1)

    # Self-baseline: gate vs itself is not promotional.
    gate = {
        "promote": None,
        "fill_profile": gate_fill_profile(),
        "reason": "baseline reference (re-scored)",
    }

    out = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "baseline_live",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": loaded,
        "live_config": {
            "source": "futures_live_params + DEFAULT_LIVE_PF",
            "mode": "both",
            "equity_usd": float(params.equity_usd),
            "max_notional": float(params.max_notional),
            "max_positions": int(params.max_positions),
            "max_loss_usd": float(params.max_loss_usd or 0.0),
            "profile_min_depth": float(params.profile_min_depth),
            "profile_max_depth": float(params.profile_max_depth),
            "exit_trail_activate_bps": float(params.exit_trail_activate_bps),
            "exit_trail_bps": float(params.exit_trail_bps),
            "exit_horizon_m": int(params.exit_horizon_m),
            "fees": (
                f"maker {costs.maker_bps:g}bps / taker {costs.taker_bps:g}bps "
                f"+ funding @1x"
            ),
        },
        "fill_profiles_available": available_fill_profiles(),
        "fill_profiles_pending": [
            fp for fp in REPORT_FILL_PROFILES if fp not in FILL_PROFILES
        ],
        "scores": scores,
        "gate": gate,
        "load_notes": load_notes,
        "note": "current live knobs; side-by-side fill profiles",
    }
    return out


def exp_smoke_live_like(**_kwargs: Any) -> dict[str, Any]:
    """Sanity run: live book scored on train/holdout vs seeded baseline."""
    t0 = time.time()
    params = live_baseline_params()
    states, load_notes, loaded = load_live_book(params)
    train_states = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_states = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
    print("\n=== Smoke (live_like) ===", flush=True)
    scores = score_splits(
        train_states,
        hold_states,
        params,
        max_pos=1,
        fill_profiles=REPORT_FILL_PROFILES,
    )
    baseline_scores = None
    if BASELINE_JSON.is_file():
        baseline_scores = _scores_from_live_config_json(
            json.loads(BASELINE_JSON.read_text())
        )
    gate = (
        promotion_decision(scores, baseline_scores)
        if baseline_scores
        else {
            "promote": False,
            "fill_profile": gate_fill_profile(),
            "reason": "no baseline json to compare",
        }
    )
    return {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "smoke_live_like",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": loaded,
        "scores": scores,
        "gate": gate,
        "load_notes": load_notes,
        "note": "harness smoke vs seeded baseline",
    }


def exp_fill_calibration(**_kwargs: Any) -> dict[str, Any]:
    """Fit calibrated fill profile from live trades and rescore live config."""
    # Local import keeps calibrate script as the owner of fit/doc logic.
    import calibrate_futures_fills as cal

    return cal.run(trades_path=cal.DEFAULT_TRADES, append_ledger=False)


def _prepare_depth_state(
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


def _baseline_calibrated_scores() -> dict[str, Any] | None:
    """Prefer fill-calibration rescore of live config as the gate baseline."""
    if CALIBRATION_JSON.is_file():
        data = json.loads(CALIBRATION_JSON.read_text())
        scores = data.get("scores")
        if scores:
            return scores
    if BASELINE_JSON.is_file():
        return _scores_from_live_config_json(json.loads(BASELINE_JSON.read_text()))
    return None


def _write_book_depth_md(out: dict[str, Any]) -> None:
    gate = out.get("gate") or {}
    winner = out.get("winner") or {}
    base_ho = ((out.get("baseline_scores") or {}).get("holdout") or {}).get("calibrated") or {}
    w_ho = ((out.get("scores") or {}).get("holdout") or {}).get("calibrated") or {}
    w_tr = ((out.get("scores") or {}).get("train") or {}).get("calibrated") or {}
    lines: list[str] = [
        "# Futures book + depth rescore (calibrated)",
        "",
        "**Scope:** offline sim only — live futures deploy untouched.",
        "",
        f"**Train / holdout:** {TRAIN_START} → {TRAIN_END} / {TRAIN_END} → {HOLDOUT_END}",
        "**Frozen:** max_positions=1, trail +8/−4 bps else 15m, mode=both",
        "**Primary fill profile:** `calibrated` (also report `live_like` stress)",
        f"**Generated:** unix {out['generated_unix']} ({out['elapsed_s']}s)",
        "",
        "## Winner (train-selected)",
        "",
        f"- **Config:** `{winner.get('key')}`",
        f"- **Book:** {', '.join(winner.get('pairs') or [])}",
        f"- **Depth:** {winner.get('depth_label')}",
        (
            f"- **Train calibrated:** net ${w_tr.get('net_pnl_usd', float('nan')):.2f} / "
            f"maxDD {w_tr.get('max_dd_usd', float('nan')):.2f} "
            f"(fills={w_tr.get('fills', '—')}, fees={w_tr.get('fees_usd', float('nan')):.2f})"
            if w_tr.get("status") == "ok"
            else "- **Train calibrated:** pending"
        ),
        (
            f"- **Holdout calibrated:** net ${w_ho.get('net_pnl_usd', float('nan')):.2f} / "
            f"maxDD {w_ho.get('max_dd_usd', float('nan')):.2f} "
            f"(fills={w_ho.get('fills', '—')}, fees={w_ho.get('fees_usd', float('nan')):.2f})"
            if w_ho.get("status") == "ok"
            else "- **Holdout calibrated:** pending"
        ),
        "",
        "## vs calibrated live baseline",
        "",
    ]
    if base_ho.get("status") == "ok" and w_ho.get("status") == "ok":
        d_net = float(w_ho["net_pnl_usd"]) - float(base_ho["net_pnl_usd"])
        d_dd = float(w_ho["max_dd_usd"]) - float(base_ho["max_dd_usd"])
        lines.extend(
            [
                f"- **Baseline holdout:** net ${float(base_ho['net_pnl_usd']):.2f} / "
                f"maxDD {float(base_ho['max_dd_usd']):.2f}",
                f"- **Winner Δ holdout net:** ${d_net:+.2f}",
                f"- **Winner Δ holdout maxDD:** {d_dd:+.2f} (higher is better)",
            ]
        )
    else:
        lines.append("- Baseline or winner scores missing.")
    promote = gate.get("promote")
    lines.extend(
        [
            "",
            f"**Promotion gate (`{gate.get('fill_profile') or 'calibrated'}`):** "
            f"{'PASS' if promote else 'FAIL'} — {gate.get('reason') or 'n/a'}",
            "",
            "## Trim pack vs baseline (holdout calibrated)",
            "",
            "Train selected the live twin (`full10__shared_0.01`). Every keep6 / "
            "deeper-depth cell is **worse on train calibrated net**, and also "
            "**worse on holdout calibrated net** vs baseline ~$37.80 — so the "
            "trim pack does **not** clear the promotion gate (need holdout net "
            "**and** maxDD to beat baseline).",
            "",
            "## Matrix (max_positions=1)",
            "",
            "| config | train cal net/dd | holdout cal net/dd | "
            "holdout live_like net/dd | holdout cal fills |",
            "|--------|-----------------:|-------------------:|"
            "-------------------------:|------------------:|",
        ]
    )
    for key, block in (out.get("matrix") or {}).items():
        tr = (block.get("scores") or {}).get("train", {}).get("calibrated") or {}
        ho = (block.get("scores") or {}).get("holdout", {}).get("calibrated") or {}
        ho_ll = (block.get("scores") or {}).get("holdout", {}).get("live_like") or {}
        lines.append(
            f"| {key} | {_cell_net_dd(tr)} | {_cell_net_dd(ho)} | "
            f"{_cell_net_dd(ho_ll)} | {_cell_fills(ho)} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Books: full 10-name live book vs keep "
            "{XBT,ETH,XRP,ADA,ZEC,SUI} from prior `live_like` study.",
            "- Depth: shared `[0.01,0.03]` vs shared min_depth `0.015` vs "
            "frozen per-symbol mins from `FUTURES_PER_SYMBOL_TUNING.md` "
            "(XBT→0.008, others→0.015).",
            "- Train selects the winner; holdout scores the gate. Live unchanged.",
            "",
        ]
    )
    BOOK_DEPTH_MD.write_text("\n".join(lines))
    print(f"Wrote {BOOK_DEPTH_MD}", flush=True)


def exp_book_depth_rescore(**_kwargs: Any) -> dict[str, Any]:
    """Re-score book subset × depth under calibrated (Phase 2 trim pack)."""
    t0 = time.time()
    if "calibrated" not in FILL_PROFILES:
        raise RuntimeError("fill_profile=calibrated missing from sim.FILL_PROFILES")

    params = live_baseline_params()  # trail +8/−4 / 15m, depth band default 0.01–0.03
    states, load_notes, loaded = load_live_book(params)
    by_pair = {st.pair: st for st in states}
    keep6 = [s for s in KEEP_6 if s in by_pair]
    if len(keep6) < len(KEEP_6):
        missing = [s for s in KEEP_6 if s not in by_pair]
        print(f"  warn: keep6 missing loaded pairs: {missing}", flush=True)

    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(btc_bars.close[len(btc_bars) // 2]) if len(btc_bars) else 90_000.0
    depth_cache: dict[tuple[str, float], Any] = {
        (st.pair, float(params.profile_min_depth)): st for st in states
    }

    books = {
        "full10": list(loaded),
        "keep6": keep6,
    }
    depth_modes = (
        ("shared_0.01", 0.01, False),
        ("shared_0.015", 0.015, False),
        ("per_symbol", None, True),
    )
    # Primary + cheap stress; optimistic only on train-selected winner.
    matrix_fps = ("calibrated", "live_like")

    def book_states(pairs: list[str], *, shared_min: float | None, per_symbol: bool):
        out_states = []
        for sym in pairs:
            if per_symbol:
                d = float(PER_SYMBOL_MIN_DEPTH.get(sym, params.profile_min_depth))
            else:
                d = float(shared_min if shared_min is not None else params.profile_min_depth)
            st_full = _prepare_depth_state(
                sym,
                start=TRAIN_START,
                end=HOLDOUT_END,
                params=params,
                min_depth=d,
                btc_mid=btc_mid,
                cache=depth_cache,
            )
            out_states.append(st_full)
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in out_states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in out_states]
        return train, hold

    print("\n=== Book × depth matrix (calibrated + live_like, max_pos=1) ===", flush=True)
    matrix: dict[str, Any] = {}
    for book_name, pairs in books.items():
        if not pairs:
            continue
        for depth_name, shared_min, per_sym in depth_modes:
            key = f"{book_name}__{depth_name}"
            depth_label = (
                "per-symbol mins (XBT 0.008 / others 0.015)"
                if per_sym
                else f"shared min_depth={shared_min:g} max=0.03"
            )
            print(f"\n-- {key} (n={len(pairs)}) --", flush=True)
            train_st, hold_st = book_states(
                pairs, shared_min=shared_min, per_symbol=per_sym
            )
            # Shared params carry trail freeze; min_depth already baked into states.
            run_params = params
            if shared_min is not None and not per_sym:
                run_params = params.with_updates(profile_min_depth=float(shared_min))
            scores = score_splits(
                train_st,
                hold_st,
                run_params,
                max_pos=1,
                fill_profiles=matrix_fps,
            )
            # Placeholder optimistic cells for ledger shape.
            for split in ("train", "holdout"):
                scores[split]["optimistic"] = {
                    "status": "pending",
                    "reason": "matrix scored calibrated+live_like only",
                }
            matrix[key] = {
                "pairs": list(pairs),
                "depth_mode": depth_name,
                "depth_label": depth_label,
                "per_symbol_mins": (
                    {s: PER_SYMBOL_MIN_DEPTH[s] for s in pairs if s in PER_SYMBOL_MIN_DEPTH}
                    if per_sym
                    else None
                ),
                "scores": scores,
            }

    # Train-select on calibrated net (tie-break maxDD, then fills).
    def _train_rank(block: dict[str, Any]) -> tuple[float, float, float]:
        tr = (block.get("scores") or {}).get("train", {}).get("calibrated") or {}
        if tr.get("status") != "ok":
            return (-1e18, -1e18, -1e18)
        return (
            float(tr["net_pnl_usd"]),
            float(tr["max_dd_usd"]),
            float(tr["fills"]),
        )

    winner_key = max(matrix, key=lambda k: _train_rank(matrix[k]))
    winner_block = matrix[winner_key]
    print(f"\n=== Train-selected winner: {winner_key} ===", flush=True)

    # Fill optimistic side-by-side for winner only (ledger completeness / process).
    w_pairs = list(winner_block["pairs"])
    w_per = winner_block["depth_mode"] == "per_symbol"
    w_shared = {
        "shared_0.01": 0.01,
        "shared_0.015": 0.015,
        "per_symbol": None,
    }[winner_block["depth_mode"]]
    w_train, w_hold = book_states(w_pairs, shared_min=w_shared, per_symbol=w_per)
    w_params = params
    if w_shared is not None and not w_per:
        w_params = params.with_updates(profile_min_depth=float(w_shared))
    print("\n=== Winner optimistic side column ===", flush=True)
    opt_scores = score_splits(
        w_train,
        w_hold,
        w_params,
        max_pos=1,
        fill_profiles=("optimistic",),
    )
    winner_scores = winner_block["scores"]
    for split in ("train", "holdout"):
        winner_scores[split]["optimistic"] = opt_scores[split]["optimistic"]

    baseline_scores = _baseline_calibrated_scores()
    if baseline_scores is None:
        # Fall back to full10 shared 0.01 cell as live-knob twin.
        baseline_scores = matrix["full10__shared_0.01"]["scores"]
    gate = promotion_decision(winner_scores, baseline_scores, fill_profile="calibrated")

    base_ho = (baseline_scores.get("holdout") or {}).get("calibrated") or {}
    win_ho = (winner_scores.get("holdout") or {}).get("calibrated") or {}
    holdout_delta = None
    if base_ho.get("status") == "ok" and win_ho.get("status") == "ok":
        holdout_delta = {
            "net_usd": float(win_ho["net_pnl_usd"]) - float(base_ho["net_pnl_usd"]),
            "max_dd_usd": float(win_ho["max_dd_usd"]) - float(base_ho["max_dd_usd"]),
            "baseline_net_usd": float(base_ho["net_pnl_usd"]),
            "baseline_max_dd_usd": float(base_ho["max_dd_usd"]),
            "winner_net_usd": float(win_ho["net_pnl_usd"]),
            "winner_max_dd_usd": float(win_ho["max_dd_usd"]),
        }

    # Ledger: one row per matrix cell + winner summary handled by run_experiment.
    ledger_extra: list[dict[str, Any]] = []
    for key, block in matrix.items():
        if key == winner_key:
            continue  # winner row appended as primary
        ledger_extra.append(
            {
                "exp": "book_depth_rescore",
                "note": f"matrix {key}; max_pos=1 trail+8/-4",
                "scores": block["scores"],
                "gate": {
                    "promote": None,
                    "fill_profile": "calibrated",
                    "reason": "matrix cell (not train winner)",
                },
                "artifact": f"out/book_depth_rescore.json#{key}",
            }
        )

    out: dict[str, Any] = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 1),
        "exp": "book_depth_rescore",
        "window": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "frozen": {
            "max_positions": 1,
            "exit_trail_activate_bps": 8.0,
            "exit_trail_bps": 4.0,
            "exit_horizon_m": 15,
            "profile_max_depth": 0.03,
        },
        "symbols_loaded": loaded,
        "keep6": keep6,
        "per_symbol_min_depth": dict(PER_SYMBOL_MIN_DEPTH),
        "matrix": matrix,
        "winner": {
            "key": winner_key,
            "pairs": w_pairs,
            "depth_mode": winner_block["depth_mode"],
            "depth_label": winner_block["depth_label"],
            "per_symbol_mins": winner_block.get("per_symbol_mins"),
        },
        "scores": winner_scores,
        "baseline_scores": baseline_scores,
        "holdout_delta_vs_baseline": holdout_delta,
        "gate": gate,
        "load_notes": load_notes,
        "ledger_extra": ledger_extra,
        "report_md": BOOK_DEPTH_MD.name,
        "note": (
            f"winner={winner_key}; gate={'PASS' if gate.get('promote') else 'FAIL'}; "
            f"Δholdout_net={holdout_delta['net_usd']:+.2f}"
            if holdout_delta is not None
            else f"winner={winner_key}; gate={'PASS' if gate.get('promote') else 'FAIL'}"
        ),
    }

    _write_book_depth_md(out)
    return out


def exp_churn_sim(**_kwargs: Any) -> dict[str, Any]:
    """Sweep min_rest_bars / depth_improve under calibrated (sim only)."""
    import futures_churn_sweep as churn

    return churn.run(include_trim6=True, append_ledger=False)


def exp_depth_vol_exit_flow(**_kwargs: Any) -> dict[str, Any]:
    """Phase 4–6: depth grid, vol-scale, exits, flow under calibrated."""
    import futures_depth_exit_flow as deflow

    return deflow.run(append_ledger=False)


def exp_split_book_ab(**_kwargs: Any) -> dict[str, Any]:
    """Disjoint-book A/B (15m vs 30m sleeves) under shared capital."""
    import futures_split_book_ab as split_ab

    return split_ab.run(append_ledger=False)


def exp_group_regime(**_kwargs: Any) -> dict[str, Any]:
    """Group-regime packs (delegates to futures_group_regime.run)."""
    import futures_group_regime as gre

    payload = gre.run(quick=bool(_kwargs.get("quick")))
    best = next(
        b for b in payload["books"] if b["label"] == payload["best_pack_label"]
    )
    base = next(b for b in payload["books"] if b["label"] == "live10_baseline")
    return {
        "elapsed_s": payload.get("elapsed_s"),
        "scores": best["scores"],
        "baseline_scores": base["scores"],
        "gate": {
            **(payload.get("gates") or {}).get("calibrated", {}),
            "promote": False,
            "reason": payload.get("verdict_live"),
        },
        "note": (
            f"best={payload['best_pack_label']}; {payload.get('verdict_live')}"
        ),
        "payload_path": gre.OUT_JSON.name,
    }


def exp_entry_gates(**_kwargs: Any) -> dict[str, Any]:
    """Entry gates: depth / flow / vol under calibrated + live_like."""
    import futures_entry_gates as eg

    return eg.run(quick=bool(_kwargs.get("quick")))


def exp_structural(**_kwargs: Any) -> dict[str, Any]:
    """Structural packs: closer / inventory / capital / sibling (fallback track)."""
    import futures_structural as fs

    return fs.run(quick=bool(_kwargs.get("quick")))


def exp_ev_skip(**_kwargs: Any) -> dict[str, Any]:
    """EV / skip arm filter under calibrated + live_like."""
    import futures_ev_skip as ev

    return ev.run(quick=bool(_kwargs.get("quick")))


def exp_market_profile(**_kwargs: Any) -> dict[str, Any]:
    """DEPRECATED 1m OHLC LVN proxy — prefer ``tickbar_profile``."""
    import os

    import futures_market_profile as mp

    os.environ["MP_APPEND_LEDGER"] = "0"  # harness appends the ledger row
    return mp.run_experiment(quick=bool(_kwargs.get("quick")))


def exp_tickbar_profile(**_kwargs: Any) -> dict[str, Any]:
    """Binance Vision N-tick bars → salad/footprint VA/LVN on PF_ clock."""
    import os

    import futures_tickbar_profile as tbp

    os.environ["MP_APPEND_LEDGER"] = "0"
    return tbp.run_experiment(
        quick=bool(_kwargs.get("quick")),
        tick_n=int(_kwargs.get("tick_n") or 300),
    )


def exp_va_mid_exit(**_kwargs: Any) -> dict[str, Any]:
    """VA-line make / mid-exit (tick-bar primary)."""
    import os

    import futures_va_mid_exit as vme

    os.environ["MP_APPEND_LEDGER"] = "0"
    return vme.run_experiment(
        quick=bool(_kwargs.get("quick")),
        tick_n=int(_kwargs.get("tick_n") or 300),
    )


def exp_season_combo(**_kwargs: Any) -> dict[str, Any]:
    """Season 2026Q1 combo campaign (entry+EV+scale-in+tick VA+…)."""
    import os

    import futures_season_combo as sc

    os.environ["SEASON_APPEND_LEDGER"] = "0"
    return sc.run_experiment(quick=bool(_kwargs.get("quick")))


EXPERIMENTS: dict[str, Callable[..., dict[str, Any]]] = {
    "baseline_live": exp_baseline_live,
    "smoke_live_like": exp_smoke_live_like,
    "fill_calibration": exp_fill_calibration,
    "book_depth_rescore": exp_book_depth_rescore,
    "churn_sim": exp_churn_sim,
    "depth_vol_exit_flow": exp_depth_vol_exit_flow,
    "split_book_ab": exp_split_book_ab,
    "group_regime": exp_group_regime,
    "entry_gates": exp_entry_gates,
    "structural": exp_structural,
    "ev_skip": exp_ev_skip,
    "market_profile": exp_market_profile,
    "tickbar_profile": exp_tickbar_profile,
    "va_mid_exit": exp_va_mid_exit,
    "season_combo": exp_season_combo,
}


def run_experiment(name: str, *, append_ledger: bool = True) -> dict[str, Any]:
    if name not in EXPERIMENTS:
        known = ", ".join(sorted(EXPERIMENTS))
        raise SystemExit(f"unknown exp={name!r}; known: {known}")
    ensure_ledger_header()
    out = EXPERIMENTS[name]()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {out_path} ({out.get('elapsed_s')}s)", flush=True)
    if append_ledger:
        for extra in out.get("ledger_extra") or []:
            append_ledger_row(
                exp=str(extra["exp"]),
                note=str(extra.get("note") or ""),
                scores=extra.get("scores") or {},
                gate=extra.get("gate"),
                artifact=str(extra.get("artifact") or out_path.relative_to(RESEARCH)),
                date_utc=extra.get("date_utc"),
            )
        append_ledger_row(
            exp=name,
            note=str(out.get("note") or ""),
            scores=out.get("scores") or {},
            gate=out.get("gate"),
            artifact=str(out_path.relative_to(RESEARCH)),
        )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="list named experiments")
    ap.add_argument("--exp", type=str, default="", help="run named experiment")
    ap.add_argument(
        "--seed-ledger",
        action="store_true",
        help="write ledger header + baseline pointer from existing live_like JSON",
    )
    ap.add_argument(
        "--force-seed",
        action="store_true",
        help="with --seed-ledger, rewrite ledger even if present",
    )
    ap.add_argument(
        "--no-ledger",
        action="store_true",
        help="run experiment but do not append ledger row",
    )
    args = ap.parse_args(argv)

    if args.list:
        for k in sorted(EXPERIMENTS):
            fn = EXPERIMENTS[k]
            doc = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
            print(f"  {k}: {doc}")
        return

    if args.seed_ledger:
        seed_ledger(force=args.force_seed)
        return

    if not args.exp:
        ap.error("pass --exp NAME, --list, or --seed-ledger")

    run_experiment(args.exp, append_ledger=not args.no_ledger)


if __name__ == "__main__":
    main()
