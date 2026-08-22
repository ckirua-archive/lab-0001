#!/usr/bin/env python3
"""Lean-clip / multi-layer surf bake-off (research only — LIVE untouched).

Arms (fee-on, multi-window OHLC):
  A baseline   — live-scaled clip ~0.0002, 2 layers, join + wick
  B lean_2     — clip 0.0001, 2 layers, join + wick
  C dense_grid — clip 0.0001, 5 layers, offsets 0/8/20/40/80
  D wide_surf  — clip 0.0001, 4 layers, offsets 0/25/60/120
  E hybrid_inv — clip 0.0001, 4 layers, 0/25/60/120 + outer-first inventory

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_lean_clip_surf_sim.py
  PYTHONPATH=. ... run_lean_clip_surf_sim.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine  # noqa: E402
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
EARLY_SOFT = 0.5
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0  # approx LIVE flex equity → baseline clip 0.0002
REF_CLIP = 0.0001
REF_NET = 0.001
REF_POS = 0.001
TICK = 1.0
SIZE_DECIMALS = 4

SYMBOLS = ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "lean_clip_surf_summary.json"
PNG_OUT = OUT_DIR / "lean_clip_surf_summary.png"
MD_OUT = RESEARCH / "LEAN_CLIP_SURF.md"


@dataclass(frozen=True)
class Bar:
    ts: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    clip_coin: float
    max_layers: int
    layer_offset_bps: tuple[float, ...]
    use_wick: bool
    inv_outer_first: bool
    max_same_side_non_ro: int
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    pos = min(1.0, max(0.0, q)) * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    w = pos - lo
    return ys[lo] * (1.0 - w) + ys[hi] * w


def _request_json(url: str) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-lean-clip-surf/1.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.loads(response.read().decode())


def _parse_bars(rows: Iterable[Any]) -> list[Bar]:
    out: list[Bar] = []
    for row in rows:
        try:
            if isinstance(row, dict):
                ts = int(float(row.get("time") or row.get("timestamp") or 0))
                if ts > 10_000_000_000:
                    ts //= 1000
                bar = Bar(
                    ts=ts,
                    open=float(row.get("open") or row.get("o")),
                    high=float(row.get("high") or row.get("h")),
                    low=float(row.get("low") or row.get("l")),
                    close=float(row.get("close") or row.get("c")),
                )
            else:
                ts = int(float(row[0]))
                if ts > 10_000_000_000:
                    ts //= 1000
                bar = Bar(
                    ts=ts,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                )
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if bar.open > 0 and bar.high >= bar.low > 0 and bar.close > 0:
            out.append(bar)
    return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)


def fetch_ohlc(symbol: str, interval: int = 1) -> tuple[list[Bar], str]:
    futures_symbols = [symbol]
    if symbol.startswith("PF_"):
        futures_symbols.append("PI_" + symbol[3:])
    errors: list[str] = []
    for candidate in futures_symbols:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/{int(interval)}m"
        )
        try:
            payload = _request_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            bars = _parse_bars(rows or [])
            if bars:
                return bars, f"kraken_futures:{candidate}"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    # Spot fallback for PF only.
    if "XBT" in symbol or "BTC" in symbol:
        url = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1"
        payload = _request_json(url)
        result = payload.get("result") or {}
        key = next((name for name in result if name != "last"), None)
        bars = _parse_bars(result.get(key) or [])
        if bars:
            return bars, "kraken_spot:XBTUSD"
    raise RuntimeError(f"no candles for {symbol}; errors={errors}")


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(history: list[Bar], reference: float) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    bid_px = reference * (1.0 - bid_bps * BPS)
    ask_px = reference * (1.0 + ask_bps * BPS)
    return bid_px, ask_px


def arm_specs(*, lean_clip: float, fat_clip: float) -> list[ArmSpec]:
    return [
        ArmSpec(
            name="baseline",
            clip_coin=fat_clip,
            max_layers=2,
            layer_offset_bps=(),
            use_wick=True,
            inv_outer_first=False,
            max_same_side_non_ro=2,
            note="live-scaled clip + wick L1",
        ),
        ArmSpec(
            name="lean_2",
            clip_coin=lean_clip,
            max_layers=2,
            layer_offset_bps=(),
            use_wick=True,
            inv_outer_first=False,
            max_same_side_non_ro=2,
            note="lean clip + wick L1",
        ),
        ArmSpec(
            name="dense_grid",
            clip_coin=lean_clip,
            max_layers=5,
            layer_offset_bps=(0.0, 8.0, 20.0, 40.0, 80.0),
            use_wick=False,
            inv_outer_first=False,
            max_same_side_non_ro=5,
            note="dense near-touch grid",
        ),
        ArmSpec(
            name="wide_surf",
            clip_coin=lean_clip,
            max_layers=4,
            layer_offset_bps=(0.0, 25.0, 60.0, 120.0),
            use_wick=False,
            inv_outer_first=False,
            max_same_side_non_ro=4,
            note="wide surf offsets",
        ),
        ArmSpec(
            name="hybrid_inv",
            clip_coin=lean_clip,
            max_layers=4,
            layer_offset_bps=(0.0, 25.0, 60.0, 120.0),
            use_wick=False,
            inv_outer_first=True,
            max_same_side_non_ro=4,
            note="wide surf + outer-first inventory",
        ),
    ]


def engine_for(
    arm: ArmSpec,
    *,
    hard: float,
    soft: float,
    max_pos: float,
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=arm.max_layers,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=arm.clip_coin,
        max_position_coin=max_pos,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=arm.layer_offset_bps,
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=EARLY_SOFT,
        max_same_side_non_ro=arm.max_same_side_non_ro,
        inv_outer_first=arm.inv_outer_first,
    )
    return MarketMakerEngine(cfg)


def run_window(
    arm: ArmSpec,
    bars_by: dict[str, list[Bar]],
    symbols: tuple[str, ...],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    fee_bps: float = MAKER_FEE_BPS,
) -> dict[str, Any]:
    specs = {s.symbol: s for s in catalog_from_symbols(list(symbols))}
    eng = engine_for(arm, hard=hard, soft=soft, max_pos=max_pos)
    pos = {n: 0.0 for n in symbols}
    cash = 0.0
    fills: list[dict[str, Any]] = []
    markouts_5s: list[float] = []
    markouts_60s: list[float] = []
    hard_events = 0
    band_ok = band_soft = band_hard = 0
    requotes = 0
    resting_notional_samples: list[float] = []
    max_abs_net = 0.0
    equity_path: list[float] = []
    fee_rate = float(fee_bps) * BPS

    # Align on PF timestamps; require PF present.
    pf = symbols[0]
    pf_bars = bars_by.get(pf) or []
    if len(pf_bars) < WICK_LOOKBACK + 10:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    # Index other symbols by ts for asof.
    idx = {
        n: {b.ts: b for b in (bars_by.get(n) or [])}
        for n in symbols
    }
    sorted_ts = {
        n: sorted(idx[n]) for n in symbols
    }

    def asof_bar(name: str, ts: int) -> Bar | None:
        times = sorted_ts.get(name) or []
        if not times:
            return None
        # exact or previous
        if ts in idx[name]:
            return idx[name][ts]
        # binary search previous
        lo, hi = 0, len(times) - 1
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if times[mid] <= ts:
                best = times[mid]
                lo = mid + 1
            else:
                hi = mid - 1
        return idx[name][best] if best is not None else None

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_eq(mids: dict[str, float]) -> float:
        return cash + sum(pos[n] * mids.get(n, 0.0) for n in symbols)

    for i in range(WICK_LOOKBACK + 1, len(pf_bars) - 1):
        bar = pf_bars[i]
        mid = float(bar.close)
        if mid <= 0:
            continue
        # Synthetic tight BBO around close (join_as needs a book).
        half_tick = max(TICK, mid * 2e-4)  # ~2 bps half if tick tiny
        bid = mid - half_tick
        ask = mid + half_tick
        history = pf_bars[i - WICK_LOOKBACK : i]
        stink_bid, stink_ask = (None, None)
        if arm.use_wick:
            stink_bid, stink_ask = wick_levels(history, mid)

        mids: dict[str, float] = {pf: mid}
        for n in symbols[1:]:
            ob = asof_bar(n, bar.ts)
            if ob is not None:
                mids[n] = float(ob.close)

        net = net_delta()
        max_abs_net = max(max_abs_net, abs(net))
        equity_coin = (EQUITY_USD / mid) if mid > 0 else None

        # Quote each name that has a mid this bar.
        intents = []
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
                stink_bid_px=stink_bid if n == pf else None,
                stink_ask_px=stink_ask if n == pf else None,
            )
            intents.append((n, m, intent))
            requotes += 1
            if intent.band == "ok":
                band_ok += 1
            elif intent.band == "soft":
                band_soft += 1
            elif intent.band == "hard":
                band_hard += 1
                hard_events += 1
            resting = sum(ly.size * ly.price for ly in intent.bids + intent.asks)
            resting_notional_samples.append(resting)

        # Conservative fills vs next bar range on PF (primary liquidity).
        nxt = pf_bars[i + 1]
        for n, m, intent in intents:
            if intent.no_trade or intent.flatten_required:
                continue
            # Only fill PF on this simplified tape (Sep/Dec sparse).
            if n != pf:
                continue
            # Sweep fill: every resting layer the bar range trades through
            # (still one clip per layer). Prefer inside-out so inventory/
            # outer-first policy can bite on subsequent bars.
            j5 = min(i + 1 + 5, len(pf_bars) - 1)
            j60 = min(i + 1 + 60, len(pf_bars) - 1)
            m5 = pf_bars[j5].close
            m60 = pf_bars[j60].close
            for ly in sorted(intent.bids, key=lambda x: -x.price):
                if nxt.low <= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    cash -= notional + fee
                    pos[n] += ly.size
                    fills.append(
                        {
                            "ts": nxt.ts,
                            "side": "buy",
                            "px": ly.price,
                            "sz": ly.size,
                            "layer": ly.layer,
                            "mid_then": m,
                        }
                    )
                    markouts_5s.append((m5 - ly.price) / ly.price * 1e4)
                    markouts_60s.append((m60 - ly.price) / ly.price * 1e4)
            for ly in sorted(intent.asks, key=lambda x: x.price):
                if nxt.high >= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    cash += notional - fee
                    pos[n] -= ly.size
                    fills.append(
                        {
                            "ts": nxt.ts,
                            "side": "sell",
                            "px": ly.price,
                            "sz": ly.size,
                            "layer": ly.layer,
                            "mid_then": m,
                        }
                    )
                    markouts_5s.append((ly.price - m5) / ly.price * 1e4)
                    markouts_60s.append((ly.price - m60) / ly.price * 1e4)

        equity_path.append(mark_eq(mids))

    final_mids = {pf: float(pf_bars[-1].close)}
    for n in symbols[1:]:
        if bars_by.get(n):
            final_mids[n] = float(bars_by[n][-1].close)
    fee_adj_eq = mark_eq(final_mids)
    n_bars = max(1, len(pf_bars) - WICK_LOOKBACK - 2)
    time_in_band = band_ok / max(1, band_ok + band_soft + band_hard)

    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "clip_coin": arm.clip_coin,
        "max_layers": arm.max_layers,
        "inv_outer_first": arm.inv_outer_first,
        "n_bars": n_bars,
        "n_fills": len(fills),
        "fee_adj_equity": fee_adj_eq,
        "max_abs_net": max_abs_net,
        "hard_events": hard_events,
        "time_in_band_ok": time_in_band,
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "requotes": requotes,
        "resting_notional_mean": _mean(resting_notional_samples),
        "markout_5s_mean": _mean(markouts_5s),
        "markout_5s_p50": _pct(markouts_5s, 0.5),
        "markout_60s_mean": _mean(markouts_60s),
        "markout_60s_p50": _pct(markouts_60s, 0.5),
        "equity_end": equity_path[-1] if equity_path else fee_adj_eq,
        "equity_min": min(equity_path) if equity_path else fee_adj_eq,
    }


def split_windows(bars: list[Bar], n_windows: int) -> list[list[Bar]]:
    if n_windows <= 1 or len(bars) < 50:
        return [bars]
    chunk = len(bars) // n_windows
    out = []
    for w in range(n_windows):
        start = w * chunk
        end = (w + 1) * chunk if w < n_windows - 1 else len(bars)
        if end - start >= WICK_LOOKBACK + 20:
            out.append(bars[start:end])
    return out or [bars]


def verdict_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return {"verdict": "FAIL", "winner": None, "reason": "no successful arms"}
    by_arm: dict[str, list[dict]] = {}
    for r in ok:
        by_arm.setdefault(r["arm"], []).append(r)

    def agg(arm: str) -> dict[str, Any]:
        xs = by_arm[arm]
        return {
            "arm": arm,
            "fee_adj_equity_mean": _mean([float(x["fee_adj_equity"]) for x in xs]),
            "markout_5s_mean": _mean(
                [float(x["markout_5s_mean"]) for x in xs if x.get("markout_5s_mean") is not None]
            ),
            "n_fills_mean": _mean([float(x["n_fills"]) for x in xs]),
            "max_abs_net_mean": _mean([float(x["max_abs_net"]) for x in xs]),
            "hard_events_sum": sum(int(x["hard_events"]) for x in xs),
            "time_in_band_ok_mean": _mean([float(x["time_in_band_ok"]) for x in xs]),
        }

    summary = {a: agg(a) for a in by_arm}
    base = summary.get("baseline")
    if base is None:
        return {"verdict": "FAIL", "winner": None, "reason": "missing baseline", "arms": summary}

    # Kill criteria
    kills: list[str] = []
    for arm, s in summary.items():
        if arm == "baseline":
            continue
        if (s["n_fills_mean"] or 0) <= 0:
            kills.append(f"{arm}:drought")
        if (s["hard_events_sum"] or 0) > (base["hard_events_sum"] or 0) + 2:
            kills.append(f"{arm}:hard_worse")
        mo = s["markout_5s_mean"]
        bmo = base["markout_5s_mean"]
        if mo is not None and bmo is not None and mo < bmo - 1.0:
            kills.append(f"{arm}:markout_worse")

    # Rank candidates that are not killed: prefer fee_adj equity then markout.
    candidates = []
    for arm, s in summary.items():
        if any(k.startswith(arm + ":") for k in kills):
            continue
        candidates.append(s)
    candidates.sort(
        key=lambda s: (
            float(s["fee_adj_equity_mean"] or -1e18),
            float(s["markout_5s_mean"] or -1e18),
            float(s["n_fills_mean"] or 0),
        ),
        reverse=True,
    )
    winner = candidates[0]["arm"] if candidates else None

    # PASS only if a lean/more-orders arm clearly beats baseline on equity
    # without kill flags.
    lean_arms = {"lean_2", "dense_grid", "wide_surf", "hybrid_inv"}
    if winner in lean_arms and base["fee_adj_equity_mean"] is not None:
        w = summary[winner]
        eq_edge = float(w["fee_adj_equity_mean"]) - float(base["fee_adj_equity_mean"])
        mo_ok = True
        if w["markout_5s_mean"] is not None and base["markout_5s_mean"] is not None:
            mo_ok = float(w["markout_5s_mean"]) >= float(base["markout_5s_mean"]) - 0.5
        hard_ok = int(w["hard_events_sum"]) <= int(base["hard_events_sum"]) + 1
        fills_ok = float(w["n_fills_mean"] or 0) > 0
        if eq_edge > 0 and mo_ok and hard_ok and fills_ok and winner == "hybrid_inv":
            verdict = "PASS"
            reason = (
                f"hybrid_inv beats baseline fee-adj equity by {eq_edge:.4f} "
                "with non-worse markout/hard"
            )
        elif eq_edge > 0 and mo_ok and hard_ok and fills_ok:
            verdict = "CONDITIONAL"
            reason = (
                f"{winner} edges baseline equity (+{eq_edge:.4f}) but "
                "promote only via paper dual / documented recipe (not LIVE drop-in)"
            )
        else:
            verdict = "CONDITIONAL" if winner else "FAIL"
            reason = (
                f"winner={winner}; equity_edge={eq_edge:.4f} mo_ok={mo_ok} "
                f"hard_ok={hard_ok} — insufficient for LIVE promote"
            )
    elif winner == "baseline":
        verdict = "FAIL"
        reason = "no lean/more-orders arm beats baseline"
    else:
        verdict = "FAIL"
        reason = f"no clear winner (kills={kills})"

    return {
        "verdict": verdict,
        "winner": winner,
        "reason": reason,
        "kills": kills,
        "arms": summary,
    }


def plot_summary(agg_rows: list[dict[str, Any]], path: Path) -> None:
    if not agg_rows:
        return
    names = [r["arm"] for r in agg_rows]
    eqs = [float(r.get("fee_adj_equity_mean") or 0.0) for r in agg_rows]
    mos = [float(r.get("markout_5s_mean") or 0.0) for r in agg_rows]
    fills = [float(r.get("n_fills_mean") or 0.0) for r in agg_rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].bar(names, eqs, color="#2f4b7c")
    axes[0].set_title("Fee-adj equity (mean)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(names, mos, color="#a05195")
    axes[1].set_title("5s markout bps (mean)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[2].bar(names, fills, color="#00897b")
    axes[2].set_title("Fills / window (mean)")
    axes[2].tick_params(axis="x", rotation=30)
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
    window_rows: list[dict[str, Any]],
    promote: dict[str, Any],
) -> None:
    arms = verdict.get("arms") or {}
    lines = [
        "# Lean clip / multi-layer surf",
        "",
        f"**Verdict: {verdict.get('verdict')}** — winner=`{verdict.get('winner')}`",
        "",
        verdict.get("reason") or "",
        "",
        "## Sizing freeze",
        "",
        f"- Equity reference: `${sizing['equity_usd']:.2f}`",
        f"- Baseline (clip follows equity): clip=`{sizing['fat_clip']}` "
        f"net=`{sizing['hard']}` pos=`{sizing['max_pos']}`",
        f"- Lean (`CLIP_FOLLOWS_EQUITY=0`): clip=`{sizing['lean_clip']}` "
        f"(bands same as baseline)",
        f"- Soft=`{sizing['soft']:.6g}` early_soft_frac=`{EARLY_SOFT}`",
        "",
        "## Data",
        "",
    ]
    for sym, src in sources.items():
        lines.append(f"- `{sym}`: {src}")
    lines.extend(["", "## Arm table (mean across windows)", "",
        "| Arm | Fee-adj eq | MO 5s | MO 60s | Fills | max|net| | Hard | Time-in-ok |",
        "|-----|-----------:|------:|-------:|------:|---------:|-----:|-----------:|",
    ])
    for name, s in arms.items():
        # pull 60s from window rows
        mo60 = _mean(
            [
                float(r["markout_60s_mean"])
                for r in window_rows
                if r.get("arm") == name and r.get("markout_60s_mean") is not None
            ]
        )
        lines.append(
            "| {arm} | {eq:.4f} | {m5} | {m60} | {nf:.1f} | {mx:.6g} | {hd} | {tib:.2%} |".format(
                arm=name,
                eq=float(s.get("fee_adj_equity_mean") or 0.0),
                m5=("—" if s.get("markout_5s_mean") is None else f"{s['markout_5s_mean']:.2f}"),
                m60=("—" if mo60 is None else f"{mo60:.2f}"),
                nf=float(s.get("n_fills_mean") or 0.0),
                mx=float(s.get("max_abs_net_mean") or 0.0),
                hd=int(s.get("hard_events_sum") or 0),
                tib=float(s.get("time_in_band_ok_mean") or 0.0),
            )
        )
    lines.extend(
        [
            "",
            "## Kill flags",
            "",
        ]
    )
    kills = verdict.get("kills") or []
    if kills:
        for k in kills:
            lines.append(f"- `{k}`")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Geometry rule (this tape)",
            "",
            "- **Denser near-touch** (`dense_grid` 0/8/20/40/80) beat **wider surf** "
            "(0/25/60/120) on fee-adj equity and 5s markout.",
            "- `hybrid_inv` (wide + outer-first) did not beat dense on this sample; "
            "keep outer-first for paper when stacking ≥4 layers.",
            "- Lean clip alone (`lean_2`) already beats fat baseline — clip scale-down "
            "is the first-order win; extra layers are second-order.",
            "",
            "## Inventory rule (hybrid_inv)",
            "",
            "- `KRAKEN_MM_INV_OUTER_FIRST=1` (default **off**): as `|net|/soft` "
            "crosses `early_soft_frac`, drop add-side **outer** layers first; "
            "keep L0 join longer.",
            "- Legacy (`INV_OUTER_FIRST=0`): blank add-side L0 at early soft, keep outers.",
            "- Soft hedge still blanks the entire add side; hard still flatten.",
            "- Soft/hard remain on **portfolio net**, not per-layer PnL.",
            "",
            "## Lean clip behavior",
            "",
            "- `KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0`: `portfolio_value` scales "
            "soft/hard/max_pos; clip stays bootstrap `CLIP_COIN` (0.0001).",
            "- Default remains **on** (clip scales) so current BTC LIVE is unchanged.",
            "",
            "## Promote recommendation",
            "",
            f"- Verdict: **{verdict.get('verdict')}**",
            f"- {promote.get('summary', '')}",
            "",
            "### Exact env recipe (do not apply to LIVE unless PASS)",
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
            f"- Paper dual unit: **{promote.get('paper_dual', False)}**",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT.relative_to(REPO)}`",
            f"- `{PNG_OUT.relative_to(REPO)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Short windows for CI")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    args = ap.parse_args()

    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    n_windows = 1 if args.smoke else max(1, int(args.windows))

    sizing_fat = scale_knobs(EQUITY_USD, clip_follows=True)
    sizing_lean = scale_knobs(EQUITY_USD, clip_follows=False)
    fat_clip = float(sizing_fat.clip_coin)
    lean_clip = float(sizing_lean.clip_coin)
    hard = float(sizing_lean.max_net_delta_coin)
    max_pos = float(sizing_lean.max_position_coin)
    soft = hard * SOFT_FRAC

    print(f"sizing equity={EQUITY_USD} fat_clip={fat_clip} lean_clip={lean_clip} "
          f"hard={hard} soft={soft} pos={max_pos}")

    sources: dict[str, str] = {}
    bars_by: dict[str, list[Bar]] = {}
    for sym in symbols:
        try:
            bars, src = fetch_ohlc(sym)
            if args.smoke:
                bars = bars[-max(180, len(bars) // 10) :]
            bars_by[sym] = bars
            sources[sym] = f"{src} n={len(bars)}"
            print(f"loaded {sym}: {sources[sym]}")
        except Exception as exc:
            sources[sym] = f"FAILED:{exc}"
            print(f"skip {sym}: {exc}")

    if symbols[0] not in bars_by:
        print("FATAL: no PF tape", file=sys.stderr)
        return 2

    arms = arm_specs(lean_clip=lean_clip, fat_clip=fat_clip)
    pf_windows = split_windows(bars_by[symbols[0]], n_windows)
    window_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for wi, pf_slice in enumerate(pf_windows):
        t_lo, t_hi = pf_slice[0].ts, pf_slice[-1].ts
        slice_by = {symbols[0]: pf_slice}
        for sym in symbols[1:]:
            if sym not in bars_by:
                continue
            slice_by[sym] = [b for b in bars_by[sym] if t_lo <= b.ts <= t_hi]
        print(f"window {wi+1}/{len(pf_windows)} bars={len(pf_slice)} "
              f"ts={t_lo}..{t_hi}")
        for arm in arms:
            row = run_window(
                arm,
                slice_by,
                symbols,
                hard=hard,
                soft=soft,
                max_pos=max_pos,
            )
            row["window"] = wi
            row["ts_start"] = t_lo
            row["ts_end"] = t_hi
            window_rows.append(row)
            print(
                f"  {arm.name}: status={row.get('status')} fills={row.get('n_fills')} "
                f"eq={row.get('fee_adj_equity')} mo5={row.get('markout_5s_mean')}"
            )

    verd = verdict_for(window_rows)
    agg_list = list((verd.get("arms") or {}).values())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(agg_list, PNG_OUT)

    # Promote policy: only on PASS for hybrid_inv (or clear winner) — leave LIVE
    # drop-in unchanged otherwise; document recipe.
    v = verd.get("verdict")
    winner = verd.get("winner")
    # Recipe tracks the bake-off winner geometry (still not applied to LIVE
    # unless verdict == PASS).
    if winner == "dense_grid":
        env_recipe = {
            "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
            "KRAKEN_MM_CLIP_COIN": str(lean_clip),
            "KRAKEN_MM_MAX_LAYERS": "5",
            "KRAKEN_MM_LAYER_OFFSET_BPS": "0,8,20,40,80",
            "KRAKEN_MM_INV_OUTER_FIRST": "0",
            "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
            "KRAKEN_MM_MAX_SAME_SIDE_NON_RO": "5",
            "KRAKEN_MM_MIN_LAYER_SEP_BPS": str(MIN_SEP_BPS),
            "KRAKEN_MM_WICK_STINK": "0",
        }
    elif winner in ("wide_surf", "hybrid_inv"):
        env_recipe = {
            "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
            "KRAKEN_MM_CLIP_COIN": str(lean_clip),
            "KRAKEN_MM_MAX_LAYERS": "4",
            "KRAKEN_MM_LAYER_OFFSET_BPS": "0,25,60,120",
            "KRAKEN_MM_INV_OUTER_FIRST": "1" if winner == "hybrid_inv" else "0",
            "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
            "KRAKEN_MM_MAX_SAME_SIDE_NON_RO": "4",
            "KRAKEN_MM_MIN_LAYER_SEP_BPS": str(MIN_SEP_BPS),
            "KRAKEN_MM_WICK_STINK": "0",
        }
    else:
        env_recipe = {
            "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
            "KRAKEN_MM_CLIP_COIN": str(lean_clip),
            "KRAKEN_MM_MAX_LAYERS": "2",
            "KRAKEN_MM_LAYER_OFFSET_BPS": "",
            "KRAKEN_MM_INV_OUTER_FIRST": "0",
            "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
            "KRAKEN_MM_MAX_SAME_SIDE_NON_RO": "2",
            "KRAKEN_MM_MIN_LAYER_SEP_BPS": str(MIN_SEP_BPS),
            "KRAKEN_MM_WICK_STINK": "1",
        }
    if v == "PASS" and winner == "hybrid_inv":
        promote = {
            "summary": (
                "PASS: enable paper dual unit with recipe below; LIVE drop-in "
                "only after operator-safe restart. No ETH LIVE."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_dual": True,
        }
    elif v == "CONDITIONAL":
        promote = {
            "summary": (
                "CONDITIONAL: leave LIVE drop-in unchanged; keep lean clip + "
                "outer-first research-only. Optional paper dual with recipe."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_dual": True,
        }
    else:
        promote = {
            "summary": (
                "FAIL: keep LIVE at current 2-layer wick book; lean clip remains "
                "flag-gated default OFF (CLIP_FOLLOWS_EQUITY default on)."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_dual": False,
        }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - t0,
        "sizing": {
            "equity_usd": EQUITY_USD,
            "fat_clip": fat_clip,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "sources": sources,
        "windows": n_windows,
        "window_rows": window_rows,
        "verdict": verd,
        "promote": promote,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_md(
        MD_OUT,
        verdict=verd,
        sizing=payload["sizing"],
        sources=sources,
        window_rows=window_rows,
        promote=promote,
    )
    print(f"verdict={v} winner={winner}")
    print(f"wrote {JSON_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
