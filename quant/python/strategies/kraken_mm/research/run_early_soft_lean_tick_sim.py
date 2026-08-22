#!/usr/bin/env python3
"""Tick-tape A/B: LIVE soft/clip vs soft-lets-go + lean clip (research only).

Baseline  — EARLY_SOFT=0.5, clip follows equity (~0.0002 @ $297), 2-layer wick
Candidate — EARLY_SOFT=0.70, CLIP_FOLLOWS_EQUITY=0 → clip 0.0001, same bands

Data: PF_XBTUSD public derivatives history v3 (event/tick prints), OHLC for wick.
Fill model: conservative trade-through (aggressor + ≥1 tick through), fee-on.
LIVE promote only when candidate clearly OK on inventory travel / fills /
notional / markouts (see verdict_for).

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_early_soft_lean_tick_sim.py
  PYTHONPATH=. ... run_early_soft_lean_tick_sim.py --smoke
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
TICK = 1.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
SYMBOL = "PF_XBTUSD"

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "early_soft_lean_tick_summary.json"
MD_OUT = RESEARCH / "EARLY_SOFT_LEAN_TICK.md"


@dataclass(frozen=True)
class Trade:
    ts: float
    price: float
    size: float
    side: str


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    early_soft_frac: float
    clip_coin: float
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-early-soft-lean-tick/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _parse_iso_s(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def fetch_trades(max_pages: int) -> list[Trade]:
    seen: dict[str, Trade] = {}
    cursor: str | None = None
    stalls = 0
    for page in range(max(1, max_pages)):
        url = (
            "https://futures.kraken.com/derivatives/api/v3/history"
            f"?symbol={SYMBOL}"
        )
        if cursor:
            url += f"&lastTime={urllib.parse.quote(cursor)}"
        try:
            rows = (_http_json(url, timeout=30) or {}).get("history") or []
        except (OSError, ValueError, urllib.error.URLError):
            break
        if not rows:
            break
        added = 0
        for row in rows:
            try:
                uid = str(
                    row.get("uid")
                    or f"{row.get('time')}-{row.get('price')}-{row.get('size')}"
                )
                tr = Trade(
                    ts=_parse_iso_s(str(row["time"])),
                    price=float(row["price"]),
                    size=abs(float(row["size"])),
                    side=str(row.get("side") or "").lower(),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if uid not in seen and tr.size > 0 and tr.price > 0:
                seen[uid] = tr
                added += 1
        next_cursor = str(rows[0]["time"])
        stalls = stalls + 1 if added == 0 or next_cursor == cursor else 0
        cursor = next_cursor
        if stalls >= 2:
            break
        if page and page % 40 == 0:
            print(f"  trade pages={page} unique={len(seen)}")
        time.sleep(0.03)
    return sorted(seen.values(), key=lambda t: (t.ts, t.price))


def fetch_ohlc() -> list[Bar]:
    errors: list[str] = []
    for candidate in (SYMBOL, "PI_XBTUSD"):
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/1m"
        )
        try:
            payload = _http_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            out: list[Bar] = []
            for row in rows or []:
                try:
                    ts = float(row.get("time") or 0)
                    if ts > 10_000_000_000:
                        ts /= 1000.0
                    bar = Bar(
                        ts=ts,
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if bar.high >= bar.low > 0 and bar.close > 0:
                    out.append(bar)
            if out:
                return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    raise RuntimeError(f"no OHLC; errors={errors}")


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
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def engine_for(
    *,
    clip: float,
    hard: float,
    soft: float,
    max_pos: float,
    early_soft: float,
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=2,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=clip,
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
        layer_offset_bps=(),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=early_soft,
        max_same_side_non_ro=2,
        inv_outer_first=False,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float | None:
    i = bisect.bisect_right(trade_ts, ts) - 1
    if i < 0:
        return None
    return prices[i]


def _asof_bars(bars: list[Bar], ts: float, n: int) -> list[Bar]:
    """Bars with bar.ts < ts (causal), last n."""
    times = [b.ts for b in bars]
    end = bisect.bisect_left(times, ts)
    start = max(0, end - n)
    return bars[start:end]


def run_arm(
    arm: ArmSpec,
    trades: list[Trade],
    bars: list[Bar],
    *,
    hard: float,
    soft: float,
    max_pos: float,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    spec = catalog_from_symbols([SYMBOL])[0]
    eng = engine_for(
        clip=arm.clip_coin,
        hard=hard,
        soft=soft,
        max_pos=max_pos,
        early_soft=arm.early_soft_frac,
    )
    fee_rate = MAKER_FEE_BPS * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    pos = 0.0
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path: list[float] = []
    two_sided = 0
    quote_steps = 0
    band_ok = band_soft = band_hard = 0
    hard_events = 0
    fee_paid = 0.0
    resting_px_samples: list[float] = []

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid is not None and sticky_mid > 0:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            if drift >= MID_FOLLOW_BPS:
                need = True

        half = max(TICK, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)
        equity_coin = EQUITY_USD / mid

        if need:
            intent = eng.compute_quotes(
                spec,
                bid=bid,
                ask=ask,
                spot=mid,
                position_size=pos,
                n_instruments=1,
                portfolio_net_delta=pos,
                equity_coin=equity_coin,
                stink_bid_px=stink_bid,
                stink_ask_px=stink_ask,
            )
            sticky = list(intent.bids) + list(intent.asks)
            sticky_mid = mid
            force_requote = False
            quote_steps += 1
            if intent.band == "ok":
                band_ok += 1
            elif intent.band == "soft":
                band_soft += 1
            elif intent.band == "hard":
                band_hard += 1
                hard_events += 1
            if intent.no_trade or intent.flatten_required:
                sticky = []
            for ly in sticky:
                resting_px_samples.append(round(ly.price / TICK) * TICK)
        else:
            intent = eng.compute_quotes(
                spec,
                bid=bid,
                ask=ask,
                spot=mid,
                position_size=pos,
                n_instruments=1,
                portfolio_net_delta=pos,
                equity_coin=equity_coin,
                stink_bid_px=stink_bid,
                stink_ask_px=stink_ask,
            )
            quote_steps += 1
            if intent.band == "ok":
                band_ok += 1
            elif intent.band == "soft":
                band_soft += 1
            elif intent.band == "hard":
                band_hard += 1
                hard_events += 1

        n_bid = sum(1 for ly in sticky if ly.side == "buy")
        n_ask = sum(1 for ly in sticky if ly.side == "sell")
        if n_bid > 0 and n_ask > 0:
            two_sided += 1

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky)
        filled_keys: set[tuple[str, float, int]] = set()
        filled_any = False

        for tr in trades[i0:i1]:
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 4), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (
                    ly.side == "buy"
                    and tr.side == "sell"
                    and tr.price <= ly.price - TICK
                ) or (
                    ly.side == "sell"
                    and tr.side == "buy"
                    and tr.price >= ly.price + TICK
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                fee_paid += fee
                if ly.side == "buy":
                    cash -= notional + fee
                    pos += ly.size
                    signed_mo = +1.0
                else:
                    cash += notional - fee
                    pos -= ly.size
                    signed_mo = -1.0
                filled_keys.add(key)
                filled_any = True
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                if p1 is not None:
                    mo1.append(signed_mo * (p1 - ly.price) / ly.price * 1e4)
                if p5 is not None:
                    mo5.append(signed_mo * (p5 - ly.price) / ly.price * 1e4)
                fills.append(
                    {
                        "ts": tr.ts,
                        "side": ly.side,
                        "px": ly.price,
                        "sz": ly.size,
                        "layer": ly.layer,
                    }
                )
            pending = rem
            sticky = pending
            inv_path.append(pos)
            if abs(pos) >= hard - 1e-15:
                hard_events += 1
                sticky = []
                force_requote = True
                break

        if filled_any:
            force_requote = True
        inv_path.append(pos)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[-1]
    fee_adj_eq = cash + pos * last_mid
    n_fills = len(fills)
    px_counter = Counter(round(f["px"] / TICK) * TICK for f in fills)
    unique_fill_px = len(px_counter)
    top_cluster = max(px_counter.values()) if px_counter else 0
    same_price_frac = (top_cluster / n_fills) if n_fills else 0.0
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)

    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "early_soft_frac": arm.early_soft_frac,
        "clip_coin": arm.clip_coin,
        "soft_band": soft,
        "hard_band": hard,
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "unique_fill_prices": unique_fill_px,
        "same_price_top_frac": same_price_frac,
        "same_price_top_n": top_cluster,
        "notional_traded": notional,
        "max_abs_net": max_abs_net,
        "inv_prog_peak": max_abs_net / soft if soft > 0 else 0.0,
        "final_net": pos,
        "time_two_sided": time_two_sided,
        "hard_events": hard_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "markout_1s_n": len(mo1),
        "markout_5s_n": len(mo5),
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "resting_unique_prices": len(set(resting_px_samples)),
        "tape_start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
    }


def verdict_for(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    if base.get("status") != "ok" or cand.get("status") != "ok":
        return {
            "verdict": "FAIL",
            "live_ok": False,
            "reason": "blocked arms",
            "base": base,
            "cand": cand,
        }

    reasons: list[str] = []
    kills: list[str] = []

    # Soft lets go: peak |net|/soft should reach farther into the soft band,
    # or absolute |net| rises. Lean clip alone can shrink absolute |net|.
    prog_b = float(base.get("inv_prog_peak") or 0.0)
    prog_c = float(cand.get("inv_prog_peak") or 0.0)
    inv_ok = (prog_c + 1e-9 >= prog_b) or (
        float(cand["max_abs_net"]) >= float(base["max_abs_net"]) - 1e-12
    )
    if inv_ok:
        reasons.append(
            f"max|net| {base['max_abs_net']:.6g}→{cand['max_abs_net']:.6g} "
            f"(inv_prog {prog_b:.2f}→{prog_c:.2f})"
        )
    else:
        kills.append("inventory_not_farther")

    # More fills OR similar notional at half clip.
    fills_up = int(cand["n_fills"]) >= int(base["n_fills"])
    notional_ok = float(cand["notional_traded"]) >= 0.70 * float(
        base["notional_traded"] or 1e-12
    )
    clip_down = float(cand["clip_coin"]) < float(base["clip_coin"]) - 1e-15
    if fills_up or (clip_down and notional_ok):
        reasons.append(
            f"fills {base['n_fills']}→{cand['n_fills']}; "
            f"notional {base['notional_traded']:.2f}→{cand['notional_traded']:.2f}"
        )
    else:
        kills.append("fills_notional_weak")

    # Less same-price concentration preferred (not a hard kill if ambiguous).
    cluster_better = float(cand["same_price_top_frac"]) <= float(
        base["same_price_top_frac"]
    ) + 0.05
    if cluster_better:
        reasons.append(
            f"same-price top frac {base['same_price_top_frac']:.2f}→"
            f"{cand['same_price_top_frac']:.2f}"
        )

    # Markouts not clearly worse (allow 0.5 bps slack).
    for key, label in (("markout_1s_mean", "m1"), ("markout_5s_mean", "m5")):
        bmo, cmo = base.get(key), cand.get(key)
        if bmo is None or cmo is None:
            continue
        if float(cmo) < float(bmo) - 0.5:
            kills.append(f"{label}_worse")
        else:
            reasons.append(f"{label} {float(bmo):+.2f}→{float(cmo):+.2f}")

    if int(cand["hard_events"]) > int(base["hard_events"]) + 2:
        kills.append("hard_worse")

    if kills:
        return {
            "verdict": "FAIL" if len(kills) >= 2 else "AMBIGUOUS",
            "live_ok": False,
            "kills": kills,
            "reasons": reasons,
        }

    # PASS only when inventory farther + fill/notional ok + no markout kill.
    return {
        "verdict": "PASS",
        "live_ok": True,
        "kills": [],
        "reasons": reasons,
    }


def write_md(payload: dict[str, Any], path: Path) -> None:
    base = payload["baseline"]
    cand = payload["candidate"]
    verd = payload["verdict"]
    lines = [
        "# Early soft + lean clip (tick tape)",
        "",
        f"**Verdict: {verd.get('verdict')}** — live_ok=`{verd.get('live_ok')}`",
        "",
        verd.get("reason") or "; ".join(verd.get("reasons") or []) or "",
        "",
        "## Sizing",
        "",
        f"- Equity ref: `${EQUITY_USD:.0f}`",
        f"- Soft/hard/pos: `{payload['sizing']['soft']}` / "
        f"`{payload['sizing']['hard']}` / `{payload['sizing']['max_pos']}`",
        f"- Baseline clip=`{base.get('clip_coin')}` early_soft=`{base.get('early_soft_frac')}`",
        f"- Candidate clip=`{cand.get('clip_coin')}` early_soft=`{cand.get('early_soft_frac')}`",
        "",
        "## Tape",
        "",
        f"- `{SYMBOL}` trades n=`{payload['tape']['n_trades']}` "
        f"{payload['tape']['start']} → {payload['tape']['end']}",
        f"- Source: `{payload['tape']['source']}`",
        "",
        "## Table",
        "",
        "| Arm | clip | soft | n_fills | uniq px | same-px top% | "
        "max|net| | two-sided | m1 | m5 | notional | hard |",
        "|-----|-----:|-----:|--------:|--------:|-------------:|--------:|"
        "----------:|---:|---:|---------:|-----:|",
    ]
    for row in (base, cand):
        if row.get("status") != "ok":
            lines.append(f"| {row.get('arm')} | blocked |||||")
            continue
        lines.append(
            "| {arm} | {clip:.6g} | {soft:.2f} | {nf} | {up} | {spf:.0%} | "
            "{mn:.6g} | {ts:.0%} | {m1} | {m5} | {notional:.2f} | {hard} |".format(
                arm=row["arm"],
                clip=row["clip_coin"],
                soft=row["early_soft_frac"],
                nf=row["n_fills"],
                up=row["unique_fill_prices"],
                spf=row["same_price_top_frac"],
                mn=row["max_abs_net"],
                ts=row["time_two_sided"],
                m1=(
                    f"{row['markout_1s_mean']:+.2f}"
                    if row.get("markout_1s_mean") is not None
                    else "n/a"
                ),
                m5=(
                    f"{row['markout_5s_mean']:+.2f}"
                    if row.get("markout_5s_mean") is not None
                    else "n/a"
                ),
                notional=row["notional_traded"],
                hard=row["hard_events"],
            )
        )
    lines.extend(
        [
            "",
            "## LIVE recipe (apply only on PASS)",
            "",
            "```",
        ]
    )
    for k, v in (payload.get("live_env") or {}).items():
        lines.append(f"{k}={v}")
    lines.extend(
        [
            "```",
            "",
            f"- LIVE applied: **{payload.get('live_applied', False)}**",
            "- Antifarm / fee floor: **unchanged**",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT.relative_to(REPO)}`",
            "",
        ]
    )
    if verd.get("kills"):
        lines.insert(6, f"Kills: `{', '.join(verd['kills'])}`")
        lines.insert(7, "")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trade-pages", type=int, default=200)
    args = ap.parse_args()
    pages = 25 if args.smoke else max(40, int(args.trade_pages))

    sizing_fat = scale_knobs(EQUITY_USD, clip_follows=True)
    sizing_lean = scale_knobs(EQUITY_USD, clip_follows=False)
    fat_clip = float(sizing_fat.clip_coin)
    lean_clip = float(sizing_lean.clip_coin)
    hard = float(sizing_fat.max_net_delta_coin)
    max_pos = float(sizing_fat.max_position_coin)
    soft = hard * SOFT_FRAC

    print(
        f"sizing equity={EQUITY_USD} fat_clip={fat_clip} lean_clip={lean_clip} "
        f"hard={hard} soft={soft} pos={max_pos}"
    )

    print(f"fetching trades pages={pages}…")
    trades = fetch_trades(pages)
    print(f"trades n={len(trades)}")
    bars = fetch_ohlc()
    print(f"ohlc n={len(bars)}")

    baseline = ArmSpec(
        name="baseline_live",
        early_soft_frac=0.5,
        clip_coin=fat_clip,
        note="LIVE-like: soft=0.5, clip follows equity",
    )
    candidate = ArmSpec(
        name="soft70_lean",
        early_soft_frac=0.70,
        clip_coin=lean_clip,
        note="soft lets go 0.70 + lean clip 0.0001",
    )

    print("running baseline…")
    base_row = run_arm(baseline, trades, bars, hard=hard, soft=soft, max_pos=max_pos)
    print(
        f"  fills={base_row.get('n_fills')} max|net|={base_row.get('max_abs_net')} "
        f"m5={base_row.get('markout_5s_mean')}"
    )
    print("running candidate…")
    cand_row = run_arm(candidate, trades, bars, hard=hard, soft=soft, max_pos=max_pos)
    print(
        f"  fills={cand_row.get('n_fills')} max|net|={cand_row.get('max_abs_net')} "
        f"m5={cand_row.get('markout_5s_mean')}"
    )

    verd = verdict_for(base_row, cand_row)
    live_env = {
        "KRAKEN_MM_EARLY_SOFT_FRAC": "0.70",
        "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
        "KRAKEN_MM_CLIP_COIN": str(lean_clip),
    }
    payload = {
        "sizing": {
            "equity_usd": EQUITY_USD,
            "fat_clip": fat_clip,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "tape": {
            "symbol": SYMBOL,
            "n_trades": len(trades),
            "start": base_row.get("tape_start") or cand_row.get("tape_start"),
            "end": base_row.get("tape_end") or cand_row.get("tape_end"),
            "source": "kraken_futures_v3_history",
            "pages": pages,
        },
        "baseline": base_row,
        "candidate": cand_row,
        "verdict": verd,
        "live_env": live_env,
        "live_applied": False,
        "fee_floor_bps": MAKER_FEE_BPS + FEE_BUFFER_BPS,
        "antifarm": "unchanged",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_md(payload, MD_OUT)
    print(json.dumps({"verdict": verd, "live_env": live_env}, indent=2, default=str))
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
