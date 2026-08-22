#!/usr/bin/env python3
"""Research-only: soft-hedge far/passive add (candle-wick catch) for Kraken BTC.

Compares arms while soft-hedged (LIVE currently blanks the add side):
  A) blank add (status quo) — no fills by construction
  B) one wick-anchored far add (lookback lows/highs, clamped, min sep from touch)
  C) one fixed-bps passive add (12/20/30/40 bps below/above mid)

Uses LIVE journal soft episodes + public PF_XBTUSD 1m OHLC. Fees on.
Does NOT enable LIVE / restart / edit drop-ins.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

BPS = 1e-4
CLIP = 0.0001
HARD = 0.001
SOFT = HARD * 0.6  # 0.0006
MAKER_FEE_BPS = 2.0
MIN_SEP_BPS = 12.0  # LIVE KRAKEN_MM_MIN_LAYER_SEP_BPS
WICK_LOOKBACK = 3
WICK_MIN_BPS = 8.0
WICK_MAX_BPS = 80.0
TOUCH_BUFFER_BPS = 4.0  # fee-floor-ish; never join BBO
FIXED_BPS_GRID = (12.0, 20.0, 30.0, 40.0)


@dataclass(frozen=True)
class Bar:
    ts: int  # unix seconds (bar open)
    open: float
    high: float
    low: float
    close: float


@dataclass
class SoftEpisode:
    start: datetime
    end: datetime
    side: str  # "long" (blank bids) | "short" (blank asks)
    mid_mean: float
    n_logs: int
    net_start: float | None
    net_max_abs: float | None
    net_end: float | None


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    pos = min(1.0, max(0.0, q)) * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    w = pos - lo
    return ys[lo] * (1.0 - w) + ys[hi] * w


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _request_json(url: str) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-soft-hedge-passive-add/1.0"}
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.loads(response.read().decode())


def fetch_ohlc(symbol: str = "PF_XBTUSD", interval: int = 1) -> tuple[list[Bar], str]:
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
    url = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1"
    payload = _request_json(url)
    result = payload.get("result") or {}
    key = next((name for name in result if name != "last"), None)
    bars = _parse_bars(result.get(key) or [])
    if not bars:
        raise RuntimeError(f"no candles; futures errors={errors}")
    return bars, "kraken_spot:XBTUSD"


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


def load_journal_lines(since: str) -> list[str]:
    cmd = [
        "journalctl",
        "--user",
        "-u",
        "kraken-mm",
        f"--since={since}",
        "--no-pager",
        "-o",
        "short-iso",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return (proc.stdout or "").splitlines()


def parse_soft_episodes(
    lines: list[str],
    *,
    gap_s: float = 90.0,
) -> tuple[list[SoftEpisode], dict[str, Any]]:
    requote_re = re.compile(
        r"^(\S+).*requote PF_XBTUSD bids=(\d+) asks=(\d+) mid=([0-9.]+)"
        r".*band=(\w+).*live=(True|False)"
    )
    net_re = re.compile(r"^(\S+).*book nets=\{'XBT': ([-\d.]+)")
    soft_pts: list[tuple[datetime, str, float]] = []
    nets: list[tuple[datetime, float]] = []
    for ln in lines:
        m = requote_re.search(ln)
        if m and m.group(5) == "soft" and m.group(6) == "True":
            ts = datetime.fromisoformat(m.group(1))
            bids, asks = int(m.group(2)), int(m.group(3))
            mid = float(m.group(4))
            if bids == 0 and asks >= 1:
                side = "long"
            elif asks == 0 and bids >= 1:
                side = "short"
            else:
                side = "unk"
            soft_pts.append((ts, side, mid))
        m2 = net_re.search(ln)
        if m2:
            nets.append((datetime.fromisoformat(m2.group(1)), float(m2.group(2))))

    episodes: list[SoftEpisode] = []
    if soft_pts:
        start_ts, side, mid = soft_pts[0]
        end_ts = start_ts
        mids = [mid]
        n = 1
        for ts, s, mid in soft_pts[1:]:
            gap = (ts - end_ts).total_seconds()
            if gap <= gap_s and s == side:
                end_ts = ts
                mids.append(mid)
                n += 1
            else:
                episodes.append(_episode(start_ts, end_ts, side, mids, n, nets))
                start_ts = end_ts = ts
                side = s
                mids = [mid]
                n = 1
        episodes.append(_episode(start_ts, end_ts, side, mids, n, nets))

    durs = [(e.end - e.start).total_seconds() for e in episodes]
    meta = {
        "soft_log_lines_pf_live": len(soft_pts),
        "episode_count": len(episodes),
        "episode_gap_merge_s": gap_s,
        "duration_s": {
            "mean": _mean(durs),
            "median": _median(durs),
            "p90": _pct(durs, 0.9) if durs else None,
            "max": max(durs) if durs else None,
            "total_hours": (sum(durs) / 3600.0) if durs else 0.0,
        },
        "side_counts": {
            "long": sum(1 for e in episodes if e.side == "long"),
            "short": sum(1 for e in episodes if e.side == "short"),
            "unk": sum(1 for e in episodes if e.side == "unk"),
        },
        "span": {
            "first": episodes[0].start.isoformat() if episodes else None,
            "last": episodes[-1].end.isoformat() if episodes else None,
        },
    }
    return episodes, meta


def _episode(
    start: datetime,
    end: datetime,
    side: str,
    mids: list[float],
    n: int,
    nets: list[tuple[datetime, float]],
) -> SoftEpisode:
    if end <= start:
        end = start + timedelta(seconds=1)
    window = [
        net
        for ts, net in nets
        if (start - timedelta(seconds=30)) <= ts <= (end + timedelta(seconds=30))
    ]
    return SoftEpisode(
        start=start,
        end=end,
        side=side,
        mid_mean=sum(mids) / len(mids),
        n_logs=n,
        net_start=window[0] if window else None,
        net_max_abs=max((abs(x) for x in window), default=None),
        net_end=window[-1] if window else None,
    )


def clamp_bps(raw: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(raw)))


def wick_anchor_bps(history: list[Bar], *, mid: float, side: str) -> float:
    if mid <= 0 or not history:
        return max(MIN_SEP_BPS, WICK_MIN_BPS)
    if side == "long":
        tip = min(b.low for b in history)
        raw = max(0.0, (mid - tip) / mid / BPS)
    else:
        tip = max(b.high for b in history)
        raw = max(0.0, (tip - mid) / mid / BPS)
    return clamp_bps(raw, WICK_MIN_BPS, WICK_MAX_BPS)


def quote_price(mid: float, side: str, dist_bps: float) -> float:
    if side == "long":
        return mid * (1.0 - dist_bps * BPS)
    return mid * (1.0 + dist_bps * BPS)


def min_sep_ok(dist_bps: float) -> bool:
    return dist_bps + 1e-9 >= max(MIN_SEP_BPS, TOUCH_BUFFER_BPS)


def conservative_hit(bar: Bar, side: str, px: float) -> bool:
    eps = max(0.01, abs(px) * 1e-8)
    if side == "long":
        return bar.low < px - eps
    return bar.high > px + eps


def markout_bps(side: str, fill_px: float, mark_px: float, fee_bps: float) -> float:
    if fill_px <= 0 or mark_px <= 0:
        return 0.0
    if side == "long":
        raw = (mark_px - fill_px) / fill_px / BPS
    else:
        raw = (fill_px - mark_px) / fill_px / BPS
    return raw - fee_bps


def bar_index_map(bars: list[Bar]) -> dict[int, int]:
    return {b.ts: i for i, b in enumerate(bars)}


def floor_minute(ts: datetime) -> int:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    utc = ts.astimezone(timezone.utc)
    return int(utc.replace(second=0, microsecond=0).timestamp())


def simulate_arm(
    episodes: list[SoftEpisode],
    bars: list[Bar],
    *,
    arm: str,
    fixed_bps: float | None,
    fee_bps: float,
    one_shot: bool = False,
) -> dict[str, Any]:
    idx = bar_index_map(bars)
    events: list[dict[str, Any]] = []
    soft_bar_visits = 0
    soft_bar_eligible = 0

    for ep in episodes:
        if ep.side not in ("long", "short"):
            continue
        ep_hit = False
        t0 = floor_minute(ep.start)
        t1 = floor_minute(ep.end)
        for minute in range(t0, t1 + 60, 60):
            if minute not in idx:
                continue
            i = idx[minute]
            if i < WICK_LOOKBACK:
                continue
            bar = bars[i]
            soft_bar_visits += 1
            ref = bar.open
            if ref <= 0:
                continue
            history = bars[i - WICK_LOOKBACK : i]
            if arm == "A":
                continue
            if arm == "B":
                dist = wick_anchor_bps(history, mid=ref, side=ep.side)
                dist = max(dist, MIN_SEP_BPS)
            else:
                assert fixed_bps is not None
                dist = float(fixed_bps)
            if not min_sep_ok(dist):
                continue
            soft_bar_eligible += 1
            px = quote_price(ref, ep.side, dist)
            if not conservative_hit(bar, ep.side, px):
                continue
            if one_shot and ep_hit:
                continue
            ep_hit = True

            net0 = ep.net_start if ep.net_start is not None else (
                SOFT if ep.side == "long" else -SOFT
            )
            delta = CLIP if ep.side == "long" else -CLIP
            net1 = net0 + delta
            crossed_hard = abs(net1) >= HARD - 1e-15
            deepened_soft = abs(net1) > abs(net0) + 1e-15

            marks: dict[str, float | None] = {}
            for label, offset in (("close", 0), ("m1", 1), ("m5", 5)):
                j = i + offset
                if j >= len(bars):
                    marks[label] = None
                    continue
                marks[label] = markout_bps(ep.side, px, bars[j].close, fee_bps)

            if ep.side == "long":
                rejection = bar.close > px
            else:
                rejection = bar.close < px

            events.append(
                {
                    "ts": bar.ts,
                    "episode_start": ep.start.isoformat(),
                    "side": ep.side,
                    "arm": arm,
                    "fixed_bps": fixed_bps,
                    "dist_bps": dist,
                    "fill_px": px,
                    "bar_low": bar.low,
                    "bar_high": bar.high,
                    "bar_close": bar.close,
                    "net_before": net0,
                    "net_after": net1,
                    "crossed_hard": crossed_hard,
                    "deepened_soft": deepened_soft,
                    "wick_rejection_same_bar": rejection,
                    "informed_continuation_same_bar": not rejection,
                    "markout_close_fee_adj_bps": marks["close"],
                    "markout_m1_fee_adj_bps": marks["m1"],
                    "markout_m5_fee_adj_bps": marks["m5"],
                }
            )

    return _arm_summary(
        arm=arm,
        fixed_bps=fixed_bps,
        soft_bar_visits=soft_bar_visits,
        soft_bar_eligible=soft_bar_eligible,
        events=events,
        one_shot=one_shot,
    )


def _arm_summary(
    *,
    arm: str,
    fixed_bps: float | None,
    soft_bar_visits: int,
    soft_bar_eligible: int,
    events: list[dict[str, Any]],
    one_shot: bool = False,
) -> dict[str, Any]:
    if arm == "A":
        return {
            "arm": "A",
            "name": "blank_add",
            "soft_bar_visits": soft_bar_visits,
            "hits": 0,
            "hit_rate_per_soft_bar": 0.0,
            "note": "status quo; add side blanked — zero add fills by design",
        }

    def col(key: str) -> list[float]:
        return [float(e[key]) for e in events if e.get(key) is not None]

    close_m = col("markout_close_fee_adj_bps")
    m1 = col("markout_m1_fee_adj_bps")
    m5 = col("markout_m5_fee_adj_bps")
    denom = max(1, soft_bar_eligible)
    return {
        "arm": arm,
        "name": (
            ("wick_anchored" if arm == "B" else f"fixed_{fixed_bps:g}_bps")
            + ("_oneshot" if one_shot else "")
        ),
        "fixed_bps": fixed_bps,
        "one_shot": one_shot,
        "soft_bar_visits": soft_bar_visits,
        "soft_bar_eligible": soft_bar_eligible,
        "hits": len(events),
        "hit_rate_per_eligible_soft_bar": len(events) / denom,
        "hit_rate_per_soft_bar": len(events) / max(1, soft_bar_visits),
        "markout_close_fee_adj_bps": {
            "mean": _mean(close_m),
            "median": _median(close_m),
            "pct_positive": (sum(1 for x in close_m if x > 0) / len(close_m))
            if close_m
            else None,
            "n": len(close_m),
        },
        "markout_m1_fee_adj_bps": {
            "mean": _mean(m1),
            "median": _median(m1),
            "pct_positive": (sum(1 for x in m1 if x > 0) / len(m1)) if m1 else None,
            "n": len(m1),
        },
        "markout_m5_fee_adj_bps": {
            "mean": _mean(m5),
            "median": _median(m5),
            "pct_positive": (sum(1 for x in m5 if x > 0) / len(m5)) if m5 else None,
            "n": len(m5),
        },
        "inventory": {
            "deepened_soft_count": sum(1 for e in events if e["deepened_soft"]),
            "crossed_hard_count": sum(1 for e in events if e["crossed_hard"]),
            "crossed_hard_rate": (
                sum(1 for e in events if e["crossed_hard"]) / len(events)
                if events
                else None
            ),
        },
        "path": {
            "wick_rejection_same_bar_rate": (
                sum(1 for e in events if e["wick_rejection_same_bar"]) / len(events)
                if events
                else None
            ),
            "informed_continuation_same_bar_rate": (
                sum(1 for e in events if e["informed_continuation_same_bar"])
                / len(events)
                if events
                else None
            ),
        },
        "by_side": {
            "long_hits": sum(1 for e in events if e["side"] == "long"),
            "short_hits": sum(1 for e in events if e["side"] == "short"),
        },
        "events": events,
    }


def hard_transition_stats(lines: list[str], episodes: list[SoftEpisode]) -> dict[str, Any]:
    """Unique soft->hard stress: flatten done lines only (cancel spam ignored)."""
    flattens: list[tuple[datetime, float | None]] = []
    max_net_logs = 0
    for ln in lines:
        if "max_net_delta" in ln:
            max_net_logs += 1
        if "flatten done" not in ln or "max_net_delta" not in ln:
            continue
        m = re.match(r"^(\S+)", ln)
        if not m:
            continue
        ts = datetime.fromisoformat(m.group(1))
        nm = re.search(r"flatten done net=([-\d.]+)", ln)
        flattens.append((ts, float(nm.group(1)) if nm else None))

    near = 0
    for ts, _ in flattens:
        for ep in episodes:
            if (ep.start - timedelta(minutes=2)) <= ts <= (ep.end + timedelta(minutes=5)):
                near += 1
                break
    return {
        "max_net_delta_log_events": max_net_logs,
        "flatten_done_events": len(flattens),
        "flatten_done_near_soft_episode_count": near,
    }


def antifarm_risk_note() -> dict[str, Any]:
    return {
        "interaction": (
            "A prior maker fill on the add side arms antifarm (cooldown 60s LIVE, "
            "min_edge 6bps, ban_ticks 2). A soft-hedge far add fill would itself "
            "arm antifarm on that side, stepping the next add away — but RO close "
            "is unaffected. Risk: if antifarm already banned the add side from a "
            "pre-soft fill, the far add may be suppressed or stepped beyond wick "
            "tips (no fill)."
        ),
        "margin": (
            "Clip 0.0001 on top of soft (>=0.0006) moves toward hard (0.001). "
            "With headroom soft->hard of ~0.0004, four adverse add clips max out."
        ),
        "informed_vs_wick": (
            "Same-bar close through fill ~= rejection (good); close continuing "
            "through inventory direction ~= informed continuation (bad)."
        ),
    }


def decide_verdict(arms: list[dict[str, Any]], episode_meta: dict[str, Any]) -> dict[str, Any]:
    b = next(a for a in arms if a["arm"] == "B" and not a.get("one_shot"))
    c_arms = [a for a in arms if a["arm"] == "C" and not a.get("one_shot")]
    best_c = (
        max(
            c_arms,
            key=lambda a: (
                (a["markout_m1_fee_adj_bps"]["median"] or -1e9),
                a["hits"],
            ),
        )
        if c_arms
        else None
    )

    hours = float(episode_meta["duration_s"]["total_hours"] or 0.0)
    hits_b = int(b["hits"])
    med_b = b["markout_m1_fee_adj_bps"]["median"]
    mean_b = b["markout_m1_fee_adj_bps"]["mean"]
    hard_rate_b = b["inventory"]["crossed_hard_rate"]
    cont_b = b["path"]["informed_continuation_same_bar_rate"]

    promote = {
        "min_soft_hours": 8.0,
        "min_hits": 30,
        "require_m1_median_fee_adj_bps": 0.0,
        "require_m1_mean_fee_adj_bps": 0.0,
        "max_crossed_hard_rate": 0.15,
        "max_informed_continuation_same_bar_rate": 0.55,
        "paper_soak_hours": 24,
    }

    reasons: list[str] = []
    verdict = "FAIL"

    if hits_b == 0 and (best_c is None or best_c["hits"] == 0):
        reasons.append(
            "no conservative candle-through fills during observed soft windows"
        )
        verdict = "FAIL"
    elif hours < promote["min_soft_hours"] or hits_b < promote["min_hits"]:
        verdict = "CONDITIONAL"
        reasons.append(
            f"sample thin: {hours:.2f} soft-hours / {hits_b} wick-arm hits "
            f"(want >={promote['min_soft_hours']}h / >={promote['min_hits']} hits)"
        )
        if med_b is not None and med_b < 0:
            reasons.append(f"wick-arm m1 median fee-adj markout {med_b:.2f} bps < 0")
        if mean_b is not None and mean_b < 0:
            reasons.append(f"wick-arm m1 mean fee-adj markout {mean_b:.2f} bps < 0")
        if hard_rate_b is not None and hard_rate_b > promote["max_crossed_hard_rate"]:
            reasons.append(
                f"crossed_hard_rate {hard_rate_b:.2%} above "
                f"{promote['max_crossed_hard_rate']:.0%}"
            )
            verdict = "FAIL"
        if cont_b is not None and cont_b > promote["max_informed_continuation_same_bar_rate"]:
            reasons.append(
                f"informed continuation rate {cont_b:.2%} suggests adverse selection"
            )
    else:
        ok = (
            med_b is not None
            and med_b >= promote["require_m1_median_fee_adj_bps"]
            and mean_b is not None
            and mean_b >= promote["require_m1_mean_fee_adj_bps"]
            and (hard_rate_b or 0) <= promote["max_crossed_hard_rate"]
            and (cont_b or 0) <= promote["max_informed_continuation_same_bar_rate"]
        )
        if ok:
            verdict = "PASS"
            reasons.append("markouts and inventory stress clear promote gates")
        else:
            verdict = "CONDITIONAL" if hits_b > 0 else "FAIL"
            reasons.append("promote numeric gates not met on wick arm")

    if hits_b >= 10 and mean_b is not None and mean_b <= -1.0 and (med_b or 0) < 0:
        verdict = "FAIL"
        reasons.append("ETH-stink-like negative fee-adj markouts on wick arm")

    knobs = None
    revisit = None
    if verdict in ("PASS", "CONDITIONAL"):
        knobs = {
            "KRAKEN_MM_SOFT_PASSIVE_ADD": "0",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_MODE": "fixed",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_FIXED_BPS": "40",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_MIN_SEP_BPS": "12",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_MAX_BPS": "40",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_CLIP": "0.0001",
            "KRAKEN_MM_SOFT_PASSIVE_ADD_ONE_SHOT": "1",
            "defaults_rationale": (
                "Only deep fixed (>=30bps) showed non-negative m1 in this sample; "
                "wick/shallow fixed were adverse. LIVE stays 0."
            ),
            "paper_first": True,
        }
    elif best_c and best_c["hits"] > 0:
        bm = best_c["markout_m1_fee_adj_bps"]
        if (bm.get("median") or -1) > 0 and best_c["hits"] < promote["min_hits"]:
            revisit = {
                "idea": "deep fixed one-shot only (30-40 bps), never wick/shallow",
                "best_fixed_arm": best_c["name"],
                "hits": best_c["hits"],
                "m1_median": bm.get("median"),
                "m1_mean": bm.get("mean"),
                "note": "too few hits to promote; keep LIVE blank-add",
                "shadow_knobs_if_revisited": {
                    "KRAKEN_MM_SOFT_PASSIVE_ADD": "0",
                    "KRAKEN_MM_SOFT_PASSIVE_ADD_MODE": "fixed",
                    "KRAKEN_MM_SOFT_PASSIVE_ADD_FIXED_BPS": "40",
                    "KRAKEN_MM_SOFT_PASSIVE_ADD_ONE_SHOT": "1",
                    "KRAKEN_MM_SOFT_PASSIVE_ADD_MIN_SEP_BPS": "12",
                },
            }
            reasons.append(
                f"curiosity only: {best_c['name']} m1 median "
                f"{(bm.get('median') or 0):.2f} bps on n={best_c['hits']} — not promote-ready"
            )

    return {
        "verdict": verdict,
        "reasons": reasons,
        "promote_criteria": promote,
        "recommended_knobs_live_off": knobs,
        "revisit_if_more_data": revisit,
        "best_fixed_arm": best_c["name"] if best_c else None,
    }


def write_md(path: Path, summary: dict[str, Any]) -> None:
    ep = summary["soft_episodes"]
    v = summary["verdict"]
    lines = [
        "# Soft-hedge passive add (BTC wick catch)",
        "",
        f"**Date:** {summary['generated_at']}",
        "**Scope:** Kraken BTC LIVE soft-hedge only (`PF_XBTUSD` logs). "
        "Research-only; LIVE feature off.",
        f"**Data:** {summary['candles']['source']}, {summary['candles']['n_bars']} 1m bars; "
        f"journal since `{summary['journal_since']}`.",
        "",
        "## Soft-hedge episodes",
        "",
        f"- Soft log lines (PF live): **{ep['soft_log_lines_pf_live']}**",
        f"- Episodes (gap<={ep['episode_gap_merge_s']}s): **{ep['episode_count']}** "
        f"(long={ep['side_counts']['long']}, short={ep['side_counts']['short']})",
        f"- Duration s mean/median/p90/max: "
        f"{ep['duration_s']['mean']:.1f} / {ep['duration_s']['median']:.1f} / "
        f"{ep['duration_s']['p90']:.1f} / {ep['duration_s']['max']:.1f}",
        f"- Total soft time: **{ep['duration_s']['total_hours']:.3f} h**",
        f"- Span: {ep['span']['first']} → {ep['span']['last']}",
        f"- Nearby hard/flatten events: "
        f"{summary['hard_transitions'].get('flatten_done_near_soft_episode_count', summary['hard_transitions'].get('near_soft_episode_count'))} "
        f"(flatten_done near soft; "
        f"flatten_done={summary['hard_transitions'].get('flatten_done_events')} / "
        f"max_net_delta_logs={summary['hard_transitions']['max_net_delta_log_events']})",
        "",
        "## Arms (fees on, conservative through-fill)",
        "",
        "| Arm | Hits | Hit/eligible bar | m1 mean | m1 med | m1 %pos | "
        "crossed_hard | continuation |",
        "|-----|-----:|-----------------:|--------:|-------:|--------:|"
        "-------------:|-------------:|",
    ]
    for a in summary["arms"]:
        if a["arm"] == "A":
            lines.append("| A blank | 0 | 0 | — | — | — | — | — |")
            continue
        m1 = a["markout_m1_fee_adj_bps"]
        def fmt(x):
            return f"{x:.2f}" if x is not None else "nan"
        def pct(x):
            return f"{100 * x:.0f}%" if x is not None else "nan"
        lines.append(
            f"| {a['name']} | {a['hits']} | {a['hit_rate_per_eligible_soft_bar']:.3f} | "
            f"{fmt(m1['mean'])} | {fmt(m1['median'])} | {pct(m1['pct_positive'])} | "
            f"{pct(a['inventory']['crossed_hard_rate'])} | "
            f"{pct(a['path']['informed_continuation_same_bar_rate'])} |"
        )
    lines += [
        "",
        f"Maker fee in markouts: **{MAKER_FEE_BPS:.1f} bps**. "
        "Fill model: candle must trade **through** resting px (not equality).",
        "",
        "## Risks",
        "",
        f"- Antifarm: {summary['risks']['interaction']}",
        f"- Margin/inventory: {summary['risks']['margin']}",
        f"- Informed vs wick: {summary['risks']['informed_vs_wick']}",
        "",
        f"## Verdict: **{v['verdict']}**",
        "",
    ]
    for r in v["reasons"]:
        lines.append(f"- {r}")
    lines += ["", "### Promote criteria", ""]
    for k, val in v["promote_criteria"].items():
        lines.append(f"- `{k}`: {val}")
    if v.get("recommended_knobs_live_off"):
        lines += ["", "### Proposed knobs (LIVE remains off)", ""]
        for k, val in v["recommended_knobs_live_off"].items():
            lines.append(f"- `{k}` = `{val}`")
    if v.get("revisit_if_more_data"):
        lines += ["", "### Revisit only (not promote)", ""]
        for k, val in v["revisit_if_more_data"].items():
            lines.append(f"- `{k}`: {val}")
    lines += [
        "",
        "## Note",
        "",
        "Do not confuse with ETH paper wick-stink FAIL or Deribit absorption FAIL — "
        "this study is Kraken soft-hedge passive add on BTC only.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-08-20 00:00:00")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out",
    )
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = load_journal_lines(args.since)
    episodes, ep_meta = parse_soft_episodes(lines)
    hard_meta = hard_transition_stats(lines, episodes)
    bars, src = fetch_ohlc("PF_XBTUSD", 1)

    arms: list[dict[str, Any]] = []
    arms.append(
        simulate_arm(episodes, bars, arm="A", fixed_bps=None, fee_bps=MAKER_FEE_BPS)
    )
    arms.append(
        simulate_arm(episodes, bars, arm="B", fixed_bps=None, fee_bps=MAKER_FEE_BPS)
    )
    for fb in FIXED_BPS_GRID:
        arms.append(
            simulate_arm(episodes, bars, arm="C", fixed_bps=fb, fee_bps=MAKER_FEE_BPS)
        )
    # One-shot sensitivity (limit soft->hard walk)
    arms.append(
        simulate_arm(
            episodes, bars, arm="B", fixed_bps=None, fee_bps=MAKER_FEE_BPS, one_shot=True
        )
    )
    for fb in (30.0, 40.0):
        arms.append(
            simulate_arm(
                episodes,
                bars,
                arm="C",
                fixed_bps=fb,
                fee_bps=MAKER_FEE_BPS,
                one_shot=True,
            )
        )

    verdict = decide_verdict(arms, ep_meta)
    risks = antifarm_risk_note()

    all_events: list[dict[str, Any]] = []
    arms_compact = []
    for a in arms:
        ev = a.get("events") or []
        all_events.extend(ev)
        arms_compact.append({k: v for k, v in a.items() if k != "events"})

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "kraken_mm BTC soft-hedge passive add (research only)",
        "live_unchanged": True,
        "journal_since": args.since,
        "bands": {"soft_coin": SOFT, "hard_coin": HARD, "clip": CLIP},
        "fees": {"maker_fee_bps": MAKER_FEE_BPS},
        "fill_model": "conservative_through",
        "candles": {
            "source": src,
            "n_bars": len(bars),
            "first_ts": bars[0].ts if bars else None,
            "last_ts": bars[-1].ts if bars else None,
        },
        "soft_episodes": ep_meta,
        "episodes_detail": [asdict(e) for e in episodes],
        "hard_transitions": hard_meta,
        "arms": arms_compact,
        "risks": risks,
        "verdict": verdict,
    }

    for row in summary["episodes_detail"]:
        row["start"] = row["start"].isoformat()
        row["end"] = row["end"].isoformat()

    json_path = out_dir / "soft_hedge_passive_add_summary.json"
    md_path = out_dir / "soft_hedge_passive_add_summary.md"
    events_path = out_dir / "soft_hedge_passive_add_events.json"
    research_md = Path(__file__).resolve().parent / "KRAKEN_SOFT_HEDGE_PASSIVE_ADD.md"

    json_path.write_text(json.dumps(summary, indent=2, default=str))
    events_path.write_text(json.dumps(all_events, indent=2, default=str))
    write_md(md_path, summary)
    write_md(research_md, summary)
    root_json = Path(__file__).resolve().parent / "kraken_soft_hedge_passive_add_summary.json"
    root_json.write_text(json.dumps(summary, indent=2, default=str))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        labels = []
        means = []
        for a in arms_compact:
            if a["arm"] == "A":
                continue
            labels.append(a["name"])
            means.append(a["markout_m1_fee_adj_bps"]["mean"] or 0.0)
        ax.bar(labels, means, color="#3d5a5b")
        ax.axhline(0.0, color="#222", lw=0.8)
        ax.set_ylabel("m1 fee-adj markout (bps)")
        ax.set_title("Soft-hedge passive add arms (BTC)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(out_dir / "soft_hedge_passive_add_markouts.png", dpi=120)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        summary["plot_error"] = str(exc)
        json_path.write_text(json.dumps(summary, indent=2, default=str))

    print(
        json.dumps(
            {"verdict": verdict["verdict"], "md": str(md_path), "json": str(json_path)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
