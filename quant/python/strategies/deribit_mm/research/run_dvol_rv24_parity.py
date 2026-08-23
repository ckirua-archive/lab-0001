#!/usr/bin/env python3
"""Agent P — DVOL−RV24 parity harness (exp 1).

Compares std-ann (sim / CH recipe) vs QV-ann (live feed recipe) on aligned
underliers: CH btc_usd index, public BTC-PERPETUAL, and optional tape/mids.
Writes research/out/dvol_rv24_parity/parity.json only. No LIVE / strategy edits.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]  # lab/deribit
STRAT = Path.home() / "dev/lab/quant/python/strategies"
sys.path.insert(0, str(STRAT))

from deribit_mm.strategy.carry_target_feed import (  # noqa: E402
    TimedValue,
    _public_json,
    fetch_public_dvol_history,
    fetch_public_price_history,
    parse_timestamp_s,
    rv24_series,
)

OUT_DIR = REPO / "research" / "out" / "dvol_rv24_parity"
CACHE_DIR = OUT_DIR / "cache"
ENV_PATH = Path.home() / ".env"
RV_WINDOW_MIN = 1440
BARS_PER_YEAR = 365.25 * 24 * 60
LIVE_PREMIUM_REF = -32.6
PASS_PREMIUM_REF = 18.0


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_cache_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def fetch_public_perp_range(
    start_s: float, end_s: float, *, timeout_s: float = 20.0
) -> list[TimedValue]:
    """BTC-PERPETUAL 1m closes for an arbitrary [start, end] window."""
    result = _public_json(
        "get_tradingview_chart_data",
        {
            "instrument_name": "BTC-PERPETUAL",
            "start_timestamp": int(start_s * 1000),
            "end_timestamp": int(end_s * 1000),
            "resolution": "1",
        },
        timeout_s=timeout_s,
    )
    if result.get("status") != "ok":
        raise ValueError(f"Deribit chart status={result.get('status')!r}")
    ticks, closes = result.get("ticks") or [], result.get("close") or []
    if len(ticks) != len(closes):
        raise ValueError("Deribit chart ticks/closes length mismatch")
    out: list[TimedValue] = []
    for raw_ts, raw_close in zip(ticks, closes):
        try:
            ts_s = parse_timestamp_s(raw_ts)
            close = float(raw_close)
        except (TypeError, ValueError):
            continue
        if close > 0 and math.isfinite(close) and start_s - 60 <= ts_s <= end_s + 30:
            out.append(TimedValue(close, ts_s, "deribit_public_btc_perpetual_1m"))
    out.sort(key=lambda x: x.ts_s)
    return out


def std_ann_series(
    points: list[TimedValue], *, window: int = RV_WINDOW_MIN
) -> list[TimedValue]:
    """Sim/CH recipe: fixed-N bar pstdev x sqrt(365.25*1440) x 100."""
    if len(points) < 2:
        return []
    rets: list[tuple[float, float]] = []
    for prev, cur in zip(points, points[1:]):
        dt = cur.ts_s - prev.ts_s
        if dt <= 0 or dt > 5 * 60:
            continue
        rets.append((cur.ts_s, math.log(cur.value / prev.value)))
    out: list[TimedValue] = []
    for i in range(window - 1, len(rets)):
        chunk = [rets[j][1] for j in range(i - window + 1, i + 1)]
        if len(chunk) < 30:
            continue
        mu = sum(chunk) / len(chunk)
        var = sum((x - mu) ** 2 for x in chunk) / len(chunk)
        sd = math.sqrt(max(0.0, var))
        rv = sd * math.sqrt(BARS_PER_YEAR) * 100.0
        out.append(TimedValue(rv, rets[i][0], "std_ann_rv24"))
    return out


def latest_at_or_before(series: list[TimedValue], ts_s: float) -> TimedValue | None:
    best: TimedValue | None = None
    for tv in series:
        if tv.ts_s <= ts_s + 1e-9:
            best = tv
        else:
            break
    return best


def ch_client():
    from clickhouse_driver import Client

    env = load_dotenv(ENV_PATH)
    if not env.get("CLICKHOUSE_HOST"):
        raise RuntimeError("CLICKHOUSE_HOST unset")
    return Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env.get("CLICKHOUSE_USER", "default"),
        password=env.get("CLICKHOUSE_PASSWORD", ""),
        database="deribit_btc",
        connect_timeout=10,
        settings={"receive_timeout": 300},
    ), env


def load_ch_index_1m(start_ms: int, end_ms: int) -> list[TimedValue]:
    client, _ = ch_client()
    pad_ms = (RV_WINDOW_MIN + 120) * 60_000
    rows = client.execute(
        """
        SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(price))
        FROM price_indexes
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s
          AND index_name='btc_usd'
        GROUP BY ts ORDER BY ts
        """,
        {"s": int(start_ms) - pad_ms, "e": int(end_ms)},
    )
    out: list[TimedValue] = []
    for ts_ms, price in rows:
        if price is None:
            continue
        p = float(price)
        if p > 0 and math.isfinite(p):
            out.append(TimedValue(p, float(ts_ms) / 1000.0, "ch_price_indexes_btc_usd_1m"))
    return out


def load_ch_mid_1m(start_ms: int, end_ms: int) -> tuple[list[TimedValue], str]:
    """Prefer mids table; else 1m mid from book_snapshots top-of-book."""
    client, _ = ch_client()
    pad_ms = (RV_WINDOW_MIN + 120) * 60_000
    s = int(start_ms) - pad_ms
    e = int(end_ms)

    n_mids = int(client.execute("SELECT count() FROM mids")[0][0])
    if n_mids > 0:
        rows = client.execute(
            """
            SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(mid))
            FROM mids
            WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s
              AND instrument_key IN ('future:BTC-PERPETUAL', 'BTC-PERPETUAL')
            GROUP BY ts ORDER BY ts
            """,
            {"s": s, "e": e},
        )
        out = [
            TimedValue(float(p), float(t) / 1000.0, "ch_mids_btc_perp_1m")
            for t, p in rows
            if p and float(p) > 0
        ]
        if out:
            return out, "ch_mids"

    rows = client.execute(
        """
        SELECT
          intDiv(received_at_ms, 60000)*60000 AS ts,
          avg(
            (
              JSONExtractFloat(arrayElement(JSONExtractArrayRaw(bids_json), 1), 1)
              + JSONExtractFloat(arrayElement(JSONExtractArrayRaw(asks_json), 1), 1)
            ) / 2.0
          ) AS mid
        FROM book_snapshots
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s
          AND instrument_key = 'future:BTC-PERPETUAL'
        GROUP BY ts
        HAVING isFinite(mid) AND mid > 0
        ORDER BY ts
        """,
        {"s": s, "e": e},
    )
    out = [
        TimedValue(float(p), float(t) / 1000.0, "ch_book_mid_btc_perp_1m")
        for t, p in rows
        if p and float(p) > 0
    ]
    if out:
        return out, "ch_book_snapshots_l1"
    return [], "unavailable"


def ch_data_end_ms() -> int | None:
    try:
        client, _ = ch_client()
        mx = client.execute(
            "SELECT max(received_at_ms) FROM price_indexes WHERE index_name='btc_usd'"
        )[0][0]
        return int(mx) if mx else None
    except Exception:
        return None


def series_tail_rv(prices: list[TimedValue], align_ts: float) -> dict[str, float | None]:
    qv = rv24_series(prices)
    std = std_ann_series(prices)
    qv_tv = latest_at_or_before(qv, align_ts)
    std_tv = latest_at_or_before(std, align_ts)
    qv_v = float(qv_tv.value) if qv_tv else None
    std_v = float(std_tv.value) if std_tv else None
    ratio = (qv_v / std_v) if (qv_v and std_v and std_v > 0) else None
    return {
        "qv_ann": qv_v,
        "std_ann": std_v,
        "qv_over_std": ratio,
        "n_prices": float(len(prices)),
        "n_qv": float(len(qv)),
        "n_std": float(len(std)),
        "qv_ts": float(qv_tv.ts_s) if qv_tv else None,
        "std_ts": float(std_tv.ts_s) if std_tv else None,
    }


def classify_verdict(
    *,
    formula_ratio: float | None,
    underlier_gap_pp: float | None,
    premium_live_like: float | None,
    mid_gap_pp: float | None,
) -> str:
    """Map gaps to formula|underlier|mid_noise|genuine_spike|mixed."""
    formula_ok = formula_ratio is not None and abs(formula_ratio - 1.0) < 0.05
    underlier_big = underlier_gap_pp is not None and abs(underlier_gap_pp) >= 8.0
    mid_big = mid_gap_pp is not None and abs(mid_gap_pp) >= 8.0
    still_neg = premium_live_like is not None and premium_live_like < -10.0

    tags: list[str] = []
    if formula_ratio is not None and not formula_ok:
        tags.append("formula")
    if underlier_big:
        tags.append("underlier")
    if mid_big:
        tags.append("mid_noise")
    if formula_ok and not underlier_big and not mid_big and still_neg:
        tags.append("genuine_spike")

    if not tags:
        if formula_ok and still_neg:
            return "genuine_spike"
        return "mixed"
    if len(tags) == 1:
        return tags[0]
    return "mixed"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blockers: list[str] = []
    now_s = time.time()
    window_end_ms = int(now_s * 1000)
    window_start_ms = window_end_ms - 72 * 3600 * 1000
    align_ts = now_s

    paths: dict[str, str] = {"parity_json": str(OUT_DIR / "parity.json")}
    metrics: dict[str, Any] = {
        "window_hours": 72.0,
        "live_premium_ref_pp": LIVE_PREMIUM_REF,
        "pass_premium_ref_pp": PASS_PREMIUM_REF,
    }

    try:
        dvol = fetch_public_dvol_history(now_s=now_s, hours=73.0, timeout_s=20.0)
    except Exception as exc:
        dvol = []
        blockers.append(f"public_dvol_fetch_failed:{exc}")
    try:
        perp = fetch_public_price_history(now_s=now_s, hours=97.0, timeout_s=20.0)
    except Exception as exc:
        perp = []
        blockers.append(f"public_perp_fetch_failed:{exc}")

    dvol_tv = latest_at_or_before(dvol, align_ts) if dvol else None
    dvol_pct = float(dvol_tv.value) if dvol_tv else None
    metrics["dvol_latest_pct"] = dvol_pct
    metrics["dvol_ts_s"] = float(dvol_tv.ts_s) if dvol_tv else None
    metrics["n_dvol"] = len(dvol)
    metrics["n_perp"] = len(perp)

    perp_live = series_tail_rv(perp, align_ts) if perp else {}
    metrics["perp"] = perp_live

    premium_live_like = None
    if dvol_pct is not None and perp_live.get("qv_ann") is not None:
        premium_live_like = dvol_pct - float(perp_live["qv_ann"])
    premium_perp_std = None
    if dvol_pct is not None and perp_live.get("std_ann") is not None:
        premium_perp_std = dvol_pct - float(perp_live["std_ann"])
    metrics["premium_live_like"] = premium_live_like
    metrics["premium_perp_std_like"] = premium_perp_std
    metrics["rv_formula_ratio"] = perp_live.get("qv_over_std")

    if perp:
        cache_perp = CACHE_DIR / "parity_public_perp_1m.csv"
        write_cache_csv(
            cache_perp,
            [{"ts_s": p.ts_s, "close": p.value} for p in perp],
            ["ts_s", "close"],
        )
        paths["cache_perp"] = str(cache_perp)
    if dvol:
        cache_dvol = CACHE_DIR / "parity_public_dvol_1m.csv"
        write_cache_csv(
            cache_dvol,
            [{"ts_s": d.ts_s, "dvol": d.value} for d in dvol],
            ["ts_s", "dvol"],
        )
        paths["cache_dvol"] = str(cache_dvol)

    ch_prices: list[TimedValue] = []
    ch_window: dict[str, Any] = {"mode": "none"}
    underlier_gap_pp = None
    premium_ch_like = None
    mid_gap_pp = None
    mid_meta: dict[str, Any] = {"source": "unavailable"}

    try:
        ch_prices = load_ch_index_1m(window_start_ms, window_end_ms)
        in_live = [
            p
            for p in ch_prices
            if window_start_ms / 1000.0 <= p.ts_s <= window_end_ms / 1000.0
        ]
        if len(in_live) < 60:
            mx = ch_data_end_ms()
            if mx is None:
                blockers.append("ch_price_indexes_unavailable")
            else:
                age_h = (window_end_ms - mx) / 3.6e6
                blockers.append(
                    f"ch_price_indexes_stale_age_h={age_h:.1f};using_ch_last_72h"
                )
                ch_end = mx
                ch_start = mx - 72 * 3600 * 1000
                ch_prices = load_ch_index_1m(ch_start, ch_end)
                ch_window = {
                    "mode": "ch_last_72h",
                    "window_start_ms": ch_start,
                    "window_end_ms": ch_end,
                    "age_h_vs_now": age_h,
                }
                try:
                    perp_hist = fetch_public_perp_range(
                        ch_start / 1000.0 - 26 * 3600, ch_end / 1000.0
                    )
                except Exception as exc:
                    perp_hist = []
                    blockers.append(f"public_perp_hist_for_ch_failed:{exc}")
                align_ch = ch_end / 1000.0
                ch_rv = series_tail_rv(ch_prices, align_ch)
                metrics["ch_index"] = ch_rv
                metrics["ch_window"] = ch_window
                if perp_hist:
                    perp_h_rv = series_tail_rv(perp_hist, align_ch)
                    metrics["perp_on_ch_window"] = perp_h_rv
                    if (
                        perp_h_rv.get("qv_ann") is not None
                        and ch_rv.get("qv_ann") is not None
                    ):
                        underlier_gap_pp = float(perp_h_rv["qv_ann"]) - float(
                            ch_rv["qv_ann"]
                        )
                    if (
                        perp_h_rv.get("std_ann") is not None
                        and ch_rv.get("std_ann") is not None
                    ):
                        metrics["underlier_gap_std_pp"] = float(
                            perp_h_rv["std_ann"]
                        ) - float(ch_rv["std_ann"])
                try:
                    dvol_hist = fetch_public_dvol_history(
                        now_s=align_ch, hours=73.0, timeout_s=20.0
                    )
                    dvol_ch = latest_at_or_before(dvol_hist, align_ch)
                    if dvol_ch and ch_rv.get("std_ann") is not None:
                        premium_ch_like = float(dvol_ch.value) - float(ch_rv["std_ann"])
                        metrics["dvol_on_ch_window_pct"] = float(dvol_ch.value)
                except Exception as exc:
                    blockers.append(f"dvol_on_ch_window_failed:{exc}")

                try:
                    mids, mid_src = load_ch_mid_1m(ch_start, ch_end)
                    mid_meta["source"] = mid_src
                    mid_meta["n"] = len(mids)
                    if mids:
                        mid_rv = series_tail_rv(mids, align_ch)
                        metrics["mid"] = mid_rv
                        if (
                            mid_rv.get("qv_ann") is not None
                            and ch_rv.get("qv_ann") is not None
                        ):
                            mid_gap_pp = float(mid_rv["qv_ann"]) - float(
                                ch_rv["qv_ann"]
                            )
                        cache_mid = CACHE_DIR / "parity_ch_book_mid_1m.csv"
                        write_cache_csv(
                            cache_mid,
                            [{"ts_s": m.ts_s, "mid": m.value} for m in mids],
                            ["ts_s", "mid"],
                        )
                        paths["cache_mid"] = str(cache_mid)
                    else:
                        blockers.append("tape_mid_cache_unavailable")
                except Exception as exc:
                    blockers.append(f"mid_load_failed:{exc}")
                    mid_meta["error"] = str(exc)

                cache_ch = CACHE_DIR / "parity_ch_btc_usd_1m.csv"
                write_cache_csv(
                    cache_ch,
                    [{"ts_s": p.ts_s, "price": p.value} for p in ch_prices],
                    ["ts_s", "price"],
                )
                paths["cache_ch_index"] = str(cache_ch)
        else:
            ch_window = {
                "mode": "live_72h",
                "window_start_ms": window_start_ms,
                "window_end_ms": window_end_ms,
            }
            ch_rv = series_tail_rv(ch_prices, align_ts)
            metrics["ch_index"] = ch_rv
            metrics["ch_window"] = ch_window
            if (
                perp_live.get("qv_ann") is not None
                and ch_rv.get("qv_ann") is not None
            ):
                underlier_gap_pp = float(perp_live["qv_ann"]) - float(ch_rv["qv_ann"])
            if dvol_pct is not None and ch_rv.get("std_ann") is not None:
                premium_ch_like = dvol_pct - float(ch_rv["std_ann"])
            try:
                mids, mid_src = load_ch_mid_1m(window_start_ms, window_end_ms)
                mid_meta["source"] = mid_src
                mid_meta["n"] = len(mids)
                if mids:
                    mid_rv = series_tail_rv(mids, align_ts)
                    metrics["mid"] = mid_rv
                    if (
                        mid_rv.get("qv_ann") is not None
                        and ch_rv.get("qv_ann") is not None
                    ):
                        mid_gap_pp = float(mid_rv["qv_ann"]) - float(ch_rv["qv_ann"])
                else:
                    blockers.append("tape_mid_cache_unavailable")
            except Exception as exc:
                blockers.append(f"mid_load_failed:{exc}")
            cache_ch = CACHE_DIR / "parity_ch_btc_usd_1m.csv"
            write_cache_csv(
                cache_ch,
                [{"ts_s": p.ts_s, "price": p.value} for p in ch_prices],
                ["ts_s", "price"],
            )
            paths["cache_ch_index"] = str(cache_ch)
    except Exception as exc:
        blockers.append(f"ch_load_failed:{exc}")

    metrics["underlier_gap_pp"] = underlier_gap_pp
    metrics["premium_ch_like"] = premium_ch_like
    metrics["mid_gap_pp"] = mid_gap_pp
    metrics["mid_meta"] = mid_meta
    metrics["ch_window"] = metrics.get("ch_window", ch_window)

    metrics["premium_matrix"] = {
        "dvol_minus_perp_qv": premium_live_like,
        "dvol_minus_perp_std": premium_perp_std,
        "dvol_minus_ch_std": premium_ch_like,
        "perp_qv_minus_ch_qv": underlier_gap_pp,
        "mid_qv_minus_ch_qv": mid_gap_pp,
    }

    if premium_ch_like is None and premium_perp_std is not None:
        metrics["premium_ch_like_proxy_perp_std"] = premium_perp_std
        blockers.append(
            "premium_ch_like_unavailable_on_live_window;proxy=dvol_minus_perp_std"
        )

    verdict_class = classify_verdict(
        formula_ratio=metrics.get("rv_formula_ratio"),
        underlier_gap_pp=underlier_gap_pp,
        premium_live_like=premium_live_like,
        mid_gap_pp=mid_gap_pp,
    )
    metrics["verdict_class"] = verdict_class

    ratio = metrics.get("rv_formula_ratio")
    ratio_s = f"{ratio:.4f}" if isinstance(ratio, (int, float)) else "n/a"
    ug = underlier_gap_pp
    ug_s = f"{ug:+.2f} pp" if isinstance(ug, (int, float)) else "n/a"
    pl = premium_live_like
    pl_s = f"{pl:+.2f} pp" if isinstance(pl, (int, float)) else "n/a"
    pc = premium_ch_like if premium_ch_like is not None else metrics.get(
        "premium_ch_like_proxy_perp_std"
    )
    pc_s = f"{pc:+.2f} pp" if isinstance(pc, (int, float)) else "n/a"

    verdict = (
        f"Parity class={verdict_class}: QV/std ratio={ratio_s} on PERP, "
        f"underlier gap (PERP-index)={ug_s}, premium_live_like={pl_s}, "
        f"premium_ch_like={pc_s}."
    )

    status = "ok"
    if not perp or dvol_pct is None:
        status = "fail"
        if not perp:
            blockers.append("no_public_perp_series")
        if dvol_pct is None:
            blockers.append("no_public_dvol")

    payload = {
        "agent": "P",
        "status": status,
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "verdict": verdict,
        "metrics": metrics,
        "paths": paths,
        "blockers": blockers,
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = OUT_DIR / "parity.json"
    atomic_write_json(out_path, payload)
    print(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
