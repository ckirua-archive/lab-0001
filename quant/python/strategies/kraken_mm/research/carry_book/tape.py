"""Aligned 1s carry-book tape: PF public trades + CH FF minute BBO + charts fallback."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kraken_mm.research.pair_realistic.tape import (
    BTC_SYMBOL,
    ETH_SYMBOL,
    align_pf_tapes,
    load_pf_tapes,
    tape_summary,
)
from kraken_mm.strategy.carry_book import (
    FF_ETH_SEP,
    FF_XBT_DEC,
    FF_XBT_SEP,
    PF_ETH,
    PF_XBT,
)

RESEARCH = Path(__file__).resolve().parents[1]
OUT_DIR = RESEARCH / "out" / "cross_sectional_carry_book"
FF_SYMBOLS = (FF_XBT_SEP, FF_XBT_DEC, FF_ETH_SEP)
ALL_SYMBOLS = (PF_XBT, FF_XBT_SEP, FF_XBT_DEC, PF_ETH, FF_ETH_SEP)
SYNTHETIC_FF_FAIL_FRAC = 0.20
MIN_REAL_FF_FRAC = 0.80


@dataclass(frozen=True)
class CarryBookTape:
    ts_ms: np.ndarray
    mids: dict[str, np.ndarray]
    spreads_bps: dict[str, np.ndarray]
    overlap_h: float
    n_steps: int
    source: str
    gaps: tuple[str, ...]
    pf_source: str
    ff_source: str
    synthetic_ff_frac: float
    real_ff_frac: float


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))


def _ch_client() -> Any:
    from clickhouse_driver import Client

    _load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST unset")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        connect_timeout=10,
        send_receive_timeout=120,
    )


def debug_ch_ff_coverage(
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    client: Any | None = None,
) -> dict[str, Any]:
    """Diagnose CH n=0: symbol presence, book_kind, time window."""
    ch = client or _ch_client()
    info: dict[str, Any] = {"symbol": symbol, "start_ms": start_ms, "end_ms": end_ms}
    try:
        rows = ch.execute(
            """
            SELECT count(), min(received_at_ms), max(received_at_ms)
            FROM kraken_eu.book_snapshots
            WHERE symbol = %(symbol)s
            """,
            {"symbol": symbol},
        )
        info["total_rows"] = int(rows[0][0]) if rows else 0
        info["global_min_ms"] = int(rows[0][1]) if rows and rows[0][1] else None
        info["global_max_ms"] = int(rows[0][2]) if rows and rows[0][2] else None
        kinds = ch.execute(
            """
            SELECT book_kind, count()
            FROM kraken_eu.book_snapshots
            WHERE symbol = %(symbol)s AND received_at_ms BETWEEN %(start)s AND %(end)s
            GROUP BY book_kind
            """,
            {"symbol": symbol, "start": start_ms, "end": end_ms},
        )
        info["book_kinds_in_window"] = {str(k): int(c) for k, c in kinds}
    except Exception as exc:  # noqa: BLE001
        info["debug_error"] = str(exc)
    return info


def fetch_ff_bbo(
    symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    client: Any | None = None,
) -> dict[int, dict[str, float]]:
    """Minute-end BBO from kraken_eu.book_snapshots."""
    ch = client or _ch_client()
    query = """
    SELECT
        toUInt64(toStartOfMinute(fromUnixTimestamp64Milli(received_at_ms))) AS minute,
        argMax(JSONExtractFloat(bids_json, 1, 1), received_at_ms) AS bid,
        argMax(JSONExtractFloat(asks_json, 1, 1), received_at_ms) AS ask
    FROM kraken_eu.book_snapshots
    WHERE symbol = %(symbol)s
      AND book_kind = 'snapshot'
      AND received_at_ms BETWEEN %(start)s AND %(end)s
    GROUP BY minute
    ORDER BY minute
    """
    rows = ch.execute(query, {"symbol": symbol, "start": start_ms, "end": end_ms})
    out: dict[int, dict[str, float]] = {}
    for minute, bid, ask in rows:
        bid, ask = float(bid), float(ask)
        if bid <= 0 or ask <= bid:
            continue
        mid = 0.5 * (bid + ask)
        out[int(minute)] = {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread_bps": (ask - bid) / mid * 1e4,
        }
    return out


def fetch_ff_candles_bbo(symbol: str, start_s: int, end_s: int) -> dict[int, dict[str, float]]:
    """Kraken Charts 1m trade candles fallback (run_taker_participation pattern)."""
    out: dict[int, dict[str, float]] = {}
    cursor = start_s
    while cursor <= end_s:
        qs = urllib.parse.urlencode({"from": cursor, "to": end_s, "count": 7000})
        url = f"https://futures.kraken.com/api/charts/v1/trade/{symbol}/1m?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "kraken-mm-carry-book/1.0"})
        with urllib.request.urlopen(req, timeout=45) as response:
            payload = json.load(response)
        rows = payload.get("candles") or []
        if not rows:
            break
        for row in rows:
            ts = int(float(row["time"]) / (1000 if float(row["time"]) > 1e12 else 1))
            if ts < start_s or ts > end_s:
                continue
            lo, hi = float(row["low"]), float(row["high"])
            close = float(row["close"])
            if lo <= 0 or hi <= lo:
                continue
            mid = close
            spread_bps = (hi - lo) / mid * 1e4 if mid > 0 else 5.0
            out[ts] = {"bid": lo, "ask": hi, "mid": mid, "spread_bps": spread_bps}
        nxt = max(out) + 60 if out else cursor + 3600
        if nxt <= cursor or not payload.get("more_candles"):
            break
        cursor = nxt
    return out


def _ff_mid_at(bbo: dict[int, dict[str, float]], ts_s: int) -> tuple[float, float, str] | None:
    if not bbo:
        return None
    keys = [k for k in bbo if k <= ts_s]
    if not keys:
        return None
    row = bbo[max(keys)]
    return float(row["mid"]), float(row["spread_bps"]), "real"


def build_carry_book_tape(
    *,
    pages: int = 800,
    refresh: bool = False,
    step_s: float = 1.0,
    pf_half_bps: float = 1.0,
) -> CarryBookTape:
    btc, eth, pf_src = load_pf_tapes(pages=pages, refresh=refresh)
    aligned = align_pf_tapes(btc, eth, step_s=step_s, half_bps=pf_half_bps, source=pf_src)
    gaps = list(aligned.gaps)
    t0_ms = int(aligned.t0 * 1000)
    t1_ms = int(aligned.t1 * 1000)
    t0_s, t1_s = int(aligned.t0), int(aligned.t1)

    ff_bbo: dict[str, dict[int, dict[str, float]]] = {}
    ff_src_parts: list[str] = []
    ch_debug: list[str] = []
    try:
        ch = _ch_client()
        for sym in FF_SYMBOLS:
            ff_bbo[sym] = fetch_ff_bbo(sym, t0_ms, t1_ms, client=ch)
            n_ch = len(ff_bbo[sym])
            ff_src_parts.append(f"ch:{sym}:n={n_ch}")
            if n_ch == 0:
                dbg = debug_ch_ff_coverage(sym, t0_ms, t1_ms, client=ch)
                ch_debug.append(f"{sym} CH debug: rows={dbg.get('total_rows')} kinds={dbg.get('book_kinds_in_window')}")
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"FF BBO CH fetch failed: {exc}")
        for sym in FF_SYMBOLS:
            ff_bbo[sym] = {}

    for sym in FF_SYMBOLS:
        if len(ff_bbo.get(sym, {})) >= 10:
            continue
        try:
            candles = fetch_ff_candles_bbo(sym, t0_s, t1_s)
            if candles:
                ff_bbo[sym] = {**ff_bbo.get(sym, {}), **candles}
                ff_src_parts.append(f"charts:{sym}:n={len(candles)}")
        except Exception as exc:  # noqa: BLE001
            gaps.append(f"FF charts fallback failed {sym}: {exc}")

    gaps.extend(ch_debug)

    n = aligned.n_steps
    ts_ms = (aligned.ts * 1000).astype(np.int64)
    mids: dict[str, np.ndarray] = {
        PF_XBT: aligned.btc_mid.copy(),
        PF_ETH: aligned.eth_mid.copy(),
    }
    spreads: dict[str, np.ndarray] = {
        PF_XBT: np.full(n, pf_half_bps * 2.0),
        PF_ETH: np.full(n, pf_half_bps * 2.0),
    }
    for sym in FF_SYMBOLS:
        mids[sym] = np.full(n, np.nan)
        spreads[sym] = np.full(n, np.nan)

    synthetic_steps = 0
    total_ff_steps = n * len(FF_SYMBOLS)
    for i, t in enumerate(aligned.ts):
        ts_s = int(t)
        for sym in FF_SYMBOLS:
            got = _ff_mid_at(ff_bbo.get(sym, {}), ts_s)
            if got is None:
                base = float(aligned.btc_mid[i] if "XBT" in sym else aligned.eth_mid[i])
                mids[sym][i] = base
                spreads[sym][i] = 5.0
                synthetic_steps += 1
            else:
                mid, sp, _ = got
                mids[sym][i] = mid
                spreads[sym][i] = sp

    synthetic_frac = synthetic_steps / max(1, total_ff_steps)
    real_frac = 1.0 - synthetic_frac
    if synthetic_frac > SYNTHETIC_FF_FAIL_FRAC:
        gaps.append(
            f"FAIL: synthetic FF fallback {synthetic_frac:.1%} > {SYNTHETIC_FF_FAIL_FRAC:.0%} of FF steps"
        )
    elif real_frac < MIN_REAL_FF_FRAC:
        gaps.append(f"WARN: real FF BBO coverage {real_frac:.1%} < {MIN_REAL_FF_FRAC:.0%}")

    return CarryBookTape(
        ts_ms=ts_ms,
        mids=mids,
        spreads_bps=spreads,
        overlap_h=aligned.overlap_h,
        n_steps=n,
        source=f"{pf_src};ff={'+'.join(ff_src_parts) or 'synthetic'}",
        gaps=tuple(gaps),
        pf_source=pf_src,
        ff_source=";".join(ff_src_parts) if ff_src_parts else "synthetic",
        synthetic_ff_frac=synthetic_frac,
        real_ff_frac=real_frac,
    )


def tape_to_grid(tape: CarryBookTape) -> dict[str, Any]:
    import pandas as pd

    df = pd.DataFrame({"ts_ms": tape.ts_ms})
    for sym in ALL_SYMBOLS:
        df[sym] = tape.mids[sym]
        df[f"{sym}_spread_bps"] = tape.spreads_bps[sym]
    return {"grid": df, "tape": tape}


def coverage_payload(tape: CarryBookTape | None, *, pages: int, gate: str, gaps: list[str]) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gate": gate,
        "min_overlap_h_required": 24.0,
        "target_overlap_h": 72.0,
        "min_real_ff_frac": MIN_REAL_FF_FRAC,
        "max_synthetic_ff_frac": SYNTHETIC_FF_FAIL_FRAC,
        "tick_cache": tape_summary(),
        "aligned": None
        if tape is None
        else {
            "n_steps": tape.n_steps,
            "overlap_h": tape.overlap_h,
            "t0_unix": float(tape.ts_ms[0]) / 1000.0,
            "t1_unix": float(tape.ts_ms[-1]) / 1000.0,
            "source": tape.source,
            "pf_source": tape.pf_source,
            "ff_source": tape.ff_source,
            "synthetic_ff_frac": tape.synthetic_ff_frac,
            "real_ff_frac": tape.real_ff_frac,
            "symbols": list(ALL_SYMBOLS),
        },
        "gaps": gaps,
        "sources": {
            "pf_public_history": {
                "endpoint": "https://futures.kraken.com/derivatives/api/v3/history",
                "symbols": [BTC_SYMBOL, ETH_SYMBOL],
            },
            "ff_bbo": {
                "primary": "clickhouse_driver kraken_eu.book_snapshots",
                "fallback": "Kraken Charts v1/trade/{symbol}/1m",
                "symbols": list(FF_SYMBOLS),
            },
            "pf_funding": {
                "endpoint": "https://futures.kraken.com/derivatives/api/v3/historical-funding-rates",
                "symbols": [PF_XBT, PF_ETH],
            },
        },
        "pages": pages,
    }


def render_data_contract(summary: dict[str, Any]) -> str:
    gate = summary.get("gate", "?")
    aligned = summary.get("aligned") or {}
    gaps = summary.get("gaps") or []
    lines = [
        "# Data contract — cross-sectional carry book",
        "",
        f"Generated: `{summary.get('generated_at')}`",
        "",
        f"**Coverage gate: `{gate}`** (min overlap {summary.get('min_overlap_h_required')}h, real FF ≥{summary.get('min_real_ff_frac', 0.8):.0%})",
        "",
        "## Legs",
        "",
        "| Leg | Mid source | Spread source |",
        "|-----|------------|---------------|",
        f"| {PF_XBT}, {PF_ETH} | PF public trades / tick_cache | PF 1bp floor |",
        f"| {FF_XBT_SEP}, {FF_XBT_DEC}, {FF_ETH_SEP} | CH BBO → Charts 1m fallback | candle range or BBO |",
        "",
        "## Kraken PF tape cache",
        "",
        "| Symbol | Cache | Trades | Span (h) |",
        "|--------|-------|-------:|---------:|",
    ]
    for key in sorted(summary.get("tick_cache") or {}):
        row = (summary.get("tick_cache") or {})[key]
        sym = key.split("_p")[0]
        lines.append(
            f"| {sym} | p{key.split('_p')[-1]} | {row.get('n_trades', '?')} | {row.get('span_h', 0):.2f} |"
        )
    if aligned:
        lines.extend(
            [
                "",
                "## Aligned overlap (sim window)",
                "",
                f"- Steps: **{aligned.get('n_steps')}** @ 1s",
                f"- Span: **{aligned.get('overlap_h', 0):.2f}h**",
                f"- Real FF coverage: **{aligned.get('real_ff_frac', 0):.1%}**",
                f"- PF source: `{aligned.get('pf_source')}`",
                f"- FF source: `{aligned.get('ff_source')}`",
            ]
        )
    lines.extend(["", "## Gaps / honesty", ""])
    for g in gaps:
        lines.append(f"- {g}")
    lines.extend(
        [
            "",
            "## Re-run",
            "",
            "```bash",
            "cd /home/dev/dev/lab/quant/python/strategies",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m kraken_mm.research.check_carry_book_coverage --pages 800",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def write_coverage_artifacts(summary: dict[str, Any], out_dir: Path | None = None) -> Path:
    dest = out_dir or OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "coverage_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (dest / "DATA_CONTRACT.md").write_text(render_data_contract(summary))
    return dest
