#!/usr/bin/env python3
"""Cross-venue viability: Kraken liq-reversal (q90_episode + E_fade_join) on Deribit / HL.

Research only. No LIVE enable. No ClickHouse.

Data sources (preferred order):
  * Deribit: public REST get_last_trades_by_instrument (liquidation field)
  * Hyperliquid / hype_mm: on-disk harvest trades.parquet (HYPE); no native liq tag
  * Optional UM forceOrder JSONL (skipped when empty)
  * Cross-venue: time-aligned Kraken PF type=liquidation prints -> venue mid/trades
  * Loud tick_wick_proxy when real liq notionals are too sparse to arm

Writes:
  research/out/liq_reversal_cross_venue_viability.json
  research/out/LIQ_REVERSAL_CROSS_VENUE_VIABILITY.md
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.run_liq_reversal_equity import (  # noqa: E402
    RECOMMENDED_FILTER,
    load_force_order_jsonl,
)
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    CACHE,
    OUT,
    TradePrint,
    build_second_bars,
    load_or_fetch_trades,
    run_filter_arm_tick,
    tick_wick_proxy_prints,
    trades_to_liq_prints,
)
from kraken_mm.strategy.liq_reversal import (  # noqa: E402
    LiqPrint,
    default_sparse_presets,
)

UA = {"User-Agent": "kraken-mm-liq-cross-venue/1.0"}
DERIBIT_REST = "https://www.deribit.com/api/v2/public/get_last_trades_by_instrument"
FOCUS_POLICIES = ("A_baseline_join", "E_fade_join")
# __file__ = .../strategies/kraken_mm/research/this.py -> parents[2] == strategies
HYPE_HARVEST = (
    Path(__file__).resolve().parents[2]
    / "hype_mm"
    / "research"
    / "out"
    / "harvest"
    / "trades.parquet"
)
UM_JSONL = OUT / "um_force_orders_sample.jsonl"
UM_JSONL_ALT = OUT / "binance_md_force_orders.jsonl"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat()


def _get_json(url: str, *, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def fetch_deribit_trades(
    instrument: str,
    *,
    max_pages: int = 40,
    sleep_s: float = 0.04,
) -> list[TradePrint]:
    """Page Deribit public trades backward (desc). Amount is USD notional on perps."""
    seen: dict[str, TradePrint] = {}
    end_ts: int | None = None
    for _ in range(max(1, int(max_pages))):
        q: dict[str, Any] = {
            "instrument_name": instrument,
            "count": 1000,
            "sorting": "desc",
        }
        if end_ts is not None:
            q["end_timestamp"] = int(end_ts)
        url = DERIBIT_REST + "?" + urllib.parse.urlencode(q)
        try:
            res = (_get_json(url) or {}).get("result") or {}
        except (OSError, ValueError, urllib.error.URLError, TimeoutError):
            break
        rows = res.get("trades") or []
        if not rows:
            break
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                ts = float(row["timestamp"]) / 1000.0
                price = float(row["price"])
                amount_usd = abs(float(row.get("amount") or 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if price <= 0.0 or amount_usd <= 0.0:
                continue
            direction = str(row.get("direction") or "").lower()
            side = (
                "buy"
                if direction.startswith("b")
                else ("sell" if direction.startswith("s") else "")
            )
            if side not in ("buy", "sell"):
                continue
            liq = row.get("liquidation")
            kind = "fill"
            if isinstance(liq, str) and liq.strip():
                kind = "liquidation"
            uid = str(row.get("trade_id") or f"{instrument}-{ts}-{price}-{amount_usd}")
            qty = amount_usd / price
            if uid not in seen:
                seen[uid] = TradePrint(
                    ts=ts,
                    price=price,
                    size=qty,
                    side=side,
                    kind=kind,
                    uid=uid,
                )
        oldest = min(int(r["timestamp"]) for r in rows if "timestamp" in r)
        end_ts = oldest - 1
        if not res.get("has_more"):
            break
        if sleep_s > 0:
            time.sleep(sleep_s)
    return sorted(seen.values(), key=lambda t: (t.ts, t.price, t.size))


def cache_deribit(instrument: str, pages: int) -> Path:
    return CACHE / f"deribit_{instrument}_trades_p{pages}.jsonl"


def load_or_fetch_deribit(
    instrument: str, *, max_pages: int, refresh: bool = False
) -> tuple[list[TradePrint], str]:
    path = cache_deribit(instrument, max_pages)
    if path.is_file() and not refresh and path.stat().st_size > 0:
        out: list[TradePrint] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                out.append(
                    TradePrint(
                        ts=float(row["ts"]),
                        price=float(row["price"]),
                        size=float(row["size"]),
                        side=str(row["side"]),
                        kind=str(row.get("kind") or "fill"),
                        uid=str(row.get("uid") or ""),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        if out:
            return sorted(out, key=lambda t: (t.ts, t.price)), f"cache:{path.name}"
    trades = fetch_deribit_trades(instrument, max_pages=max_pages)
    CACHE.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in trades:
            fh.write(
                json.dumps(
                    {
                        "ts": t.ts,
                        "price": t.price,
                        "size": t.size,
                        "side": t.side,
                        "kind": t.kind,
                        "uid": t.uid,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
    return trades, f"deribit_rest:{instrument}:pages={max_pages}"


def deribit_liq_prints(
    trades: Sequence[TradePrint], *, instrument: str, underlying: str
) -> list[LiqPrint]:
    out: list[LiqPrint] = []
    for t in trades:
        if str(t.kind).lower() not in {"liquidation", "partial liquidation"}:
            continue
        notional = float(t.price) * float(t.size)
        out.append(
            LiqPrint(
                ts=float(t.ts),
                symbol=instrument,
                underlying=underlying,
                side=t.side,
                price=float(t.price),
                qty=float(t.size),
                notional=notional,
                source="deribit_trade_liquidation",
                event_id=t.uid or f"deribit-{instrument}-{t.ts}",
            )
        )
    return out


def load_hl_hype_trades(
    path: Path = HYPE_HARVEST, *, max_hours: float | None = 24.0
) -> tuple[list[TradePrint], str]:
    if not path.is_file():
        return [], f"missing:{path}"
    df = pd.read_parquet(path)
    if df.empty:
        return [], f"empty:{path}"
    t1 = float(df["ts_ms"].max()) / 1000.0
    cut = t1 - float(max_hours) * 3600.0 if max_hours and max_hours > 0 else 0.0
    if max_hours and max_hours > 0:
        df = df[df["ts_ms"] >= cut * 1000.0]
    out: list[TradePrint] = []
    for row in df.itertuples(index=False):
        side = str(getattr(row, "side") or "").lower()
        if side not in ("buy", "sell"):
            continue
        try:
            ts = float(getattr(row, "ts_ms")) / 1000.0
            price = float(getattr(row, "price"))
            size = abs(float(getattr(row, "size")))
        except (TypeError, ValueError):
            continue
        if price <= 0.0 or size <= 0.0:
            continue
        tid = str(getattr(row, "trade_id", "") or f"hl-{ts}-{price}-{size}")
        out.append(
            TradePrint(ts=ts, price=price, size=size, side=side, kind="fill", uid=tid)
        )
    out.sort(key=lambda t: (t.ts, t.price, t.size))
    note = f"harvest:{path.name}:hours<={max_hours}:n={len(out)}"
    return out, note


def pick_um_jsonl() -> Path:
    for p in (UM_JSONL, UM_JSONL_ALT):
        if p.is_file() and p.stat().st_size > 0:
            return p
    return UM_JSONL if UM_JSONL.is_file() else UM_JSONL_ALT


def kraken_liq_cross_prints(
    *,
    underlying: str,
    t0: float,
    t1: float,
    trade_pages: int = 800,
) -> tuple[list[LiqPrint], dict[str, Any]]:
    """Time-align Kraken PF liquidation prints onto [t0, t1] (cross-venue signal)."""
    pf = "PF_XBTUSD" if underlying == "XBT" else "PF_ETHUSD"
    try:
        trades, src = load_or_fetch_trades(pf, max_pages=trade_pages, refresh=False)
    except Exception as exc:  # noqa: BLE001
        return [], {"error": str(exc), "pf": pf}
    liqs = trades_to_liq_prints(trades, symbol=pf)
    clipped = [p for p in liqs if t0 <= float(p.ts) <= t1]
    remapped = [
        replace(p, symbol=f"CROSS_KRAKEN_{pf}", source="kraken_liq_cross_venue")
        for p in clipped
    ]
    meta = {
        "pf": pf,
        "tape_source": src,
        "n_kraken_liq_total": len(liqs),
        "n_kraken_liq_in_window": len(remapped),
        "window": [_iso(t0), _iso(t1)],
    }
    return remapped, meta


def compose_venue_prints(
    *,
    venue: str,
    symbol: str,
    underlying: str,
    trades: Sequence[TradePrint],
    native_liqs: Sequence[LiqPrint],
    allow_cross_kraken: bool,
    allow_wick: bool = True,
) -> tuple[list[LiqPrint], str, dict[str, Any]]:
    um_path = pick_um_jsonl()
    um: list[LiqPrint] = []
    um_bytes = um_path.stat().st_size if um_path.is_file() else 0
    um_err: str | None
    if um_bytes > 0:
        try:
            um = [
                p
                for p in load_force_order_jsonl(um_path)
                if p.underlying == underlying
                and trades[0].ts <= p.ts <= trades[-1].ts
            ]
        except Exception as exc:  # noqa: BLE001
            um = []
            um_err = str(exc)
        else:
            um_err = None
    else:
        um_err = "empty_or_missing"

    cross: list[LiqPrint] = []
    cross_meta: dict[str, Any] = {}
    if allow_cross_kraken and trades:
        cross, cross_meta = kraken_liq_cross_prints(
            underlying=underlying, t0=trades[0].ts, t1=trades[-1].ts
        )

    native_n = sum(p.notional for p in native_liqs)
    cross_n = sum(p.notional for p in cross)
    um_n = sum(p.notional for p in um)
    need_proxy = (native_n + cross_n + um_n) < 50_000.0 or (
        len(native_liqs) + len(cross) + len(um)
    ) < 8

    proxy: list[LiqPrint] = []
    if allow_wick and need_proxy:
        proxy = tick_wick_proxy_prints(trades, symbol=symbol, underlying=underlying)

    merged = sorted(
        list(native_liqs) + list(cross) + list(um) + list(proxy),
        key=lambda p: (p.ts, p.notional),
    )
    parts = []
    if native_liqs:
        parts.append(f"{venue}_liq({len(native_liqs)})")
    if cross:
        parts.append(f"KRAKEN_CROSS({len(cross)})")
    if um:
        parts.append(f"UM_forceOrder({len(um)})")
    if proxy:
        parts.append(f"TICK_WICK_PROXY({len(proxy)})")
    source = "+".join(parts) if parts else "none"
    meta = {
        "venue": venue,
        "symbol": symbol,
        "underlying": underlying,
        "n_native_liq": len(native_liqs),
        "native_liq_notional_usd": float(native_n),
        "n_um_force_order": len(um),
        "um_jsonl": str(um_path),
        "um_jsonl_bytes": um_bytes,
        "um_error": um_err,
        "cross_kraken": cross_meta,
        "n_tick_wick_proxy": len(proxy),
        "proxy_labeled": bool(proxy),
        "need_proxy": need_proxy,
        "n_prints_total": len(merged),
    }
    return merged, source, meta


def slim_arm(sim: dict[str, Any], baseline_eq: float | None) -> dict[str, Any]:
    out = {
        "policy": sim["policy"],
        "final_equity_usd": sim["final_equity_usd"],
        "n_fills": sim["n_fills"],
        "n_fade_fills": sim["n_fade_fills"],
        "fill_conditional_markout_1s_bps": sim.get("fill_conditional_markout_1s_bps"),
        "fill_conditional_markout_5s_bps": sim.get("fill_conditional_markout_5s_bps"),
        "fill_conditional_markout_30s_bps": sim.get("fill_conditional_markout_30s_bps"),
        "n_fill_markouts": sim.get("n_fill_markouts"),
        "max_drawdown_usd": sim.get("max_drawdown_usd"),
        "quote_coverage": sim.get("quote_coverage"),
    }
    if baseline_eq is not None:
        out["vs_baseline_usd"] = float(sim["final_equity_usd"]) - float(baseline_eq)
    return out


def verdict_for(
    *,
    venue: str,
    vs_baseline: float | None,
    fill_mo_5s: float | None,
    n_episodes: int,
    n_fade_fills: int,
    proxy_only: bool,
    n_native_liq: int,
    span_hours: float,
) -> tuple[str, str]:
    if span_hours < 0.5 or n_episodes < 1:
        return (
            "CONDITIONAL",
            f"insufficient tape/episodes (span_h={span_hours:.2f}, n_episodes={n_episodes}); "
            "need multi-hour venue trade JSONL + liquidation stream dump",
        )
    if proxy_only and n_native_liq == 0:
        if (
            vs_baseline is not None
            and vs_baseline > 0.05
            and fill_mo_5s is not None
            and fill_mo_5s > 0.5
            and n_fade_fills >= 3
        ):
            return (
                "CONDITIONAL",
                "tick_wick_proxy edge vs A, but no native liquidations in sample — "
                "need venue liq tape (Deribit trade.liquidation dump / HL liq feed) before YES",
            )
        return (
            "CONDITIONAL",
            "no native liquidations; wick-proxy did not clear equity+markout bar — "
            "need real liq JSONL aligned to venue trades",
        )
    if vs_baseline is None:
        return "CONDITIONAL", "sim incomplete"
    if vs_baseline > 0.05 and (fill_mo_5s is None or fill_mo_5s > 0.0) and n_episodes >= 2:
        return (
            "YES",
            f"E_fade_join beats A by ${vs_baseline:.2f} on q90_episode "
            f"(n_episodes={n_episodes}, fade_fills={n_fade_fills})",
        )
    if vs_baseline < -0.5 and n_fade_fills >= 3:
        return (
            "NO",
            f"E_fade_join loses to A by ${vs_baseline:.2f} with fills present — "
            "policy not viable on this tape",
        )
    if abs(vs_baseline) <= 0.05 and n_fade_fills == 0:
        return (
            "CONDITIONAL",
            "overlay nearly flat vs A with zero fade fills — arms not harvesting; "
            f"need denser liq stream (native={n_native_liq})",
        )
    return (
        "CONDITIONAL",
        f"mixed/weak: vsA=${vs_baseline:.3f}, mo5s={fill_mo_5s}, "
        f"episodes={n_episodes}, fade_fills={n_fade_fills}, venue={venue}",
    )


def run_venue_case(
    *,
    venue: str,
    symbol: str,
    underlying: str,
    trades: Sequence[TradePrint],
    tape_source: str,
    native_liqs: Sequence[LiqPrint],
    allow_cross_kraken: bool,
) -> dict[str, Any]:
    if len(trades) < 50:
        return {
            "venue": venue,
            "symbol": symbol,
            "verdict": "CONDITIONAL",
            "reason": f"insufficient trades n={len(trades)} — need tape file",
            "tape_source": tape_source,
            "span_hours": None,
            "n_trades": len(trades),
            "n_episodes": None,
            "n_prints": None,
            "liq_source": None,
            "arms": {},
            "needed_files": [
                f"research/out/tick_cache/{venue}_{symbol}_trades.jsonl",
                "liquidation-tagged prints or UM forceOrder JSONL",
            ],
        }
    bars = build_second_bars(trades)
    prints, source, liq_meta = compose_venue_prints(
        venue=venue,
        symbol=symbol,
        underlying=underlying,
        trades=trades,
        native_liqs=native_liqs,
        allow_cross_kraken=allow_cross_kraken,
    )
    sparse = default_sparse_presets()[RECOMMENDED_FILTER]
    pack = run_filter_arm_tick(
        bars,
        trades,
        prints,
        underlying=underlying,
        filter_name=RECOMMENDED_FILTER,
        sparse=sparse,
        policies=FOCUS_POLICIES,
    )
    arms = {a["policy"]: a for a in pack["arms"]}
    base = arms.get("A_baseline_join")
    fade = arms.get("E_fade_join")
    base_eq = None if base is None else float(base["final_equity_usd"])
    slim = {
        "A_baseline_join": None if base is None else slim_arm(base, None),
        "E_fade_join": None if fade is None else slim_arm(fade, base_eq),
    }
    vs = None if fade is None or base_eq is None else float(slim["E_fade_join"]["vs_baseline_usd"])
    mo5 = None if fade is None else fade.get("fill_conditional_markout_5s_bps")
    proxy_only = bool(liq_meta.get("proxy_labeled")) and int(liq_meta.get("n_native_liq") or 0) == 0
    span_h = (trades[-1].ts - trades[0].ts) / 3600.0
    verdict, reason = verdict_for(
        venue=venue,
        vs_baseline=vs,
        fill_mo_5s=None if mo5 is None else float(mo5),
        n_episodes=int(pack["n_episodes"]),
        n_fade_fills=0 if fade is None else int(fade.get("n_fade_fills") or 0),
        proxy_only=proxy_only,
        n_native_liq=int(liq_meta.get("n_native_liq") or 0),
        span_hours=span_h,
    )
    return {
        "venue": venue,
        "symbol": symbol,
        "underlying": underlying,
        "verdict": verdict,
        "reason": reason,
        "filter": RECOMMENDED_FILTER,
        "focus_policy": "E_fade_join",
        "tape_source": tape_source,
        "liq_source": source,
        "liq_meta": liq_meta,
        "t0": _iso(trades[0].ts),
        "t1": _iso(trades[-1].ts),
        "span_hours": span_h,
        "n_trades": len(trades),
        "n_bars": len(bars),
        "n_prints": len(prints),
        "n_episodes": pack["n_episodes"],
        "n_cascade": pack["n_cascade"],
        "n_fade": pack["n_fade"],
        "overlay_coverage": pack["overlay_coverage"],
        "armed_coverage": pack["armed_coverage"],
        "fade_markout_next_bps": pack["fade_markout_next_bps"],
        "cascade_markout_next_bps": pack["cascade_markout_next_bps"],
        "arms": slim,
        "live_untouched": True,
    }


def run_deribit(pages: int = 40) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for instrument, underlying in (("BTC-PERPETUAL", "XBT"), ("ETH-PERPETUAL", "ETH")):
        print(f"  deribit {instrument}…", flush=True)
        trades, src = load_or_fetch_deribit(instrument, max_pages=pages, refresh=False)
        native = deribit_liq_prints(trades, instrument=instrument, underlying=underlying)
        out.append(
            run_venue_case(
                venue="deribit",
                symbol=instrument,
                underlying=underlying,
                trades=trades,
                tape_source=src,
                native_liqs=native,
                allow_cross_kraken=True,
            )
        )
    return out


def run_hyperliquid(max_hours: float = 24.0) -> list[dict[str, Any]]:
    print(f"  hl HYPE harvest path={HYPE_HARVEST} exists={HYPE_HARVEST.is_file()}", flush=True)
    trades, src = load_hl_hype_trades(max_hours=max_hours)
    # HYPE is not XBT/ETH; reuse ETH notional floor via underlying label for tracker.
    underlying = "ETH"
    native: list[LiqPrint] = []
    return [
        run_venue_case(
            venue="hyperliquid",
            symbol="HYPE",
            underlying=underlying,
            trades=trades,
            tape_source=src,
            native_liqs=native,
            allow_cross_kraken=False,
        )
    ]


def write_md(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Liq-reversal cross-venue viability",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "Target stack: **`q90_episode` + `E_fade_join`** (Kraken research prior).",
        "LIVE untouched. No ClickHouse.",
        "",
        "## Verdicts",
        "",
    ]
    for case in report["cases"]:
        arms = case.get("arms") or {}
        e = arms.get("E_fade_join") or {}
        a = arms.get("A_baseline_join") or {}
        span = case.get("span_hours")
        span_s = f"{float(span):.2f}h" if span is not None else "n/a"
        lines.extend(
            [
                f"### {case['venue']} / `{case.get('symbol')}` → **{case['verdict']}**",
                "",
                f"- Reason: {case.get('reason')}",
                f"- Tape: `{case.get('tape_source')}` | liq: `{case.get('liq_source')}`",
                f"- Span: {span_s} | trades={case.get('n_trades')} | "
                f"episodes={case.get('n_episodes')} | prints={case.get('n_prints')}",
                f"- Equity A: `{a.get('final_equity_usd')}` | E: `{e.get('final_equity_usd')}` | "
                f"vsA: `{e.get('vs_baseline_usd')}`",
                f"- Fill-cond markout E (1s/5s/30s bps): "
                f"`{e.get('fill_conditional_markout_1s_bps')}` / "
                f"`{e.get('fill_conditional_markout_5s_bps')}` / "
                f"`{e.get('fill_conditional_markout_30s_bps')}` "
                f"(n_fade_fills={e.get('n_fade_fills')})",
                "",
            ]
        )
    lines.extend(
        [
            "## Data gaps / needed files",
            "",
            "- Non-empty Binance UM `forceOrder` JSONL "
            "(`research/out/um_force_orders_sample.jsonl` or `binance_md_force_orders.jsonl`)",
            "- Deribit gateway dump of trades with `liquidation` in {M,T,MT} over multi-day window",
            "- Hyperliquid liquidation / ADL stream (harvest trades have no liq tag) "
            "or BTC/ETH HL trade JSONL if targeting those coins",
            "",
            "## Paths",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- MD: `{path}`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    print("deribit…", flush=True)
    cases.extend(run_deribit(pages=40))
    print("hyperliquid HYPE…", flush=True)
    cases.extend(run_hyperliquid(max_hours=24.0))

    json_path = OUT / "liq_reversal_cross_venue_viability.json"
    md_path = OUT / "LIQ_REVERSAL_CROSS_VENUE_VIABILITY.md"
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live_untouched": True,
        "clickhouse_used": False,
        "recommended_filter": RECOMMENDED_FILTER,
        "recommended_policy": "E_fade_join",
        "cases": cases,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "notes": [
            "UM forceOrder JSONL empty in-repo at run time → wick/cross labels used when needed",
            "Deribit native liq via trade.liquidation field when present",
            "HL harvest is HYPE-only; no native liquidation field on public trades",
        ],
    }
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True, default=str) + "\n",
        encoding="utf-8",
    )
    write_md(report, md_path)
    print(
        json.dumps(
            {c["venue"] + "/" + str(c.get("symbol")): c["verdict"] for c in cases},
            indent=2,
        )
    )
    print("wrote", json_path)
    print("wrote", md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
