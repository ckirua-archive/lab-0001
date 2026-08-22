"""Phase 0 — PF tape coverage gate + data contract artifacts."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kraken_mm.research.pair_realistic.tape import (
    BTC_SYMBOL,
    ETH_SYMBOL,
    align_pf_tapes,
    load_pf_tapes,
    tape_summary,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "out" / "btc_eth_pair_inventory" / "realistic"
MIN_OVERLAP_H = 24.0
TARGET_OVERLAP_H = 72.0


def _ch_table_stats() -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "tables": {}, "gaps": []}
    try:
        from clickhouse_driver import Client

        env_path = Path.home() / ".env"
        if env_path.is_file():
            for line in env_path.read_text().splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
        host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
        if not host:
            out["gaps"].append("CLICKHOUSE_HOST unset")
            return out
        client = Client(
            host=host,
            port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
            user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
            password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
            database="kraken_mm",
        )
        for tbl, q in (
            (
                "fills_markouts",
                "SELECT instrument, count(), min(ts), max(ts) FROM kraken_mm.fills_markouts FINAL "
                "WHERE instrument IN ('PF_XBTUSD','PF_ETHUSD') GROUP BY instrument",
            ),
            (
                "quote_snapshots",
                "SELECT instrument, count(), min(ts), max(ts) FROM kraken_mm.quote_snapshots "
                "WHERE instrument IN ('PF_XBTUSD','PF_ETHUSD') GROUP BY instrument",
            ),
            (
                "fills",
                "SELECT instrument, count(), min(ts), max(ts) FROM kraken_mm.fills FINAL "
                "WHERE instrument IN ('PF_XBTUSD','PF_ETHUSD') GROUP BY instrument",
            ),
        ):
            try:
                rows = client.execute(q)
                out["tables"][tbl] = [
                    {
                        "instrument": r[0],
                        "n": int(r[1]),
                        "t0": r[2].isoformat() if hasattr(r[2], "isoformat") else str(r[2]),
                        "t1": r[3].isoformat() if hasattr(r[3], "isoformat") else str(r[3]),
                    }
                    for r in rows
                ]
            except Exception as exc:  # noqa: BLE001
                out["tables"][tbl] = {"error": str(exc)}
        out["ok"] = True
        out["note"] = "native clickhouse_driver; never ClickHouse MCP"
    except Exception as exc:  # noqa: BLE001
        out["gaps"].append(f"CH probe failed: {exc}")
    return out


def run_coverage_gate(
    *,
    pages: int = 800,
    refresh: bool = False,
    min_overlap_h: float = MIN_OVERLAP_H,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    dest = out_dir or OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)

    tick = tape_summary()
    ch = _ch_table_stats()
    gaps: list[str] = list(ch.get("gaps") or [])

    try:
        btc, eth, src = load_pf_tapes(pages=pages, refresh=refresh)
        tape = align_pf_tapes(btc, eth, source=src)
        gaps.extend(tape.gaps)
        aligned_ok = tape.overlap_h >= min_overlap_h
        gate = "PASS" if aligned_ok else "WARN"
        if tape.overlap_h < min_overlap_h:
            gaps.append(
                f"aligned overlap {tape.overlap_h:.2f}h < min {min_overlap_h}h — sim proceeds with gap flag"
            )
    except Exception as exc:  # noqa: BLE001
        tape = None
        gate = "FAIL"
        gaps.append(f"PF alignment failed: {exc}")
        aligned_ok = False

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gate": gate,
        "min_overlap_h_required": min_overlap_h,
        "target_overlap_h": TARGET_OVERLAP_H,
        "tick_cache": tick,
        "clickhouse": ch,
        "aligned": None
        if tape is None
        else {
            "n_steps": tape.n_steps,
            "overlap_h": tape.overlap_h,
            "t0_unix": tape.t0,
            "t1_unix": tape.t1,
            "source": tape.source,
            "btc_trades": len(tape.btc_trades),
            "eth_trades": len(tape.eth_trades),
        },
        "gaps": gaps,
        "sources": {
            "pf_public_history": {
                "endpoint": "https://futures.kraken.com/derivatives/api/v3/history",
                "resolution": "tick (public trades)",
                "symbols": [BTC_SYMBOL, ETH_SYMBOL],
                "cache_dir": str(Path(__file__).resolve().parents[1] / "out" / "tick_cache"),
            },
            "synthetic_bbo": {
                "method": "last_trade_mid ± 2bps (no L2 book in tape)",
                "note": "join_as uses synthetic BBO like run_eth_hygiene_equity",
            },
            "clickhouse_calibration": {
                "database": "kraken_mm",
                "tables": ["quote_snapshots", "fills", "fills_markouts"],
                "kraken_eu_pf": "ABSENT for PF_XBTUSD/PF_ETHUSD per prior phase0",
            },
        },
    }

    json_path = dest / "coverage_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True))

    md = _render_data_contract(summary)
    md_path = dest / "DATA_CONTRACT.md"
    md_path.write_text(md)

    return summary


def _render_data_contract(summary: dict[str, Any]) -> str:
    gate = summary.get("gate", "?")
    aligned = summary.get("aligned") or {}
    gaps = summary.get("gaps") or []
    lines = [
        "# Data contract — realistic BTC–ETH pair research",
        "",
        f"Generated: `{summary.get('generated_at')}`",
        "",
        f"**Coverage gate: `{gate}`** (min overlap {summary.get('min_overlap_h_required')}h, target {summary.get('target_overlap_h')}h)",
        "",
        "## Kraken PF tape (primary sim clock)",
        "",
        "| Symbol | Cache | Trades | Span (h) |",
        "|--------|-------|-------:|---------:|",
    ]
    tick = summary.get("tick_cache") or {}
    for key in sorted(tick):
        row = tick[key]
        lines.append(
            f"| {key.split('_p')[0]} | p{key.split('_p')[-1]} | {row.get('n_trades', '?')} | {row.get('span_h', 0):.2f} |"
        )
    if aligned:
        lines.extend(
            [
                "",
                "## Aligned overlap (sim window)",
                "",
                f"- Steps: **{aligned.get('n_steps')}** @ 1s",
                f"- Span: **{aligned.get('overlap_h', 0):.2f}h**",
                f"- t0/t1 unix: `{aligned.get('t0_unix')}` → `{aligned.get('t1_unix')}`",
                f"- Source: `{aligned.get('source')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## ClickHouse (calibration only — native driver)",
            "",
        ]
    )
    ch = summary.get("clickhouse") or {}
    for tbl, rows in (ch.get("tables") or {}).items():
        lines.append(f"### `{tbl}`")
        if isinstance(rows, list):
            for r in rows:
                lines.append(
                    f"- `{r.get('instrument')}`: n={r.get('n')} {r.get('t0')} → {r.get('t1')}"
                )
        else:
            lines.append(f"- {rows}")
    lines.extend(["", "## Gaps / honesty", ""])
    for g in gaps:
        lines.append(f"- {g}")
    lines.extend(
        [
            "",
            "## Min history needed",
            "",
            "- **Calibration**: ≥200 live quote_snapshots + ≥20 fills per instrument/side (identifiable κ)",
            "- **Realistic replay**: ≥24h aligned PF overlap (target 72h); current cache may be shorter",
            "- **Paper soak promote**: ≥48h isolated paper units + realistic sim PASS bar (see PAPER_SOAK_PLAN.md)",
            "",
            "## Re-run coverage gate",
            "",
            "```bash",
            "cd /home/dev/dev/lab/quant/python/strategies",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m kraken_mm.research.check_pair_pf_coverage",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"
