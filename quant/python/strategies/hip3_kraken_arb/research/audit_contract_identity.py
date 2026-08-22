#!/usr/bin/env python3
"""Live contract-identity audit for the 13 HIP-3 × Kraken TradFi pairs.

Public REST only (no OE). Writes checklist JSON + refreshes
``research/contract_identity.md`` status table.

Fields attempted:
  - tick / contract size / ISIN (Kraken)
  - szDecimals / maxLeverage / growthMode / deployerFeeScale (HIP-3)
  - funding rates (raw snapshot; period/units NOT normalized)
  - trading hours / halts / corp actions → usually unknown from public APIs

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  python3 hip3_kraken_arb/research/audit_contract_identity.py
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRAT = ROOT.parent
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from hip3_kraken_arb.strategy.instruments import (  # noqa: E402
    DEFAULT_STATIC_UNDERLYINGS,
    HIP3_DEX,
    hip3_symbol,
    kraken_symbol,
)

OUT = Path(__file__).resolve().parent / "out"
MD = Path(__file__).resolve().parent / "contract_identity.md"
UA = "hip3-kraken-arb-identity/0.1"
KRAKEN_INSTR = "https://futures.kraken.com/derivatives/api/v3/instruments"
KRAKEN_TICKERS = "https://futures.kraken.com/derivatives/api/v3/tickers"
HL_INFO = "https://api.hyperliquid.xyz/info"

# US equity ISINs are not expected on Kraken MTF wrappers; document mismatch.
KNOWN_EQUITY_ISIN = {
    "AAPL": "US0378331005",
    "AMZN": "US0231351067",
    "COIN": "US19260Q1076",
    "GOOGL": "US02079K3059",
    "HOOD": "US7707001027",
    "META": "US30303M1027",
    "MSTR": "US5949724083",
    "NVDA": "US67066G1040",
    "TSLA": "US88160R1014",
}


def _get(url: str, payload: dict[str, Any] | None = None) -> Any:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": UA}
        if body
        else {"User-Agent": UA},
        method="POST" if body else "GET",
    )
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        return json.loads(resp.read().decode())


def _status(value: Any, *, verified_if_present: bool = True) -> str:
    if value is None or value == "" or value == {}:
        return "unknown"
    return "verified" if verified_if_present else "observed"


def audit_one(
    underlying: str,
    *,
    kraken_by: dict[str, Any],
    ticker_by: dict[str, Any],
    hip_by: dict[str, Any],
    ctx_by: dict[str, Any],
) -> dict[str, Any]:
    u = underlying.upper()
    ksym = kraken_symbol(u)
    hsym = hip3_symbol(u)
    ki = kraken_by.get(ksym) or {}
    kt = ticker_by.get(ksym) or {}
    hm = hip_by.get(u) or {}
    hc = ctx_by.get(u) or {}

    kraken_isin = ki.get("isin")
    equity_isin = KNOWN_EQUITY_ISIN.get(u)
    isin_note = None
    isin_status = "unknown"
    if kraken_isin:
        isin_status = "observed"
        if equity_isin and str(kraken_isin) != equity_isin:
            isin_note = (
                f"Kraken ISIN {kraken_isin} ≠ listed equity ISIN {equity_isin} "
                "(MTF wrapper / structured product — not share fungibility)"
            )
            isin_status = "mismatch"
        elif equity_isin:
            isin_status = "verified_match"
            isin_note = "matches listed equity ISIN"
        else:
            isin_note = "no reference equity ISIN in checklist (FX or special)"

    # Funding period/units: Kraken exposes coefficient; HL funding is a raw rate.
    k_fund = kt.get("fundingRate")
    h_fund = hc.get("funding")
    funding = {
        "kraken_fundingRate": None if k_fund is None else float(k_fund),
        "kraken_fundingRateCoefficient": ki.get("fundingRateCoefficient"),
        "kraken_maxRelativeFundingRate": ki.get("maxRelativeFundingRate"),
        "hip3_funding": None if h_fund is None else float(h_fund),
        "period_normalized": False,
        "status": "observed_raw_not_normalized"
        if (k_fund is not None or h_fund is not None)
        else "unknown",
        "note": (
            "Do not compare Kraken vs HIP-3 funding levels until period/units "
            "are normalized (research blocker)."
        ),
    }

    fields = {
        "index_oracle": {
            # Prices observed ≠ verified identical index methodology.
            "status": "observed" if hc.get("oraclePx") or kt.get("markPrice") else "unknown",
            "hip3_oraclePx": hc.get("oraclePx"),
            "hip3_markPx": hc.get("markPx"),
            "kraken_markPrice": kt.get("markPrice"),
            "note": "oracle/mark present ≠ same index methodology",
        },
        "corp_actions": {
            "status": "unknown",
            "note": "not published on these public endpoints",
        },
        "trading_hours": {
            "status": "unknown",
            "kraken_openingDate": ki.get("openingDate"),
            "note": "openingDate ≠ session hours / US cash hours alignment",
        },
        "halts": {
            "status": "unknown",
            "kraken_tradeable": ki.get("tradeable"),
            "note": "tradeable flag only; halt policy not verified",
        },
        "funding_period_units": funding,
        "contract_size_tick": {
            "status": "verified" if ki and hm else "unknown",
            "kraken_tickSize": ki.get("tickSize"),
            "kraken_contractSize": ki.get("contractSize"),
            "kraken_contractValueTradePrecision": ki.get("contractValueTradePrecision"),
            "hip3_szDecimals": hm.get("szDecimals"),
            "hip3_maxLeverage": hm.get("maxLeverage"),
            "hip3_growthMode": hm.get("growthMode"),
            "hip3_deployerFeeScale": hm.get("deployerFeeScale"),
        },
        "isin": {
            "status": isin_status,
            "kraken_isin": kraken_isin,
            "reference_equity_isin": equity_isin,
            "note": isin_note,
        },
    }

    # Pair-level rollup: verified only if size/tick present AND no isin mismatch
    # AND funding normalized (which it isn't) — so overall stays unverified.
    blockers = []
    if fields["isin"]["status"] == "mismatch":
        blockers.append("isin_mismatch_vs_equity")
    if fields["funding_period_units"]["status"] != "verified":
        blockers.append("funding_not_normalized")
    if fields["corp_actions"]["status"] != "verified":
        blockers.append("corp_actions_unknown")
    if fields["trading_hours"]["status"] != "verified":
        blockers.append("hours_unknown")
    if fields["halts"]["status"] != "verified":
        blockers.append("halts_unknown")
    if fields["index_oracle"]["status"] != "verified":
        blockers.append("index_methodology_unverified")
    if not ki:
        blockers.append("kraken_instrument_missing")
    if not hm:
        blockers.append("hip3_market_missing")

    overall = "verified" if not blockers else "unverified"
    return {
        "underlying": u,
        "kraken_symbol": ksym,
        "hip3_symbol": hsym,
        "present_both_venues": bool(ki and hm),
        "overall": overall,
        "blockers": blockers,
        "fields": fields,
    }


def run_audit(underlyings: list[str] | None = None) -> dict[str, Any]:
    unds = [u.upper() for u in (underlyings or list(DEFAULT_STATIC_UNDERLYINGS))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        kf = pool.submit(_get, KRAKEN_INSTR)
        tf = pool.submit(_get, KRAKEN_TICKERS)
        hf = pool.submit(_get, HL_INFO, {"type": "metaAndAssetCtxs", "dex": HIP3_DEX})
        kraken = kf.result()
        tickers = tf.result()
        hip_meta, hip_ctx = hf.result()

    kraken_by = {
        str(i.get("symbol")): i
        for i in (kraken.get("instruments") or [])
        if i.get("symbol")
    }
    ticker_by = {
        str(t.get("symbol")): t for t in (tickers.get("tickers") or []) if t.get("symbol")
    }
    names = [
        str(m.get("name", "")).split(":", 1)[-1].upper()
        for m in (hip_meta.get("universe") or [])
    ]
    hip_by = {
        str(m.get("name", "")).split(":", 1)[-1].upper(): m
        for m in (hip_meta.get("universe") or [])
    }
    ctx_by = {n: c for n, c in zip(names, hip_ctx or [])}

    pairs = [
        audit_one(u, kraken_by=kraken_by, ticker_by=ticker_by, hip_by=hip_by, ctx_by=ctx_by)
        for u in unds
    ]
    n_verified = sum(1 for p in pairs if p["overall"] == "verified")
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "live_orders": False,
        "n_pairs": len(pairs),
        "n_overall_verified": n_verified,
        "pairs": pairs,
        "conclusion": (
            "Shared tickers remain hedge candidates. No pair is fully verified: "
            "funding periods/units are not normalized; corp actions / hours / "
            "halts are unknown from public APIs; Kraken ISINs are MTF wrappers "
            "and typically mismatch listed equity ISINs."
        ),
    }


def render_md(report: dict[str, Any]) -> str:
    lines = [
        "# Contract identity checklist (HIP-3 × Kraken TradFi)",
        "",
        f"Generated: `{report['generated_at']}`  ",
        f"Pairs audited: **{report['n_pairs']}** · overall verified: "
        f"**{report['n_overall_verified']}**  ",
        "LIVE OE: **off**",
        "",
        "## Operating rule",
        "",
        "Same ticker ≠ fungible identity. Treat as a **hedge candidate** until",
        "index methodology, corporate actions, trading hours, halts, and",
        "funding period/units are verified for both legs.",
        "",
        "## Status table",
        "",
        "| Und | Both venues | Tick/size | ISIN | Funding norm | Hours | Halts | Corp | Overall |",
        "|-----|:-----------:|:---------:|:----:|:------------:|:-----:|:-----:|:----:|:-------:|",
    ]
    for p in report["pairs"]:
        f = p["fields"]
        lines.append(
            "| {u} | {both} | {tick} | {isin} | {fund} | {hrs} | {halt} | {corp} | {ov} |".format(
                u=p["underlying"],
                both="yes" if p["present_both_venues"] else "no",
                tick=f["contract_size_tick"]["status"],
                isin=f["isin"]["status"],
                fund=f["funding_period_units"]["status"],
                hrs=f["trading_hours"]["status"],
                halt=f["halts"]["status"],
                corp=f["corp_actions"]["status"],
                ov=p["overall"],
            )
        )
    lines.extend(
        [
            "",
            "## Field notes",
            "",
            "- **Tick/size:** live from Kraken instruments + HIP-3 meta (`szDecimals`).",
            "- **ISIN:** Kraken MTF product ISIN vs listed equity ISIN — mismatch is",
            "  expected for wrappers and blocks “same legal instrument” claims.",
            "- **Funding:** raw rates captured; **not** period/unit-normalized.",
            "- **Hours / halts / corp actions:** not on public endpoints → `unknown`.",
            "",
            "## Conclusion",
            "",
            report["conclusion"],
            "",
            "## Refresh",
            "",
            "```bash",
            "cd /home/dev/dev/lab/quant/python/strategies",
            "python3 hip3_kraken_arb/research/audit_contract_identity.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit HIP-3 × Kraken contract identity")
    p.add_argument("--underlyings", nargs="+", default=list(DEFAULT_STATIC_UNDERLYINGS))
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--md", type=Path, default=MD)
    args = p.parse_args(argv)

    report = run_audit(list(args.underlyings))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = args.out_dir / f"contract_identity_{ts}.json"
    latest = args.out_dir / "contract_identity_latest.json"
    text = json.dumps(report, indent=2, default=str)
    dest.write_text(text, encoding="utf-8")
    latest.write_text(text, encoding="utf-8")
    args.md.write_text(render_md(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(dest),
                "md": str(args.md),
                "n_pairs": report["n_pairs"],
                "n_overall_verified": report["n_overall_verified"],
                "sample_blockers": (report["pairs"][0]["blockers"] if report["pairs"] else []),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
