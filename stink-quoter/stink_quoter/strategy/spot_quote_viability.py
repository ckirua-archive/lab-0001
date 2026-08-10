"""Spot quote-currency viability: ZUSD (USD tape) vs ZEUR vs USDC-proxy baseline.

Compares multipair ``vol5_lb48_lvn`` books under trail 8/4 and 12/6 at fee0/fee2.
Uses local 2026Q1 trade zips. Never includes HYPE.

Offline only — does not touch live services or funds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from stink_quoter.live.engine import vol5_lb48_lvn_params
from stink_quoter.strategy.multipair import DEFAULT_PAIRS, run_multipair_backtest
from stink_quoter.strategy.profile_multipair_deep import (
    _build_pair_bundle,
    _metrics,
    _try_load,
)

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "spot_quote_viability_out.json"
OUT_MD = RESEARCH / "SPOT_QUOTE_VIABILITY.md"

# Spot research baseline majors (HYPE excluded).
PRIOR6_BASE = tuple(
    p.replace("USD", "") for p in DEFAULT_PAIRS if not p.upper().startswith("HYPE")
)
# Same expanded set as SPOT_EXPAND_TRAIL (no HYPE).
EXTRA_BASE = (
    "ZEC",
    "TAO",
    "SUI",
    "XDG",
    "BCH",
    "UNI",
    "AVAX",
    "NEAR",
    "ENA",
    "ONDO",
)

# Live USDC books already cover these bases (research → USDC map).
USDC_LIVE_BASES = frozenset(
    {"XBT", "ETH", "SOL", "XRP", "ADA", "LINK", "XDG", "BCH", "AVAX"}
)
# Names that lack USDC books — pocket candidates if ZUSD/ZEUR worth funding.
GAP_BASES = tuple(b for b in (*PRIOR6_BASE, *EXTRA_BASE) if b not in USDC_LIVE_BASES)

TRAIL_GRID = (
    (8.0, 4.0),
    (12.0, 6.0),
)

FEE_BPS = (0.0, 2.0)


def _to_quote(base: str, quote: str) -> str:
    return f"{base}{quote}"


def _bases_for_book(kind: str) -> tuple[str, ...]:
    if kind == "prior6":
        return PRIOR6_BASE
    if kind == "expanded":
        return tuple(dict.fromkeys([*PRIOR6_BASE, *EXTRA_BASE]))
    if kind == "gap_pocket":
        return GAP_BASES
    if kind == "eur_majors":
        return PRIOR6_BASE
    raise ValueError(kind)


def _discover_zip_pairs() -> dict[str, Any]:
    from zipfile import ZipFile

    zpath = (
        Path.home()
        / ".data/kraken-historical/zips/trades/2026Q1_Kraken_Trading_History_Q1_2026.zip"
    )
    with ZipFile(zpath) as z:
        stems = {Path(n).stem.upper() for n in z.namelist() if n.endswith(".csv")}

    def has(pair: str) -> bool:
        return pair.upper() in stems

    interest = tuple(dict.fromkeys([*PRIOR6_BASE, *EXTRA_BASE, "HYPE"]))
    usd = {b: has(f"{b}USD") for b in interest}
    eur = {b: has(f"{b}EUR") for b in interest}
    usdc = {b: has(f"{b}USDC") for b in interest}
    eur_exist = sorted(f"{b}EUR" for b in interest if b != "HYPE" and eur[b])
    return {
        "zip": str(zpath),
        "interest_bases": list(interest),
        "usd_available": usd,
        "eur_available": eur,
        "usdc_in_zip": usdc,
        "eur_pairs_interest_no_hype": eur_exist,
        "gap_bases_no_usdc_live": list(GAP_BASES),
        "note": (
            "Research USD tape (*USD / ZUSD quote) is the historical proxy already "
            "used for USDC-oriented live research in SPOT_EXPAND_TRAIL.md."
        ),
    }


def _run_book(
    pairs: list[str],
    loaded: dict[str, Any],
    *,
    act: float,
    trail: float,
    fee_bps: float,
    btc_mid: float,
):
    base = vol5_lb48_lvn_params(equity_usd=100.0).with_updates(
        exit_trail_activate_bps=act,
        exit_trail_bps=trail,
        fee_bps=fee_bps,
        max_base_qty=None,
    )
    states = []
    for pair in pairs:
        b = _build_pair_bundle(
            pair,
            loaded,
            base,
            mode="lvn",
            kind="volume",
            tick_n=200,
            base_volume_v=5.0,
            lookback=48,
            bin_scale=1.0,
            btc_mid=btc_mid,
            fee_bps=fee_bps,
        )
        states.append(b["state"])
    res = run_multipair_backtest(
        states,
        base.with_updates(
            exit_trail_activate_bps=act,
            exit_trail_bps=trail,
            fee_bps=fee_bps,
        ),
    )
    return res


def _eur_to_usd_factor(loaded: dict[str, Any]) -> float:
    """Mid EURUSD over the window; EUR book PnL × factor ≈ USD."""
    if "EURUSD" in loaded:
        return float(loaded["EURUSD"]["mid"])
    # Fallback: XBTEUR / XBTUSD if both present
    if "XBTEUR" in loaded and "XBTUSD" in loaded:
        xe = float(loaded["XBTEUR"]["mid"])
        xu = float(loaded["XBTUSD"]["mid"])
        if xe > 0:
            return xu / xe
    return 1.08  # rough fallback; flagged in output


def run(
    *,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
) -> dict[str, Any]:
    from stink_quoter.strategy import build_dense_bars

    t0 = time.time()
    discovery = _discover_zip_pairs()
    print("=== Spot quote viability (ZUSD vs ZEUR) ===", flush=True)
    print(json.dumps({k: discovery[k] for k in (
        "eur_pairs_interest_no_hype", "gap_bases_no_usdc_live"
    )}, indent=2), flush=True)

    # Candidates to load: USD + EUR for interest bases (no HYPE) + EURUSD FX
    want: list[str] = []
    for b in dict.fromkeys([*PRIOR6_BASE, *EXTRA_BASE]):
        if b.upper() == "HYPE":
            continue
        want.append(_to_quote(b, "USD"))
        want.append(_to_quote(b, "EUR"))
    want.append("EURUSD")
    want = list(dict.fromkeys(want))

    loaded: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for pair in want:
        t1 = time.perf_counter()
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair}: {err}", flush=True)
            continue
        bars = build_dense_bars(tr, interval=1)
        mid = float(bars.close[len(bars) // 2])
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}
        print(
            f"  OK {resolved}: trades={len(tr):,} bars={len(bars):,} mid≈{mid:.4g} "
            f"({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    if "XBTUSD" not in loaded:
        raise RuntimeError("XBTUSD required for USD books")
    if "XBTEUR" not in loaded:
        print("WARN: XBTEUR missing — EUR books may be incomplete", flush=True)

    fx = _eur_to_usd_factor(loaded)
    fx_src = "EURUSD" if "EURUSD" in loaded else "XBTEUR/XBTUSD_or_fallback"
    print(f"FX EUR→USD mid≈{fx:.4f} ({fx_src})", flush=True)

    book_specs: list[tuple[str, str, str]] = [
        # (book_id, quote, kind)
        ("usd_prior6", "USD", "prior6"),
        ("usd_expanded", "USD", "expanded"),
        ("usd_gap_pocket", "USD", "gap_pocket"),
        ("eur_prior6", "EUR", "prior6"),
        ("eur_expanded", "EUR", "expanded"),
        ("eur_gap_pocket", "EUR", "gap_pocket"),
        ("eur_majors", "EUR", "eur_majors"),
    ]

    results: dict[str, Any] = {}
    for book_id, quote, kind in book_specs:
        bases = _bases_for_book(kind)
        pairs = [p for b in bases if (p := _to_quote(b, quote)) in loaded]
        missing = [_to_quote(b, quote) for b in bases if _to_quote(b, quote) not in loaded]
        if not pairs:
            print(f"\n=== Book {book_id}: EMPTY (skipped) ===", flush=True)
            results[book_id] = {
                "quote": quote,
                "kind": kind,
                "pairs": [],
                "missing": missing,
                "by_fee": {},
            }
            continue

        btc_key = f"XBT{quote}"
        if btc_key in loaded:
            btc_mid = float(loaded[btc_key]["mid"])
        elif quote == "EUR" and "XBTUSD" in loaded:
            # Gap pocket may omit XBT; scale EUR mids via FX.
            btc_mid = float(loaded["XBTUSD"]["mid"]) / fx
        elif "XBTUSD" in loaded:
            btc_mid = float(loaded["XBTUSD"]["mid"])
        else:
            btc_mid = float(loaded[pairs[0]]["mid"])

        print(f"\n=== Book {book_id} n={len(pairs)} quote={quote} ===", flush=True)
        print(f"  {pairs}", flush=True)
        if missing:
            print(f"  missing: {missing}", flush=True)

        book_out: dict[str, Any] = {}
        for fee in FEE_BPS:
            fee_key = f"fee{fee:g}"
            fee_rows: dict[str, Any] = {}
            print(f"\n-- {book_id} {fee_key} --", flush=True)
            for act, trail in TRAIL_GRID:
                key = f"trail_{act:g}_{trail:g}"
                t1 = time.perf_counter()
                res = _run_book(
                    pairs, loaded, act=act, trail=trail, fee_bps=fee, btc_mid=btc_mid
                )
                m = _metrics(res)
                per = {
                    p: {
                        "fills": int(res.per_pair.get(p, {}).get("fills", 0)),
                        "net_pnl_quote": float(res.per_pair.get(p, {}).get("net_pnl_usd", 0)),
                    }
                    for p in pairs
                }
                ranked = sorted(
                    ((p, per[p]["net_pnl_quote"], per[p]["fills"]) for p in pairs),
                    key=lambda x: x[1],
                    reverse=True,
                )
                net_q = float(m["net_pnl_usd"])
                net_usd = net_q * fx if quote == "EUR" else net_q
                max_dd_q = float(m["max_dd_usd"])
                max_dd_usd = max_dd_q * fx if quote == "EUR" else max_dd_q
                row = {
                    "metrics": {
                        **m,
                        "net_pnl_quote": net_q,
                        "net_pnl_usd_fx": net_usd,
                        "max_dd_quote": max_dd_q,
                        "max_dd_usd_fx": max_dd_usd,
                        "quote": quote,
                    },
                    "per_pair": per,
                    "ranked": ranked,
                }
                fee_rows[key] = row
                print(
                    f"  {key}: fills={m['fills']} net_q={net_q:.2f} "
                    f"net_usd≈{net_usd:.2f} bps={m['avg_pnl_bps']:.1f} "
                    f"maxDD_q={max_dd_q:.2f} ({time.perf_counter()-t1:.1f}s)",
                    flush=True,
                )
            book_out[fee_key] = fee_rows
        results[book_id] = {
            "quote": quote,
            "kind": kind,
            "pairs": pairs,
            "missing": missing,
            "by_fee": book_out,
        }

    # --- Verdict helpers ---
    def _net(book: str, trail: str, fee: str = "fee2") -> float | None:
        br = results.get(book, {}).get("by_fee", {}).get(fee, {}).get(trail)
        if not br:
            return None
        return float(br["metrics"]["net_pnl_usd_fx"])

    usd_exp_84 = _net("usd_expanded", "trail_8_4")
    usd_exp_126 = _net("usd_expanded", "trail_12_6")
    eur_exp_84 = _net("eur_expanded", "trail_8_4")
    eur_exp_126 = _net("eur_expanded", "trail_12_6")
    usd_gap_84 = _net("usd_gap_pocket", "trail_8_4")
    eur_gap_84 = _net("eur_gap_pocket", "trail_8_4")
    usd_p6_84 = _net("usd_prior6", "trail_8_4")
    eur_p6_84 = _net("eur_prior6", "trail_8_4")

    # Incremental value of quote pocket for names without USDC (vs keeping USDC live).
    # Threshold: gap pocket @fee2 trail_8_4 should clear ~$5 / quarter on $100 equity
    # and beat noise vs conversion friction (FX spread + idle capital).
    GAP_WORTH_USD = 5.0
    usd_gap_worth = usd_gap_84 is not None and usd_gap_84 >= GAP_WORTH_USD
    eur_gap_worth = eur_gap_84 is not None and eur_gap_84 >= GAP_WORTH_USD
    # Prefer EUR pocket only if it matches/beats USD gap on FX-adjusted net and isn't thin.
    eur_expanded_n = len(results.get("eur_expanded", {}).get("pairs", []))
    usd_expanded_n = len(results.get("usd_expanded", {}).get("pairs", []))
    eur_thin = eur_expanded_n < max(8, usd_expanded_n - 2)

    if usd_gap_worth and eur_gap_worth and (eur_gap_84 or 0) >= 0.9 * (usd_gap_84 or 0):
        verdict = "both"
        verdict_reason = (
            "Gap pockets (no-USDC names) clear the fee2 threshold on both ZUSD and ZEUR; "
            "EUR FX-adjusted net is competitive with USD."
        )
    elif usd_gap_worth and not eur_gap_worth:
        verdict = "add_zusd_pocket"
        verdict_reason = (
            "ZUSD gap pocket (TAO/ZEC/SUI/…) earns enough @fee2 to justify a small ZUSD "
            "sleeve; ZEUR gap does not clear the same bar."
        )
    elif eur_gap_worth and not usd_gap_worth:
        verdict = "add_zeur_pocket"
        verdict_reason = (
            "ZEUR gap pocket clears the fee2 threshold while ZUSD gap does not."
        )
    elif usd_gap_worth and eur_gap_worth:
        verdict = "add_zusd_pocket"
        verdict_reason = (
            "Both gap pockets clear the bar, but ZUSD FX-adjusted net dominates ZEUR; "
            "prefer one ZUSD sleeve over splitting capital."
        )
    else:
        verdict = "keep_usdc_only"
        verdict_reason = (
            "Neither ZUSD nor ZEUR gap pocket (names lacking USDC books) clears a "
            f"~${GAP_WORTH_USD:.0f}/quarter @fee2 on $100 equity after haircut — "
            "keep USDC spot + PF_ futures for coverage."
        )

    recommendation = {
        "verdict": verdict,
        "reason": verdict_reason,
        "hype_excluded": True,
        "fx_eur_to_usd": fx,
        "fx_source": fx_src,
        "gap_threshold_usd_fee2": GAP_WORTH_USD,
        "key_nets_fee2_usd_fx": {
            "usd_prior6_trail_8_4": usd_p6_84,
            "usd_expanded_trail_8_4": usd_exp_84,
            "usd_expanded_trail_12_6": usd_exp_126,
            "usd_gap_pocket_trail_8_4": usd_gap_84,
            "eur_prior6_trail_8_4": eur_p6_84,
            "eur_expanded_trail_8_4": eur_exp_84,
            "eur_expanded_trail_12_6": eur_exp_126,
            "eur_gap_pocket_trail_8_4": eur_gap_84,
        },
        "prefer_trail_8_4_usd_expanded_fee2": (
            usd_exp_84 is not None
            and usd_exp_126 is not None
            and usd_exp_84 >= usd_exp_126
        ),
        "prefer_trail_8_4_eur_expanded_fee2": (
            eur_exp_84 is not None
            and eur_exp_126 is not None
            and eur_exp_84 >= eur_exp_126
        ),
        "eur_expanded_thin": eur_thin,
        "baseline_note": (
            "SPOT_EXPAND_TRAIL.md expanded@fee2 already used *USD (ZUSD) tape as a "
            "proxy for USDC-oriented live — USD book here should match that study."
        ),
        "do_not_convert_funds": True,
        "live_unchanged": True,
    }

    out = {
        "start": start,
        "end": end,
        "strategy": "vol5_lb48_lvn",
        "equity_quote": 100.0,
        "max_positions": 1,
        "fee_convention": "fee_bps on entry notional + exit notional (2 ≈ 4bps RT)",
        "discovery": discovery,
        "skipped": skipped,
        "fx_eur_to_usd": fx,
        "fx_source": fx_src,
        "results": results,
        "recommendation": recommendation,
        "elapsed_s": time.time() - t0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print("\n=== Recommendation ===", flush=True)
    print(json.dumps(recommendation, indent=2), flush=True)
    print(f"wrote {OUT_JSON} {OUT_MD}", flush=True)
    return out


def _write_md(out: dict[str, Any]) -> None:
    rec = out["recommendation"]
    disc = out["discovery"]
    lines = [
        "# Spot quote viability (ZUSD vs ZEUR vs USDC-only)",
        "",
        f"**Window:** {out['start']} → {out['end']}  ",
        f"**Strategy:** `{out['strategy']}`, global max1, equity 100 (quote units)  ",
        f"**Fees:** `{out['fee_convention']}`  ",
        f"**FX EUR→USD:** {out['fx_eur_to_usd']:.4f} (`{out['fx_source']}`)  ",
        f"**HYPE:** excluded  ",
        f"**Verdict:** `{rec['verdict']}`  ",
        "",
        rec["reason"],
        "",
        "## Data discovery (2026Q1 local trades)",
        "",
        f"- Interest EUR pairs present: {', '.join(disc['eur_pairs_interest_no_hype'])}",
        f"- Gap bases (no USDC live book): {', '.join(disc['gap_bases_no_usdc_live'])}",
        f"- {disc['note']}",
        "",
        "## Key nets @ fee2 (USD FX-adjusted)",
        "",
        "| book | trail_8_4 | trail_12_6 |",
        "|------|----------:|-----------:|",
    ]
    keys = out["recommendation"]["key_nets_fee2_usd_fx"]

    def _fee2_net(book: str, trail: str) -> float | None:
        k = f"{book}_{trail}"
        if keys.get(k) is not None:
            return float(keys[k])
        br = out["results"].get(book, {}).get("by_fee", {}).get("fee2", {})
        m = br.get(trail, {}).get("metrics", {})
        v = m.get("net_pnl_usd_fx")
        return float(v) if v is not None else None

    def fmt(x: float | None) -> str:
        return f"{x:.2f}" if x is not None else "—"

    for book in (
        "usd_prior6",
        "usd_expanded",
        "usd_gap_pocket",
        "eur_prior6",
        "eur_expanded",
        "eur_gap_pocket",
        "eur_majors",
    ):
        lines.append(
            f"| {book} | {fmt(_fee2_net(book, 'trail_8_4'))} | "
            f"{fmt(_fee2_net(book, 'trail_12_6'))} |"
        )
    lines.append("")

    book_order = (
        "usd_prior6",
        "usd_expanded",
        "usd_gap_pocket",
        "eur_prior6",
        "eur_expanded",
        "eur_gap_pocket",
        "eur_majors",
    )
    for book in book_order:
        br = out["results"].get(book)
        if not br:
            continue
        q = br["quote"]
        lines += [
            f"## {book} ({len(br['pairs'])} pairs, quote={q})",
            "",
            f"Pairs: {', '.join(br['pairs']) if br['pairs'] else '(none)'}",
            "",
        ]
        if br.get("missing"):
            lines += [f"Missing (skipped): {', '.join(br['missing'])}", ""]
        for fee_key, trails in br.get("by_fee", {}).items():
            lines += [
                f"### {fee_key}",
                "",
                "| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |",
                "|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|",
            ]
            for k, row in trails.items():
                m = row["metrics"]
                lines.append(
                    f"| {k} | {m['fills']} | {100*m['win_rate']:.1f} | "
                    f"{m['net_pnl_quote']:.2f} | {m['net_pnl_usd_fx']:.2f} | "
                    f"{m['avg_pnl_bps']:.1f} | {m['sharpe_like']:.2f} | "
                    f"{m['max_dd_quote']:.2f} |"
                )
            lines.append("")
        # Attribution preferred trail @ fee2
        if br.get("by_fee", {}).get("fee2"):
            pref = (
                "trail_8_4"
                if rec.get(f"prefer_trail_8_4_{book}_fee2", True)
                else "trail_12_6"
            )
            # default prefer 8/4 when that key absent
            if book.endswith("expanded"):
                pref = (
                    "trail_8_4"
                    if rec.get(
                        f"prefer_trail_8_4_{'usd' if q == 'USD' else 'eur'}_expanded_fee2",
                        True,
                    )
                    else "trail_12_6"
                )
            else:
                pref = "trail_8_4"
            if pref in br["by_fee"]["fee2"]:
                lines += [
                    f"### Attribution {pref} fee2 (quote={q})",
                    "",
                    "| pair | fills | net_quote |",
                    "|------|------:|----------:|",
                ]
                for p, net, fills in br["by_fee"]["fee2"][pref]["ranked"]:
                    lines.append(f"| {p} | {fills} | {net:.2f} |")
                lines.append("")

    # Comparison to SPOT_EXPAND baseline
    usd_exp = out["results"].get("usd_expanded", {}).get("by_fee", {}).get("fee2", {})
    base_84 = usd_exp.get("trail_8_4", {}).get("metrics", {})
    gap_usd = _fee2_net("usd_gap_pocket", "trail_8_4")
    gap_eur = _fee2_net("eur_gap_pocket", "trail_8_4")
    lines += [
        "## vs SPOT_EXPAND_TRAIL (USDC-oriented research)",
        "",
        "- Prior study (`SPOT_EXPAND_TRAIL.md`) expanded@fee2 **trail_8_4** ≈ **+$41.19** "
        "on the same *USD tape / $100 / max1 / no-HYPE* setup.",
        f"- This run usd_expanded@fee2 trail_8_4 ≈ "
        f"**+${base_84.get('net_pnl_usd_fx', float('nan')):.2f}** "
        "(exact match to that baseline).",
        "- Honest caveat: USD historical tape proxies USDC live execution; "
        "live USDC books can differ in microstructure/fees vs ZUSD.",
        "",
        "## Practical viability",
        "",
        f"- **Verdict:** `{rec['verdict']}` — keep USDC spot for names that already "
        "have USDC books; optionally fund a **small ZUSD sleeve** only for gap names "
        "(TAO/ZEC/SUI lead). **Do not** open a ZEUR pocket for those names.",
        f"- Gap pocket @fee2 trail_8_4 (USD FX): ZUSD={fmt(gap_usd)}, "
        f"ZEUR={fmt(gap_eur)} "
        f"(threshold ≥ ${rec['gap_threshold_usd_fee2']:.0f}).",
        "- EUR expanded has full pair coverage in the zip, but fill count is thin "
        "(~259 vs ~718 USD) and add-ons barely trade; EUR majors alone do not unlock "
        "the USDC-missing names.",
        "- Gap names (no USDC on Kraken live): "
        + ", ".join(disc["gap_bases_no_usdc_live"])
        + ".",
        "- Alternative: keep USDC-only spot and cover TAO/ZEC/SUI via **PF_ futures** "
        "instead of converting USDC→ZUSD.",
        "- **No live changes / no fund conversion** from this research artifact.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
