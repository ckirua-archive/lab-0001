#!/usr/bin/env python
"""Baseline-integrity evidence for the fair_tox knob sweep (Track F).

The sweep runner (``run_carry_target_mm_sim.py --fair-tox-sweep``) is wired and
unit-tested, but it cannot produce a promotable result while the frozen holdout
baseline does not reproduce. This module records the measurements that establish
that, so the JSON/PNG artifacts under ``research/out/fair_tox_param_sweep/`` are
reproducible from a single command rather than pasted into a memo by hand.

Every number below came from the commands named in ``provenance``. Nothing here
runs the strategy engine; it is a recording of runs already performed, kept
separate from ``fair_tox_sweep.py`` (which holds the live sweep logic).

Research-only. LIVE and paper units untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm")
OUT_DIR = REPO / "research" / "out" / "fair_tox_param_sweep"

# Identical tape across every run below - this is what makes the comparison fair.
TAPE = {
    "window": "Aug 10 00:00:22.4 -> Aug 11 09:00:20.2 UTC",
    "window_hours": 66.0,
    "holdout_frac": 0.5,
    "n_books": 673403,
    "n_trades": 53603,
    "n_quote_attempts": 475004,
    "binance_mids": 1135068,
    "note": (
        "books/trades/quote-attempt counts are byte-identical to the counts "
        "recorded in RIDGE_SIGNAL_BAKEOFF.md, so the tape is not the variable."
    ),
}

PROVENANCE = {
    "documented": (
        "research/RIDGE_SIGNAL_BAKEOFF.md verdict table, run 2026-08-21 17:24 UTC"
    ),
    "reproduction": (
        "python run_carry_target_mm_sim.py --ridge-bakeoff "
        "--arms fair_tox,mid_raw --window-hours 66"
    ),
    "reason_counts": (
        "python research/diag_one_arm.py --track ridge_bakeoff --arm mid_raw "
        "--window-hours {h}"
    ),
    "shadow": (
        "python research/diag_one_arm.py --track ridge_bakeoff --arm mid_raw "
        "--window-hours 8 --engine-root /tmp/shadow  # dust threshold 1e-15 -> 1e-6"
    ),
}

# --- 1. the documented champion baseline vs what the harness produces now ----

BASELINE_DRIFT: list[dict[str, Any]] = [
    {
        "arm": "mid_raw",
        "scope": "documented",
        "fee_on_equity_usd": 1.3874,
        "max_drawdown_usd": 3.5939,
        "signed_markout_5s_usd": 0.00121341,
        "n_fills": 6516,
        "fill_ratio": 0.0137,
        "inventory_tw_abs": 0.005373,
        "max_abs_net_delta": 0.006258,
        "hard_fuse_rate": 0.0,
    },
    {
        "arm": "mid_raw",
        "scope": "reproduction",
        "fee_on_equity_usd": -0.19572236348093766,
        "maker_fees_usd": 0.1920,
        "inventory_mtm_usd": -0.0096,
        "max_drawdown_usd": 1.033110070731027,
        "signed_markout_5s_usd": 0.00047595259960025527,
        "n_fills": 99,
        "fill_ratio": 0.00020841929752170508,
        "inventory_tw_abs": 0.0005613192599716477,
        "max_abs_net_delta": 0.0024169729497692653,
        "hard_fuse_rate": 0.0,
    },
    {
        "arm": "fair_tox",
        "scope": "documented",
        "fee_on_equity_usd": 2.2685,
        "max_drawdown_usd": 3.4609,
        "signed_markout_5s_usd": 0.00124212,
        "n_fills": 6174,
        "fill_ratio": 0.0130,
        "inventory_tw_abs": 0.005292,
        "max_abs_net_delta": 0.006287,
        "hard_fuse_rate": 0.0,
    },
    {
        "arm": "fair_tox",
        "scope": "reproduction",
        "fee_on_equity_usd": -0.0935,
        "maker_fees_usd": 0.0930,
        "inventory_mtm_usd": -0.0064,
        "signed_markout_5s_usd": 0.000246145,
        "n_fills": 49,
        "fill_ratio": 0.00010315702604609645,
        "max_abs_net_delta": 0.00135891,
        "hard_fuse_rate": 0.0,
    },
]

# --- 2. where the quotes go (mid_raw, engine reason counts) -------------------

REASON_COUNTS = {
    "holdout_66h_worktree": {
        "n_quote_attempts": 475004,
        "n_l0_quotes": 43363,
        "NOQUOTE:as_join": 420357,
        "as_join": 29497,
        "as_skew": 13866,
        "NOQUOTE:as_skew": 11284,
        "n_fills": 99,
    },
    "window_8h_worktree": {
        "n_quote_attempts": 50563,
        "n_l0_quotes": 6639,
        "NOQUOTE:as_join": 43924,
        "as_join": 6639,
        "n_fills": 11,
        "fee_on_equity_usd": -0.0033,
    },
    "window_8h_worktree_inv_ro_off": {
        "note": (
            "DERIBIT_MM_INVENTORY_REDUCE_ONLY=0 - the documented kill switch. "
            "Byte-identical to the default run: the switch does not restore quoting."
        ),
        "n_quote_attempts": 50563,
        "n_l0_quotes": 6639,
        "NOQUOTE:as_join": 43924,
        "n_fills": 11,
        "fee_on_equity_usd": -0.0033,
    },
    "window_8h_shadow_dust_fix": {
        "note": (
            "Shadow copy of the strategies package with local_reduce_only_flags "
            "dust threshold 1e-15 -> 1e-6. Working tree untouched."
        ),
        "n_quote_attempts": 50563,
        "n_l0_quotes": 28682,
        "NOQUOTE:as_join": 21881,
        "as_join": 28537,
        "as_skew": 145,
        "n_fills": 110,
        "fee_on_equity_usd": 0.09767237236972548,
    },
}

# --- 3. the mechanism, measured ---------------------------------------------

MECHANISM = {
    "summary": (
        "A dust position disables two-sided quoting. local_reduce_only_flags() "
        "treats any |position| > 1e-15 BTC as 'positioned' and tags the closing "
        "side reduce-only. tag_layers_reduce_only() cannot size a reduce-only "
        "clip that small (below one contract), so it returns zero layers. The "
        "engine's 'never leave a naked add side' guard then clears the opposite "
        "side too, leaving no quotes at all with intent.reason still 'as_join' - "
        "which is why the harness logs NOQUOTE:as_join."
    ),
    "site": (
        "quant/python/strategies/deribit_mm/strategy/engine.py ~981-987 "
        "(naked-add-side guard) + xs_delta_hedge.local_reduce_only_flags "
        "dust threshold 1e-15"
    ),
    "counter_match": {
        "tag_layers_reduce_only_1_in_0_out": 43924,
        "noquote_as_join": 43924,
        "note": "exact match on the 8h window - the suppression is fully explained",
    },
    "positions_at_suppressed_cycles_btc": {
        "+0.00000006": 23154,
        "+0.00000002": 11162,
        "-0.00000006": 9608,
        "note": "~6e-8 BTC (about $0.007) is enough to disarm the whole book",
    },
    "ownership": (
        "Uncommitted work in the shared strategies package (LIVE safety stack / "
        "inventory reduce-only). Only 7 of 31 deribit_mm strategy modules are "
        "tracked by git, so the pre-regression engine cannot be checked out and "
        "the documented baseline cannot be reconstructed."
    ),
    "live_relevance": (
        "Same code path runs in LIVE: a real maker holding dust would stop "
        "quoting both sides. Flagged, not fixed - engine ownership sits with the "
        "workstream that is editing it."
    ),
}

SWEEP_STATUS = {
    "verdict": "BLOCKED_NO_PROMOTE",
    "reason": (
        "The sweep runner works, but on the current baseline fair_tox takes 49 "
        "fills over 33h (fill ratio 0.0001). Three different toxicity configs "
        "returned byte-identical metrics, so every knob reads as 'muted'. No "
        "config can clear the promote bar and none should be trusted if it did."
    ),
    "promote_decision": "NO_PROMOTE - no config evaluated, baseline not valid",
    "live_config_changed": False,
    "paper_config_changed": False,
    "requires_before_rerun": [
        "dust-position reduce-only guard fixed in the shared engine",
        "fair_tox reproduces the documented holdout baseline "
        "(fee-on equity ~ +2.27, ~6174 fills) on the identical tape",
    ],
}


def build_payload(knobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Assemble the JSON artifact for research/out/fair_tox_param_sweep/."""
    return {
        "track": "F (--fair-tox-sweep)",
        "purpose": "fair_tox own-knob sweep on the frozen holdout",
        "status": SWEEP_STATUS,
        "tape": TAPE,
        "provenance": PROVENANCE,
        "baseline_drift": BASELINE_DRIFT,
        "reason_counts": REASON_COUNTS,
        "mechanism": MECHANISM,
        "knobs": knobs or [],
    }


def knob_table() -> list[dict[str, Any]]:
    """Knob inventory from the sweep module (name, group, default, grid)."""
    import fair_tox_sweep as FTS

    return [
        {
            "name": k.name,
            "group": k.group,
            "default": k.default,
            "values": list(k.values),
            "n_values": len(k.values),
            "target": k.env or k.arm_field or "",
            "expected_live": bool(k.expected_live),
            "note": k.note,
        }
        for k in FTS.KNOBS
    ]


def write_png(payload: dict[str, Any], path: Path) -> None:
    """Baseline-drift bars: documented vs what the harness produces now."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload["baseline_drift"]
    arms = ["mid_raw", "fair_tox"]

    def val(arm: str, scope: str, key: str) -> float:
        for r in rows:
            if r["arm"] == arm and r["scope"] == scope:
                return float(r.get(key, 0.0) or 0.0)
        return 0.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    width = 0.36
    xs = range(len(arms))

    panels = [
        ("fee_on_equity_usd", "fee-on equity (USD)"),
        ("n_fills", "fills"),
        ("signed_markout_5s_usd", "signed 5s markout (USD)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        doc = [val(a, "documented", key) for a in arms]
        rep = [val(a, "reproduction", key) for a in arms]
        ax.bar([x - width / 2 for x in xs], doc, width, label="documented (17:24 UTC)")
        ax.bar([x + width / 2 for x in xs], rep, width, label="reproduction (now)")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(arms)
        ax.set_title(title)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.grid(alpha=0.25, axis="y")
        if key == "n_fills":
            ax.set_yscale("symlog")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "fair_tox sweep BLOCKED - identical tape (673,403 books / 475,004 quote "
        "attempts), baseline does not reproduce",
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_quote_png(payload: dict[str, Any], path: Path) -> None:
    """Where the quote cycles go, and what the dust fix recovers (8h window)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = payload["reason_counts"]
    scopes = [
        ("window_8h_worktree", "working tree"),
        ("window_8h_worktree_inv_ro_off", "INVENTORY_REDUCE_ONLY=0"),
        ("window_8h_shadow_dust_fix", "shadow: dust 1e-15 -> 1e-6"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    labels = [lbl for _, lbl in scopes]
    quoted = [int(rc[k].get("n_l0_quotes", 0)) for k, _ in scopes]
    supp = [int(rc[k].get("NOQUOTE:as_join", 0)) for k, _ in scopes]
    xs = range(len(scopes))
    axes[0].bar(xs, quoted, 0.55, label="L0 quotes placed")
    axes[0].bar(xs, supp, 0.55, bottom=quoted, label="NOQUOTE:as_join")
    axes[0].set_xticks(list(xs))
    axes[0].set_xticklabels(labels, fontsize=8, rotation=12)
    axes[0].set_title("quote cycles, 8h window (50,563 attempts)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, axis="y")

    fills = [int(rc[k].get("n_fills", 0)) for k, _ in scopes]
    axes[1].bar(xs, fills, 0.55, color="tab:green")
    for x, f in zip(xs, fills):
        axes[1].text(x, f, str(f), ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(list(xs))
    axes[1].set_xticklabels(labels, fontsize=8, rotation=12)
    axes[1].set_title("fills, 8h window (mid_raw)")
    axes[1].grid(alpha=0.25, axis="y")

    fig.suptitle(
        "Dust-position reduce-only guard suppresses ~87% of quote cycles; the "
        "documented kill switch does not disarm it",
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    payload = build_payload(knob_table())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js = OUT_DIR / "fair_tox_param_sweep.json"
    js.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {js}")
    p1 = OUT_DIR / "baseline_drift.png"
    write_png(payload, p1)
    print(f"Wrote {p1}")
    p2 = OUT_DIR / "quote_suppression.png"
    write_quote_png(payload, p2)
    print(f"Wrote {p2}")
    print(f"knobs catalogued: {len(payload['knobs'])}")
    print(f"status: {payload['status']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
