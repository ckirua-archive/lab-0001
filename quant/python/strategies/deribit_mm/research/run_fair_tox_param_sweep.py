#!/usr/bin/env python3
"""Track F runner: sweep the champion ``fair_tox`` arm's own knobs.

``fair_tox`` won the Wave-3 bakeoff (~+2.27 fee-on equity vs ``mid_raw`` ~+1.39
on the Aug 10 00:00 -> Aug 11 09:00 UTC holdout) but nobody had ever swept its
own configuration. This runner does one-factor-at-a-time around the frozen
default, then a small 2-axis refinement around whatever survived, and applies a
strict promote bar that requires consistency across **both** UTC sessions.

Knob specs / per-session accounting / promote rule live in ``fair_tox_sweep``.

Research-only. LIVE and paper systemd units are never touched: a winning config
is reported as a recommendation that still needs a paper soak.

Usage::

    cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
    PYTHONPATH=/home/dev/dev/lab/quant/python/strategies:$PWD/research \\
      /home/dev/.venvs/dev/bin/python research/run_carry_target_mm_sim.py \\
        --fair-tox-sweep --window-hours 66
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
for _p in (str(QUANT_STRATEGIES), str(REPO / "research")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fair_tox_sweep as FTS  # noqa: E402

OUT_DIR = REPO / "research" / "out"
SWEEP_DIR = OUT_DIR / "fair_tox_param_sweep"
PATH_SWEEP_JSON = SWEEP_DIR / "fair_tox_param_sweep.json"
PNG_CURVES = SWEEP_DIR / "sensitivity_curves.png"
PNG_SESSION = SWEEP_DIR / "session_consistency.png"
PNG_HEATMAP = SWEEP_DIR / "refine_heatmap.png"
MD_OUT = REPO / "research" / "FAIR_TOX_PARAM_SWEEP.md"

# Thin per-arm record kept in the sweep JSON (equity curves stay out).
SWEEP_METRIC_KEYS = (
    "fee_on_equity_usd",
    "gross_spread_capture_usd",
    "fees_paid_usd",
    "inventory_mtm_usd",
    "cash_usd",
    "max_drawdown_usd",
    "signed_markout_1s_usd",
    "signed_markout_5s_usd",
    "signed_markout_30s_usd",
    "signed_markout_1s_bps_mean",
    "signed_markout_5s_bps_mean",
    "signed_markout_30s_bps_mean",
    "n_fills",
    "fill_ratio",
    "n_quote_attempts",
    "inventory_tw_abs",
    "max_abs_net_delta",
    "hard_fuse_rate",
    "n_hard_fuse",
    "runtime_s",
)


def thin_metrics(met: dict) -> dict:
    """Sweep-JSON subset of a ``run_arm`` result."""
    return {k: met.get(k) for k in SWEEP_METRIC_KEYS}


def scope_gain(
    rec: dict,
    base: dict,
    scope: str,
    metric: str = "fee_on_equity_usd",
) -> float:
    """Candidate-minus-default for one scope (``full`` or a session label)."""
    if scope == "full":
        cand = float(rec.get("full", {}).get(metric, float("nan")))
        bv = float(base.get(metric, float("nan")))
    else:
        cand = float(
            (rec.get("sessions", {}).get(scope, {}) or {}).get(metric, float("nan"))
        )
        bv = float(
            (base.get("sessions", {}).get(scope, {}) or {}).get(metric, float("nan"))
        )
    if not (math.isfinite(cand) and math.isfinite(bv)):
        return float("-inf")
    return cand - bv


def select_refine_axes(
    rows: list[dict],
    base_full: dict,
    session_labels: list[str],
    *,
    metric: str = "fee_on_equity_usd",
    n_knobs: int = 2,
    n_values: int = 3,
) -> dict[str, list]:
    """Pick refinement axes from OFAT gains that hold on **every** scope.

    A knob only earns an axis when some swept value beat the default on the full
    window *and* on each UTC session. Single-session winners are exactly what
    this sweep is trying not to chase, so they cannot seed a refinement.
    """
    scopes = ["full", *session_labels]
    best_by_knob: dict[str, tuple[float, object]] = {}
    for rec in rows:
        kname = str(rec.get("knob", ""))
        spec = FTS.KNOBS_BY_NAME.get(kname)
        if spec is None or not spec.expected_live:
            continue
        worst = min(scope_gain(rec, base_full, s, metric) for s in scopes)
        prev = best_by_knob.get(kname)
        if prev is None or worst > prev[0]:
            best_by_knob[kname] = (worst, rec.get("value"))

    ranked = sorted(((v[0], k, v[1]) for k, v in best_by_knob.items()), key=lambda t: -t[0])
    axes: dict[str, list] = {}
    for worst_gain, kname, best_val in ranked:
        if len(axes) >= n_knobs or worst_gain <= 0.0:
            break
        grid = list(FTS.knob(kname).values)
        idx = next(
            (j for j, v in enumerate(grid) if FTS.same_value(v, best_val)), None
        )
        if idx is None:
            continue
        lo = max(0, idx - (n_values // 2))
        axes[kname] = grid[lo : lo + n_values] or [best_val]
    return axes


# --- plots ----------------------------------------------------------------

SESSION_COLORS = ("#e67e22", "#2980b9", "#27ae60", "#8e44ad")


def plot_sensitivity(
    sensitivity: dict,
    rows: list[dict],
    base_full: dict,
    session_labels: list[str],
    path: Path,
    *,
    metric: str = "fee_on_equity_usd",
) -> None:
    """One subplot per knob: metric vs knob value, full window + each session."""
    names = [k.name for k in FTS.KNOBS if k.name in sensitivity]
    if not names:
        return
    by_knob: dict[str, list[dict]] = {}
    for r in rows:
        by_knob.setdefault(str(r["knob"]), []).append(r)

    ncol = 4
    nrow = int(math.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, kname in zip(axes, names, strict=False):
        spec = FTS.knob(kname)
        recs = sorted(by_knob.get(kname, []), key=lambda r: FTS._sort_key(r["value"]))
        # Splice the frozen default into the curve so the baseline is visible.
        merged = [(FTS.fmt_value(r["value"]), r) for r in recs]
        merged.append(
            (
                FTS.fmt_value(spec.default),
                {"full": base_full, "sessions": base_full.get("sessions", {})},
            )
        )
        merged.sort(key=lambda t: FTS._sort_key(t[0]))
        labs = [t[0] for t in merged]
        xi = list(range(len(labs)))
        ax.plot(
            xi,
            [float(t[1].get("full", {}).get(metric, float("nan"))) for t in merged],
            "o-",
            lw=1.6,
            ms=4,
            color="#2c3e50",
            label="full",
        )
        for lab, color in zip(session_labels, SESSION_COLORS):
            ax.plot(
                xi,
                [
                    float(
                        (t[1].get("sessions", {}).get(lab, {}) or {}).get(
                            metric, float("nan")
                        )
                    )
                    for t in merged
                ],
                "s--",
                lw=1.0,
                ms=3,
                color=color,
                label=lab,
            )
        ax.axhline(
            float(base_full.get(metric, float("nan"))), color="#7f8c8d", lw=0.9, ls=":"
        )
        ax.set_xticks(xi)
        ax.set_xticklabels(labs, fontsize=7, rotation=45)
        flat = bool(sensitivity.get(kname, {}).get("full", {}).get("flat"))
        tag = " [FLAT]" if flat else ("" if spec.expected_live else " [ctrl]")
        ax.set_title(f"{kname}{tag}", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
    for ax in axes[len(names) :]:
        ax.axis("off")
    axes[0].legend(loc="best", fontsize=6)
    fig.suptitle(
        "fair_tox OFAT sensitivity: fee-on equity USD (dotted line = frozen default)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_session_consistency(
    rows: list[dict],
    base_full: dict,
    session_labels: list[str],
    path: Path,
    *,
    metric: str = "fee_on_equity_usd",
) -> None:
    """Scatter per-session gain vs default: only the NE quadrant is promotable."""
    if len(session_labels) < 2:
        return
    s0, s1 = session_labels[0], session_labels[1]
    xs = [scope_gain(r, base_full, s0, metric) for r in rows]
    ys = [scope_gain(r, base_full, s1, metric) for r in rows]

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    ax.axhline(0.0, color="#7f8c8d", lw=1.0)
    ax.axvline(0.0, color="#7f8c8d", lw=1.0)
    ax.scatter(xs, ys, s=22, c="#95a5a6", alpha=0.75, label="sweep arm")
    both = [
        (x, y, r)
        for x, y, r in zip(xs, ys, rows)
        if math.isfinite(x) and math.isfinite(y) and x > 0 and y > 0
    ]
    if both:
        ax.scatter(
            [b[0] for b in both],
            [b[1] for b in both],
            s=54,
            c="#27ae60",
            edgecolor="k",
            lw=0.5,
            label="better on both sessions",
        )
        for x, y, r in both:
            lab = r.get("arm", "")
            if r.get("knob"):
                lab = f"{r['knob']}={FTS.fmt_value(r['value'])}"
            ax.annotate(
                lab,
                (x, y),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xlabel(f"{s0} fee-on gain vs default (USD)")
    ax.set_ylabel(f"{s1} fee-on gain vs default (USD)")
    ax.set_title("Per-session consistency (NE quadrant = promote candidate)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_refine_heatmap(
    refine: dict, path: Path, *, metric: str = "fee_on_equity_usd"
) -> None:
    """Heatmap of the 2-axis refinement grid (skipped unless exactly 2 axes)."""
    axes_spec = refine.get("axes") or {}
    rows = refine.get("rows") or []
    if len(axes_spec) != 2 or not rows:
        return
    (ka, va), (kb, vb) = list(axes_spec.items())
    va, vb = list(va), list(vb)
    grid = np.full((len(vb), len(va)), np.nan)
    for r in rows:
        cfg = r.get("config_diff", {})
        xa = cfg.get(ka, FTS.knob(ka).default)
        xb = cfg.get(kb, FTS.knob(kb).default)
        i = next((j for j, v in enumerate(vb) if FTS.same_value(v, xb)), None)
        k = next((j for j, v in enumerate(va) if FTS.same_value(v, xa)), None)
        if i is None or k is None:
            continue
        grid[i, k] = float(r.get("full", {}).get(metric, float("nan")))

    fig, ax = plt.subplots(figsize=(1.7 * len(va) + 3.2, 1.3 * len(vb) + 2.8))
    im = ax.imshow(grid, cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(va)))
    ax.set_xticklabels([FTS.fmt_value(v) for v in va])
    ax.set_yticks(range(len(vb)))
    ax.set_yticklabels([FTS.fmt_value(v) for v in vb])
    ax.set_xlabel(ka)
    ax.set_ylabel(kb)
    for i in range(len(vb)):
        for k in range(len(va)):
            if math.isfinite(grid[i, k]):
                ax.text(
                    k, i, f"{grid[i, k]:.3f}", ha="center", va="center",
                    fontsize=7, color="w",
                )
    ax.set_title(f"Refinement grid: {metric} (full holdout)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- memo -----------------------------------------------------------------


def _f(x, spec="{:.4f}") -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return spec.format(v) if math.isfinite(v) else "n/a"


def write_memo(payload: dict, path: Path) -> None:
    """Sensitivity table, best config, robustness caveats, promote decision."""
    base = payload.get("base", {})
    sess = [s["label"] for s in payload.get("sessions", [])]
    sens = payload.get("sensitivity_fee_on", {})
    sens5 = payload.get("sensitivity_mo5", {})
    promote = payload.get("promote", {})
    rows = list(payload.get("ofat", []))
    refine = payload.get("refine", {})
    all_rows = rows + list(refine.get("rows") or [])

    L: list[str] = [
        "# fair_tox parameter sweep (own-knob squeeze)",
        "",
        f"**Run:** {payload.get('run_ts')} "
        "(`research/run_carry_target_mm_sim.py --fair-tox-sweep`).",
        "",
        "**LIVE and paper systemd units untouched.** Research-only sweep of the "
        "champion arm's own knobs on the frozen holdout. Any winner below is a "
        "*recommendation* that requires a paper soak before any promotion.",
        "",
        "## Scope",
        "",
        f"- Holdout tape: {payload.get('data_note')} "
        f"(`--window-hours {payload.get('window_hours')}`, holdout frac "
        f"{payload.get('holdout_frac')}). Maker fees ON.",
        f"- Sessions (UTC day): {', '.join(sess) or 'n/a'}",
        f"- Stage `{payload.get('stage')}`; arms run: "
        f"{promote.get('n_arms', 0)} sweep + 1 base",
        "- Conventional decomposition per arm (fee-on equity, fees, inventory MTM, "
        "signed 1s/5s/30s markouts, fills, fill ratio, inventory TW abs-delta, max "
        "abs-delta, max drawdown, hard-fuse). Never `markout_adj_pnl` alone.",
        "",
        "## Base: frozen default `fair_tox`",
        "",
        "| scope | fee-on equity | fees | inv MTM | mo1 | mo5 | mo30 | fills | "
        "fill ratio | TW abs-d | max abs-d | max DD | fuse |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def metric_row(label: str, m: dict) -> str:
        return (
            f"| {label} | {_f(m.get('fee_on_equity_usd'))} | "
            f"{_f(m.get('fees_paid_usd'))} | {_f(m.get('inventory_mtm_usd'))} | "
            f"{_f(m.get('signed_markout_1s_usd'), '{:.6g}')} | "
            f"{_f(m.get('signed_markout_5s_usd'), '{:.6g}')} | "
            f"{_f(m.get('signed_markout_30s_usd'), '{:.6g}')} | "
            f"{int(m.get('n_fills') or 0)} | {_f(m.get('fill_ratio'), '{:.4f}')} | "
            f"{_f(m.get('inventory_tw_abs'), '{:.6g}')} | "
            f"{_f(m.get('max_abs_net_delta'), '{:.6g}')} | "
            f"{_f(m.get('max_drawdown_usd'))} | "
            f"{_f(m.get('hard_fuse_rate'), '{:.4f}')} |"
        )

    L.append(metric_row("full holdout", base))
    for s in sess:
        L.append(metric_row(s, (base.get("sessions", {}) or {}).get(s, {})))

    L += [
        "",
        "## Knob sensitivity (fee-on equity USD, full holdout)",
        "",
        "`FLAT` means every swept value produced a bit-identical result: the knob "
        "cannot reach an executable quote in this path. A large `peak/spread` with "
        "a small `spread` means the apparent optimum is one noisy point.",
        "",
        "| knob | group | live? | default | n | flat | spread | best value | "
        "best - default | peak/spread |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in FTS.KNOBS:
        e = sens.get(k.name)
        if not e:
            continue
        st = e.get("full", {})
        best = st.get("best_value")
        L.append(
            f"| `{k.name}` | {k.group} | "
            f"{'yes' if k.expected_live else 'control'} | "
            f"{FTS.fmt_value(k.default)} | {len(e.get('values') or [])} | "
            f"{'**FLAT**' if st.get('flat') else 'no'} | "
            f"{_f(st.get('spread'), '{:.4g}')} | "
            f"{FTS.fmt_value(best) if best is not None else 'n/a'} | "
            f"{_f(st.get('best_minus_default'), '{:+.4f}')} | "
            f"{_f(st.get('peak_over_spread'), '{:.2f}')} |"
        )

    L += [
        "",
        "### Same knobs, signed 5s markout (USD per fill)",
        "",
        "| knob | flat | spread | best value | best - default |",
        "|---|---|---|---|---|",
    ]
    for k in FTS.KNOBS:
        e = sens5.get(k.name)
        if not e:
            continue
        st = e.get("full", {})
        best = st.get("best_value")
        L.append(
            f"| `{k.name}` | {'**FLAT**' if st.get('flat') else 'no'} | "
            f"{_f(st.get('spread'), '{:.4g}')} | "
            f"{FTS.fmt_value(best) if best is not None else 'n/a'} | "
            f"{_f(st.get('best_minus_default'), '{:+.6g}')} |"
        )

    muted = payload.get("muted_knobs") or []
    moved = payload.get("control_knobs_that_moved") or []
    flat_live = payload.get("expected_live_knobs_that_were_flat") or []
    L += [
        "",
        "## Which knobs are even reachable",
        "",
        f"- **Flat / unreachable:** "
        f"{', '.join(f'`{m}`' for m in muted) or 'none'}",
        f"- **Moving:** "
        f"{', '.join(f'`{m}`' for m in payload.get('moving_knobs') or []) or 'none'}",
        f"- Controls predicted muted that nevertheless moved: "
        f"{', '.join(f'`{m}`' for m in moved) or 'none (code reading held)'}",
        f"- Knobs predicted live that came out flat: "
        f"{', '.join(f'`{m}`' for m in flat_live) or 'none'}",
        "",
        "`fair_tox` quotes through `join_as` with `max_layers=1`. "
        "`engine._fill_quotes_as` overwrites the single L0 price with "
        "`_join_bbo_bid` / `_join_bbo_ask` after the ladder is built, so the AS "
        "reservation and everything feeding it (the `fair_full` composition, AS "
        "gamma/kappa, the toxicity *widen* term) cannot move an executable quote. "
        "What remains controllable is **whether** a side is quoted at all "
        "(toxicity side-pause), **how big** the clip is, the **inventory bands**, "
        "and the **fee floor** the BBO join steps outside of.",
        "",
        "## Per-session consistency (top arms by full-window fee-on equity)",
        "",
        "| arm | full fee-on | "
        + " | ".join(f"{s} fee-on" for s in sess)
        + " | full mo5 | fills | verdict |",
        "|---|---|" + "---|" * len(sess) + "---|---|---|",
    ]
    for r in payload.get("top_by_fee_on", [])[:12]:
        rec = next((x for x in all_rows if x["arm"] == r["arm"]), None)
        if rec is None:
            continue
        cells = " | ".join(
            _f(
                ((rec.get("sessions", {}) or {}).get(s, {}) or {}).get(
                    "fee_on_equity_usd"
                )
            )
            for s in sess
        )
        L.append(
            f"| `{r['arm']}` | {_f(r.get('fee_on_equity_usd'))} | {cells} | "
            f"{_f(r.get('signed_markout_5s_usd'), '{:.6g}')} | "
            f"{int(r.get('n_fills') or 0)} | {r.get('verdict')} |"
        )

    rule = promote.get("rule", {})
    L += [
        "",
        "## Promote bar (applied strictly)",
        "",
        "A config wins only if, on the full holdout **and every** UTC session:",
        "",
        "1. higher fee-on equity than default `fair_tox`",
        "2. higher signed 5s markout than default",
        f"3. fills >= {rule.get('min_fill_frac')}x default",
        f"4. inventory TW abs-delta / max abs-delta / max drawdown <= "
        f"{rule.get('max_risk_ratio')}x default",
        f"5. hard-fuse rate <= default + {rule.get('max_fuse_abs_increase')} absolute",
        "",
        "Improving one session but not the other scores `SINGLE_SESSION` "
        "(curve-fit suspect), never PASS.",
        "",
        f"- Arms evaluated: {promote.get('n_arms')}",
        f"- **PASS: {promote.get('n_pass')}** {promote.get('pass_arms') or ''}",
        f"- of which flagged noise-margin (relative margin < "
        f"{rule.get('noise_margin_rel')} on some scope): "
        f"{promote.get('n_pass_noise_suspect', 0)}",
        f"- SINGLE_SESSION (flagged curve-fitting): "
        f"{promote.get('n_single_session')} "
        f"{promote.get('single_session_arms') or ''}",
        "",
    ]
    for det in promote.get("pass_arms_detail") or []:
        L += [
            f"- `{det['arm']}`: min primary relative margin "
            f"{_f(det.get('min_primary_rel_margin'), '{:+.4%}')}"
            + (
                f" -- **noise-margin suspect** on {det.get('noise_scopes')}"
                if det.get("noise_suspect")
                else ""
            ),
        ]
    L += [
        "",
        f"### Decision: **{promote.get('verdict')}**",
        "",
    ]
    if promote.get("verdict") == "PASS":
        L += [
            "A configuration cleared the bar. It is **not** promoted here -- LIVE "
            "and paper config are unchanged. The next step is a paper soak of the "
            "recommended config, compared against this holdout, before any LIVE "
            "change is even proposed.",
        ]
        if promote.get("n_pass_noise_suspect"):
            L += [
                "",
                "Read the margins above before acting: a PASS whose relative "
                "margin on a primary metric is a fraction of a percent is a "
                "rounding artefact of one tape, not an edge.",
            ]
    else:
        L += [
            "No configuration cleared the bar, so the frozen default `fair_tox` "
            "stands. That is the useful result: the champion's own knobs are "
            "either unreachable in the `join_as` L0 path or their response is not "
            "consistent across both sessions, so this holdout provides no "
            "evidence-backed retune. Default is at / near a local optimum on the "
            "reachable knobs.",
        ]

    if refine.get("note"):
        L += ["", f"**Refinement:** {refine['note']}"]
    elif refine.get("axes"):
        L += [
            "",
            f"**Refinement axes:** `{json.dumps(refine.get('axes'), default=str)}` "
            f"({len(refine.get('rows') or [])} arms).",
        ]

    L += ["", "## Robustness caveats", ""]
    for c in payload.get("caveats", []):
        L += [f"- {c}"]

    paths = payload.get("paths", {})
    L += [
        "",
        "## Artifacts",
        "",
        f"- Sweep summary: `{paths.get('summary_json')}`",
        f"- Sensitivity curves: `{paths.get('sensitivity_png')}`",
        f"- Session consistency: `{paths.get('session_png')}`",
        f"- Refinement heatmap: `{paths.get('heatmap_png')}` (when refinement ran)",
        f"- This memo: `{paths.get('memo_md')}`",
        "",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


# --- main -----------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the fair_tox knob sweep on the frozen holdout."""
    import argparse

    import run_carry_target_mm_sim as sim

    ap = argparse.ArgumentParser(description="fair_tox own-knob sweep (research)")
    ap.add_argument("--window-hours", type=float, default=66.0)
    ap.add_argument(
        "--stage",
        choices=("ofat", "refine", "both"),
        default="both",
        help="ofat = one-factor-at-a-time only; both adds a 2-axis refinement",
    )
    ap.add_argument(
        "--knobs",
        type=str,
        default="",
        help="Comma-separated knob subset (default: every knob in KNOBS)",
    )
    ap.add_argument(
        "--max-arms",
        type=int,
        default=0,
        help="Cap sweep arms (0 = no cap); smoke-test aid",
    )
    ap.add_argument("--out-json", type=Path, default=PATH_SWEEP_JSON)
    ap.add_argument("--out-md", type=Path, default=MD_OUT)
    ap.add_argument("--no-md", action="store_true", help="JSON/PNG only")
    args = ap.parse_args(argv)

    print("=== fair_tox knob sweep (LIVE untouched; research-only) ===")
    # Keep PNGs next to the JSON so a redirected smoke run cannot clobber the
    # published artifacts under research/out/fair_tox_param_sweep/.
    art_dir = Path(args.out_json).parent
    png_curves = art_dir / PNG_CURVES.name
    png_session = art_dir / PNG_SESSION.name
    png_heatmap = art_dir / PNG_HEATMAP.name

    knob_names = None
    if args.knobs.strip():
        knob_names = [k.strip() for k in args.knobs.split(",") if k.strip()]
        unknown = [k for k in knob_names if k not in FTS.KNOBS_BY_NAME]
        if unknown:
            print(f"ERROR: unknown knobs {unknown}")
            return 1

    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:  # noqa: BLE001 - fall back to BBO-only tape
        print(f"size books unavailable ({exc}); BBO-only fallback")
        books, trades, dmeta = sim._LS.load_deribit(float(args.window_hours))

    _, _, books_h, trades_h = sim._LS._split_holdout(books, trades, sim.HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])
    print(
        f"holdout books={len(books_h)} trades={len(trades_h)} "
        f"{datetime.fromtimestamp(t0 / 1000, tz=timezone.utc)} -> "
        f"{datetime.fromtimestamp(t1 / 1000, tz=timezone.utc)}"
    )

    bn_ts = bn_mid = None
    bn_df, bn_meta = sim._LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    base_arm = next(a for a in sim.RIDGE_BAKEOFF_ARMS if a.name == "fair_tox")
    windows: list[tuple[str, int, int]] = []

    def run_cfg(arm) -> tuple[dict, dict]:
        met = sim.run_arm(
            arm,
            books_h,
            trades_h,
            [],
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            return_frames=True,
        )
        wins = windows or FTS.session_windows(met["_path_df"])
        if not windows:
            windows.extend(wins)
        sessions = FTS.split_sessions(met, books_h, windows=wins)
        met.pop("_path_df", None)
        met.pop("_fill_df", None)
        return met, sessions

    print("-- base fair_tox (frozen default)")
    base_met, base_sessions = run_cfg(
        FTS.apply_config(base_arm, FTS.default_config())
    )
    session_labels = [w[0] for w in windows]
    print(f"sessions: {windows}")
    base_full = {**thin_metrics(base_met), "sessions": base_sessions}

    configs = [] if args.stage == "refine" else FTS.ofat_configs(knob_names)
    if args.max_arms and args.max_arms > 0:
        configs = configs[: int(args.max_arms)]
    print(f"OFAT arms: {len(configs)}")

    rows: list[dict] = []
    for i, (kname, val, cfg) in enumerate(configs, start=1):
        arm = FTS.apply_config(base_arm, cfg)
        print(f"-- [{i}/{len(configs)}] {arm.name}")
        met, sessions = run_cfg(arm)
        rows.append(
            {
                "arm": arm.name,
                "knob": kname,
                "value": val,
                "config_diff": FTS.diff_from_default(cfg),
                "full": thin_metrics(met),
                "sessions": sessions,
                "promote": FTS.evaluate_promote(
                    met, base_met, sessions, base_sessions
                ),
            }
        )

    sensitivity = FTS.summarize_ofat(
        rows, metric="fee_on_equity_usd", session_labels=session_labels
    )
    sensitivity_mo5 = FTS.summarize_ofat(
        rows, metric="signed_markout_5s_usd", session_labels=session_labels
    )

    refine: dict = {"axes": {}, "rows": [], "note": ""}
    if args.stage in ("refine", "both") and rows:
        axes = select_refine_axes(rows, base_full, session_labels)
        refine["axes"] = {k: list(v) for k, v in axes.items()}
        if not axes:
            refine["note"] = (
                "No live knob improved fee-on equity on the full window and on "
                "every session, so there is nothing to refine toward; the "
                "refinement grid was skipped by design rather than seeded from a "
                "single-session winner."
            )
            print(f"refine: skipped -- {refine['note']}")
        else:
            combos = [c for c in FTS.grid_configs(axes) if FTS.diff_from_default(c)]
            print(f"refine axes={refine['axes']} arms={len(combos)}")
            for i, cfg in enumerate(combos, start=1):
                arm = FTS.apply_config(base_arm, cfg)
                print(f"-- refine [{i}/{len(combos)}] {arm.name}")
                met, sessions = run_cfg(arm)
                refine["rows"].append(
                    {
                        "arm": arm.name,
                        "config_diff": FTS.diff_from_default(cfg),
                        "full": thin_metrics(met),
                        "sessions": sessions,
                        "promote": FTS.evaluate_promote(
                            met, base_met, sessions, base_sessions
                        ),
                    }
                )

    all_rows = rows + list(refine.get("rows") or [])
    passing = [r for r in all_rows if r["promote"]["verdict"] == "PASS"]
    single = [r for r in all_rows if r["promote"]["verdict"] == "SINGLE_SESSION"]
    ranked = sorted(
        all_rows,
        key=lambda r: -float(r["full"].get("fee_on_equity_usd", float("-inf"))),
    )
    muted = [k for k, v in sensitivity.items() if bool(v.get("full", {}).get("flat"))]
    moving = [k for k in sensitivity if k not in muted]
    surprises = [k for k in moving if not FTS.KNOBS_BY_NAME[k].expected_live]
    dead_expected = [k for k in muted if FTS.KNOBS_BY_NAME[k].expected_live]

    payload = {
        "run_ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window_hours": float(args.window_hours),
        "holdout_frac": sim.HOLDOUT_FRAC,
        "stage": args.stage,
        "data_note": (
            f"books={len(books_h)} trades={len(trades_h)} "
            f"{datetime.fromtimestamp(t0 / 1000, tz=timezone.utc)} -> "
            f"{datetime.fromtimestamp(t1 / 1000, tz=timezone.utc)}"
        ),
        "binance": bn_meta,
        "sessions": [{"label": w[0], "t0_ms": w[1], "t1_ms": w[2]} for w in windows],
        "base_arm": "fair_tox",
        "base": base_full,
        "base_params": base_met.get("params", {}),
        "knob_table": [
            {
                "name": k.name,
                "group": k.group,
                "default": k.default,
                "values": list(k.values),
                "env": k.env,
                "arm_field": k.arm_field,
                "expected_live": k.expected_live,
                "note": k.note,
            }
            for k in FTS.KNOBS
            if knob_names is None or k.name in knob_names
        ],
        "ofat": rows,
        "sensitivity_fee_on": sensitivity,
        "sensitivity_mo5": sensitivity_mo5,
        "refine": refine,
        "promote": {
            "rule": FTS.evaluate_promote(
                base_met, base_met, base_sessions, base_sessions
            )["rule"],
            "n_arms": len(all_rows),
            "n_pass": len(passing),
            "n_single_session": len(single),
            "pass_arms": [r["arm"] for r in passing],
            "single_session_arms": [r["arm"] for r in single],
            "verdict": "PASS" if passing else "NO_PROMOTE",
            "pass_arms_detail": [
                {
                    "arm": r["arm"],
                    "config_diff": r.get("config_diff"),
                    "noise_suspect": r["promote"].get("noise_suspect"),
                    "noise_scopes": r["promote"].get("noise_scopes"),
                    "min_primary_rel_margin": r["promote"].get(
                        "min_primary_rel_margin"
                    ),
                }
                for r in passing
            ],
            "n_pass_noise_suspect": sum(
                1 for r in passing if r["promote"].get("noise_suspect")
            ),
        },
        "top_by_fee_on": [
            {
                "arm": r["arm"],
                "fee_on_equity_usd": r["full"].get("fee_on_equity_usd"),
                "signed_markout_5s_usd": r["full"].get("signed_markout_5s_usd"),
                "n_fills": r["full"].get("n_fills"),
                "verdict": r["promote"]["verdict"],
            }
            for r in ranked[:12]
        ],
        "muted_knobs": sorted(muted),
        "moving_knobs": sorted(moving),
        "control_knobs_that_moved": sorted(surprises),
        "expected_live_knobs_that_were_flat": sorted(dead_expected),
        "caveats": [
            "Research-only sweep on one frozen ~33h holdout; not a paper/LIVE "
            "promote.",
            "fair_tox runs join_as with max_layers=1, so L0 is overwritten by the "
            "BBO join: knobs that only move the AS reservation or the base "
            "half-spread cannot change an L0 price and come out exactly flat.",
            "The per-session split is by UTC day; two sessions is a weak "
            "consistency test that can reject robustness but never confirm it.",
            "OFAT cannot see knob interactions outside the 2-axis refinement grid.",
            "Promoting any winner requires a paper soak first; LIVE config is "
            "unchanged by this run.",
        ],
        "paths": {
            "summary_json": str(Path(args.out_json)),
            "sensitivity_png": str(png_curves),
            "session_png": str(png_session),
            "heatmap_png": str(png_heatmap),
            "memo_md": str(Path(args.out_md)),
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")

    plot_sensitivity(sensitivity, rows, base_full, session_labels, png_curves)
    plot_session_consistency(all_rows, base_full, session_labels, png_session)
    plot_refine_heatmap(refine, png_heatmap)
    for p in (png_curves, png_session, png_heatmap):
        if p.is_file():
            print(f"Wrote {p}")

    if not args.no_md:
        write_memo(payload, Path(args.out_md))
        print(f"Wrote {args.out_md}")

    print(
        f"\nbase fee_on={float(base_met.get('fee_on_equity_usd', float('nan'))):.4f} "
        f"mo5={float(base_met.get('signed_markout_5s_usd', float('nan'))):.6g} "
        f"fills={int(base_met.get('n_fills', 0))}"
    )
    print(
        f"PROMOTE {payload['promote']['verdict']} (pass={len(passing)} "
        f"single_session={len(single)} of {len(all_rows)})"
    )
    print(f"muted knobs ({len(muted)}): {sorted(muted)}")
    if surprises:
        print(f"WARNING control knobs that moved: {surprises}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
