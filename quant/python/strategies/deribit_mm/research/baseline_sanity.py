"""Pre-flight sanity gate for sim bakeoffs.

Why this exists
---------------
Two separate research waves reached confident-looking conclusions off a broken
sim baseline:

* The ridge fair-mid wave reported ridge arms as "byte-identical to their
  non-ridge twins". They were identical, but the interesting part (are the
  quotes moving?) was masked because the arms were barely quoting at all.
* The join-compatible consumer wave benchmarked against a `fair_tox` reference
  that had silently collapsed from ~6174 fills to 49 over the same 33h tape,
  after uncommitted inventory reduce-only work in the shared strategy engine
  started blanking both sides whenever a dust-sized reduce-only clip could not
  be sized. Every arm read as muted.

In both cases the *arms* were fine and the *baseline* was broken. Nothing in the
pipeline noticed, because every check was relative: arm-vs-reference deltas stay
internally consistent even when the reference is rubble.

This module makes the baseline itself falsifiable. A bakeoff calls
:func:`assert_baseline_sane` on its reference arm before spending time on
candidates, and refuses to publish numbers that cannot be trusted.

Two independent classes of check
--------------------------------
1. **Reproduction** -- the reference arm must land near its documented numbers
   (fills, fee-on equity, and the sign of fee-on equity). Catches "the baseline
   moved" whatever the cause.
2. **Liveness** -- the arm must actually be quoting: bounded fraction of
   no-quote cycles and a floor on fills. Catches wholesale quote suppression
   even for an arm that has no documented reference to compare against.

Provenance note
---------------
The reference numbers below are transcribed from the verdict table in
``research/RIDGE_SIGNAL_BAKEOFF.md``, which is the surviving record of the
pre-regression run: ``research/out/ridge_signal_bakeoff/strategy_bakeoff_summary.json``
was later overwritten by a regressed two-arm subset and must not be used as a
baseline source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

# Holdout the references were measured on. A sanity check against numbers from a
# different window/tape is meaningless, so the gate refuses to run unless the
# caller is on this configuration.
REFERENCE_WINDOW_HOURS = 66.0
REFERENCE_HOLDOUT_FRAC = 0.5
REFERENCE_TAPE_NOTE = (
    "books=673403 trades=53603 "
    "2026-08-10 00:00:22.400000+00:00 -> 2026-08-11 09:00:20.200000+00:00"
)


@dataclass(frozen=True)
class BaselineRef:
    """Documented metrics for a reference arm on the frozen holdout."""

    arm: str
    fee_on_equity_usd: float
    n_fills: int
    signed_markout_5s_usd: float | None = None
    inventory_tw_abs: float | None = None
    max_abs_net_delta: float | None = None
    max_drawdown_usd: float | None = None
    source: str = ""


# Pre-regression run, 2026-08-21 (RIDGE_SIGNAL_BAKEOFF.md verdict table).
_SRC = "RIDGE_SIGNAL_BAKEOFF.md verdict table (pre-regression run)"
BASELINE_REFERENCES: dict[str, BaselineRef] = {
    "fair_tox": BaselineRef(
        arm="fair_tox",
        fee_on_equity_usd=2.2685,
        n_fills=6174,
        signed_markout_5s_usd=0.00124212,
        inventory_tw_abs=0.005292,
        max_abs_net_delta=0.006287,
        max_drawdown_usd=3.4609,
        source=_SRC,
    ),
    "mid_raw": BaselineRef(
        arm="mid_raw",
        fee_on_equity_usd=1.3874,
        n_fills=6516,
        signed_markout_5s_usd=0.00121341,
        inventory_tw_abs=0.00531375,
        max_abs_net_delta=0.00625776,
        max_drawdown_usd=3.5939,
        source="RIDGE_VISIBILITY.md (`mid_raw_join`, pre-regression run)",
    ),
}


@dataclass(frozen=True)
class SanityTolerance:
    """How far the baseline may drift before a bakeoff is refused.

    Deliberately loose on magnitude and strict on structure. Sim PnL legitimately
    wobbles with unrelated engine work, but a reference arm that loses 99% of its
    fills or flips the sign of its equity is not a wobble.
    """

    # Fills are the liveness proxy: a 6174 -> 49 collapse is the signature.
    fills_rel_tol: float = 0.25
    # Equity is noisier; allow a wide band but still catch order-of-magnitude moves.
    equity_rel_tol: float = 0.60
    equity_abs_tol: float = 0.50
    # A reference that flips sign is not the same strategy any more.
    require_equity_sign_match: bool = True
    # Liveness floors, applicable even without a documented reference.
    max_noquote_frac: float = 0.60
    min_fills: int = 500
    min_fill_ratio: float = 0.002


@dataclass
class SanityReport:
    ok: bool = True
    arm: str = ""
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    observed: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "arm": self.arm,
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "observed": dict(self.observed),
            "expected": dict(self.expected),
            "checks": dict(self.checks),
        }

    def render(self) -> str:
        head = "PASS" if self.ok else "FAIL"
        lines = [f"[baseline sanity] {head}: arm={self.arm or '?'}"]
        for k, v in sorted(self.observed.items()):
            exp = self.expected.get(k)
            suffix = f" (expected {exp})" if exp is not None else ""
            lines.append(f"    {k} = {v}{suffix}")
        for w in self.warnings:
            lines.append(f"    WARN  {w}")
        for f_ in self.failures:
            lines.append(f"    FAIL  {f_}")
        return "\n".join(lines)


class BaselineSanityError(RuntimeError):
    """Raised when a bakeoff's reference arm cannot be trusted."""

    def __init__(self, report: SanityReport):
        self.report = report
        super().__init__(report.render())


def _f(d: dict, key: str) -> float:
    try:
        v = float(d.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")
    return v


def _rel_ok(obs: float, exp: float, rel_tol: float, abs_tol: float = 0.0) -> bool:
    if not (math.isfinite(obs) and math.isfinite(exp)):
        return False
    return abs(obs - exp) <= max(abs_tol, rel_tol * abs(exp))


def noquote_frac(metrics: dict) -> float:
    """Fraction of quote cycles the engine refused.

    Prefers the explicit counter; falls back to summing ``NOQUOTE:`` reason keys
    for summaries written before that counter existed.
    """
    frac = _f(metrics, "noquote_frac")
    if math.isfinite(frac):
        return frac
    n_quote = _f(metrics, "n_quote_attempts")
    if not (math.isfinite(n_quote) and n_quote > 0):
        return float("nan")
    n_no = _f(metrics, "n_noquote_cycles")
    if not math.isfinite(n_no):
        reasons = metrics.get("reason_counts") or {}
        if not isinstance(reasons, dict):
            return float("nan")
        n_no = float(
            sum(int(v) for k, v in reasons.items() if str(k).startswith("NOQUOTE:"))
        )
    return n_no / n_quote


def check_baseline(
    metrics: dict,
    *,
    arm: str | None = None,
    ref: BaselineRef | None = None,
    tol: SanityTolerance | None = None,
    window_hours: float | None = None,
    holdout_frac: float | None = None,
) -> SanityReport:
    """Evaluate reproduction + liveness for one reference arm.

    ``ref=None`` looks the arm up in :data:`BASELINE_REFERENCES`; an arm with no
    documented reference still gets the liveness checks.
    """
    tol = tol or SanityTolerance()
    name = str(arm or metrics.get("arm") or "")
    if ref is None:
        ref = BASELINE_REFERENCES.get(name)
    rep = SanityReport(arm=name)

    # Comparing against references measured on a different tape is meaningless.
    if window_hours is not None and not _rel_ok(
        float(window_hours), REFERENCE_WINDOW_HOURS, 1e-9
    ):
        rep.failures.append(
            f"window_hours={window_hours} != reference {REFERENCE_WINDOW_HOURS}; "
            "documented baselines do not apply"
        )
    if holdout_frac is not None and not _rel_ok(
        float(holdout_frac), REFERENCE_HOLDOUT_FRAC, 1e-9
    ):
        rep.failures.append(
            f"holdout_frac={holdout_frac} != reference {REFERENCE_HOLDOUT_FRAC}; "
            "documented baselines do not apply"
        )

    fills = _f(metrics, "n_fills")
    equity = _f(metrics, "fee_on_equity_usd")
    fill_ratio = _f(metrics, "fill_ratio")
    nq = noquote_frac(metrics)

    rep.observed = {
        "n_fills": None if math.isnan(fills) else int(fills),
        "fee_on_equity_usd": equity,
        "fill_ratio": fill_ratio,
        "noquote_frac": nq,
        "n_quote_attempts": _f(metrics, "n_quote_attempts"),
    }

    # --- Liveness (no documented reference required) ---
    if math.isfinite(nq) and nq > tol.max_noquote_frac:
        rep.checks["quoting_not_suppressed"] = False
        rep.failures.append(
            f"quote suppression {nq:.1%} of cycles > {tol.max_noquote_frac:.0%} "
            "limit; the book is barely quoting, so arm deltas are noise. "
            f"top reasons: {_top_reasons(metrics)}"
        )
    else:
        rep.checks["quoting_not_suppressed"] = True

    if math.isfinite(fills) and fills < tol.min_fills:
        rep.checks["fills_above_floor"] = False
        rep.failures.append(
            f"n_fills={int(fills)} < floor {tol.min_fills}; too few fills for "
            "markout or equity comparisons to mean anything"
        )
    else:
        rep.checks["fills_above_floor"] = True

    if math.isfinite(fill_ratio) and fill_ratio < tol.min_fill_ratio:
        rep.checks["fill_ratio_above_floor"] = False
        rep.failures.append(
            f"fill_ratio={fill_ratio:.6f} < floor {tol.min_fill_ratio}"
        )
    else:
        rep.checks["fill_ratio_above_floor"] = True

    # --- Reproduction (needs a documented reference) ---
    if ref is None:
        rep.warnings.append(
            f"no documented reference for arm {name!r}; liveness checks only"
        )
    else:
        rep.expected = {
            "n_fills": int(ref.n_fills),
            "fee_on_equity_usd": ref.fee_on_equity_usd,
            "source": ref.source,
        }
        ok_fills = _rel_ok(fills, float(ref.n_fills), tol.fills_rel_tol)
        rep.checks["fills_reproduce"] = ok_fills
        if not ok_fills:
            rep.failures.append(
                f"n_fills={_fmt(fills)} vs documented {ref.n_fills} "
                f"(tol {tol.fills_rel_tol:.0%}) -- baseline does not reproduce"
            )

        ok_eq = _rel_ok(
            equity, ref.fee_on_equity_usd, tol.equity_rel_tol, tol.equity_abs_tol
        )
        rep.checks["equity_reproduces"] = ok_eq
        if not ok_eq:
            rep.failures.append(
                f"fee_on_equity_usd={_fmt(equity)} vs documented "
                f"{ref.fee_on_equity_usd} (tol {tol.equity_rel_tol:.0%} / "
                f"{tol.equity_abs_tol} abs) -- baseline does not reproduce"
            )

        if tol.require_equity_sign_match:
            same_sign = (
                math.isfinite(equity)
                and equity * ref.fee_on_equity_usd > 0.0
            )
            rep.checks["equity_sign_matches"] = bool(same_sign)
            if not same_sign:
                rep.failures.append(
                    f"fee_on_equity_usd sign flipped: {_fmt(equity)} vs documented "
                    f"{ref.fee_on_equity_usd}"
                )

    rep.ok = not rep.failures
    return rep


def _fmt(x: float) -> str:
    return "nan" if not math.isfinite(x) else f"{x:.4f}"


def _top_reasons(metrics: dict, n: int = 3) -> str:
    reasons = metrics.get("reason_counts") or {}
    if not isinstance(reasons, dict) or not reasons:
        return "unavailable"
    top = sorted(reasons.items(), key=lambda kv: -int(kv[1]))[:n]
    return ", ".join(f"{k}={v}" for k, v in top)


def assert_baseline_sane(
    metrics: dict,
    *,
    arm: str | None = None,
    ref: BaselineRef | None = None,
    tol: SanityTolerance | None = None,
    window_hours: float | None = None,
    holdout_frac: float | None = None,
    allow_broken: bool = False,
) -> SanityReport:
    """Raise :class:`BaselineSanityError` unless the reference arm is trustworthy.

    ``allow_broken=True`` downgrades the failure to a printed warning, for
    deliberate diagnostic runs against a known-bad engine. It must never be set
    for a run whose numbers will be published.
    """
    rep = check_baseline(
        metrics,
        arm=arm,
        ref=ref,
        tol=tol,
        window_hours=window_hours,
        holdout_frac=holdout_frac,
    )
    if rep.ok:
        print(rep.render())
        return rep
    if allow_broken:
        print(rep.render())
        print(
            "[baseline sanity] OVERRIDDEN (--allow-broken-baseline): results from "
            "this run are diagnostic only and must not be reported as a verdict."
        )
        return rep
    raise BaselineSanityError(rep)


def check_arms_not_degenerate(
    results: Iterable[dict], *, tol: SanityTolerance | None = None
) -> SanityReport:
    """Flag a wave where distinct configurations produced identical numbers.

    The earlier "ridge == twin" readings were technically true and analytically
    worthless: unrelated arms collapsing onto identical equity is a symptom of a
    muted book, not evidence about a signal.
    """
    tol = tol or SanityTolerance()
    rep = SanityReport(arm="<wave>")
    rows = [r for r in results if isinstance(r, dict)]
    rep.observed["n_arms"] = len(rows)
    if len(rows) < 2:
        return rep

    buckets: dict[tuple, list[str]] = {}
    for r in rows:
        key = (
            round(_f(r, "fee_on_equity_usd"), 10),
            int(_f(r, "n_fills")) if math.isfinite(_f(r, "n_fills")) else -1,
        )
        buckets.setdefault(key, []).append(str(r.get("arm")))

    collisions = {k: v for k, v in buckets.items() if len(v) > 1}
    rep.observed["identical_groups"] = [sorted(v) for v in collisions.values()]
    rep.checks["arms_are_distinguishable"] = not collisions
    if collisions:
        groups = "; ".join(", ".join(sorted(v)) for v in collisions.values())
        rep.warnings.append(
            f"arms with byte-identical fee-on equity and fills: {groups}. "
            "Verify each arm is actually changing outbound quotes before "
            "drawing any conclusion from the tie."
        )
    rep.ok = True  # advisory: ties can be legitimate (e.g. a truly mute channel)
    return rep
