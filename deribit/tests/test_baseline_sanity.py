"""Tests for the bakeoff pre-flight gate.

The gate's job is narrow: refuse to let a wave publish arm-vs-reference deltas
when the reference arm itself is not behaving. The cases below are anchored on
the two real incidents it is meant to catch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parents[1] / "research"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

import baseline_sanity as BS  # noqa: E402

# The measured fair_tox metrics from the regressed engine (2026-08-21).
REGRESSED_FAIR_TOX = {
    "arm": "fair_tox",
    "n_fills": 49,
    "fee_on_equity_usd": -0.09352835546283803,
    "fill_ratio": 0.00010315702604609645,
    "n_quote_attempts": 475004,
    "n_noquote_cycles": 445271,
    "noquote_frac": 445271 / 475004,
    "signed_markout_5s_usd": 0.0002461447179285965,
    "reason_counts": {
        "NOQUOTE:mo_alpha_skew": 442050,
        "mo_alpha_skew": 29649,
        "NOQUOTE:position_limits": 3052,
    },
}


def healthy_fair_tox(**over: object) -> dict:
    """A reference arm at its documented numbers."""
    ref = BS.BASELINE_REFERENCES["fair_tox"]
    m = {
        "arm": "fair_tox",
        "n_fills": ref.n_fills,
        "fee_on_equity_usd": ref.fee_on_equity_usd,
        "signed_markout_5s_usd": ref.signed_markout_5s_usd,
        "fill_ratio": 0.0130,
        "n_quote_attempts": 475004,
        "n_noquote_cycles": 60000,
        "noquote_frac": 60000 / 475004,
        "reason_counts": {"mo_alpha_skew": 400000},
    }
    m.update(over)
    return m


class TestHealthyBaseline:
    def test_documented_baseline_passes(self) -> None:
        rep = BS.check_baseline(
            healthy_fair_tox(), window_hours=66.0, holdout_frac=0.5
        )
        assert rep.ok, rep.render()
        assert all(rep.checks.values())

    def test_assert_returns_report_and_does_not_raise(self) -> None:
        rep = BS.assert_baseline_sane(
            healthy_fair_tox(), window_hours=66.0, holdout_frac=0.5
        )
        assert rep.ok

    def test_moderate_pnl_drift_is_tolerated(self) -> None:
        """Unrelated engine work legitimately moves sim PnL a little."""
        rep = BS.check_baseline(healthy_fair_tox(fee_on_equity_usd=2.9))
        assert rep.ok, rep.render()

    def test_moderate_fill_drift_is_tolerated(self) -> None:
        rep = BS.check_baseline(healthy_fair_tox(n_fills=5200, fill_ratio=0.011))
        assert rep.ok, rep.render()


class TestRegressionIsCaught:
    def test_regressed_baseline_fails(self) -> None:
        rep = BS.check_baseline(
            REGRESSED_FAIR_TOX, window_hours=66.0, holdout_frac=0.5
        )
        assert not rep.ok

    def test_regressed_baseline_names_every_independent_symptom(self) -> None:
        rep = BS.check_baseline(REGRESSED_FAIR_TOX)
        assert rep.checks["quoting_not_suppressed"] is False
        assert rep.checks["fills_above_floor"] is False
        assert rep.checks["fills_reproduce"] is False
        assert rep.checks["equity_reproduces"] is False
        assert rep.checks["equity_sign_matches"] is False

    def test_failure_message_surfaces_the_suppression_reason(self) -> None:
        """An operator should learn *why* from the failure, not just that."""
        rep = BS.check_baseline(REGRESSED_FAIR_TOX)
        blob = rep.render()
        assert "mo_alpha_skew" in blob
        assert "93" in blob  # 93.7% of cycles suppressed

    def test_assert_raises_on_regressed_baseline(self) -> None:
        with pytest.raises(BS.BaselineSanityError) as ei:
            BS.assert_baseline_sane(REGRESSED_FAIR_TOX)
        assert "does not reproduce" in str(ei.value)
        assert ei.value.report.ok is False

    def test_override_downgrades_to_warning(self) -> None:
        rep = BS.assert_baseline_sane(REGRESSED_FAIR_TOX, allow_broken=True)
        assert rep.ok is False, "override must not fake a pass"


class TestSuppressionDetection:
    def test_suppression_alone_fails_a_healthy_looking_arm(self) -> None:
        """Catches a muted book even for an arm with no documented reference."""
        m = {
            "arm": "some_new_arm",
            "n_fills": 4000,
            "fee_on_equity_usd": 1.0,
            "fill_ratio": 0.01,
            "n_quote_attempts": 100_000,
            "noquote_frac": 0.95,
        }
        rep = BS.check_baseline(m)
        assert not rep.ok
        assert rep.checks["quoting_not_suppressed"] is False

    def test_unknown_arm_gets_liveness_checks_and_a_warning(self) -> None:
        m = {
            "arm": "unknown_arm",
            "n_fills": 4000,
            "fee_on_equity_usd": 1.0,
            "fill_ratio": 0.01,
            "n_quote_attempts": 100_000,
            "noquote_frac": 0.1,
        }
        rep = BS.check_baseline(m)
        assert rep.ok
        assert any("no documented reference" in w for w in rep.warnings)

    def test_noquote_frac_falls_back_to_reason_counts(self) -> None:
        """Older summaries predate the explicit counter."""
        m = {
            "n_quote_attempts": 1000,
            "reason_counts": {"NOQUOTE:a": 700, "NOQUOTE:b": 100, "fine": 200},
        }
        assert BS.noquote_frac(m) == pytest.approx(0.8)

    def test_noquote_frac_prefers_explicit_counter(self) -> None:
        m = {
            "n_quote_attempts": 1000,
            "n_noquote_cycles": 250,
            "reason_counts": {"NOQUOTE:a": 999},
        }
        assert BS.noquote_frac(m) == pytest.approx(0.25)

    def test_noquote_frac_is_nan_without_quote_attempts(self) -> None:
        import math

        assert math.isnan(BS.noquote_frac({"reason_counts": {"NOQUOTE:a": 1}}))


class TestWindowGuard:
    def test_wrong_window_invalidates_the_documented_reference(self) -> None:
        rep = BS.check_baseline(healthy_fair_tox(), window_hours=24.0)
        assert not rep.ok
        assert any("window_hours" in f for f in rep.failures)

    def test_wrong_holdout_frac_invalidates_the_reference(self) -> None:
        rep = BS.check_baseline(healthy_fair_tox(), holdout_frac=0.3)
        assert not rep.ok
        assert any("holdout_frac" in f for f in rep.failures)


class TestSignFlip:
    def test_sign_flip_fails_even_within_absolute_tolerance(self) -> None:
        """A near-zero-but-negative reference is not a small drift."""
        tol = BS.SanityTolerance(equity_abs_tol=100.0, equity_rel_tol=100.0)
        rep = BS.check_baseline(healthy_fair_tox(fee_on_equity_usd=-0.05), tol=tol)
        assert not rep.ok
        assert rep.checks["equity_sign_matches"] is False

    def test_sign_check_can_be_disabled(self) -> None:
        tol = BS.SanityTolerance(
            equity_abs_tol=100.0,
            equity_rel_tol=100.0,
            require_equity_sign_match=False,
        )
        rep = BS.check_baseline(healthy_fair_tox(fee_on_equity_usd=-0.05), tol=tol)
        assert rep.ok, rep.render()


class TestMissingData:
    def test_missing_metrics_fail_closed(self) -> None:
        """An absent metric must not be treated as a pass."""
        rep = BS.check_baseline({"arm": "fair_tox"})
        assert not rep.ok

    def test_report_is_json_serialisable(self) -> None:
        import json

        rep = BS.check_baseline(REGRESSED_FAIR_TOX)
        json.dumps(rep.as_dict())


class TestDegeneracyDetector:
    def test_identical_arms_are_flagged(self) -> None:
        """The 'ridge == twin' reading that wasted an earlier wave."""
        rows = [
            {"arm": "fair_tox", "fee_on_equity_usd": 1.0, "n_fills": 100},
            {"arm": "ridge_fair_tox", "fee_on_equity_usd": 1.0, "n_fills": 100},
            {"arm": "other", "fee_on_equity_usd": 2.0, "n_fills": 200},
        ]
        rep = BS.check_arms_not_degenerate(rows)
        assert rep.checks["arms_are_distinguishable"] is False
        assert any("fair_tox" in w and "ridge_fair_tox" in w for w in rep.warnings)

    def test_distinct_arms_are_not_flagged(self) -> None:
        rows = [
            {"arm": "a", "fee_on_equity_usd": 1.0, "n_fills": 100},
            {"arm": "b", "fee_on_equity_usd": 1.5, "n_fills": 120},
        ]
        rep = BS.check_arms_not_degenerate(rows)
        assert rep.checks["arms_are_distinguishable"] is True
        assert not rep.warnings

    def test_degeneracy_is_advisory_not_fatal(self) -> None:
        """A genuinely mute channel is allowed to tie; it just must be noticed."""
        rows = [
            {"arm": "a", "fee_on_equity_usd": 1.0, "n_fills": 100},
            {"arm": "b", "fee_on_equity_usd": 1.0, "n_fills": 100},
        ]
        assert BS.check_arms_not_degenerate(rows).ok is True

    def test_single_arm_wave_is_trivially_fine(self) -> None:
        rep = BS.check_arms_not_degenerate([{"arm": "a"}])
        assert rep.ok


class TestReferenceProvenance:
    def test_references_match_the_surviving_memo_values(self) -> None:
        """Guards against silently 're-baselining' onto regressed numbers."""
        ft = BS.BASELINE_REFERENCES["fair_tox"]
        assert (ft.fee_on_equity_usd, ft.n_fills) == (2.2685, 6174)
        assert ft.signed_markout_5s_usd == 0.00124212
        mr = BS.BASELINE_REFERENCES["mid_raw"]
        assert (mr.fee_on_equity_usd, mr.n_fills) == (1.3874, 6516)

    def test_every_reference_cites_a_source(self) -> None:
        for name, ref in BS.BASELINE_REFERENCES.items():
            assert ref.source, f"{name} has no provenance"
