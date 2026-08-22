"""Unit tests for multi_strat_risk_alloc (Phase A)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from multi_strat_risk_alloc import (  # noqa: E402
    DEFAULT_W_MAX,
    align_equity_1m,
    clip_scale_from_weight,
    equity_delta_returns,
    erc_weights,
    evaluate_budget_promote,
    incremental_dedupe,
    load_equity_curves,
    map_erc_weights_to_budget,
    pivot_equity,
    project_capped_simplex,
    run_allocator,
    tilt_scale_from_weight,
    write_outputs,
)

FIXTURE = REPO / "research" / "fixtures" / "arm_equity_curves_fixture.parquet"
MINUTE_MS = 60_000


def _make_curves(
    arms_rets: dict[str, np.ndarray],
    *,
    t0: int = 1_700_000_000_000,
) -> pd.DataFrame:
    rows = []
    for arm, rets in arms_rets.items():
        eq = np.cumsum(np.asarray(rets, dtype=float))
        for i, e in enumerate(eq):
            rows.append({"arm": arm, "ts_ms": t0 + i * MINUTE_MS, "equity_usd": float(e)})
    return pd.DataFrame(rows)


def test_incremental_dedupe_drops_equity_twin() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(scale=0.1, size=80)
    twin = base.copy()
    other = rng.normal(scale=0.3, size=80) + 0.01
    df = _make_curves({"mid_raw": base, "fixed_cartea": twin, "fair_tox": other})
    wide = pivot_equity(df)
    aligned = align_equity_1m(wide)
    rets = equity_delta_returns(aligned)
    kept, dropped = incremental_dedupe(
        aligned,
        rets,
        prefer_order=["mid_raw", "fair_tox", "fixed_cartea"],
    )
    assert "mid_raw" in kept
    assert "fair_tox" in kept
    assert "fixed_cartea" not in kept
    assert any(d["arm"] == "fixed_cartea" and d["reason"] == "equity_twin" for d in dropped)


def test_incremental_dedupe_drops_high_corr() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(scale=0.2, size=120)
    # Near-identical returns (corr ~1) but not exact equity twin (scaled + drift).
    b = a * 1.000001 + 1e-6
    c = rng.normal(scale=0.5, size=120)
    df = _make_curves({"fair_tox": a, "ridge_fair_tox": b, "mid_raw": c})
    wide = pivot_equity(df)
    aligned = align_equity_1m(wide)
    rets = equity_delta_returns(aligned)
    kept, dropped = incremental_dedupe(
        aligned,
        rets,
        prefer_order=["mid_raw", "fair_tox", "ridge_fair_tox"],
    )
    assert "fair_tox" in kept
    assert "ridge_fair_tox" not in kept
    assert any(d["arm"] == "ridge_fair_tox" and d["reason"] == "return_corr" for d in dropped)


def test_erc_simplex_constraints() -> None:
    rng = np.random.default_rng(2)
    A = rng.normal(size=(4, 4))
    cov = A @ A.T + 0.05 * np.eye(4)
    w = erc_weights(cov, w_max=DEFAULT_W_MAX)
    assert w.shape == (4,)
    assert abs(float(w.sum()) - 1.0) < 1e-8
    assert float(w.min()) >= -1e-12
    assert float(w.max()) <= DEFAULT_W_MAX + 1e-10


def test_erc_respects_tight_w_max() -> None:
    # Highly unequal vols → uncapped ERC would overload the quiet sleeve.
    cov = np.diag([1.0, 0.01, 0.01, 0.01]).astype(float)
    w = erc_weights(cov, w_max=0.40)
    assert abs(float(w.sum()) - 1.0) < 1e-8
    assert float(w.max()) <= 0.40 + 1e-10
    assert float(w.min()) >= -1e-12


def test_project_capped_simplex_basic() -> None:
    w = project_capped_simplex(np.array([10.0, -1.0, 0.5]), w_max=0.6)
    assert abs(float(w.sum()) - 1.0) < 1e-8
    assert float(w.max()) <= 0.6 + 1e-10
    assert float(w.min()) >= -1e-12


def test_tilt_scale_monotonicity() -> None:
    """Weight→tilt scale must be non-decreasing in w_sleeve for fixed w_ref."""
    w_ref = 0.25
    ws = (0.0, 0.05, 0.1, 0.25, 0.4, 0.5)
    scales = [tilt_scale_from_weight(w, w_ref, tilt_frac_base=0.15) for w in ws]
    assert scales == sorted(scales)
    assert scales[0] == pytest.approx(0.0)
    assert scales[3] == pytest.approx(0.15)
    assert clip_scale_from_weight(0.5, 0.25) == pytest.approx(2.0)
    assert tilt_scale_from_weight(0.1, 0.0) == 0.0
    clips = [clip_scale_from_weight(w, w_ref) for w in ws]
    assert clips == sorted(clips)


def test_map_erc_weights_to_budget_composed() -> None:
    weights = {
        "mid_raw": 0.1,
        "fair_tox": 0.4,
        "ridge_carry_fade_control": 0.2,
        "carry_on_fair_tox": 0.3,
    }
    bud = map_erc_weights_to_budget(weights, tilt_frac_base=0.15)
    c = bud["composed"]
    assert c["mid_policy"] == "fair_tox"
    assert c["hard_caps_unchanged"] is True
    assert c["clip_scale"] == pytest.approx(1.0)
    # net tilt = 0.15*(0.3-0.2)/0.4 = 0.0375, sign +1
    assert c["tilt_frac_eff"] == pytest.approx(0.0375)
    assert c["carry_sign"] == pytest.approx(1.0)
    # Monotonic per-sleeve tilt vs weight
    sleeves = bud["per_sleeve"]
    assert sleeves["carry_on_fair_tox"]["tilt_frac_eff"] > sleeves["ridge_carry_fade_control"]["tilt_frac_eff"]


def test_evaluate_budget_promote_fail_and_pass() -> None:
    fair = {
        "fee_on_equity_usd": 1.0,
        "signed_markout_5s_usd": 0.01,
        "inventory_tw_abs": 0.005,
        "max_abs_net_delta": 0.01,
    }
    worse = {
        "fee_on_equity_usd": 0.5,
        "signed_markout_5s_usd": 0.005,
        "inventory_tw_abs": 0.004,
        "max_abs_net_delta": 0.009,
    }
    fail = evaluate_budget_promote(worse, fair, equal_weight_synth_equity=0.2)
    assert fail["verdict"] == "FAIL"
    assert fail["diagnostic_only"] is True

    better = {
        "fee_on_equity_usd": 1.5,
        "signed_markout_5s_usd": 0.02,
        "inventory_tw_abs": 0.005,
        "max_abs_net_delta": 0.01,
    }
    ok = evaluate_budget_promote(better, fair, equal_weight_synth_equity=0.2)
    assert ok["verdict"] == "PASS"
    assert ok["checks"]["equity_beats_equal_weight_synth"] is True


def test_fixture_pipeline_and_cli_outputs(tmp_path: Path) -> None:
    assert FIXTURE.is_file(), f"missing fixture {FIXTURE}"
    df = load_equity_curves(FIXTURE)
    assert set(df.columns) >= {"arm", "ts_ms", "equity_usd"}
    result = run_allocator(df)
    assert result.kept_arms
    assert abs(sum(result.weights.values()) - 1.0) < 1e-8
    assert max(result.weights.values()) <= DEFAULT_W_MAX + 1e-10
    assert min(result.weights.values()) >= -1e-12
    # Twin / near-dupe should be dropped from fixture.
    assert "ridge_all" not in result.kept_arms
    written = write_outputs(result, tmp_path)
    assert written["json"].is_file()
    assert written["md"].is_file()
    assert "ERC weights" in written["md"].read_text(encoding="utf-8")
