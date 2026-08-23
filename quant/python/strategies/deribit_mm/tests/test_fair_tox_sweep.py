"""Unit tests for the fair_tox knob sweep (Track F).

Covers the sweep config plumbing (knob specs -> Arm -> env), per-session
conventional accounting, the strict promote bar, and the response-curve
flatness diagnostics. No ClickHouse / no sim run.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
for _p in (str(QUANT), str(REPO / "research")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fair_tox_sweep as FTS  # noqa: E402

DAY_MS = 86_400_000
T0 = 1_754_784_000_000  # 2025-08-10 00:00:00 UTC


# --- knob table -----------------------------------------------------------


def test_knob_spec_requires_exactly_one_target():
    with pytest.raises(ValueError):
        FTS.KnobSpec("bad", "g", 1.0, (1.0, 2.0))
    with pytest.raises(ValueError):
        FTS.KnobSpec(
            "bad", "g", 1.0, (1.0,), env="DERIBIT_MM_X", arm_field="clip_scale"
        )


def test_knob_table_is_self_consistent():
    assert FTS.KNOBS, "knob table must not be empty"
    names = [k.name for k in FTS.KNOBS]
    assert len(names) == len(set(names)), "duplicate knob names"
    for k in FTS.KNOBS:
        assert k.default in k.values or any(
            FTS.same_value(v, k.default) for v in k.values
        ), f"{k.name}: default {k.default} missing from swept values"
        if k.env is not None:
            assert k.env.startswith("DERIBIT_MM_")
    # Controls exist so a wrong code reading is falsifiable.
    assert any(not k.expected_live for k in FTS.KNOBS)
    assert any(k.expected_live for k in FTS.KNOBS)


def test_off_default_drops_the_frozen_value():
    spec = FTS.knob("tox_widen_score")
    off = spec.off_default()
    assert len(off) == len(spec.values) - 1
    assert not any(FTS.same_value(v, spec.default) for v in off)


def test_unknown_knob_raises():
    with pytest.raises(KeyError):
        FTS.knob("no_such_knob")


def test_default_config_matches_specs():
    cfg = FTS.default_config()
    assert set(cfg) == {k.name for k in FTS.KNOBS}
    assert FTS.diff_from_default(cfg) == {}
    assert FTS.arm_name(cfg) == "fair_tox"


def test_same_value_handles_str_and_numeric():
    assert FTS.same_value(1, 1.0)
    assert FTS.same_value("ar", "ar")
    assert not FTS.same_value("ar", "legacy")
    assert not FTS.same_value(0.4, 0.5)


def test_fmt_value_is_compact():
    assert FTS.fmt_value(1.0) == "1"
    assert FTS.fmt_value(0.35) == "0.35"
    assert FTS.fmt_value("legacy") == "legacy"


# --- Arm construction -----------------------------------------------------


@pytest.fixture(scope="module")
def sim():
    import run_carry_target_mm_sim as _sim

    return _sim


@pytest.fixture
def base_arm(sim):
    return next(a for a in sim.RIDGE_BAKEOFF_ARMS if a.name == "fair_tox")


def test_base_arm_has_sweep_fields(base_arm):
    for field in (
        "max_layers",
        "layer_step_bps",
        "size_growth",
        "pct_qty_base_bps",
        "mkt_impact_bps",
        "hard_scale",
        "env_overrides",
    ):
        assert hasattr(base_arm, field), f"Arm missing sweep field {field}"
    assert base_arm.env_overrides is None
    assert base_arm.hard_scale == 1.0


def test_apply_config_default_leaves_arm_clean(base_arm):
    arm = FTS.apply_config(base_arm, FTS.default_config())
    assert arm.name == "fair_tox"
    assert arm.env_overrides is None
    assert arm.max_layers is None
    assert arm.gamma == base_arm.gamma
    # Strategy flags must survive: this is still the champion arm.
    assert arm.fair_mid and arm.toxicity and arm.cont_phi and arm.xs_delta
    assert arm.quote_model == "join_as"
    assert arm.carry is False


def test_apply_config_env_knob_writes_env_override(base_arm):
    cfg = dict(FTS.default_config(), tox_widen_score=0.6)
    arm = FTS.apply_config(base_arm, cfg)
    assert arm.env_overrides == {"DERIBIT_MM_TOXICITY_WIDEN_SCORE": "0.6"}
    assert arm.name == "fair_tox[tox_widen_score=0.6]"


def test_apply_config_arm_field_knob_writes_field(base_arm):
    cfg = dict(FTS.default_config(), max_layers=3, as_gamma=1.0)
    arm = FTS.apply_config(base_arm, cfg)
    assert arm.max_layers == 3
    assert isinstance(arm.max_layers, int)
    assert arm.gamma == pytest.approx(1.0)
    assert arm.env_overrides is None
    assert "as_gamma=1" in arm.name and "max_layers=3" in arm.name


def test_apply_config_is_pure(base_arm):
    before = (base_arm.env_overrides, base_arm.max_layers, base_arm.gamma)
    FTS.apply_config(base_arm, dict(FTS.default_config(), max_layers=2, as_gamma=5.0))
    assert (base_arm.env_overrides, base_arm.max_layers, base_arm.gamma) == before


def test_ofat_configs_change_exactly_one_knob():
    configs = FTS.ofat_configs()
    expected = sum(len(k.off_default()) for k in FTS.KNOBS)
    assert len(configs) == expected
    for kname, val, cfg in configs:
        diff = FTS.diff_from_default(cfg)
        assert list(diff) == [kname], f"{kname} config perturbed {list(diff)}"
        assert FTS.same_value(diff[kname], val)


def test_ofat_configs_subset():
    configs = FTS.ofat_configs(["tox_gate_abs"])
    assert {c[0] for c in configs} == {"tox_gate_abs"}


def test_grid_configs_is_full_factorial_and_deduped():
    axes = {"tox_widen_score": [0.3, 0.4, 0.5], "tox_gate_abs": [0.25, 0.35]}
    combos = FTS.grid_configs(axes)
    assert len(combos) == 6
    seen = {
        (c["tox_widen_score"], c["tox_gate_abs"]) for c in combos
    }
    assert len(seen) == 6
    # Untouched knobs keep their frozen defaults.
    for c in combos:
        assert c["tox_window_s"] == FTS.knob("tox_window_s").default


def test_grid_configs_rejects_unknown_axis():
    with pytest.raises(KeyError):
        FTS.grid_configs({"nope": [1, 2]})


# --- env plumbing (the part that actually decides the sweep is valid) ------


@pytest.fixture
def clean_env():
    """Snapshot / restore ``os.environ`` around tests that call ``_set_arm_env``.

    ``_set_arm_env`` writes ``DERIBIT_MM_*`` process-wide; without this the
    strategy flags (notably ``DERIBIT_MM_FAIR_MID=1``) leak into unrelated
    engine tests in the same session.
    """
    snapshot = dict(os.environ)
    for key in [k for k in os.environ if k.startswith("DERIBIT_MM_")]:
        del os.environ[key]
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def test_set_arm_env_applies_toxicity_override(sim, base_arm, clean_env):
    from deribit_mm.strategy.toxicity import ToxicityConfig

    arm = FTS.apply_config(
        base_arm, dict(FTS.default_config(), tox_widen_score=0.62, tox_gate_abs=0.11)
    )
    sim._set_arm_env(arm)
    cfg = ToxicityConfig.from_env()
    assert cfg.enabled is True
    assert cfg.widen_score == pytest.approx(0.62)
    assert cfg.gate_abs == pytest.approx(0.11)
    # Untouched toxicity knobs stay at library defaults.
    assert cfg.window_s == pytest.approx(3.0)


def test_set_arm_env_applies_fair_mid_override(sim, base_arm, clean_env):
    from deribit_mm.strategy.fair_mid import FairMidConfig

    arm = FTS.apply_config(base_arm, dict(FTS.default_config(), fair_bn_alpha=0.0))
    sim._set_arm_env(arm)
    cfg = FairMidConfig.from_env()
    assert cfg.bn_alpha == pytest.approx(0.0)
    # eta stays at the frozen sim default written by _set_arm_env.
    assert cfg.eta_bps == pytest.approx(sim.ETA_BPS)


def test_set_arm_env_does_not_leak_between_arms(sim, base_arm, clean_env):
    """OFAT isolation: a knob set on arm N must be gone on arm N+1."""
    from deribit_mm.strategy.toxicity import ToxicityConfig

    tuned = FTS.apply_config(
        base_arm, dict(FTS.default_config(), tox_widen_score=0.9)
    )
    sim._set_arm_env(tuned)
    assert ToxicityConfig.from_env().widen_score == pytest.approx(0.9)

    plain = FTS.apply_config(base_arm, FTS.default_config())
    sim._set_arm_env(plain)
    assert ToxicityConfig.from_env().widen_score == pytest.approx(
        FTS.knob("tox_widen_score").default
    )


def test_sweep_env_keys_cover_every_env_knob(sim):
    """Every env-driven knob must be in SWEEP_ENV_KEYS or it can leak."""
    env_knobs = {k.env for k in FTS.KNOBS if k.env}
    managed = set(sim.SWEEP_ENV_KEYS)
    # Keys _set_arm_env always writes explicitly are safe without a reset.
    always_written = {
        "DERIBIT_MM_FAIR_MID_BN_ALPHA",
        "DERIBIT_MM_FAIR_MID_ETA_BPS",
        "DERIBIT_MM_FAIR_MID_INV_GAMMA",
    }
    missing = env_knobs - managed - always_written
    assert not missing, f"env knobs can leak across arms: {sorted(missing)}"


# --- per-session accounting ----------------------------------------------


def _path(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _synthetic_path() -> pd.DataFrame:
    """Two UTC sessions, 3 samples each, with cumulative counters."""
    return _path(
        [
            # 2025-08-10
            {
                "ts_ms": T0,
                "equity_usd": 0.0,
                "cash_usd": 0.0,
                "fees_paid_usd": 0.0,
                "portfolio_net_delta": 0.0,
                "n_fills": 0,
                "n_quote_attempts": 0,
                "n_hard_fuse": 0,
            },
            {
                "ts_ms": T0 + 1000,
                "equity_usd": 1.0,
                "cash_usd": 0.5,
                "fees_paid_usd": 0.1,
                "portfolio_net_delta": 0.002,
                "n_fills": 5,
                "n_quote_attempts": 50,
                "n_hard_fuse": 1,
            },
            {
                "ts_ms": T0 + 2000,
                "equity_usd": 2.0,
                "cash_usd": 1.5,
                "fees_paid_usd": 0.2,
                "portfolio_net_delta": -0.004,
                "n_fills": 9,
                "n_quote_attempts": 100,
                "n_hard_fuse": 2,
            },
            # 2025-08-11
            {
                "ts_ms": T0 + DAY_MS,
                "equity_usd": 2.0,
                "cash_usd": 1.5,
                "fees_paid_usd": 0.2,
                "portfolio_net_delta": 0.0,
                "n_fills": 9,
                "n_quote_attempts": 100,
                "n_hard_fuse": 2,
            },
            {
                "ts_ms": T0 + DAY_MS + 1000,
                "equity_usd": 5.0,
                "cash_usd": 4.0,
                "fees_paid_usd": 0.5,
                "portfolio_net_delta": 0.010,
                "n_fills": 14,
                "n_quote_attempts": 160,
                "n_hard_fuse": 2,
            },
        ]
    )


def _fills(ts_list: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_ms": ts_list,
            "instrument": ["BTC-PERPETUAL"] * len(ts_list),
            "side": ["buy"] * len(ts_list),
            "price": [100000.0] * len(ts_list),
            "size_btc": [0.001] * len(ts_list),
            "mid": [100000.0] * len(ts_list),
        }
    )


def test_session_windows_splits_by_utc_day():
    wins = FTS.session_windows(_synthetic_path())
    assert [w[0] for w in wins] == ["2025-08-10", "2025-08-11"]
    assert wins[0][1] == T0
    assert wins[0][2] == T0 + 2000
    assert wins[1][1] == T0 + DAY_MS
    # Sorted by start time.
    assert wins[0][1] < wins[1][1]


def test_session_windows_empty_path():
    assert FTS.session_windows(pd.DataFrame()) == []


def test_utc_date_boundary():
    assert FTS.utc_date(T0) == "2025-08-10"
    assert FTS.utc_date(T0 + DAY_MS - 1) == "2025-08-10"
    assert FTS.utc_date(T0 + DAY_MS) == "2025-08-11"


def _zero_markouts(*_args, **_kwargs):
    return {1.0: [0.25], 5.0: [0.5], 30.0: [0.75]}


def test_session_metrics_uses_deltas_not_levels():
    path = _synthetic_path()
    fills = _fills([T0 + 500, T0 + 1500, T0 + DAY_MS + 500])
    m = FTS.session_metrics(
        path,
        fills,
        pd.DataFrame(),
        t0_ms=T0 + DAY_MS,
        t1_ms=T0 + DAY_MS + 1000,
        markout_fn=_zero_markouts,
        markout_bps_fn=_zero_markouts,
    )
    # Session 2 equity goes 2.0 -> 5.0, so its contribution is +3.0 (not 5.0).
    assert m["fee_on_equity_usd"] == pytest.approx(3.0)
    assert m["fees_paid_usd"] == pytest.approx(0.3)
    assert m["cash_usd"] == pytest.approx(2.5)
    assert m["inventory_mtm_usd"] == pytest.approx(0.5)
    assert m["gross_spread_capture_usd"] == pytest.approx(3.3)
    assert m["n_fills"] == 1
    assert m["n_quote_attempts"] == 60
    assert m["fill_ratio"] == pytest.approx(1 / 60)
    assert m["n_hard_fuse"] == 0
    assert m["hard_fuse_rate"] == pytest.approx(0.0)
    assert m["max_abs_net_delta"] == pytest.approx(0.010)
    assert m["session"] == "2025-08-11"
    assert m["signed_markout_5s_usd"] == pytest.approx(0.5)


def test_session_metrics_first_session_and_fuse_rate():
    path = _synthetic_path()
    fills = _fills([T0 + 500, T0 + 1500, T0 + DAY_MS + 500])
    m = FTS.session_metrics(
        path,
        fills,
        pd.DataFrame(),
        t0_ms=T0,
        t1_ms=T0 + 2000,
        markout_fn=_zero_markouts,
        markout_bps_fn=_zero_markouts,
    )
    assert m["fee_on_equity_usd"] == pytest.approx(2.0)
    assert m["n_fills"] == 2
    assert m["n_quote_attempts"] == 100
    assert m["n_hard_fuse"] == 2
    assert m["hard_fuse_rate"] == pytest.approx(0.02)
    # Time-weighted |net| over [0, 0.002] then [0.002, -0.004] at 1s each.
    assert m["inventory_tw_abs"] == pytest.approx((0.0 * 1000 + 0.002 * 1000) / 2000)


def test_session_metrics_empty_slice_is_nan():
    m = FTS.session_metrics(
        _synthetic_path(),
        pd.DataFrame(),
        pd.DataFrame(),
        t0_ms=T0 - 10 * DAY_MS,
        t1_ms=T0 - 9 * DAY_MS,
        markout_fn=_zero_markouts,
        markout_bps_fn=_zero_markouts,
    )
    assert np.isnan(m["fee_on_equity_usd"])


def test_split_sessions_uses_attached_frames(monkeypatch):
    met = {"_path_df": _synthetic_path(), "_fill_df": _fills([T0 + 500])}
    monkeypatch.setattr(
        "ridge_sim_accounting.signed_fill_markouts_usd", _zero_markouts
    )
    monkeypatch.setattr(
        "ridge_sim_accounting.signed_fill_markouts_bps", _zero_markouts
    )
    out = FTS.split_sessions(met, pd.DataFrame())
    assert set(out) == {"2025-08-10", "2025-08-11"}
    assert out["2025-08-10"]["fee_on_equity_usd"] == pytest.approx(2.0)


def test_split_sessions_without_frames():
    assert FTS.split_sessions({}, pd.DataFrame()) == {}


# --- promote bar ----------------------------------------------------------


def _metrics(fee_on: float, mo5: float, **kw) -> dict:
    out = {
        "fee_on_equity_usd": fee_on,
        "signed_markout_5s_usd": mo5,
        "n_fills": 1000,
        "inventory_tw_abs": 0.005,
        "max_abs_net_delta": 0.006,
        "max_drawdown_usd": 3.0,
        "hard_fuse_rate": 0.0,
    }
    out.update(kw)
    return out


def test_promote_pass_when_better_on_every_scope():
    base = _metrics(2.0, 0.001)
    cand = _metrics(3.0, 0.002)
    bs = {"d1": _metrics(1.0, 0.001), "d2": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(1.4, 0.0015), "d2": _metrics(1.6, 0.0016)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "PASS"
    assert res["sessions"] == ["d1", "d2"]
    assert res["reasons"] == []


def test_promote_single_session_is_flagged_not_passed():
    base = _metrics(2.0, 0.001)
    cand = _metrics(3.0, 0.002)
    bs = {"d1": _metrics(1.0, 0.001), "d2": _metrics(1.0, 0.001)}
    # Session d2 gets worse: full-window gain came from one session only.
    cs = {"d1": _metrics(2.4, 0.002), "d2": _metrics(0.6, 0.0005)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "SINGLE_SESSION"
    assert any("d2" in r for r in res["reasons"])


def test_promote_fails_on_markout_even_when_equity_better():
    base = _metrics(2.0, 0.002)
    cand = _metrics(3.0, 0.001)
    bs = {"d1": _metrics(1.0, 0.002)}
    cs = {"d1": _metrics(1.5, 0.001)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"
    assert any("signed_markout_5s_usd" in r for r in res["reasons"])


def test_promote_fails_on_fill_floor():
    base = _metrics(2.0, 0.001, n_fills=1000)
    cand = _metrics(3.0, 0.002, n_fills=700)  # 70% < 75%
    bs = {"d1": _metrics(1.0, 0.001, n_fills=500)}
    cs = {"d1": _metrics(1.5, 0.002, n_fills=350)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"
    assert res["checks"]["full"]["n_fills"]["pass"] is False
    assert res["checks"]["full"]["n_fills"]["frac"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "metric", ["inventory_tw_abs", "max_abs_net_delta", "max_drawdown_usd"]
)
def test_promote_fails_on_each_risk_guardrail(metric):
    base = _metrics(2.0, 0.001)
    cand = _metrics(3.0, 0.002, **{metric: base[metric] * 1.5})
    bs = {"d1": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(1.5, 0.002, **{metric: base[metric] * 1.5})}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"
    assert res["checks"]["full"][metric]["pass"] is False


def test_promote_allows_guardrail_at_exactly_the_limit():
    base = _metrics(2.0, 0.001)
    cand = _metrics(3.0, 0.002, inventory_tw_abs=0.005 * FTS.MAX_RISK_RATIO)
    bs = {"d1": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(1.5, 0.002, inventory_tw_abs=0.005 * FTS.MAX_RISK_RATIO)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "PASS"


def test_promote_fails_on_hard_fuse_increase():
    base = _metrics(2.0, 0.001, hard_fuse_rate=0.0)
    cand = _metrics(3.0, 0.002, hard_fuse_rate=0.05)
    bs = {"d1": _metrics(1.0, 0.001, hard_fuse_rate=0.0)}
    cs = {"d1": _metrics(1.5, 0.002, hard_fuse_rate=0.05)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"


def test_promote_identity_is_fail_not_pass():
    """Default vs itself must not PASS (strict >, no ties)."""
    base = _metrics(2.0, 0.001)
    bs = {"d1": _metrics(1.0, 0.001)}
    res = FTS.evaluate_promote(base, base, bs, bs)
    assert res["verdict"] == "FAIL"
    assert res["rule"]["min_fill_frac"] == FTS.MIN_FILL_FRAC
    assert res["rule"]["requires_all_sessions"] is True


def test_promote_flags_noise_margin_win():
    """A PASS won on a rounding-level margin must be flagged, not celebrated."""
    base = _metrics(2.0, 0.0024000)
    cand = _metrics(3.0, 0.0024001)  # mo5 better by 0.004%
    bs = {"d1": _metrics(1.0, 0.0024000)}
    cs = {"d1": _metrics(1.5, 0.0024001)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "PASS"
    assert res["noise_suspect"] is True
    assert "full" in res["noise_scopes"]
    assert res["checks"]["full"]["signed_markout_5s_usd"]["noise_margin"] is True
    assert res["min_primary_rel_margin"] < FTS.NOISE_MARGIN_REL


def test_promote_healthy_margin_not_flagged():
    base = _metrics(2.0, 0.001)
    cand = _metrics(3.0, 0.002)
    bs = {"d1": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(1.5, 0.0015)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "PASS"
    assert res["noise_suspect"] is False
    assert res["noise_scopes"] == []
    assert res["min_primary_rel_margin"] >= FTS.NOISE_MARGIN_REL


def test_promote_noise_flag_only_applies_to_passes():
    base = _metrics(2.0, 0.002)
    cand = _metrics(2.0000001, 0.001)  # tiny equity win, markout loss -> FAIL
    bs = {"d1": _metrics(1.0, 0.002)}
    cs = {"d1": _metrics(1.0000001, 0.001)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"
    assert res["noise_suspect"] is False


def test_promote_rel_delta_reported():
    base = _metrics(2.0, 0.001)
    cand = _metrics(2.5, 0.002)
    bs = {"d1": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(1.5, 0.002)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    chk = res["checks"]["full"]["fee_on_equity_usd"]
    assert chk["delta"] == pytest.approx(0.5)
    assert chk["rel_delta"] == pytest.approx(0.25)


def test_promote_handles_nan_metrics():
    base = _metrics(2.0, 0.001)
    cand = _metrics(float("nan"), 0.002)
    bs = {"d1": _metrics(1.0, 0.001)}
    cs = {"d1": _metrics(float("nan"), 0.002)}
    res = FTS.evaluate_promote(cand, base, cs, bs)
    assert res["verdict"] == "FAIL"


# --- response curves ------------------------------------------------------


def test_response_stats_detects_flat_curve():
    st = FTS.response_stats([1, 2, 3], [2.5, 2.5, 2.5], default_value=2)
    assert st["flat"] is True
    assert st["n_distinct"] == 1
    assert st["spread"] == pytest.approx(0.0)
    assert st["peak_over_spread"] == pytest.approx(0.0)
    assert st["best_minus_default"] == pytest.approx(0.0)


def test_response_stats_peaky_curve():
    st = FTS.response_stats([1, 2, 3, 4], [1.0, 1.0, 5.0, 1.0], default_value=1)
    assert st["flat"] is False
    assert st["best_value"] == 3
    assert st["max"] == pytest.approx(5.0)
    assert st["best_minus_default"] == pytest.approx(4.0)
    # Best sits far above the median relative to the spread -> single spike.
    assert st["peak_over_spread"] == pytest.approx(1.0)


def test_response_stats_ignores_nan():
    st = FTS.response_stats([1, 2, 3], [1.0, float("nan"), 3.0])
    assert st["n_finite"] == 2
    assert st["best_value"] == 3


def test_response_stats_all_nan():
    st = FTS.response_stats([1, 2], [float("nan"), float("nan")])
    assert st["flat"] is True
    assert st["n_distinct"] == 0


def test_summarize_ofat_shape():
    rows = [
        {
            "knob": "tox_widen_score",
            "value": 0.2,
            "full": {"fee_on_equity_usd": 1.0},
            "sessions": {"d1": {"fee_on_equity_usd": 0.4}},
        },
        {
            "knob": "tox_widen_score",
            "value": 0.6,
            "full": {"fee_on_equity_usd": 3.0},
            "sessions": {"d1": {"fee_on_equity_usd": 1.4}},
        },
    ]
    out = FTS.summarize_ofat(rows, session_labels=["d1"])
    entry = out["tox_widen_score"]
    assert entry["group"] == "toxicity_gate"
    assert entry["expected_live"] is True
    assert entry["values"] == [0.2, 0.6]
    assert entry["full"]["best_value"] == 0.6
    assert entry["session::d1"]["best_value"] == 0.6


# --- refinement axis selection -------------------------------------------


@pytest.fixture(scope="module")
def runner():
    import run_fair_tox_param_sweep as _r

    return _r


def _row(knob: str, value, full: float, s1: float, s2: float) -> dict:
    return {
        "knob": knob,
        "value": value,
        "full": {"fee_on_equity_usd": full},
        "sessions": {
            "d1": {"fee_on_equity_usd": s1},
            "d2": {"fee_on_equity_usd": s2},
        },
    }


def _base_full(full: float, s1: float, s2: float) -> dict:
    return {
        "fee_on_equity_usd": full,
        "sessions": {
            "d1": {"fee_on_equity_usd": s1},
            "d2": {"fee_on_equity_usd": s2},
        },
    }


def test_select_refine_axes_picks_consistent_winner(runner):
    base = _base_full(2.0, 1.0, 1.0)
    rows = [
        _row("tox_widen_score", 0.5, 3.0, 1.5, 1.5),  # better everywhere
        _row("tox_widen_score", 0.6, 2.5, 1.2, 1.3),
    ]
    axes = runner.select_refine_axes(rows, base, ["d1", "d2"])
    assert "tox_widen_score" in axes
    assert 0.5 in axes["tox_widen_score"]


def test_select_refine_axes_rejects_single_session_winner(runner):
    base = _base_full(2.0, 1.0, 1.0)
    # Big full-window gain, but entirely from d1; d2 got worse.
    rows = [_row("tox_widen_score", 0.5, 3.0, 2.5, 0.5)]
    axes = runner.select_refine_axes(rows, base, ["d1", "d2"])
    assert axes == {}


def test_select_refine_axes_ignores_control_knobs(runner):
    base = _base_full(2.0, 1.0, 1.0)
    rows = [_row("tox_widen_bps", 5.0, 9.0, 5.0, 4.0)]
    axes = runner.select_refine_axes(rows, base, ["d1", "d2"])
    assert axes == {}


def test_select_refine_axes_caps_knob_count(runner):
    base = _base_full(2.0, 1.0, 1.0)
    rows = [
        _row("tox_widen_score", 0.5, 3.0, 1.6, 1.6),
        _row("tox_gate_abs", 0.25, 3.0, 1.5, 1.5),
        _row("tox_window_s", 5.0, 3.0, 1.4, 1.4),
    ]
    axes = runner.select_refine_axes(rows, base, ["d1", "d2"], n_knobs=2)
    assert len(axes) == 2


def test_scope_gain_handles_missing_scope(runner):
    base = _base_full(2.0, 1.0, 1.0)
    rec = _row("tox_widen_score", 0.5, 3.0, 1.5, 1.5)
    assert runner.scope_gain(rec, base, "full") == pytest.approx(1.0)
    assert runner.scope_gain(rec, base, "d1") == pytest.approx(0.5)
    assert runner.scope_gain(rec, base, "nope") == float("-inf")


def test_thin_metrics_keeps_conventional_keys(runner):
    met = {k: 1.0 for k in runner.SWEEP_METRIC_KEYS}
    met["equity_curve"] = [1, 2, 3]
    thin = runner.thin_metrics(met)
    assert "equity_curve" not in thin
    for key in (
        "fee_on_equity_usd",
        "fees_paid_usd",
        "inventory_mtm_usd",
        "signed_markout_1s_usd",
        "signed_markout_5s_usd",
        "signed_markout_30s_usd",
        "n_fills",
        "fill_ratio",
        "inventory_tw_abs",
        "max_abs_net_delta",
        "hard_fuse_rate",
        "max_drawdown_usd",
    ):
        assert key in thin, f"conventional key {key} dropped from sweep JSON"


# --- evidence artifact module --------------------------------------------


def test_evidence_payload_shape():
    """The published JSON must carry the blocker, the tape and the knob table."""
    import fair_tox_sweep_evidence as EV

    payload = EV.build_payload(EV.knob_table())
    assert payload["status"]["verdict"] == "BLOCKED_NO_PROMOTE"
    assert payload["status"]["live_config_changed"] is False
    assert payload["status"]["paper_config_changed"] is False
    assert payload["tape"]["n_books"] == 673403
    assert payload["tape"]["n_quote_attempts"] == 475004
    assert payload["knobs"], "knob inventory must not be empty"
    assert len(payload["knobs"]) == len(FTS.KNOBS)


def test_evidence_knob_table_matches_sweep_specs():
    import fair_tox_sweep_evidence as EV

    rows = EV.knob_table()
    assert {r["name"] for r in rows} == {k.name for k in FTS.KNOBS}
    for r in rows:
        spec = FTS.KNOBS_BY_NAME[r["name"]]
        assert r["target"] == (spec.env or spec.arm_field or "")
        assert r["n_values"] == len(spec.values)
        assert r["default"] == spec.default


def test_evidence_baseline_drift_is_same_tape_comparison():
    """Documented vs reproduction must be paired per arm, else the memo lies."""
    import fair_tox_sweep_evidence as EV

    rows = EV.BASELINE_DRIFT
    for arm in ("mid_raw", "fair_tox"):
        scopes = {r["scope"] for r in rows if r["arm"] == arm}
        assert scopes == {"documented", "reproduction"}
    doc = next(
        r for r in rows if r["arm"] == "fair_tox" and r["scope"] == "documented"
    )
    rep = next(
        r for r in rows if r["arm"] == "fair_tox" and r["scope"] == "reproduction"
    )
    # The regression this memo exists to report: fills collapse, equity flips.
    assert doc["n_fills"] > 50 * rep["n_fills"]
    assert doc["fee_on_equity_usd"] > 0.0 > rep["fee_on_equity_usd"]


def test_evidence_suppression_counters_reconcile():
    """tag-returns-empty count must equal the NOQUOTE count, or the story breaks."""
    import fair_tox_sweep_evidence as EV

    rc = EV.REASON_COUNTS["window_8h_worktree"]
    mech = EV.MECHANISM["counter_match"]
    assert mech["tag_layers_reduce_only_1_in_0_out"] == rc["NOQUOTE:as_join"]
    assert mech["noquote_as_join"] == rc["NOQUOTE:as_join"]
    assert rc["n_l0_quotes"] + rc["NOQUOTE:as_join"] == rc["n_quote_attempts"]


def test_evidence_kill_switch_run_is_identical():
    """The documented off switch changed nothing - keep that claim honest."""
    import fair_tox_sweep_evidence as EV

    base = EV.REASON_COUNTS["window_8h_worktree"]
    off = EV.REASON_COUNTS["window_8h_worktree_inv_ro_off"]
    for k in ("n_quote_attempts", "n_l0_quotes", "NOQUOTE:as_join", "n_fills"):
        assert base[k] == off[k]


def test_evidence_shadow_fix_recovers_quoting():
    import fair_tox_sweep_evidence as EV

    base = EV.REASON_COUNTS["window_8h_worktree"]
    fix = EV.REASON_COUNTS["window_8h_shadow_dust_fix"]
    assert fix["n_fills"] > base["n_fills"]
    assert fix["n_l0_quotes"] > base["n_l0_quotes"]
    assert fix["NOQUOTE:as_join"] < base["NOQUOTE:as_join"]
    assert fix["fee_on_equity_usd"] > 0.0 > base["fee_on_equity_usd"]


def test_evidence_writes_artifacts(tmp_path):
    import fair_tox_sweep_evidence as EV

    payload = EV.build_payload(EV.knob_table())
    p1 = tmp_path / "baseline_drift.png"
    p2 = tmp_path / "quote_suppression.png"
    EV.write_png(payload, p1)
    EV.write_quote_png(payload, p2)
    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 1000
