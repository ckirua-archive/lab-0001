"""Unit tests for ridge fair-mid consumer + conventional PnL accounting."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from ridge_signal_model import (  # noqa: E402
    asof_feature_row,
    fair_mid_from_prediction_bps,
    load_ridge_model,
)
from ridge_sim_accounting import (  # noqa: E402
    CONVENTIONAL_REPORT_KEYS,
    decompose_conventional_pnl,
)

FIXTURE = REPO / "research" / "fixtures" / "ridge_signal_model.json"


def test_fixture_schema_and_variants() -> None:
    assert FIXTURE.exists()
    m = load_ridge_model(FIXTURE, variant="ridge_all")
    assert m.n_features == 22
    assert m.horizon_s == 1.0
    assert m.alpha == 1.0
    assert m.cap_bps == 0.5
    assert m.train_start_ms > 0 and m.train_end_ms > m.train_start_ms
    assert len(m.feature_order) == len(m.coefficients) == len(m.impute_median)
    assert m.feature_order[0] == "microprice_disp_bps"

    ew = load_ridge_model(FIXTURE, variant="equal_weight_all")
    assert ew.model_type == "equal_weight"
    assert abs(sum(ew.coefficients) - 1.0) < 1e-12

    fam = load_ridge_model(FIXTURE, variant="best_single_family_ridge")
    assert fam.family == "local"


def test_impute_clip_scale_predict_and_cap() -> None:
    m = load_ridge_model(FIXTURE, variant="ridge_all")
    # NaN microprice → impute 0; large mo_alpha clipped to clip_hi=5 then scaled.
    row = {c: 0.0 for c in m.feature_order}
    row["microprice_disp_bps"] = float("nan")
    row["mo_alpha"] = 100.0  # clipped to 5.0
    pred = m.predict_bps(row, apply_cap=True)
    # z_mo = (5 - 0) / 1 = 5; contrib = 0.15 * 5 = 0.75 → capped at 0.5
    assert abs(pred - 0.5) < 1e-12

    uncapped = m.predict_bps(row, apply_cap=False)
    assert uncapped > 0.5

    # Positive microprice alone: coef 0.25 * 2.0 = 0.50 (+ intercept 0.01) → cap 0.5
    row2 = {c: 0.0 for c in m.feature_order}
    row2["microprice_disp_bps"] = 2.0
    pred2 = m.predict_bps(row2, apply_cap=True)
    assert abs(pred2 - 0.5) < 1e-12


def test_fair_mid_formula() -> None:
    mid = 100_000.0
    pred = 0.5  # bps
    got = fair_mid_from_prediction_bps(mid, pred)
    expect = mid * math.exp(pred * 1e-4)
    assert abs(got - expect) < 1e-9

    m = load_ridge_model(FIXTURE, variant="ridge_all")
    row = {c: 0.0 for c in m.feature_order}
    row["microprice_disp_bps"] = 1.0  # pred = 0.25 + 0.01 = 0.26
    fm = m.fair_mid(mid, row)
    pred_bps = m.predict_bps(row)
    assert abs(fm - mid * math.exp(pred_bps * 1e-4)) < 1e-9


def test_asof_feature_row_causal() -> None:
    ts = np.array([1000, 2000, 3000], dtype=np.int64)
    x = np.array([[1.0], [2.0], [3.0]])
    assert asof_feature_row(ts, x, 999) is None
    assert asof_feature_row(ts, x, 1000)[0] == 1.0
    assert asof_feature_row(ts, x, 2500)[0] == 2.0
    assert asof_feature_row(ts, x, 9000)[0] == 3.0


def test_conventional_pnl_decomposition_identity() -> None:
    # One buy fill then mark mid higher → inventory MTM + cash + fees identity.
    books = pd.DataFrame(
        {
            "ts_ms": [0, 1000, 5000, 30_000],
            "instrument": ["BTC-PERPETUAL"] * 4,
            "mid": [100.0, 100.0, 101.0, 102.0],
        }
    )
    # Buy 1 BTC @ 100, fee 0.1 → cash=-100.1, pos=1, mid_end=102 → inv=102, equity=1.9
    fills = pd.DataFrame(
        [
            {
                "ts_ms": 1000,
                "instrument": "BTC-PERPETUAL",
                "side": "buy",
                "price": 100.0,
                "size_usd": 100.0,
                "size_btc": 1.0,
                "fee_usd": 0.1,
                "layer": 0,
                "mid": 100.0,
            }
        ]
    )
    path = pd.DataFrame(
        [
            {
                "ts_ms": 0,
                "equity_usd": 0.0,
                "cash_usd": 0.0,
                "portfolio_net_delta": 0.0,
                "n_fills": 0,
            },
            {
                "ts_ms": 30_000,
                "equity_usd": 1.9,
                "cash_usd": -100.1,
                "portfolio_net_delta": 1.0,
                "n_fills": 1,
            },
        ]
    )
    summ = {
        "status": "ok",
        "n_fills": 1,
        "fees_paid_usd": 0.1,
        "final_cash_usd": -100.1,
        "inventory_mtm_usd": 102.0,
        "final_equity_usd": 1.9,
        "n_quote_attempts": 10,
        "n_hard_fuse": 1,
        "hard_fuse_rate": 0.1,
        "inventory_tw_abs": 0.5,
        "max_abs_net_delta": 1.0,
    }
    out = decompose_conventional_pnl(
        path_df=path, fill_df=fills, books=books, summary=summ
    )
    assert abs(out["fee_on_equity_usd"] - 1.9) < 1e-12
    assert abs(out["gross_spread_capture_usd"] - 2.0) < 1e-12  # equity + fees
    assert abs(out["fees_paid_usd"] - 0.1) < 1e-12
    assert abs(out["inventory_mtm_usd"] - 102.0) < 1e-12
    assert abs(out["cash_usd"] + 100.1) < 1e-12
    # 5s markout: mid at 1000+5000=6000 → asof 5000 → 101; buy → (101-100)*1 = 1
    assert abs(out["signed_markout_5s_usd"] - 1.0) < 1e-12
    assert abs(out["fill_ratio"] - 0.1) < 1e-12
    for k in CONVENTIONAL_REPORT_KEYS:
        assert k in out["conventional_report"]
    # Sole-metric trap: markout_adj must not be the only reported field.
    assert "fee_on_equity_usd" in out
    assert "signed_markout_5s_usd" in out


def test_ridge_bakeoff_arm_stubs_wired() -> None:
    import run_carry_target_mm_sim as sim

    names = [a.name for a in sim.RIDGE_BAKEOFF_ARMS]
    expected = [
        "mid_raw",
        "fixed_cartea",
        "equal_weight_all",
        "best_single_family_ridge",
        "ridge_all",
        "fair_tox",
        "ridge_fair_tox",
        "carry_on_fair_tox",
        "ridge_carry_on_fair_tox",
        "ridge_carry_fade_control",
    ]
    assert names == expected

    by = {a.name: a for a in sim.RIDGE_BAKEOFF_ARMS}
    assert by["mid_raw"].ridge_fair is False and by["mid_raw"].mo_alpha is False
    assert by["fixed_cartea"].mo_alpha is True and by["fixed_cartea"].ridge_fair is False
    assert by["ridge_all"].ridge_fair and by["ridge_all"].ridge_model_key == "ridge_all"
    assert by["equal_weight_all"].ridge_model_key == "equal_weight_all"
    assert by["best_single_family_ridge"].ridge_model_key == "best_single_family_ridge"
    assert by["ridge_fair_tox"].toxicity and by["ridge_fair_tox"].ridge_fair
    assert by["carry_on_fair_tox"].fair_mid and by["carry_on_fair_tox"].carry
    assert by["ridge_carry_on_fair_tox"].ridge_fair and by["ridge_carry_on_fair_tox"].carry
    assert by["ridge_carry_fade_control"].carry_sign == -1.0

    models = sim.load_ridge_models_for_arms(FIXTURE)
    assert set(models) >= {
        "ridge_all",
        "equal_weight_all",
        "best_single_family_ridge",
    }


def test_run_arm_ridge_fair_mid_override_tiny_tape() -> None:
    """Mini event replay: ridge fair mid is applied and conventional keys present."""
    import run_carry_target_mm_sim as sim

    m = load_ridge_model(FIXTURE, variant="ridge_all")
    # Constant features with microprice_disp=1 → pred ~0.26 bps
    feat = np.zeros(m.n_features, dtype=float)
    feat[list(m.feature_order).index("microprice_disp_bps")] = 1.0
    feat_ts = np.array([0], dtype=np.int64)
    feat_x = feat.reshape(1, -1)

    mid0 = 50_000.0
    books = pd.DataFrame(
        {
            "ts_ms": [0, 200, 400, 2000, 6000],
            "instrument": ["BTC-PERPETUAL"] * 5,
            "bid": [mid0 - 5] * 5,
            "ask": [mid0 + 5] * 5,
            "mid": [mid0] * 5,
            "bid_sz": [2.0] * 5,
            "ask_sz": [2.0] * 5,
        }
    )
    trades = pd.DataFrame(
        {
            "ts_ms": [500, 1500],
            "instrument": ["BTC-PERPETUAL", "BTC-PERPETUAL"],
            "price": [mid0 + 5, mid0 - 5],
            "size": [20.0, 20.0],
            "side": ["buy", "sell"],
        }
    )
    arm = next(a for a in sim.RIDGE_BAKEOFF_ARMS if a.name == "ridge_all")
    met = sim.run_arm(
        arm,
        books,
        trades,
        signals=[],
        ridge_models={"ridge_all": m},
        feature_ts_ms=feat_ts,
        feature_matrix=feat_x,
    )
    assert met["status"] == "ok"
    assert met["n_ridge_updates"] > 0
    assert met.get("last_ridge_pred_bps") is not None
    assert abs(float(met["last_ridge_pred_bps"]) - m.predict_bps(feat)) < 1e-12
    for k in ("fee_on_equity_usd", "fees_paid_usd", "inventory_mtm_usd", "signed_markout_5s_usd"):
        assert k in met
    assert "conventional_report" in met


def test_ridge_cap_override_and_visibility_arms() -> None:
    """Runtime cap override + visibility arm list for AS/join diagnosis."""
    import run_carry_target_mm_sim as sim
    from dataclasses import replace

    m = load_ridge_model(FIXTURE, variant="ridge_all")
    assert m.cap_bps == 0.5
    m5 = replace(m, cap_bps=5.0)
    row = {c: 0.0 for c in m.feature_order}
    row["microprice_disp_bps"] = 100.0  # saturates past 0.5bps model cap
    pred_capped = m.predict_bps(row)
    pred_wide = m5.predict_bps(row)
    pred_raw = m.predict_bps(row, apply_cap=False)
    assert abs(pred_capped - 0.5) < 1e-12
    assert pred_raw > 0.5
    assert abs(pred_wide - min(5.0, pred_raw)) < 1e-12
    assert pred_wide > pred_capped

    names = [a.name for a in sim.RIDGE_VISIBILITY_ARMS]
    assert names == [
        "mid_raw_join",
        "ridge_join_c0.5",
        "mid_raw_as",
        "ridge_as_c0.5",
        "ridge_as_c2",
        "ridge_as_c5",
        "ridge_as_c10",
    ]
    join = next(a for a in sim.RIDGE_VISIBILITY_ARMS if a.name == "ridge_join_c0.5")
    assert join.quote_model == "join_as" and join.ridge_cap_bps == 0.5
    as5 = next(a for a in sim.RIDGE_VISIBILITY_ARMS if a.name == "ridge_as_c5")
    assert as5.quote_model == "as" and as5.ridge_cap_bps == 5.0

    # Tiny tape with large cap on AS: ridge updates + visibility metrics present.
    feat = np.zeros(m.n_features, dtype=float)
    feat[list(m.feature_order).index("microprice_disp_bps")] = 100.0
    feat_ts = np.array([0], dtype=np.int64)
    feat_x = feat.reshape(1, -1)
    mid0 = 50_000.0
    books = pd.DataFrame(
        {
            "ts_ms": [0, 200, 400, 2000],
            "instrument": ["BTC-PERPETUAL"] * 4,
            "bid": [mid0 - 5] * 4,
            "ask": [mid0 + 5] * 4,
            "mid": [mid0] * 4,
            "bid_sz": [2.0] * 4,
            "ask_sz": [2.0] * 4,
        }
    )
    trades = pd.DataFrame(columns=["ts_ms", "instrument", "price", "size", "side"])
    arm = replace(as5, ridge_model_key="ridge_all")
    met = sim.run_arm(
        arm,
        books,
        trades,
        signals=[],
        ridge_models={"ridge_all": m},
        feature_ts_ms=feat_ts,
        feature_matrix=feat_x,
    )
    assert met["status"] == "ok"
    assert met["n_ridge_updates"] > 0
    assert abs(float(met["ridge_cap_bps"]) - 5.0) < 1e-12
    # Fixture microprice=100 → pred ~1.26bps under cap=5 (not saturating to 5).
    assert abs(float(met["last_ridge_pred_bps"]) - float(m5.predict_bps(feat))) < 1e-12
    assert float(met["last_ridge_pred_bps"]) > 0.5
    assert "frac_l0_moved_vs_bbo" in met
    assert "n_l0_quotes" in met
