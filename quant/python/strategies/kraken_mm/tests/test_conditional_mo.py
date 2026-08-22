"""Unit tests for conditional E[MO|x] and edge_gate override."""

from __future__ import annotations

from kraken_mm.strategy.conditional_mo import (
    ConditionalMoModel,
    MoFeatureEngine,
    MoFeatures,
    calibrate_conditional_mo,
)
from kraken_mm.strategy.edge_gate import EdgeGateConfig, QuoteAction, decide_quote


def test_feature_engine_is_causal_and_side_aware() -> None:
    eng = MoFeatureEngine(tick=1.0)
    for i in range(30):
        side = "buy" if i % 3 else "sell"
        eng.on_print(1000.0 + i, 100_000.0 + i, 0.01, side)
    buy = eng.features(side="buy", now=1030.0, mid=100_030.0)
    sell = eng.features(side="sell", now=1030.0, mid=100_030.0)
    assert isinstance(buy.flow_against, float)
    assert buy.flow_against * sell.flow_against <= 0.0 or abs(buy.flow_against) < 1e-9


def test_calibrate_bucket_lookup_separates_adverse_regimes() -> None:
    rows = [
        {"features": MoFeatures(flow_against=0.9, tox_p=0.9).as_dict(), "m5": -4.0},
        {"features": MoFeatures(flow_against=0.8, tox_p=0.85).as_dict(), "m5": -5.0},
        {"features": MoFeatures(flow_against=-0.5, tox_p=0.2).as_dict(), "m5": 1.0},
        {"features": MoFeatures(flow_against=-0.4, tox_p=0.1).as_dict(), "m5": 0.5},
        {"features": MoFeatures(flow_against=0.0, tox_p=0.4).as_dict(), "m5": -1.0},
        {"features": MoFeatures(flow_against=0.05, tox_p=0.45).as_dict(), "m5": -1.2},
    ]
    model = calibrate_conditional_mo(rows)
    hi = model.predict(MoFeatures(flow_against=0.85, tox_p=0.88))
    lo = model.predict(MoFeatures(flow_against=-0.45, tox_p=0.15))
    assert hi > lo
    assert hi >= 3.0
    assert lo <= 0.5
    assert model.n_train == 6


def test_decide_quote_respects_e_mo_override() -> None:
    cfg = EdgeGateConfig(
        maker_fee_bps=2.0, e_mo_bps=0.0, theta_join=0.0, theta_behind=-2.0
    )
    d0 = decide_quote(side="buy", fair=100.0, join_px=100.0, mid=100.0, cfg=cfg)
    d1 = decide_quote(
        side="buy", fair=100.0, join_px=100.0, mid=100.0, cfg=cfg, e_mo_bps=5.0
    )
    assert d1.e_mo_bps == 5.0
    assert d1.edge_hat_bps < d0.edge_hat_bps
    assert d1.action in (QuoteAction.BEHIND, QuoteAction.SKIP)


def test_conditional_model_as_dict_roundtrip_keys() -> None:
    model = ConditionalMoModel(baseline_bps=1.25, n_train=3)
    d = model.as_dict()
    assert d["baseline_bps"] == 1.25
    assert d["n_train"] == 3
    assert "bucket_e_mo" in d
