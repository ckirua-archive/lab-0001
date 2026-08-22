"""Helpers for BTC churn / PF+FF topology bakeoff (no I/O)."""

from __future__ import annotations

from kraken_mm.research.run_btc_churn_bakeoff import (
    build_btc_churn_arms,
    pick_winner,
    same_l0_cluster,
    score_arm,
    symbols_for_arm,
)
from kraken_mm.strategy.engine import QuoteLayer
from kraken_mm.research.run_btc_churn_bakeoff import l0_prices_by_side


def test_same_l0_cluster_detects_stack():
    hit, n = same_l0_cluster([100.0, 100.0, 101.0], tick=1.0)
    assert hit is True
    assert n == 2
    miss, n2 = same_l0_cluster([100.0, 102.0], tick=1.0)
    assert miss is False
    assert n2 == 1


def test_build_arms_covers_baseline_eth_fat():
    arms = build_btc_churn_arms()
    names = {a.name for a in arms}
    assert "baseline_btc" in names
    assert "eth_churn_port" in names
    assert "fat_clip" in names
    eth = next(a for a in arms if a.name == "eth_churn_port")
    assert eth.flip_cooldown_s == 45.0
    assert eth.pf_first is True
    assert eth.ff_join_extra_bps == 8.0
    assert eth.ff_skip_add is True
    assert eth.inv_skew_loaded_mult == 1.75
    base = next(a for a in arms if a.name == "baseline_btc")
    assert base.flip_cooldown_s == 0.0
    assert base.pf_first is False


def test_symbols_for_arm_one_ff_nearer_expiry():
    arms = {a.name: a for a in build_btc_churn_arms()}
    syms = symbols_for_arm(arms["one_ff"])
    assert syms[0] == "PF_XBTUSD"
    assert len(syms) == 2
    assert syms[1] == "FF_XBTUSD_260925"


def test_l0_prices_skips_ro_and_outer():
    sticky = {
        "PF_XBTUSD": [
            QuoteLayer("buy", 100.0, 0.0001, 0, reduce_only=False),
            QuoteLayer("buy", 99.0, 0.0001, 1, reduce_only=False),
        ],
        "FF_XBTUSD_260925": [
            QuoteLayer("buy", 100.0, 0.0001, 0, reduce_only=True),
            QuoteLayer("sell", 101.0, 0.0001, 0, reduce_only=False),
        ],
    }
    by = l0_prices_by_side(sticky)
    assert by["buy"] == [100.0]
    assert by["sell"] == [101.0]


def test_pick_winner_prefers_churn_when_better():
    ranked = [
        {
            "arm": "eth_churn_port",
            "fee_adj_equity": -0.1,
            "same_l0_frac": 0.2,
            "n_fills": 50,
            "max_abs_net": 0.001,
            "knobs": {"flip_cooldown_s": 45.0},
        },
        {
            "arm": "baseline_btc",
            "fee_adj_equity": -0.5,
            "same_l0_frac": 0.8,
            "n_fills": 80,
            "max_abs_net": 0.001,
            "knobs": {},
        },
        {
            "arm": "fat_clip",
            "fee_adj_equity": -1.0,
            "same_l0_frac": 0.9,
            "n_fills": 40,
            "max_abs_net": 0.002,
            "knobs": {},
        },
    ]
    # Ensure score order matches list order for this fixture.
    ranked = sorted(ranked, key=score_arm, reverse=True)
    decision = pick_winner(ranked)
    assert decision["winner"] == "eth_churn_port"
    assert decision["verdict"] == "PASS_CHURN"
    assert decision["fat_control_loses"] is True
