from __future__ import annotations

import numpy as np

from stink_quoter.futures.discrete_mm import MMConfig, MMFeatures, run_discrete_mm
from stink_quoter.strategy.sim import DenseBars


def _case(n: int = 80) -> tuple[DenseBars, MMFeatures]:
    ts = np.arange(1_767_225_600, 1_767_225_600 + 60 * n, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    open_ = close.copy()
    high = close + 0.15
    low = close - 0.15
    # Repeated strict penetrations through an 8bp quote.
    low[20:50:4] = 99.80
    high[22:52:4] = 100.20
    bars = DenseBars(
        pair="PF_TEST", ts=ts, open=open_, high=high, low=low, close=close,
        volume=np.ones(n), sell_vol=np.zeros(n), buy_vol=np.zeros(n), bar_minutes=1,
    )
    z = np.zeros(n)
    feat = MMFeatures(
        fair=close.copy(), bid_anchor=np.full(n, np.nan), ask_anchor=np.full(n, np.nan),
        volatility_bps=np.full(n, 2.0), momentum_bps=z.copy(), imbalance=z.copy(),
        toxicity=z.copy(), basis_bps=z.copy(),
    )
    return bars, feat


def test_discrete_mm_hard_cap_and_accounting():
    bars, feat = _case()
    cfg = MMConfig(
        family="deterministic", sizing="bands", levels=2, quote_bps=8,
        vol_mult=0, clip_usd=3, pair_cap_usd=10, maker_touch_p=1,
        max_age_bars=8, refresh_bars=1,
    )
    res = run_discrete_mm(bars, feat, cfg)
    assert res.fills > 0
    assert res.max_abs_inventory_usd <= 10.01
    assert np.isclose(res.net_pnl_usd, res.gross_pnl_usd - res.fees_usd)
    assert np.isclose(res.turnover_usd, res.maker_turnover_usd + res.taker_turnover_usd)
    assert res.forced_flattens >= 1


def test_toxic_flow_pulls_wrong_side():
    bars, feat = _case()
    toxic = np.ones(len(bars)) * 0.9
    imbal = np.ones(len(bars)) * 0.8
    feat = MMFeatures(
        fair=feat.fair, bid_anchor=feat.bid_anchor, ask_anchor=feat.ask_anchor,
        volatility_bps=feat.volatility_bps, momentum_bps=feat.momentum_bps,
        imbalance=imbal, toxicity=toxic, basis_bps=feat.basis_bps,
    )
    cfg = MMConfig(
        family="microprice", levels=1, quote_bps=8, vol_mult=0,
        maker_touch_p=1, flatten_toxicity=0.99,
    )
    res = run_discrete_mm(bars, feat, cfg)
    # Positive toxic flow permits maker asks only; buys are forced taker covers.
    assert res.fill_side[0] == -1
    assert int(np.sum(res.fill_side == 1)) == res.forced_flattens


def test_post_only_and_delay_are_causal():
    bars, feat = _case(30)
    cfg = MMConfig(
        family="deterministic", levels=1, quote_bps=0, vol_mult=0,
        maker_touch_p=1, arm_delay_bars=2,
    )
    res = run_discrete_mm(bars, feat, cfg)
    assert res.post_only_rejects > 0
    assert res.maker_fills == 0


def test_all_policy_and_sizing_families_run():
    bars, feat = _case(35)
    for family in (
        "as_baseline", "microprice", "value_profile", "queue_ladder",
        "inventory_bands", "regime_switch", "deterministic",
    ):
        for sizing in ("exponential", "geometric", "logistic", "bands"):
            res = run_discrete_mm(
                bars, feat,
                MMConfig(family=family, sizing=sizing, levels=1, maker_touch_p=0.5),
            )
            assert np.isfinite(res.net_pnl_usd)
