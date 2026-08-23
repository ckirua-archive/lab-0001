"""Tests for the DVOL MM research modules (offline; no network)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

RESEARCH = Path(__file__).resolve().parents[1] / "research" / "dvol_mm"
sys.path.insert(0, str(RESEARCH))

import dvol_data as D  # noqa: E402
import dvol_model as M  # noqa: E402
import dvol_sim as S  # noqa: E402


# --------------------------------------------------------------------------
# OU model
# --------------------------------------------------------------------------
def _ou_path(kappa=0.05, theta=40.0, sigma=1.5, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = theta
    for i in range(1, n):
        x[i] = x[i - 1] + kappa * (theta - x[i - 1]) + sigma * rng.normal()
    return x


def test_fit_ou_recovers_parameters():
    x = _ou_path()
    fit = M.fit_ou(x, dt=1.0)
    assert fit is not None
    assert fit.kappa == pytest.approx(0.05, rel=0.35)
    assert fit.theta == pytest.approx(40.0, abs=2.0)
    assert fit.sigma == pytest.approx(1.5, rel=0.25)
    assert fit.half_life == pytest.approx(math.log(2) / fit.kappa, rel=1e-9)


def test_fit_ou_rejects_non_mean_reverting():
    rng = np.random.default_rng(3)
    rw = np.cumsum(rng.normal(size=3000)) + 40.0
    fit = M.fit_ou(rw, dt=1.0)
    # a driftless random walk has rho ~ 1; either rejected or a near-zero kappa
    if fit is not None:
        assert fit.kappa < 0.01


def test_fit_ou_too_short_returns_none():
    assert M.fit_ou(np.arange(5.0)) is None


def test_ou_forecast_decays_to_theta():
    fit = M.OUFit(kappa=0.1, theta=40.0, sigma=1.0, half_life=math.log(2) / 0.1,
                  rho=math.exp(-0.1), n=100, r2=0.5)
    assert M.ou_forecast(60.0, fit, 0.0) == pytest.approx(60.0)
    assert M.ou_forecast(60.0, fit, 1000.0) == pytest.approx(40.0, abs=1e-6)
    # halfway at the half-life
    assert M.ou_forecast(60.0, fit, fit.half_life) == pytest.approx(50.0, abs=1e-6)


def test_ou_forecast_sd_monotone_and_bounded():
    fit = M.OUFit(kappa=0.1, theta=40.0, sigma=2.0, half_life=math.log(2) / 0.1,
                  rho=math.exp(-0.1), n=100, r2=0.5)
    sds = [M.ou_forecast_sd(fit, h) for h in (1, 5, 20, 100, 1000)]
    assert all(b >= a for a, b in zip(sds, sds[1:]))
    stationary = 2.0 / math.sqrt(2 * 0.1)
    assert sds[-1] == pytest.approx(stationary, rel=1e-3)


# --------------------------------------------------------------------------
# No-lookahead guarantees -- the thing most likely to silently break
# --------------------------------------------------------------------------
def test_walk_forward_ou_has_no_lookahead():
    """A forecast made at t must not change when data after t+horizon changes."""
    x = _ou_path(n=600, seed=11)
    horizon = 5
    _, preds_a = M.walk_forward_ou(x, horizon=horizon, min_train=200, refit_every=1)

    y = x.copy()
    y[500:] += 25.0  # violently perturb the far future
    _, preds_b = M.walk_forward_ou(y, horizon=horizon, min_train=200, refit_every=1)

    # predictions issued at t <= 499 use only data up to t, so must be identical
    a = preds_a[:500]
    b = preds_b[:500]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 50
    np.testing.assert_allclose(a[both], b[both], rtol=1e-12, atol=1e-12)


def test_walk_forward_har_has_no_lookahead():
    rng = np.random.default_rng(5)
    rv = 40 + np.cumsum(rng.normal(scale=0.5, size=400))
    rv = np.abs(rv)
    _, pa = M.walk_forward_har(rv, horizon=1, min_train=150)
    rv2 = rv.copy()
    rv2[320:] *= 3.0
    _, pb = M.walk_forward_har(rv2, horizon=1, min_train=150)
    a, b = pa[:319], pb[:319]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 30
    np.testing.assert_allclose(a[both], b[both], rtol=1e-10, atol=1e-10)


def test_har_features_are_causal():
    rv = np.arange(50.0)
    X, _ok = M.har_features(rv, 1, 5, 22)
    # the monthly regressor at index i is the mean of rv[i-21..i], never beyond i
    i = 30
    assert X[i, 2] == pytest.approx(np.mean(rv[i - 21 : i + 1]))
    assert X[i, 0] == pytest.approx(rv[i])


def test_realized_vol_is_causal_and_annualized():
    rng = np.random.default_rng(2)
    closes = 100 * np.exp(np.cumsum(rng.normal(scale=0.01, size=500)))
    rv = M.realized_vol(closes, bars_per_day=24.0, window_bars=24)
    assert np.isnan(rv[:24]).all()
    # perturbing the tail must not change an earlier value
    c2 = closes.copy()
    c2[400:] *= 2.0
    rv2 = M.realized_vol(c2, bars_per_day=24.0, window_bars=24)
    assert rv[300] == pytest.approx(rv2[300])
    # 1% hourly moves -> roughly 0.01*sqrt(24*365)*100 pct
    assert rv[300] == pytest.approx(0.01 * math.sqrt(24 * 365) * 100, rel=0.5)


# --------------------------------------------------------------------------
# Capacity ceiling
# --------------------------------------------------------------------------
def test_flow_capacity_ceiling_arithmetic():
    c = S.flow_capacity_ceiling(
        total_volume_contracts=100.0,
        avg_price=40.0,
        days_listed=10.0,
        n_trades=8,
        half_spread_pts=0.5,
        capture_frac=0.5,
        equity_usd=20.0,
    )
    # 50 contracts captured * 0.5 pts = 25 USD gross
    assert c.gross_usd == pytest.approx(25.0)
    assert c.maker_fees_usd == pytest.approx(50.0 * 40.0 * D.MAKER_FEE)
    assert c.net_usd == pytest.approx(25.0 - 50.0 * 40.0 * D.MAKER_FEE)
    assert c.net_usd_per_day == pytest.approx(c.net_usd / 10.0)


def test_capacity_ceiling_scales_linearly_in_capture():
    kw = dict(total_volume_contracts=100.0, avg_price=40.0, days_listed=10.0,
              n_trades=8, half_spread_pts=1.0, equity_usd=20.0)
    a = S.flow_capacity_ceiling(capture_frac=0.25, **kw)
    b = S.flow_capacity_ceiling(capture_frac=0.5, **kw)
    assert b.gross_usd == pytest.approx(2 * a.gross_usd)


# --------------------------------------------------------------------------
# Simulator invariants
# --------------------------------------------------------------------------
def _flat_path(n=2000, level=40.0):
    return np.full(n, level), np.arange(n) * (1.0 / 60.0)  # 1-minute bars in hours


def test_sim_respects_inventory_cap():
    idx, ts = _flat_path()
    cfg = S.SimConfig(name="cap", arrivals_per_day=5000.0, max_abs_inventory=0.3,
                      require_inside_touch=False, quote_size=0.1, seed=1)
    r = S.simulate_mm(idx, ts, cfg)
    assert r.n_fills > 0
    assert r.max_abs_inventory <= cfg.max_abs_inventory + 1e-9
    assert abs(r.end_inventory) <= cfg.max_abs_inventory + 1e-9


def test_sim_charges_maker_fees():
    idx, ts = _flat_path()
    cfg = S.SimConfig(name="fees", arrivals_per_day=2000.0, require_inside_touch=False, seed=2)
    r = S.simulate_mm(idx, ts, cfg)
    assert r.n_fills > 0
    assert r.fees_usd > 0
    assert r.fees_usd == pytest.approx(r.notional_traded_usd * D.MAKER_FEE, rel=1e-9)
    assert r.net_pnl_usd == pytest.approx(r.gross_pnl_usd - r.fees_usd, rel=1e-9)


def test_sim_inside_touch_blocks_fills_when_uncompetitive():
    """Quoting outside a wide resting book must yield zero flow."""
    idx, ts = _flat_path(level=40.0)
    # our quotes at 40 +/- 0.5 are INSIDE 35.2/44.0 -> fills allowed
    cfg_in = S.SimConfig(name="in", arrivals_per_day=3000.0, half_width_pts=0.5,
                         require_inside_touch=True, seed=4)
    r_in = S.simulate_mm(idx, ts, cfg_in, resting_bid=35.2, resting_ask=44.0)
    assert r_in.n_fills > 0
    # a huge width puts us outside the resting book -> no flow at all
    cfg_out = S.SimConfig(name="out", arrivals_per_day=3000.0, half_width_pts=20.0,
                          require_inside_touch=True, seed=4)
    r_out = S.simulate_mm(idx, ts, cfg_out, resting_bid=35.2, resting_ask=44.0)
    assert r_out.n_fills == 0
    assert r_out.net_pnl_usd == pytest.approx(0.0)


def test_sim_zero_flow_is_zero_pnl():
    idx, ts = _flat_path()
    cfg = S.SimConfig(name="noflow", arrivals_per_day=0.0, seed=6)
    r = S.simulate_mm(idx, ts, cfg)
    assert r.n_fills == 0
    assert r.net_pnl_usd == pytest.approx(0.0)
    assert r.fees_usd == pytest.approx(0.0)


def test_sim_quotes_snap_to_tick_grid():
    idx, ts = _flat_path(level=40.03)
    cfg = S.SimConfig(name="tick", arrivals_per_day=4000.0, require_inside_touch=False,
                      use_forecast_anchor=False, seed=8)
    r = S.simulate_mm(idx, ts, cfg)
    assert r.n_fills > 0
    for f in r.fills:
        assert f["px"] / D.TICK == pytest.approx(round(f["px"] / D.TICK), abs=1e-6)


def test_sim_flat_market_tight_quotes_are_profitable():
    """Sanity: with no price risk, capturing spread must make money."""
    idx, ts = _flat_path()
    cfg = S.SimConfig(name="flat", arrivals_per_day=3000.0, half_width_pts=1.0,
                      aggressor_buy_frac=0.5, require_inside_touch=False,
                      use_forecast_anchor=False, max_abs_inventory=1.0, seed=9)
    r = S.simulate_mm(idx, ts, cfg)
    assert r.n_fills > 10
    assert r.net_pnl_usd > 0


def test_sim_trending_market_punishes_one_sided_flow():
    """Adverse selection must show up: index runs away from our fills."""
    n = 2000
    idx = np.linspace(40.0, 60.0, n)
    ts = np.arange(n) * (1.0 / 60.0)
    cfg = S.SimConfig(name="trend", arrivals_per_day=3000.0, half_width_pts=0.5,
                      aggressor_buy_frac=1.0, require_inside_touch=False,
                      use_forecast_anchor=False, max_abs_inventory=1.0, seed=10)
    r = S.simulate_mm(idx, ts, cfg, settle_value=60.0)
    assert r.n_fills > 0
    # forced short into a rising index
    assert r.end_inventory < 0
    assert r.net_pnl_usd < 0


def test_sim_requires_nontrivial_path():
    with pytest.raises(ValueError):
        S.simulate_mm(np.array([40.0]), np.array([0.0]), S.SimConfig(name="x"))


# --------------------------------------------------------------------------
# Options fallback fee reality
# --------------------------------------------------------------------------
def test_straddle_fee_uses_underlying_bps_when_premium_large():
    c = S.straddle_fee_reality(underlying_px=77000.0, straddle_premium_btc=0.05, n_hedges=0)
    # 3 bps of underlying = 23.1; 12.5% of half-premium = 0.025*77000*0.125 = 240 -> bps binds
    assert c.fee_per_leg_usd == pytest.approx(77000.0 * 3.0 / 1e4)


def test_straddle_fee_capped_by_premium_fraction_when_premium_tiny():
    c = S.straddle_fee_reality(underlying_px=77000.0, straddle_premium_btc=0.0002, n_hedges=0)
    cap = (0.0002 / 2) * 77000.0 * 0.125
    assert c.fee_per_leg_usd == pytest.approx(cap)
    assert c.fee_per_leg_usd < 77000.0 * 3.0 / 1e4


def test_straddle_hedging_increases_cost_and_breakeven():
    kw = dict(underlying_px=77000.0, straddle_premium_btc=0.035, vega_per_vol_pp_usd=60.0)
    a = S.straddle_fee_reality(n_hedges=0, **kw)
    b = S.straddle_fee_reality(n_hedges=24, **kw)
    assert b.total_cost_usd > a.total_cost_usd
    assert b.vol_pp_needed_to_break_even > a.vol_pp_needed_to_break_even


# --------------------------------------------------------------------------
# Book sample loading
# --------------------------------------------------------------------------
def test_load_book_samples_computes_spread_stats(tmp_path):
    p = tmp_path / "s.jsonl"
    rows = [
        {"instrument_name": "X", "best_bid": 35.2, "best_ask": 44.0,
         "best_bid_amt": 78.2, "best_ask_amt": 1.0, "bids": [[35.2, 78.2]],
         "asks": [[44.0, 1.0]], "index_price": 42.5, "mark_price": 40.3},
        {"instrument_name": "X", "best_bid": 35.2, "best_ask": 44.0,
         "best_bid_amt": 78.2, "best_ask_amt": 1.0, "bids": [[35.2, 78.2]],
         "asks": [[44.0, 1.0]], "index_price": 42.5, "mark_price": 40.3},
        {"instrument_name": "X", "error": "boom"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    st = D.load_book_samples(p)["X"]
    assert st.n == 3
    assert st.errors == 1
    assert st.two_sided == 2
    assert len(st.distinct_l1) == 1  # a frozen book
    assert st.spread_pts == [pytest.approx(8.8), pytest.approx(8.8)]


def test_load_book_samples_missing_file_is_empty(tmp_path):
    assert D.load_book_samples(tmp_path / "nope.jsonl") == {}


def test_fee_and_contract_constants_match_exchange():
    """Guard against silently drifting from the venue spec we researched."""
    assert D.MAKER_FEE == 0.00015
    assert D.TAKER_FEE == 0.00035
    assert D.TICK == 0.1
    assert D.CONTRACT_SIZE == 0.1
    assert D.MIN_TRADE_AMOUNT == 0.1
    assert D.FRONT == "BTCDVOL_USDC-26AUG26"
