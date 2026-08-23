"""Unit tests for Avellaneda–Stoikov inventory / reservation helpers."""

from __future__ import annotations

import math

from deribit_mm.strategy.inventory import (
    BP,
    DEFAULT_GAMMA,
    DEFAULT_HORIZON_S,
    DEFAULT_KAPPA,
    DEFAULT_MAX_SHIFT_BPS,
    DEFAULT_Q_CAP,
    ReservationParams,
    as_halves_fee_floor_clamp,
    combined_inventory_q,
    join_half_spread_bps,
    optimal_half_spread,
    reservation_price,
)


def test_reservation_long_inventory_below_mid():
    params = ReservationParams(gamma=0.1, kappa=1.5, q_cap=2.0, max_shift_bps=50.0)
    mid = 50_000.0
    q = combined_inventory_q(
        local_btc=0.0002,
        net_delta_btc=0.0001,
        equity_btc=0.001,
        soft_btc=0.0006,
    )
    assert q > 0.0
    r = reservation_price(mid, q, sigma=0.40, T=1.0 / (365 * 24), params=params)
    assert r < mid
    assert math.isfinite(r)


def test_reservation_short_inventory_above_mid():
    params = ReservationParams()
    mid = 50_000.0
    q = combined_inventory_q(-0.0002, -0.0001, 0.001, 0.0006)
    assert q < 0.0
    r = reservation_price(mid, q, sigma=0.40, T=1.0 / (365 * 24), params=params)
    assert r > mid


def test_optimal_half_spread_never_undercuts_fee_floor():
    params = ReservationParams(gamma=0.1, kappa=1.5)
    # Tiny vol/horizon → AS term small; fee floor must win.
    hs = optimal_half_spread(sigma=0.0, T=0.0, fee_floor_bps=2.0, params=params)
    assert hs >= 2.0
    hs2 = optimal_half_spread(sigma=0.01, T=1e-9, fee_floor_bps=5.0, params=params)
    assert hs2 >= 5.0


def test_join_half_spread_fee_floor_on_tight_book():
    # book 0.14 bps → half 0.07 + 1.0 buffer = 1.07 < fee 2.5 → floor
    assert abs(join_half_spread_bps(2.5, 0.14, 1.0) - 2.5) < 1e-12


def test_join_half_spread_widens_with_book():
    # book 8 → half 4 + 1 = 5 > fee 2.5
    assert abs(join_half_spread_bps(2.5, 8.0, 1.0) - 5.0) < 1e-12


def test_join_half_independent_of_as_optimal():
    """join half ignores γ·σ²·T; AS-optimal at γ=1 / T=7d is much wider."""
    params = ReservationParams(gamma=1.0, kappa=5000.0, horizon_s=604800.0)
    as_bps = optimal_half_spread(0.40, params.horizon_years(), 2.5, params)
    join_bps = join_half_spread_bps(2.5, 0.14, 1.0)
    assert join_bps == 2.5
    assert as_bps > 10.0
    assert join_bps < as_bps * 0.5


def test_as_halves_fee_floor_raises_under_floor_side():
    """Reservation skew can put bid inside fee floor vs mid → bid half widens."""
    mid = 70_000.0
    floor_bps = 2.5
    floor_abs = mid * floor_bps * BP
    # Short skew: r above mid; δ at fee floor → bid mid-distance < floor.
    skew_bps = 1.5
    r = mid * (1.0 + skew_bps * BP)
    half = floor_abs  # δ already at floor vs reservation
    bid_raw = r - half
    assert (mid - bid_raw) / mid * 1e4 < floor_bps - 1e-9  # under-floor without clamp

    half_bid, half_ask = as_halves_fee_floor_clamp(mid, r, half, floor_bps)
    bid = r - half_bid
    ask = r + half_ask
    assert (mid - bid) / mid * 1e4 >= floor_bps - 1e-9
    assert (ask - mid) / mid * 1e4 >= floor_bps - 1e-9
    # Aggressive bid widened; passive ask unchanged (already above floor).
    assert half_bid > half + 1e-12
    assert abs(half_ask - half) < 1e-12


def test_as_halves_fee_floor_above_floor_unchanged():
    """Symmetric / wide δ → both halves pass through unchanged."""
    mid = 70_000.0
    r = mid
    half = mid * 5.0 * BP  # 5 bps > 2.5 floor
    half_bid, half_ask = as_halves_fee_floor_clamp(mid, r, half, 2.5)
    assert abs(half_bid - half) < 1e-12
    assert abs(half_ask - half) < 1e-12


def test_as_halves_fee_floor_skew_asymmetric_both_ge_floor():
    """Long inventory skew: ask is aggressive; both sides stay ≥ floor vs mid."""
    mid = 70_000.0
    floor_bps = 2.5
    floor_abs = mid * floor_bps * BP
    skew_bps = 1.2
    r = mid * (1.0 - skew_bps * BP)  # long → r < mid
    half = floor_abs
    half_bid, half_ask = as_halves_fee_floor_clamp(mid, r, half, floor_bps)
    bid = r - half_bid
    ask = r + half_ask
    bid_bps = (mid - bid) / mid * 1e4
    ask_bps = (ask - mid) / mid * 1e4
    assert bid_bps >= floor_bps - 1e-9
    assert ask_bps >= floor_bps - 1e-9
    # Still asymmetric: passive bid deeper than aggressive ask.
    assert bid_bps > ask_bps + 0.5
    assert half_ask > half + 1e-12  # ask widened to floor
    assert abs(half_bid - half) < 1e-12  # bid already deep


def test_finite_at_sigma_zero():
    params = ReservationParams()
    mid = 50_000.0
    r = reservation_price(mid, q=1.0, sigma=0.0, T=1.0, params=params)
    assert r == mid
    assert math.isfinite(r)
    hs = optimal_half_spread(sigma=0.0, T=1.0, fee_floor_bps=2.0, params=params)
    assert math.isfinite(hs)
    assert hs >= 2.0


def test_combined_inventory_q_scales():
    # local 0.0002 / 0.001 + net 0.0003 / 0.0006 = 0.2 + 0.5 = 0.7
    q = combined_inventory_q(0.0002, 0.0003, 0.001, 0.0006)
    assert abs(q - 0.7) < 1e-12
    # soft <= 0 → fall back to equity for portfolio term
    q2 = combined_inventory_q(0.0002, 0.0003, 0.001, 0.0)
    assert abs(q2 - (0.0002 / 0.001 + 0.0003 / 0.001)) < 1e-12
    assert combined_inventory_q(0.1, 0.1, 0.0, 0.0) == 0.0


def test_q_cap_and_max_shift(monkeypatch):
    params = ReservationParams(gamma=10.0, q_cap=0.5, max_shift_bps=10.0)
    mid = 50_000.0
    # Huge q + gamma would blow through without caps
    r = reservation_price(mid, q=100.0, sigma=1.0, T=1.0, params=params)
    assert math.isfinite(r)
    # max shift 10 bps → |r-mid|/mid <= 10e-4
    assert abs(r - mid) / mid <= 10.0 * 1e-4 + 1e-12


def test_reservation_params_from_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_AS_GAMMA", "0.25")
    monkeypatch.setenv("DERIBIT_MM_AS_KAPPA", "2.0")
    monkeypatch.setenv("DERIBIT_MM_AS_HORIZON_S", "1800")
    monkeypatch.setenv("DERIBIT_MM_AS_Q_CAP", "1.5")
    monkeypatch.setenv("DERIBIT_MM_AS_MAX_SHIFT_BPS", "25")
    p = ReservationParams.from_env()
    assert p.gamma == 0.25
    assert p.kappa == 2.0
    assert p.horizon_s == 1800.0
    assert p.q_cap == 1.5
    assert p.max_shift_bps == 25.0


def test_reservation_params_from_env_defaults(monkeypatch):
    for key in (
        "DERIBIT_MM_AS_GAMMA",
        "DERIBIT_MM_AS_KAPPA",
        "DERIBIT_MM_AS_HORIZON_S",
        "DERIBIT_MM_AS_Q_CAP",
        "DERIBIT_MM_AS_MAX_SHIFT_BPS",
    ):
        monkeypatch.delenv(key, raising=False)
    p = ReservationParams.from_env()
    assert p.gamma == DEFAULT_GAMMA
    assert p.kappa == DEFAULT_KAPPA
    assert p.horizon_s == DEFAULT_HORIZON_S
    assert p.q_cap == DEFAULT_Q_CAP
    assert p.max_shift_bps == DEFAULT_MAX_SHIFT_BPS
    assert p.horizon_years() == DEFAULT_HORIZON_S / (365 * 24 * 3600)
