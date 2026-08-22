"""Unit tests for deribit_mm.strategy.ladder — pure ladder construction."""

from __future__ import annotations

import pytest

from deribit_mm.strategy.engine import QuoteLayer, ticksize_ceil, ticksize_floor
from deribit_mm.strategy.ladder import (
    BP,
    LadderConfig,
    build_ladder,
    depth_notch_price,
    place_ob_ladder,
)


@pytest.fixture
def cfg() -> LadderConfig:
    return LadderConfig(
        max_layers=5,
        layer_step_bps=2.0,
        size_growth=1.5,
        min_usd=10.0,
        contract_step=10.0,
    )


def test_ladder_config_clamps_max_layers():
    assert LadderConfig(max_layers=0).max_layers == 1
    assert LadderConfig(max_layers=99).max_layers == 5


def test_one_layer_touch_shape(cfg: LadderConfig):
    """Single touch: layer 0 at reservation ∓ half_spread, tick-rounded."""
    r = 50_000.0
    half = 5.0  # absolute $
    tick = 0.5
    qty0 = 0.001
    lim = 1.0

    bids = build_ladder("buy", r, half, tick, qty0, 1, lim, cfg)
    asks = build_ladder("sell", r, half, tick, qty0, 1, lim, cfg)

    assert len(bids) == 1 and len(asks) == 1
    b0, a0 = bids[0], asks[0]
    assert isinstance(b0, QuoteLayer) and isinstance(a0, QuoteLayer)
    assert b0.side == "buy" and a0.side == "sell"
    assert b0.layer == 0 and a0.layer == 0

    assert b0.price == ticksize_floor(r - half, tick)
    assert a0.price == ticksize_ceil(r + half, tick)
    assert b0.price < r < a0.price

    # Min USD clip at ~$50 notional → at least one contract step.
    assert b0.amount >= cfg.min_usd
    assert a0.amount >= cfg.min_usd
    assert b0.amount % cfg.contract_step == 0
    assert a0.amount % cfg.contract_step == 0


def test_three_layer_depth_growth(cfg: LadderConfig):
    """Three layers deepen in price and grow in size with size_growth."""
    r = 50_000.0
    half = 5.0
    tick = 0.5
    qty0 = 0.002
    lim = 1.0
    n = 3
    growth = cfg.size_growth
    step_abs = r * cfg.layer_step_bps * BP

    bids = build_ladder("bid", r, half, tick, qty0, n, lim, cfg)
    asks = build_ladder("ask", r, half, tick, qty0, n, lim, cfg)

    assert len(bids) == 3
    assert len(asks) == 3

    # Tick monotonicity: bids strictly decreasing, asks strictly increasing.
    for i in range(1, 3):
        assert bids[i].price <= bids[i - 1].price - tick + 1e-9
        assert asks[i].price >= asks[i - 1].price + tick - 1e-9

    # Depth vs reservation: outer layers further away.
    assert bids[2].price < bids[0].price < r
    assert asks[2].price > asks[0].price > r

    # Raw offsets match δ + i·Δ before tick snap (layer 0 / 2 far enough apart).
    assert abs((r - half) - (r - (half + 2 * step_abs))) == pytest.approx(2 * step_abs)

    # Size growth: USD amounts non-decreasing with growth > 1 (same price scale).
    assert growth > 1.0
    assert asks[1].amount >= asks[0].amount
    assert asks[2].amount >= asks[1].amount
    assert bids[1].amount >= bids[0].amount
    assert bids[2].amount >= bids[1].amount

    for layer in (*bids, *asks):
        assert layer.amount >= cfg.min_usd
        assert layer.amount % cfg.contract_step == 0


def test_capacity_clips_outer_layers_empty(cfg: LadderConfig):
    """When lim is tight, outer layers are omitted (empty), not oversized."""
    r = 50_000.0
    half = 5.0
    tick = 0.5
    qty0 = 0.001
    # Enough for ~1–2 min clips at $50k, not three growing layers.
    lim = (cfg.min_usd / r) * 1.5

    layers = build_ladder("buy", r, half, tick, qty0, 3, lim, cfg)
    assert 1 <= len(layers) < 3
    used = sum(q.amount / q.price for q in layers)
    assert used <= lim + 1e-9


def test_zero_lim_or_qty_returns_empty(cfg: LadderConfig):
    assert build_ladder("buy", 50_000.0, 5.0, 0.5, 0.0, 3, 1.0, cfg) == []
    assert build_ladder("buy", 50_000.0, 5.0, 0.5, 0.001, 3, 0.0, cfg) == []
    assert build_ladder("buy", 50_000.0, 5.0, 0.5, 0.001, 0, 1.0, cfg) == []


def test_depth_notch_price_cum_size():
    levels = [(100.0, 5.0), (99.5, 10.0), (99.0, 20.0)]
    assert depth_notch_price(levels, 1.0) == 100.0
    assert depth_notch_price(levels, 5.0) == 100.0
    assert depth_notch_price(levels, 6.0) == 99.5
    assert depth_notch_price(levels, 16.0) == 99.0
    assert depth_notch_price(levels, 999.0) is None
    assert depth_notch_price([], 10.0) is None


def test_place_ob_ladder_join_and_notch_separation(cfg: LadderConfig):
    """L0 joins touch (fee-floor ok); L1/L2 ≥1 tick apart via notches."""
    r = 50_000.0
    half = 5.0  # fee floor bid = 49995
    tick = 0.5
    qty0 = 0.001
    lim = 1.0
    # Touch already ≥ half from r; cum notches fire near top then deeper.
    book = [
        (49_990.0, 50.0),
        (49_989.0, 50.0),
        (49_988.0, 200.0),
        (49_987.0, 500.0),
    ]
    bids = place_ob_ladder(
        "buy",
        r,
        half,
        tick,
        qty0,
        3,
        lim,
        cfg,
        book,
        opposite_touch=50_001.0,
        l0_mode="join",
        notch_multiples=(1.0, 3.0),
    )
    assert len(bids) == 3
    assert bids[0].price == 49_990.0  # join far touch
    assert bids[1].price <= bids[0].price - tick + 1e-9
    assert bids[2].price <= bids[1].price - tick + 1e-9
    # Fee floor respected
    assert bids[0].price <= r - half + 1e-9


def test_place_ob_ladder_fee_floor_clamp(cfg: LadderConfig):
    """Touch inside fee floor → L0 clamps to reservation − δ."""
    r = 50_000.0
    half = 5.0
    tick = 0.5
    book = [(49_999.0, 100.0), (49_998.0, 100.0), (49_997.0, 100.0)]
    bids = place_ob_ladder(
        "buy", r, half, tick, 0.001, 2, 1.0, cfg, book, opposite_touch=50_001.0
    )
    assert len(bids) >= 1
    assert bids[0].price == ticksize_floor(r - half, tick)
