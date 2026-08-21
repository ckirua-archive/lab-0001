"""Unit tests for sim-only fill matching (touch slack)."""

from __future__ import annotations

from deribit_mm.strategy.sim_fills import (
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)


def test_strict_cross_ask_and_bid() -> None:
    assert aggressor_hits_quote(
        trade_side="buy", trade_px=100.0, quote_px=100.0, tick=0.5, slack_ticks=0.0
    )
    assert not aggressor_hits_quote(
        trade_side="buy", trade_px=99.5, quote_px=100.0, tick=0.5, slack_ticks=0.0
    )
    assert aggressor_hits_quote(
        trade_side="sell", trade_px=100.0, quote_px=100.0, tick=0.5, slack_ticks=0.0
    )
    assert not aggressor_hits_quote(
        trade_side="sell", trade_px=100.5, quote_px=100.0, tick=0.5, slack_ticks=0.0
    )


def test_slack_reaches_fee_floor_quote_behind_touch() -> None:
    # 1-tick book: trade lifts ask at 100000.5; our ask ~1bp behind mid.
    mid = 100_000.0
    tick = 0.5
    trade_ask = mid + tick  # join touch
    our_ask = mid * (1.0 + 1e-4)  # +1bp ≈ +10 USD ≈ 20 ticks
    slack = default_fee_floor_slack_ticks(mid, tick, half_spread_bps=1.0, pad_ticks=5.0)
    assert slack >= 20.0
    assert aggressor_hits_quote(
        trade_side="buy",
        trade_px=trade_ask,
        quote_px=our_ask,
        tick=tick,
        slack_ticks=slack,
    )
    assert not aggressor_hits_quote(
        trade_side="buy",
        trade_px=trade_ask,
        quote_px=our_ask,
        tick=tick,
        slack_ticks=0.0,
    )


def test_slack_bid_side_symmetric() -> None:
    mid = 100_000.0
    tick = 0.5
    trade_bid = mid - tick
    our_bid = mid * (1.0 - 2e-4)  # -2bp
    slack = default_fee_floor_slack_ticks(mid, tick, half_spread_bps=2.0, pad_ticks=5.0)
    assert aggressor_hits_quote(
        trade_side="sell",
        trade_px=trade_bid,
        quote_px=our_bid,
        tick=tick,
        slack_ticks=slack,
    )


def test_unknown_side_never_hits() -> None:
    assert not aggressor_hits_quote(
        trade_side="mid", trade_px=100.0, quote_px=100.0, tick=0.5, slack_ticks=100.0
    )


def test_default_slack_scales_with_mid() -> None:
    lo = default_fee_floor_slack_ticks(50_000.0, 0.5, half_spread_bps=2.0, pad_ticks=0.0)
    hi = default_fee_floor_slack_ticks(100_000.0, 0.5, half_spread_bps=2.0, pad_ticks=0.0)
    assert abs(hi - 2 * lo) < 1e-9


def test_apply_aggressor_fills_ask_with_slack() -> None:
    from deribit_mm.strategy.sim_fills import apply_aggressor_to_quotes

    mid = 100_000.0
    tick = 0.5
    slack = default_fee_floor_slack_ticks(mid, tick, half_spread_bps=2.0, pad_ticks=5.0)
    asks = [(0, mid * (1.0 + 1e-4), 10.0)]  # +1bp
    fills, bids, asks_left = apply_aggressor_to_quotes(
        instrument="BTC-PERPETUAL",
        trade_side="buy",
        trade_px=mid + tick,
        trade_sz=10.0,
        trade_ts=1.0,
        trade_id="t1",
        bids=[],
        asks=asks,
        tick=tick,
        slack_ticks=slack,
    )
    assert len(fills) == 1
    assert fills[0].side == "sell"
    assert fills[0].amount == 10.0
    assert asks_left == []
    assert bids == []


def test_sim_fill_to_ch_row_tags_sim_src() -> None:
    from deribit_mm.strategy.sim_fills import SimFill, sim_fill_to_ch_row

    row = sim_fill_to_ch_row(
        SimFill(
            instrument="BTC-PERPETUAL",
            side="buy",
            price=100_000.0,
            amount=10.0,
            amount_btc=0.0001,
            ts=1.5,
            trade_id="abc",
            layer=0,
            aggressor_side="sell",
            aggressor_px=99_999.5,
        ),
        src="sim",
        maker_fee_bps=1.5,
        strategy_id="paper-cartea",
    )
    assert row["src"] == "sim"
    assert row["trade_id"].startswith("sim:paper-cartea:")
    assert row["liquidity"] == "M"
    assert abs(float(row["fee_est_btc"]) - 0.0001 * 1.5e-4) < 1e-15
