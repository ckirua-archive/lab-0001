"""Tests for peeling own size off BBO before join-touch."""

from __future__ import annotations

from kraken_mm.strategy.external_bbo import (
    at_displayed_touch,
    own_touch_sizes,
    peel_own_bbo,
)


def test_peel_own_ask_when_sole_at_touch():
    bids = [(78472.0, 0.0001), (78428.0, 1.1367), (78002.0, 0.96)]
    asks = [(78640.0, 0.0001), (78780.0, 1.1367), (79268.0, 2.4)]
    own_buys = {78472.0: 0.0001}
    own_sells = {78640.0: 0.0001}
    bid, ask = peel_own_bbo(
        bids, asks, own_buys=own_buys, own_sells=own_sells, tick=1.0
    )
    assert bid == 78428.0
    assert ask == 78780.0


def test_peel_keeps_level_when_others_share_touch():
    bids = [(78428.0, 1.2)]
    asks = [(78780.0, 1.1367)]
    own_buys = {78428.0: 0.0001}
    own_sells = {78780.0: 0.0001}
    bid, ask = peel_own_bbo(
        bids, asks, own_buys=own_buys, own_sells=own_sells, tick=1.0
    )
    assert bid == 78428.0
    assert ask == 78780.0


def test_own_touch_detection():
    resting = [
        {"side": "buy", "limitPrice": 78472.0, "size": 0.0001},
        {"side": "sell", "limitPrice": 78640.0, "size": 0.0001},
    ]
    buys, sells = own_touch_sizes(resting, tick=1.0)
    on_bid, on_ask = at_displayed_touch(
        bid=78472.0, ask=78640.0, own_buys=buys, own_sells=sells, tick=1.0
    )
    assert on_bid and on_ask
    on_bid2, on_ask2 = at_displayed_touch(
        bid=78400.0, ask=78780.0, own_buys=buys, own_sells=sells, tick=1.0
    )
    assert not on_bid2 and not on_ask2


def test_inside_resting_triggers_peel_target():
    """Resting ask below ticker ask must still peel to external (not stay cut)."""
    from kraken_mm.strategy.external_bbo import peel_own_bbo

    bids = [(73515.0, 0.001)]
    asks = [(77544.0, 5.7), (78548.0, 0.001)]
    own_buys = {73508.0: 0.0001}
    own_sells = {77061.0: 0.0001}  # inside book ask
    bid, ask = peel_own_bbo(bids, asks, own_buys=own_buys, own_sells=own_sells, tick=1.0)
    assert ask == 77544.0
    assert bid == 73515.0
