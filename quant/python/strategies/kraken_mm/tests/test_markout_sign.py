"""Sign convention + Kraken fee_bps units for fill markouts."""

from __future__ import annotations

from kraken_mm.markout import fee_bps_from_row, signed_markout_bps


def test_signed_markout_maker_buy_profits_if_mid_rises() -> None:
    assert abs(signed_markout_bps(side="buy", mid_at_fill=100.0, mid_later=100.1) - 10.0) < 1e-9
    assert abs(signed_markout_bps(side="buy", mid_at_fill=100.0, mid_later=99.9) + 10.0) < 1e-9


def test_signed_markout_maker_sell_profits_if_mid_falls() -> None:
    assert abs(signed_markout_bps(side="sell", mid_at_fill=100.0, mid_later=99.9) - 10.0) < 1e-9
    assert abs(signed_markout_bps(side="sell", mid_at_fill=100.0, mid_later=100.1) + 10.0) < 1e-9


def test_fee_bps_kraken_usd_over_notional() -> None:
    # maker fee ~2 bps: $0.001 on 0.002 ETH @ 2500
    row = {"fee": 0.001, "amount": 0.002, "price": 2500.0}
    got = fee_bps_from_row(row)
    assert got is not None
    assert abs(got - 2.0) < 1e-9


def test_fee_bps_does_not_divide_fee_by_coin_alone() -> None:
    row = {"fee": 0.001, "amount_btc": 0.002, "price": 2500.0}
    got = fee_bps_from_row(row)
    assert got is not None
    assert got < 100.0  # old bug was ~5000
