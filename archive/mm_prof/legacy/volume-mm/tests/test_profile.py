from __future__ import annotations

from hashlib import sha256
from math import sqrt

import numpy as np
import pytest

from volume_mm.constants import MarketType
from volume_mm.models import Profile, Trade, VwapBands
from volume_mm.profile import profile, raw_profile, rolling_vwap, session_profile, vwap


_SOURCE = "https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2024-01-01.zip"
_SHA256 = sha256(b"profile fixture").hexdigest()


def _trade(time_ms: int, price: float, quantity: float, trade_id: int) -> Trade:
    return Trade(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file=_SOURCE,
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=trade_id,
        price=price,
        is_buyer_maker=False,
        base_qty=quantity,
    )


def test_profile_has_ascending_histogram_poc_and_seventy_percent_value_area() -> None:
    trades = (
        _trade(1_000, 102.0, 2.0, 1),
        _trade(1_001, 100.0, 3.0, 2),
        _trade(1_002, 101.0, 5.0, 3),
    )

    result = profile(trades, "regular")

    assert isinstance(result, Profile)
    assert result.price_base_qty == ((100.0, 3.0), (101.0, 5.0), (102.0, 2.0))
    assert result.total_base_qty == 10.0
    assert sum(volume for _, volume in result.price_base_qty) == result.total_base_qty
    assert result.poc_price == 101.0
    # POC volume is five; deterministic left expansion adds three and reaches 70%.
    assert (result.value_area_low_price, result.value_area_high_price) == (100.0, 101.0)


def test_poc_and_value_area_ties_choose_lower_price() -> None:
    levels = raw_profile(np.array([103.0, 101.0, 102.0]), np.array([5.0, 5.0, 1.0]))

    assert levels.poc_price == 101.0
    assert levels.value_area_low_price == 101.0
    assert levels.value_area_high_price == 103.0


def test_weighted_vwap_and_population_bands() -> None:
    trades = (_trade(1_000, 100.0, 1.0, 1), _trade(1_001, 110.0, 3.0, 2))

    result = vwap(trades, "session", band_stddev_multipliers=(1.0, 2.0))

    assert isinstance(result, VwapBands)
    assert result.vwap_price == 107.5
    assert result.weighted_price_stddev == pytest.approx(sqrt(18.75))
    assert result.base_qty == 4.0
    assert result.lower_band_prices == pytest.approx((107.5 - sqrt(18.75), 107.5 - 2 * sqrt(18.75)))
    assert result.upper_band_prices == pytest.approx((107.5 + sqrt(18.75), 107.5 + 2 * sqrt(18.75)))


def test_session_and_rolling_vwap_do_not_include_future_observations() -> None:
    trades = (
        _trade(1_000, 100.0, 1.0, 1),
        _trade(1_001, 110.0, 1.0, 2),
        _trade(2_001, 1_000.0, 1.0, 3),
    )

    session = session_profile(trades, "first-session", 1_000, 1_001)
    rolling = rolling_vwap(trades, 1_000, "rolling", band_stddev_multipliers=())

    assert session.total_base_qty == 2.0
    assert session.poc_price == 100.0
    assert len(rolling) == 3
    assert rolling[1].vwap_price == 105.0
    assert rolling[1].window_end_time_ms == 1_001
    assert rolling[2].vwap_price == 1_000.0


def test_zero_total_volume_is_rejected() -> None:
    trades = (_trade(1_000, 100.0, 0.0, 1),)

    with pytest.raises(ValueError, match="total volume"):
        profile(trades, "empty-flow")
    with pytest.raises(ValueError, match="total volume"):
        vwap(trades, "empty-flow")
