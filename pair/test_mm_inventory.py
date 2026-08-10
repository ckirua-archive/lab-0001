import pytest
from mm_inventory import RiskConfig, plan


def test_leverage_cap_limits_hundred_usdc_book():
    result = plan(40.0, 0.005, 0.0, RiskConfig())
    assert result.max_notional == 200.0
    assert result.max_inventory_base == 5.0
    assert result.bid_size == result.ask_size == 1.0


def test_inventory_skew_suppresses_risk_increasing_quote():
    result = plan(40.0, 0.005, 2.5, RiskConfig())
    assert result.inventory_fraction == pytest.approx(0.5)
    assert result.bid_size == pytest.approx(0.5)
    assert result.ask_size == 1.0


def test_volatility_can_bind_before_leverage():
    result = plan(40.0, 0.05, 0.0, RiskConfig())
    assert result.max_notional == pytest.approx(60.0)
