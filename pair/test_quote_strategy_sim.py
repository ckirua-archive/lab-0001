import pytest

from quote_strategy_sim import Fill, metrics


def test_metrics_compounds_raw_fill_returns_and_drawdown():
    fills = [
        Fill(0, 1, 2, 1, 1.1, 0.1, "target"),
        Fill(3, 4, 5, 1, 0.9, -0.1, "stop"),
    ]
    result = metrics(fills)
    assert result["trades"] == 2
    assert result["cumulative"] == pytest.approx(-0.01)
    assert result["max_drawdown"] == pytest.approx(-0.1)
