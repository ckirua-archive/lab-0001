import numpy as np

from pair_research import BacktestConfig, backtest, walk_forward_residuals


def test_walk_forward_residuals_do_not_use_current_bar_in_fit():
    btc = np.linspace(0.0, 1.0, 12)
    hype = 2.0 * btc + 0.001 * np.sin(np.arange(len(btc)))
    hype[-1] += 1.0
    beta, residual, zscore = walk_forward_residuals(btc, hype, lookback_bars=6)
    assert np.isclose(beta[-1], 2.0, atol=0.01)
    assert residual[-1] > 0.9
    assert zscore[-1] > 1.0


def test_backtest_charges_all_four_leg_turnover_costs():
    # HYPE jumps, signal enters at the next bar, and reversion closes after that.
    btc = np.linspace(0.0, 1.0, 12)
    hype = 2.0 * btc + 0.001 * np.sin(np.arange(len(btc)))
    hype[9] += 1.0
    config = BacktestConfig(lookback_bars=8, entry_z=3.0, exit_z=2.0, stop_z=100.0, cost_bps_per_leg=10.0)
    trades = backtest(np.arange(len(btc)), btc, hype, config)
    assert len(trades) == 1
    assert trades[0].exit_reason == "mean_reversion"
    assert np.isclose(trades[0].gross_return - trades[0].net_return, 0.002)


def test_backtest_closes_an_open_position_at_end_of_data():
    btc = np.linspace(0.0, 1.0, 12)
    hype = 2.0 * btc + 0.001 * np.sin(np.arange(len(btc)))
    hype[9:] += 1.0
    config = BacktestConfig(lookback_bars=8, entry_z=3.0, exit_z=0.1, stop_z=1e9)
    trades = backtest(np.arange(len(btc)), btc, hype, config)
    assert len(trades) == 1
    assert trades[0].exit_reason == "end_of_data"
    assert trades[0].exit_ts == 11
