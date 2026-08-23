from pair_research import Trade
from experiments import split_trades


def trade(entry_ts: int, exit_ts: int) -> Trade:
    return Trade(entry_ts, exit_ts, 1, 2.0, 0.0, 0.01, 0.002, "mean_reversion")


def test_split_excludes_crossing_trades_from_selection_and_holdout():
    training, holdout = split_trades(
        [trade(1, 4), trade(4, 6), trade(6, 8)],
        split_ts=5,
    )
    assert [item.entry_ts for item in training] == [1]
    assert [item.entry_ts for item in holdout] == [6]
