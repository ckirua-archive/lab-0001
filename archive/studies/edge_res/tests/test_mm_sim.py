from bisect import bisect_left, bisect_right

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.mm_sim import MmSimulationConfig, simulate_mm

UTC = timezone.utc
TS = pl.Datetime("us", time_zone="UTC")
BASE = datetime(2025, 5, 1, 12, tzinfo=UTC)


def _trades(*entries: tuple[int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(entries),
            "ts": [BASE + timedelta(seconds=seconds) for seconds, _ in entries],
            "price": [price for _, price in entries],
            "quantity": [1.0] * len(entries),
        },
        schema={"symbol": pl.String, "ts": TS, "price": pl.Float64, "quantity": pl.Float64},
    )


def _decisions(*entries: tuple[int, float, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(entries),
            "ts": [BASE + timedelta(seconds=seconds) for seconds, _, _ in entries],
            "bid_offset": [bid for _, bid, _ in entries],
            "ask_offset": [ask for _, _, ask in entries],
        },
        schema={"symbol": pl.String, "ts": TS, "bid_offset": pl.Float64, "ask_offset": pl.Float64},
    )


def _config(**overrides: float) -> MmSimulationConfig:
    values = {
        "maker_fee_rate": 0.0,
        "terminal_taker_cost_rate": 0.0,
        "max_inventory": 10.0,
        "quote_size": 1.0,
    }
    values.update(overrides)
    return MmSimulationConfig(**values)


def test_bid_and_ask_only_fill_on_later_trade_throughs() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 99.0), (70, 101.0)),
        _decisions((60, 0.01, 0.01)),
        _config(),
    )
    row = result.ledger.row(0, named=True)
    assert row["fair_price"] == 100.0
    assert row["bid_price"] == 99.0
    assert row["ask_price"] == 101.0
    assert row["bid_filled"] is True
    assert row["ask_filled"] is True
    assert row["bid_fill_ts"] == BASE + timedelta(seconds=61)
    assert row["ask_fill_ts"] == BASE + timedelta(seconds=70)


def test_each_side_is_capped_to_one_fill_per_interval() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 98.0), (62, 97.0), (63, 96.0)),
        _decisions((60, 0.01, 0.5)),
        _config(),
    )
    row = result.ledger.row(0, named=True)
    assert row["bid_filled"] is True
    assert row["bid_fill_ts"] == BASE + timedelta(seconds=61)
    assert row["bid_fill_quantity"] == 1.0
    assert result.summary["bid_fills"] == 1


def test_inventory_cap_blocks_another_bid_fill() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 99.0), (121, 98.0)),
        _decisions((60, 0.01, 0.5), (120, 0.01, 0.5)),
        _config(max_inventory=1.0),
    )
    first, second = result.ledger.iter_rows(named=True)
    assert first["bid_filled"] is True
    assert first["inventory_after_fills"] == 1.0
    assert second["bid_filled"] is False
    assert second["inventory_after_fills"] == 1.0
    assert result.summary["bid_fills"] == 1


def test_maker_fee_is_debited_from_cash_and_reported() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 99.0)),
        _decisions((60, 0.01, 0.5)),
        _config(maker_fee_rate=0.01),
    )
    row = result.ledger.row(0, named=True)
    assert row["bid_maker_fee"] == pytest.approx(0.99)
    assert row["cash_after_fills"] == pytest.approx(-99.99)
    assert result.summary["maker_fees"] == pytest.approx(0.99)
    assert result.summary["net_pnl"] == pytest.approx(-0.99)


def test_terminal_inventory_is_forced_closed_at_final_trade_with_penalty() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 99.0), (70, 110.0)),
        _decisions((60, 0.01, 0.5)),
        _config(terminal_taker_cost_rate=0.01),
    )
    row = result.ledger.row(0, named=True)
    assert row["terminal_close_side"] == "sell"
    assert row["terminal_close_quantity"] == 1.0
    assert row["terminal_close_price"] == 110.0
    assert row["terminal_taker_cost"] == pytest.approx(1.1)
    assert row["inventory_after"] == 0.0
    assert result.summary["net_pnl"] == pytest.approx(9.9)


def test_no_future_trade_is_used_as_fair_or_fill_evidence() -> None:
    result = simulate_mm(
        _trades((10, 100.0), (20, 90.0)),
        _decisions((0, 0.01, 0.01)),
        _config(),
    )
    row = result.ledger.row(0, named=True)
    assert row["fair_price"] is None
    assert row["bid_price"] is None
    assert row["ask_price"] is None
    assert row["bid_filled"] is False
    assert row["ask_filled"] is False
    assert result.summary["fill_count"] == 0


def test_cash_inventory_conservation_identity_includes_terminal_cost() -> None:
    result = simulate_mm(
        _trades((0, 100.0), (61, 99.0), (70, 110.0)),
        _decisions((60, 0.01, 0.5)),
        _config(maker_fee_rate=0.001, terminal_taker_cost_rate=0.002),
    )
    summary = result.summary
    assert summary["net_pnl"] == pytest.approx(
        summary["mark_to_market_pnl"] - summary["terminal_taker_cost"]
    )
    assert summary["gross_pnl"] == pytest.approx(
        summary["net_pnl"] + summary["maker_fees"] + summary["terminal_taker_cost"]
    )
    assert summary["conservation_error"] == pytest.approx(0.0)


def test_rejects_non_utc_or_unsorted_inputs_and_invalid_parameters() -> None:
    local = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "ts": [datetime(2025, 5, 1, 12)],
            "price": [100.0],
            "quantity": [1.0],
        },
        schema={"symbol": pl.String, "ts": pl.Datetime("us"), "price": pl.Float64, "quantity": pl.Float64},
    )
    with pytest.raises(ValueError, match="UTC"):
        simulate_mm(local, _decisions((60, 0.01, 0.01)), _config())
    with pytest.raises(ValueError, match="sorted"):
        simulate_mm(_trades((61, 99.0), (0, 100.0)), _decisions((60, 0.01, 0.01)), _config())
    with pytest.raises(ValueError, match="maker_fee_rate"):
        simulate_mm(_trades((0, 100.0)), _decisions((60, 0.01, 0.01)), _config(maker_fee_rate=-0.01))


def _reference_trace(
    trades: pl.DataFrame, decisions: pl.DataFrame, config: MmSimulationConfig
) -> tuple[list[tuple[object, ...]], dict[str, object]]:
    tape = list(trades.select("ts", "price").iter_rows(named=True))
    times = [trade["ts"] for trade in tape]
    inventory = cash = fees = 0.0
    bid_fills = ask_fills = 0
    trace: list[tuple[object, ...]] = []
    for decision in decisions.iter_rows(named=True):
        ts = decision["ts"]
        fair_index = bisect_left(times, ts) - 1
        fair = None if fair_index < 0 else float(tape[fair_index]["price"])
        bid = None if fair is None else fair * (1.0 - decision["bid_offset"])
        ask = None if fair is None else fair * (1.0 + decision["ask_offset"])
        bid_ts = ask_ts = None
        bid_fee = ask_fee = 0.0
        before_inventory, before_cash = inventory, cash
        if fair is not None:
            for trade in tape[
                bisect_right(times, ts) : bisect_left(times, ts + timedelta(minutes=1))
            ]:
                if bid_ts is None and trade["price"] <= bid and inventory + config.quote_size <= config.max_inventory:
                    bid_ts = trade["ts"]
                    bid_fee = bid * config.quote_size * config.maker_fee_rate
                    cash -= bid * config.quote_size + bid_fee
                    inventory += config.quote_size
                    fees += bid_fee
                    bid_fills += 1
                if ask_ts is None and trade["price"] >= ask and inventory - config.quote_size >= -config.max_inventory:
                    ask_ts = trade["ts"]
                    ask_fee = ask * config.quote_size * config.maker_fee_rate
                    cash += ask * config.quote_size - ask_fee
                    inventory -= config.quote_size
                    fees += ask_fee
                    ask_fills += 1
        trace.append(
            (
                fair,
                bid,
                ask,
                bid_ts,
                ask_ts,
                bid_fee,
                ask_fee,
                before_inventory,
                before_cash,
                inventory,
                cash,
            )
        )
    mark = tape[-1]
    terminal_inventory = inventory
    close_quantity = abs(inventory)
    close_cost = close_quantity * mark["price"] * config.terminal_taker_cost_rate
    if inventory > 0.0:
        cash += close_quantity * mark["price"] - close_cost
    elif inventory < 0.0:
        cash -= close_quantity * mark["price"] + close_cost
    return trace, {
        "bid_fills": bid_fills,
        "ask_fills": ask_fills,
        "maker_fees": fees,
        "terminal_inventory_before_close": terminal_inventory,
        "terminal_close_quantity": close_quantity,
        "terminal_taker_cost": close_cost,
        "net_pnl": cash,
    }


def test_vectorized_interval_candidates_match_reference_proxy_ledger_and_summary() -> None:
    trades = _trades(
        (0, 100.0),
        (60, 100.0),
        (61, 99.0),
        (61, 101.0),
        (90, 99.0),
        (121, 101.0),
        (122, 99.0),
        (180, 102.0),
    )
    decisions = _decisions((60, 0.01, 0.01), (120, 0.01, 0.01))
    config = _config(maker_fee_rate=0.001, terminal_taker_cost_rate=0.002, max_inventory=1.0)
    expected_trace, expected_summary = _reference_trace(trades, decisions, config)

    result = simulate_mm(trades, decisions, config)

    assert list(
        result.ledger.select(
            "fair_price",
            "bid_price",
            "ask_price",
            "bid_fill_ts",
            "ask_fill_ts",
            "bid_maker_fee",
            "ask_maker_fee",
            "inventory_before",
            "cash_before",
            "inventory_after_fills",
            "cash_after_fills",
        ).iter_rows()
    ) == expected_trace
    assert {key: result.summary[key] for key in expected_summary} == expected_summary


def test_workload_uses_decision_sized_python_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    interval_count = 120
    trades = _trades(
        *[
            (minute * 60 + second, 99.0 if second % 2 else 101.0)
            for minute in range(interval_count)
            for second in range(1, 60)
        ]
    )
    decisions = _decisions(
        *[(minute * 60, 0.01, 0.01) for minute in range(interval_count)]
    )
    original_iter_rows = pl.DataFrame.iter_rows
    observed_rows = 0

    def counting_iter_rows(self: pl.DataFrame, *args: object, **kwargs: object) -> object:
        nonlocal observed_rows
        for row in original_iter_rows(self, *args, **kwargs):
            observed_rows += 1
            yield row

    monkeypatch.setattr(pl.DataFrame, "iter_rows", counting_iter_rows)
    result = simulate_mm(trades, decisions, _config())

    assert result.summary["interval_count"] == interval_count
    assert observed_rows <= interval_count * 2
