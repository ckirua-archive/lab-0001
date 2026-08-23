from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


SPEC = importlib.util.spec_from_file_location("deribit_mm_replay", Path(__file__).with_name("deribit_mm_replay.py"))
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = replay
SPEC.loader.exec_module(replay)


def book_rows(*times: int, bid_size: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame([
        {"ts_ms": time, "bid": 100.0, "bid_size": bid_size, "ask": 101.0, "ask_size": 10.0}
        for time in times
    ])


def test_no_look_ahead_print_is_not_fill_eligible() -> None:
    quote = replay.RestingQuote(
        side="bid", price=100.0, displayed_size=1.0, placed_ms=1_000,
        expires_ms=2_000, queue_ahead_btc=0.0, required_print_volume_btc=1.0,
    )
    assert not replay.is_fill_eligible(quote, {"ts_ms": 999, "price": 99.0, "size": 5.0, "side": "sell"})
    assert not replay.is_fill_eligible(quote, {"ts_ms": 1_000, "price": 100.0, "size": 5.0, "side": "sell"})
    assert replay.is_fill_eligible(quote, {"ts_ms": 1_001, "price": 100.0, "size": 5.0, "side": "sell"})
    assert not replay.is_fill_eligible(quote, {"ts_ms": 2_000, "price": 100.0, "size": 5.0, "side": "sell"})


def test_queue_ahead_threshold_requires_queue_and_quoted_size() -> None:
    prints = pd.DataFrame([
        {"ts_ms": 1_100, "price": 100.0, "size": 5.9, "side": "sell"},
        {"ts_ms": 1_200, "price": 100.0, "size": 0.2, "side": "sell"},
    ])
    result = replay.replay(
        book_rows(1_000, 2_000, 3_000), prints, queue_ahead_fraction=0.5,
        order_size_btc=1.0, inventory_cap_btc=2.0, cancel_reprice_ms=3_000,
    )
    assert result["summary"]["modeled_fills"] == 1
    fill = result["fills"][0]
    assert fill["fill_ms"] == 1_200
    assert fill["queue_ahead_btc"] == 5.0
    assert fill["cumulative_print_volume_btc"] == pytest.approx(6.1)


def test_inventory_cap_prevents_additional_same_direction_quote() -> None:
    prints = pd.DataFrame([
        {"ts_ms": 1_100, "price": 100.0, "size": 1.0, "side": "sell"},
        {"ts_ms": 2_100, "price": 100.0, "size": 1.0, "side": "sell"},
    ])
    result = replay.replay(
        book_rows(1_000, 2_000, 3_000), prints, queue_ahead_fraction=0.0,
        order_size_btc=1.0, inventory_cap_btc=1.0,
    )
    assert result["summary"]["modeled_buy_fills"] == 1
    assert result["summary"]["final_inventory_btc"] == 1.0
    assert result["diagnostics"]["quotes_placed"]["bid"] == 1



def test_markouts_use_first_fresh_book_strictly_after_fill_and_horizon() -> None:
    snapshots = pd.DataFrame([
        {"ts_ms": 1_000, "bid": 90.0, "bid_size": 1.0, "ask": 91.0, "ask_size": 1.0},
        {"ts_ms": 1_001, "bid": 99.0, "bid_size": 1.0, "ask": 100.0, "ask_size": 1.0},
        {"ts_ms": 1_999, "bid": 98.0, "bid_size": 1.0, "ask": 99.0, "ask_size": 1.0},
        {"ts_ms": 2_000, "bid": 80.0, "bid_size": 1.0, "ask": 81.0, "ask_size": 1.0},
        {"ts_ms": 2_001, "bid": 97.0, "bid_size": 1.0, "ask": 98.0, "ask_size": 1.0},
    ])

    immediate, markouts = replay.fill_markouts(
        "bid", 100.0, 1_000, snapshots, order_size_btc=1.0,
        horizons_seconds=(1,), max_book_age_ms=100,
    )

    assert immediate == pytest.approx(-100.0)
    assert markouts["1"]["executable_unwind_price"] == 97.0
    assert markouts["1"]["executable_markout_bps"] == pytest.approx(-300.0)


def test_markouts_require_sufficient_opposite_top_book_size() -> None:
    snapshots = pd.DataFrame([
        {"ts_ms": 1_001, "bid": 99.0, "bid_size": 0.999, "ask": 100.0, "ask_size": 1.0},
        {"ts_ms": 2_001, "bid": 98.0, "bid_size": 0.999, "ask": 99.0, "ask_size": 1.0},
    ])

    immediate, markouts = replay.fill_markouts(
        "bid", 100.0, 1_000, snapshots, order_size_btc=1.0,
        horizons_seconds=(1,), max_book_age_ms=100,
    )

    assert immediate is None
    assert markouts["1"]["executable_unwind_price"] is None
    assert markouts["1"]["executable_markout_bps"] is None
    assert markouts["1"]["executable_pnl_usdc"] is None


def test_generator_horizons_are_retained_for_every_fill_and_summary() -> None:
    prints = pd.DataFrame([
        {"ts_ms": 1_100, "price": 100.0, "size": 1.0, "side": "sell"},
        {"ts_ms": 2_100, "price": 100.0, "size": 1.0, "side": "sell"},
    ])

    result = replay.replay(
        book_rows(1_000, 2_000, 3_000, 4_000, 5_000), prints,
        queue_ahead_fraction=0.0, order_size_btc=1.0, inventory_cap_btc=2.0,
        horizons_seconds=(horizon for horizon in (1, 2)),
    )

    assert result["summary"]["modeled_fills"] == 2
    assert [list(fill["markouts"]) for fill in result["fills"]] == [["1", "2"], ["1", "2"]]
    assert list(result["summary"]["mean_executable_markout_bps"]) == ["1", "2"]