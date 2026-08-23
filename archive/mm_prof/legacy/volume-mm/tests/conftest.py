from decimal import Decimal
from pathlib import Path

import pytest


_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def binance_um_trades_path() -> Path:
    """Path to a Binance Vision USDⓈ-M aggregate-trades CSV fixture."""
    return _FIXTURES_DIR / "binance_um_trades.csv"


@pytest.fixture(scope="session")
def binance_um_book_depth_path() -> Path:
    """Path to a sampled aggregate-depth fixture, not an L2 order book."""
    return _FIXTURES_DIR / "binance_um_book_depth.csv"


@pytest.fixture(scope="session")
def binance_um_liquidations_path() -> Path:
    """Path to a Binance Vision USDⓈ-M liquidation-snapshot CSV fixture."""
    return _FIXTURES_DIR / "binance_um_liquidations.csv"


@pytest.fixture(scope="session")
def binance_um_fixture_paths(
    binance_um_trades_path: Path,
    binance_um_book_depth_path: Path,
    binance_um_liquidations_path: Path,
) -> dict[str, Path]:
    """Stable paths for the three compact USDⓈ-M source fixtures."""
    return {
        "trades": binance_um_trades_path,
        "book_depth": binance_um_book_depth_path,
        "liquidations": binance_um_liquidations_path,
    }


@pytest.fixture(scope="session")
def binance_um_expected_facts() -> dict[str, object]:
    """Canonical facts and source semantics shared by ingestion tests."""
    return {
        "identity": {
            "venue": "binance",
            "market_type": "um",
            "symbol": "BTCUSDT",
        },
        "trades": {
            "columns": (
                "id",
                "price",
                "qty",
                "quoteQty",
                "time",
                "isBuyerMaker",
            ),
            "count": 6,
            "ids": (1001, 1002, 1003, 1004, 1005, 1006),
            "times_ms": (
                1704067200000,
                1704067200100,
                1704067200200,
                1704067200300,
                1704067200400,
                1704067200500,
            ),
            "aggressive_sides": ("sell", "buy", "sell", "buy", "sell", "buy"),
            "total_quantity": Decimal("1.950"),
            "buy_aggressor_quantity": Decimal("1.200"),
            "sell_aggressor_quantity": Decimal("0.750"),
            "quote_quantities": (
                Decimal("10500.00"),
                Decimal("16800.20"),
                Decimal("6300.15"),
                Decimal("25200.90"),
                Decimal("14700.35"),
                Decimal("8400.40"),
            ),
            "total_quote_quantity": Decimal("81902.00"),
            "footprint_cell_volume_order": ("buy_aggressor", "sell_aggressor"),
            "footprint_cells": {
                Decimal("42000.00"): (Decimal("0.000"), Decimal("0.250")),
                Decimal("42000.50"): (Decimal("0.400"), Decimal("0.000")),
                Decimal("42001.00"): (Decimal("0.000"), Decimal("0.500")),
                Decimal("42001.50"): (Decimal("0.600"), Decimal("0.000")),
                Decimal("42002.00"): (Decimal("0.200"), Decimal("0.000")),
            },
        },
        "book_depth": {
            "columns": ("timestamp", "percentage", "depth", "notional"),
            "sample_count": 4,
            "source_timestamp_ms": 1786147201000,
            "percentage_bands": (-5.0, -0.2, 0.2, 5.0),
            "signed_percentage_from_reference": True,
            "representation": "sampled_aggregate_depth",
            "reconstructable_l2": False,
            "bbo_available": False,
        },
        "liquidations": {
            "columns": (
                "symbol",
                "side",
                "order_type",
                "time_in_force",
                "original_quantity",
                "price",
                "average_price",
                "order_status",
                "last_filled_quantity",
                "accumulated_filled_quantity",
                "order_trade_time",
            ),
            "event_count": 1,
            "coverage": {
                "available_intervals_ms": ((1704067200000, 1704067200300),),
                "absent_data_intervals_ms": ((1704067200300, 1704067200500),),
                "known_zero_activity_intervals_ms": ((1704067200500, 1704067200600),),
            },
        },
    }
