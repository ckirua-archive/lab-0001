from hip3_kraken_arb.strategy.carry import CarrySignal
from hip3_kraken_arb.strategy.engine import Book, EngineConfig, evaluate_arb
from hip3_kraken_arb.strategy.fees import FeeSchedule
from hip3_kraken_arb.strategy.instruments import pair_from_underlying


def _sig(score: float) -> CarrySignal:
    return CarrySignal(
        ts_us=0,
        hip3_mid=101.0,
        kraken_mid=100.0,
        basis_bps=100.0,
        fair_bps=0.0,
        dislocation_bps=100.0,
        z=2.0,
        persist=1.0,
        funding_spread_bps=None,
        score=score,
    )


def test_stale_no_trade():
    d = evaluate_arb(
        pair=pair_from_underlying("AAPL"),
        hip3=Book(100.0, 100.1, 5, 5),
        kraken=Book(100.0, 100.1, 5, 5),
        qty_hip3=0.0,
        qty_kraken=0.0,
        signal=_sig(1.0),
        equity_usd=10_000.0,
        hip3_age_ms=5_000.0,
    )
    assert d.action == "no_trade"


def test_hard_residual_flattens():
    d = evaluate_arb(
        pair=pair_from_underlying("AAPL"),
        hip3=Book(100.0, 100.1, 5, 5),
        kraken=Book(100.0, 100.1, 5, 5),
        qty_hip3=3.0,
        qty_kraken=0.0,
        signal=_sig(0.0),
        equity_usd=10_000.0,
        engine_cfg=EngineConfig(hard_residual=2.0, clip=1.0),
    )
    assert d.action == "flatten_residual"
    assert d.flatten_required is True


def test_taker_taker_when_cross_clears():
    # HIP-3 bid 102 vs Kraken ask 100 -> buy Kraken sell HIP-3
    d = evaluate_arb(
        pair=pair_from_underlying("AAPL"),
        hip3=Book(102.0, 102.2, 10, 10),
        kraken=Book(99.8, 100.0, 10, 10),
        qty_hip3=0.0,
        qty_kraken=0.0,
        signal=_sig(1.0),
        equity_usd=10_000.0,
        fees=FeeSchedule(),
        engine_cfg=EngineConfig(allow_taker_taker=True, clip=1.0),
    )
    assert d.action == "taker_taker"
    assert d.taker_edge_bps is not None and d.taker_edge_bps > 15.0
    assert len(d.intents) == 2
