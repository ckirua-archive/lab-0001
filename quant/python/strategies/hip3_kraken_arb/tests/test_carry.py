import math

from hip3_kraken_arb.strategy.carry import (
    CarryConfig,
    arb_score,
    basis_bps,
    build_carry_signal_series,
    evaluate_pair_target,
    lagged_median,
    persistence,
    target_pair_qty,
    zscore,
)


def test_basis_and_zscore():
    assert abs(basis_bps(101.0, 100.0) - 100.0) < 1e-9
    assert zscore(20.0, 10.0, 5.0, cap=2.5) == 2.0
    assert zscore(100.0, 0.0, 1.0, cap=2.5) == 2.5
    assert zscore(1.0, 0.0, 0.0) == 0.0


def test_lagged_median_no_lookahead():
    xs = [1.0] * 20 + [100.0]
    med = lagged_median(xs, lookback=20)
    assert med == 1.0


def test_persistence_and_score():
    assert persistence([1, 1, 1, -1], lookback=4) == 0.75
    sc = arb_score(2.0, 1.0, persist_weight=0.5, z_cap=2.5)
    assert abs(sc - 2.0) < 1e-12


def test_target_sign_rich_hip3_short():
    eq, mid, tilt, kappa, score = 10_000.0, 100.0, 0.15, 0.75, 1.0
    expected = -tilt * (eq / mid) * math.tanh(kappa * score)
    got = target_pair_qty(score, equity_usd=eq, mid=mid, tilt_frac=tilt, kappa=kappa)
    assert abs(got - expected) < 1e-12
    tgt = evaluate_pair_target(score, equity_usd=eq, mid=mid, cfg=CarryConfig(tilt_frac=tilt, kappa=kappa))
    assert tgt.target_hip3 < 0
    assert abs(tgt.target_kraken + tgt.target_hip3) < 1e-12


def test_signal_series_warmup():
    n = 80
    ts = list(range(n))
    k = [100.0] * n
    h = [100.0 + 0.1 * ((i % 20) - 10) for i in range(n)]
    sigs = build_carry_signal_series(ts, h, k, cfg=CarryConfig(lookback=16, persist_lookback=8))
    assert len(sigs) > 0
    assert all(math.isfinite(s.score) for s in sigs)
