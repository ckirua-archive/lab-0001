"""Unit tests for fill / round-trip PnL attribution."""

from __future__ import annotations

from hip3_kraken_arb.data.tardis import Quote
from hip3_kraken_arb.research.attribution import (
    MidIndex,
    attribute_round_trips,
    summarize_attribution,
)
from hip3_kraken_arb.sim.replay import Fill, replay_synthetic


def test_mid_index_asof_and_horizon():
    qs = [
        Quote(1_000_000, 100.0, 100.2, 1, 1),
        Quote(2_000_000, 100.1, 100.3, 1, 1),
        Quote(5_000_000, 100.5, 100.7, 1, 1),
    ]
    idx = MidIndex.from_quotes(qs)
    assert idx.asof(1_500_000) == qs[0].mid
    assert idx.asof(2_000_000) == qs[1].mid
    assert abs(idx.asof_horizon(1_000_000, 1.0) - qs[1].mid) < 1e-12
    assert idx.asof_horizon(1_000_000, 4.0) == qs[2].mid


def test_round_trip_identity_closes():
    # Two-leg cross: buy hip3 @ 100, sell kraken @ 100.2 -> gross 0.2 USD / clip
    t0 = 10_000_000
    fills = [
        Fill(
            ts_us=t0,
            venue="hip3",
            side="buy",
            price=100.0,
            size=1.0,
            fee_usd=0.09,
            liquidity="taker",
            reason="taker_taker edge=20.00 >= 15.00",
            action="taker_taker",
            gross_edge_bps=20.0,
            required_bps=15.0,
            net_edge_bps=5.0,
            residual_after=1.0,
            qty_hip3_after=1.0,
            qty_kraken_after=0.0,
        ),
        Fill(
            ts_us=t0,
            venue="kraken",
            side="sell",
            price=100.2,
            size=1.0,
            fee_usd=0.05,
            liquidity="taker",
            reason="taker_taker edge=20.00 >= 15.00",
            action="taker_taker",
            gross_edge_bps=20.0,
            required_bps=15.0,
            net_edge_bps=5.0,
            residual_after=0.0,
            qty_hip3_after=1.0,
            qty_kraken_after=-1.0,
        ),
    ]
    # Flat mids at entry; mid moves +1s/+5s/+30s
    hq = [
        Quote(t0, 99.95, 100.05, 5, 5),
        Quote(t0 + 1_000_000, 99.94, 100.04, 5, 5),
        Quote(t0 + 5_000_000, 99.90, 100.00, 5, 5),
        Quote(t0 + 30_000_000, 99.80, 99.90, 5, 5),
    ]
    kq = [
        Quote(t0, 100.15, 100.25, 5, 5),
        Quote(t0 + 1_000_000, 100.14, 100.24, 5, 5),
        Quote(t0 + 5_000_000, 100.10, 100.20, 5, 5),
        Quote(t0 + 30_000_000, 100.00, 100.10, 5, 5),
    ]
    rows = attribute_round_trips(fills, kraken_quotes=kq, hip3_quotes=hq)
    assert len(rows) == 1
    rt = rows[0]
    assert rt.n_legs == 2
    assert rt.entry_gross_edge_bps == 20.0
    assert rt.required_cost_bps == 15.0
    assert rt.net_edge_bps == 5.0
    assert abs(rt.fees_usd - 0.14) < 1e-12
    assert rt.gross_edge_usd is not None and abs(rt.gross_edge_usd - 0.2) < 1e-12
    assert rt.fee_hip3_usd == 0.09
    assert rt.fee_kraken_usd == 0.05
    assert rt.markout_1s_usd is not None
    assert rt.markout_5s_usd is not None
    assert rt.markout_30s_usd is not None
    assert rt.close_mark_usd is not None
    assert rt.identity_usd is not None
    assert rt.identity_err_usd is not None and abs(rt.identity_err_usd) < 1e-9

    summary = summarize_attribution(rows)
    assert summary.n_round_trips == 1
    assert abs(summary.identity_err_usd) < 1e-9


def test_synthetic_replay_attribution_runs():
    r = replay_synthetic(underlying="AAPL", steps=600, seed=3)
    assert r.kind == "synthetic"
    # Build quote tapes from synthetic helper for markouts.
    from hip3_kraken_arb.sim.replay import synthetic_tape

    kq, hq, _, _ = synthetic_tape(underlying="AAPL", steps=600, seed=3)
    rows = attribute_round_trips(
        r.fills, kraken_quotes=kq, hip3_quotes=hq, equity=r.equity
    )
    summary = summarize_attribution(rows, result=r, start_equity=r.start_equity_usd)
    assert summary.n_fills == r.n_fills
    assert summary.fees_usd >= 0.0
    # Identity closes per RT when both legs + markouts exist.
    for rt in rows:
        if rt.identity_err_usd is not None:
            assert abs(rt.identity_err_usd) < 1e-6
