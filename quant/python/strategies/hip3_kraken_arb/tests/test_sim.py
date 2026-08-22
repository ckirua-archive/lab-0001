from hip3_kraken_arb.config import live_orders_enabled
from hip3_kraken_arb.data.clickhouse_md import _bbo_from_levels, hip3_instrument_key
from hip3_kraken_arb.sim.replay import replay_synthetic


def test_live_default_off():
    assert live_orders_enabled() is False


def test_synthetic_replay_accounting():
    r = replay_synthetic(underlying="AAPL", steps=800, seed=7)
    assert r.kind == "synthetic"
    assert r.n_signals > 0
    assert any("SYNTHETIC" in m for m in r.missing)
    assert r.fees_usd >= 0.0
    # Residual after hedges should stay bounded vs clip*steps fantasy.
    assert r.max_abs_residual < 50.0
    if r.fills:
        hip3 = sum(f.size if f.side == "buy" else -f.size for f in r.fills if f.venue == "hip3")
        kraken = sum(f.size if f.side == "buy" else -f.size for f in r.fills if f.venue == "kraken")
        # Engine state matches fill tape.
        assert abs(hip3 - r.equity[-1].qty_hip3) < 1e-9
        assert abs(kraken - r.equity[-1].qty_kraken) < 1e-9


def test_hip3_ch_key_and_bbo_parse():
    assert hip3_instrument_key("aapl") == "perp:xyz:AAPL"
    bbo = _bbo_from_levels(
        '[{"price":"100.0","size":"2"}]',
        '[{"price":"100.2","size":"3"}]',
    )
    assert bbo == (100.0, 100.2, 2.0, 3.0)
