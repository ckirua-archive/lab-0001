"""Portfolio selection + delta helpers."""

from __future__ import annotations

from deribit_mm.strategy.engine import EngineConfig, InstrumentMeta, MarketMakerEngine
from deribit_mm.strategy.portfolio import (
    DeltaState,
    band_mode,
    build_delta_state,
    delta_state,
    hedge_side,
    max_names_for_equity,
    min_clip_btc,
    portfolio_config_from_env,
    portfolio_snapshot,
    select_portfolio,
    soft_band_btc,
    soft_hard_bands,
    target_flatten_sizes,
)


def test_min_clip_btc():
    assert abs(min_clip_btc(50_000.0, 10.0) - 0.0002) < 1e-12


def test_max_names_micro_equity():
    # 0.001 BTC, 50% lim, 10 USD @ 50k → clip 2e-4 → N = floor(0.0005/2e-4)=2
    n = max_names_for_equity(0.001, 50_000.0, pct_lim_long=0.5, pct_lim_short=1.0)
    assert n == 2


def test_select_auto_prefers_perp_and_inventory():
    insts = [
        {"instrument_name": "BTC-25DEC26", "expiration_timestamp": 1_800_000_000_000},
        {"instrument_name": "BTC-PERPETUAL"},
        {"instrument_name": "BTC-25SEP26", "expiration_timestamp": 1_700_000_000_000},
    ]
    pos = [
        {"instrument_name": "BTC-25DEC26", "size_currency": -0.0001},
        {"instrument_name": "BTC-PERPETUAL", "size_currency": 0.0001},
    ]
    picked, reason = select_portfolio(
        insts,
        positions=pos,
        equity_btc=0.001,
        spot=50_000.0,
        pct_lim_long=0.5,
        pct_lim_short=1.0,
        mode="auto",
        max_n=3,
        min_names=2,
    )
    names = [i["instrument_name"] for i in picked]
    assert reason.startswith("auto")
    assert "BTC-PERPETUAL" in names
    assert len(names) >= 2


def test_select_blocks_tiny_equity():
    insts = [{"instrument_name": "BTC-PERPETUAL"}, {"instrument_name": "BTC-25DEC26"}]
    picked, reason = select_portfolio(
        insts,
        equity_btc=0.00005,
        spot=50_000.0,
        pct_lim_long=0.5,
        pct_lim_short=1.0,
        mode="auto",
        min_names=2,
    )
    assert picked == []
    assert "equity_too_small" in reason


def test_portfolio_snapshot_net():
    snap = portfolio_snapshot(
        [
            {"instrument_name": "A", "size_currency": 0.0002},
            {"instrument_name": "B", "size_currency": -0.00015},
        ],
        names=["A", "B"],
        equity_btc=0.001,
        spot=50_000.0,
    )
    assert abs(snap.net_delta_btc - 5e-5) < 1e-12


def test_soft_band_btc_helper(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_SOFT_NET_DELTA_BTC", raising=False)
    monkeypatch.delenv("DERIBIT_MM_SOFT_NET_DELTA_FRAC", raising=False)
    assert abs(soft_band_btc(0.001) - 0.0006) < 1e-15
    assert soft_band_btc(0.0) == 0.0
    assert abs(soft_band_btc(0.001, frac=0.5) - 0.0005) < 1e-15


def test_build_delta_state_for_engine():
    st = build_delta_state(
        net=0.00025,
        equity_btc=0.001,
        hard_btc=0.00035,
        soft_btc=0.0002,
    )
    assert st.band == "soft"
    assert st.hedge == "ask"
    assert abs(st.abs - 0.00025) < 1e-15
    assert st.sizes_btc == {}


def test_hedge_side_long_prefers_asks():
    assert hedge_side(0.0002) == "ask"
    assert hedge_side(-0.0002) == "bid"
    assert hedge_side(0.0) is None


def test_soft_hard_bands_default_frac(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_SOFT_NET_DELTA_BTC", raising=False)
    monkeypatch.delenv("DERIBIT_MM_SOFT_NET_DELTA_FRAC", raising=False)
    monkeypatch.setenv("DERIBIT_MM_MAX_NET_DELTA_BTC", "0.001")
    soft, hard = soft_hard_bands()
    assert hard == 0.001
    assert abs(soft - 0.0006) < 1e-15


def test_soft_hard_bands_absolute_override(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_MAX_NET_DELTA_BTC", "0.001")
    monkeypatch.setenv("DERIBIT_MM_SOFT_NET_DELTA_BTC", "0.0004")
    soft, hard = soft_hard_bands()
    assert hard == 0.001
    assert soft == 0.0004
    assert soft_band_btc(0.001) == 0.0004


def test_soft_hard_bands_explicit_args_ignore_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_MAX_NET_DELTA_BTC", "9.0")
    soft, hard = soft_hard_bands(hard_band=0.00035, soft_band=0.0002)
    assert hard == 0.00035
    assert soft == 0.0002


def test_band_mode_regions():
    assert band_mode(0.0001, soft_band=0.0002, hard_band=0.00035) == "ok"
    assert band_mode(0.00025, soft_band=0.0002, hard_band=0.00035) == "soft"
    assert band_mode(0.00035, soft_band=0.0002, hard_band=0.00035) == "hard"
    assert band_mode(0.001, soft_band=0.0002, hard_band=0.00035) == "hard"


def test_delta_state_long_book():
    st = delta_state(
        [
            {"instrument_name": "A", "size_currency": 0.0003},
            {"instrument_name": "B", "size_currency": 0.0001},
            {"instrument_name": "C", "size_currency": -0.00005},
        ],
        names=["A", "B", "C"],
        equity_btc=0.001,
        spot=50_000.0,
        soft_band=0.0002,
        hard_band=0.00035,
    )
    assert isinstance(st, DeltaState)
    assert abs(st.net - 0.00035) < 1e-15
    assert abs(st.abs - 0.00035) < 1e-15
    assert abs(st.pct_of_equity - 0.35) < 1e-12
    assert st.band == "hard"
    assert st.hedge == "ask"
    assert st.sizes_btc["A"] == 0.0003


def test_delta_state_soft_band():
    st = delta_state(
        [{"instrument_name": "A", "size_currency": 0.00025}],
        names=["A"],
        equity_btc=0.001,
        spot=50_000.0,
        soft_band=0.0002,
        hard_band=0.00035,
    )
    assert st.band == "soft"
    assert st.hedge == "ask"


def test_target_flatten_sizes_greedy_largest_same_sign():
    names = ["small", "big", "short"]
    sizes = {"small": 0.0001, "big": 0.0004, "short": -0.00005}
    # net = 0.00045; reduce to 0 → need 0.00045 from longs, big first
    out = target_flatten_sizes(names, sizes, spot=50_000.0, target_abs_net=0.0)
    assert out["big"] == -0.0004
    assert abs(out["small"] - (-0.00005)) < 1e-12
    assert "short" not in out
    # Applying closes brings net to ~0 (opposite short remains vs residual long)
    new_net = sum(sizes[n] + out.get(n, 0.0) for n in names)
    assert abs(new_net) < 1e-12


def test_target_flatten_sizes_to_soft_target():
    names = ["A", "B"]
    sizes = {"A": 0.0003, "B": 0.0002}
    # net=0.0005; target soft 0.0002 → need 0.0003; A (larger) first
    out = target_flatten_sizes(
        names, sizes, spot=50_000.0, target_abs_net=0.0002
    )
    assert abs(out["A"] - (-0.0003)) < 1e-12
    assert "B" not in out
    new_net = sum(sizes[n] + out.get(n, 0.0) for n in names)
    assert abs(new_net - 0.0002) < 1e-12


def test_target_flatten_sizes_short_net_buys():
    names = ["A", "B"]
    sizes = {"A": -0.0004, "B": -0.0001}
    out = target_flatten_sizes(names, sizes, spot=50_000.0, target_abs_net=0.0)
    assert abs(out["A"] - 0.0004) < 1e-12
    assert abs(out["B"] - 0.0001) < 1e-12
    assert hedge_side(sum(sizes.values())) == "bid"


def test_target_flatten_sizes_flat_is_empty():
    assert target_flatten_sizes(["A"], {"A": 0.0}, spot=50_000.0) == {}


def test_portfolio_config_includes_soft(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_SOFT_NET_DELTA_BTC", raising=False)
    monkeypatch.setenv("DERIBIT_MM_MAX_NET_DELTA_BTC", "0.00035")
    monkeypatch.setenv("DERIBIT_MM_SOFT_NET_DELTA_FRAC", "0.5")
    cfg = portfolio_config_from_env()
    assert cfg["max_net_delta_btc"] == 0.00035
    assert abs(cfg["soft_net_delta_btc"] - 0.000175) < 1e-15
    assert cfg["soft_net_delta_frac"] == 0.5


def test_engine_portfolio_delta_gate():
    eng = MarketMakerEngine(
        EngineConfig(max_layers=1, max_net_delta_btc=0.0001, max_position_btc=0.0)
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=0.0002,
    )
    assert intent.no_trade and intent.reason == "max_net_delta"
    assert intent.flatten_required is True
    assert intent.cancel_all is True


def test_engine_soft_band_hedge_asks_only():
    """Long net in soft band → asks only; never book-wide cancel_all."""
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_net_delta_btc=0.0002,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    # soft = 0.6 * 0.0002 = 0.00012; net 0.00015 → soft hedge (asks)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=0.00015,
    )
    assert intent.reason == "hedge_mode"
    assert intent.cancel_all is False
    assert intent.flatten_required is False
    assert not intent.bids
    assert intent.asks


def test_engine_portfolio_headroom_cuts_bids():
    """When another min clip would breach max_net, empty names must not bid."""
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_net_delta_btc=0.0002,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    # Below soft (0.6*0.0002=0.00012): net 0.0001 → two-sided policy, but
    # room_long = 0.0001 < min clip 2e-4 → bids cut by headroom only.
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=4,
        portfolio_net_delta_btc=0.0001,
    )
    assert intent.reason == "ok"
    assert not intent.bids
    assert intent.asks
    assert intent.cancel_all is False


def test_engine_real_btc_clip_allows_micro_portfolio():
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            pct_lim_long=0.5,
            pct_lim_short=1.0,
            pct_qty_base=1e-6,
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta_btc=0.0,
    )
    assert intent.reason == "ok"
    assert intent.bids or intent.asks
    for q in intent.bids + intent.asks:
        assert q.amount >= 10.0
        assert q.amount % 10 == 0
