"""Unit tests for tick-bin naked POC / HVN core."""

from __future__ import annotations

import pytest

from deribit_mm.strategy.naked_poc import (
    NakedPocConfig,
    NakedPocTracker,
    TouchMode,
    TradeTick,
    build_tick_volume_profile,
    identify_poc_hvns,
    price_to_tick_index,
    tags_node,
    tick_index_to_price,
    update_from_trades,
)


TICK = 0.5


def test_tick_round_trip():
    assert price_to_tick_index(100.0, TICK) == 200
    assert tick_index_to_price(200, TICK) == 100.0
    assert price_to_tick_index(100.24, TICK) == 200
    assert price_to_tick_index(100.26, TICK) == 201


def test_build_profile_tick_bins_not_equal_width():
    """Volume clusters on exact ticks; bins are tick-sized, not 40 equal ranges."""
    prices = [100.0] * 10 + [101.0] * 3 + [99.0] * 2
    sizes = [1.0] * len(prices)
    prof = build_tick_volume_profile(prices, sizes, tick_size=TICK)
    assert prof.total_volume == pytest.approx(15.0)
    # Contiguous tick span (not a fixed 40-bin equal-width grid).
    assert all(
        abs(prof.bins[i + 1].price - prof.bins[i].price - TICK) < 1e-12
        for i in range(len(prof.bins) - 1)
    )
    by_px = {b.price: b.volume for b in prof.bins}
    assert by_px[100.0] == pytest.approx(10.0)
    assert by_px[101.0] == pytest.approx(3.0)
    assert by_px[99.0] == pytest.approx(2.0)
    # Empty ticks between clusters carry zero volume.
    assert by_px.get(99.5, 0.0) == pytest.approx(0.0)


def test_identify_poc_and_multi_hvn():
    # Sparse ticks so local maxima are well separated.
    prices = (
        [100.0] * 20
        + [102.0] * 12
        + [104.0] * 8
        + [101.0] * 2
        + [103.0] * 2
    )
    prof = build_tick_volume_profile(prices, tick_size=TICK)
    poc, hvns = identify_poc_hvns(prof, top_hvn=2, hvn_min_frac_of_poc=0.2)
    assert poc is not None
    assert poc.kind == "poc"
    assert poc.price == pytest.approx(100.0)
    assert poc.volume == pytest.approx(20.0)
    hvn_px = sorted(h.price for h in hvns)
    assert hvn_px == pytest.approx([102.0, 104.0])
    assert all(h.kind == "hvn" for h in hvns)


def test_hvn_frac_filter_drops_weak_peaks():
    prices = [100.0] * 20 + [102.0] * 2 + [101.0] * 1
    prof = build_tick_volume_profile(prices, tick_size=TICK)
    _, hvns = identify_poc_hvns(prof, top_hvn=5, hvn_min_frac_of_poc=0.5)
    assert hvns == ()


def test_tags_trade_vs_mid():
    assert tags_node(
        node_price=100.0,
        tick_size=TICK,
        trade_price=100.0,
        mid=None,
        mode=TouchMode.TRADE,
    )
    assert not tags_node(
        node_price=100.0,
        tick_size=TICK,
        trade_price=100.5,
        mid=None,
        mode=TouchMode.TRADE,
    )
    assert tags_node(
        node_price=100.0,
        tick_size=TICK,
        trade_price=None,
        mid=100.4,
        mode=TouchMode.MID_WITHIN_1TICK,
    )
    assert not tags_node(
        node_price=100.0,
        tick_size=TICK,
        trade_price=None,
        mid=101.1,
        mode=TouchMode.MID_WITHIN_1TICK,
    )


def test_tag_mitigates_naked_poc():
    """Build a POC away from price, then a return print mitigates it."""
    cfg = NakedPocConfig(
        tick_size=TICK,
        lookback_trades=30,
        snapshot_every_trades=30,
        top_hvn=0,
        hvn_min_frac_of_poc=0.0,
        touch_mode=TouchMode.TRADE,
    )
    hits: list = []
    tr = NakedPocTracker(cfg, on_hit=hits.append)

    # Cluster volume at 100 while trading at 100, then leave to 103.
    for i in range(25):
        tr.update(TradeTick(ts=float(i), price=100.0, size=1.0))
    # Move away so snapshot can birth a naked POC.
    for i in range(25, 30):
        ev = tr.update(TradeTick(ts=float(i), price=103.0, size=0.1))
    # Snapshot fires at trade 30; POC should still be 100 (heavy volume).
    assert any(e.kind == "born" and e.node.kind == "poc" for e in ev)
    naked = tr.naked_nodes()
    assert len(naked) >= 1
    assert naked[0].price == pytest.approx(100.0)
    assert not naked[0].mitigated

    # Tag POC → mitigated + on_hit
    ev2 = tr.update(TradeTick(ts=100.0, price=100.0, size=1.0))
    assert any(e.kind == "mitigated" for e in ev2)
    assert hits and hits[0].kind == "mitigated"
    assert tr.naked_nodes() == ()
    assert tr.all_nodes()[0].mitigated is True


def test_multi_node_independent_mitigation():
    """Two HVNs + POC: tagging one leaves the others naked."""
    cfg = NakedPocConfig(
        tick_size=TICK,
        lookback_trades=50,
        snapshot_every_trades=10_000,  # manual snapshot only
        top_hvn=2,
        hvn_min_frac_of_poc=0.2,
        touch_mode=TouchMode.TRADE,
    )
    tr = NakedPocTracker(cfg)
    # Three separated peaks; finish away from all of them.
    seq = [100.0] * 20 + [105.0] * 12 + [110.0] * 10 + [107.0] * 3
    for i, px in enumerate(seq):
        tr.update(TradeTick(ts=float(i), price=px, size=1.0))

    born = tr.force_snapshot(ts=1000.0, trade_price=107.0)
    assert sum(1 for e in born if e.kind == "born") >= 2
    naked_px = {n.price for n in tr.naked_nodes()}
    assert 100.0 in naked_px  # POC
    assert 105.0 in naked_px or 110.0 in naked_px

    # Mitigate only 100
    ev = tr.update(TradeTick(ts=1001.0, price=100.0, size=1.0))
    assert any(e.kind == "mitigated" and e.node.price == pytest.approx(100.0) for e in ev)
    still = {n.price for n in tr.naked_nodes()}
    assert 100.0 not in still
    assert still  # other node(s) remain naked


def test_mid_touch_mode_mitigates_without_exact_trade():
    cfg = NakedPocConfig(
        tick_size=1.0,
        lookback_trades=10,
        snapshot_every_trades=10_000,
        top_hvn=0,
        touch_mode=TouchMode.MID_WITHIN_1TICK,
    )
    tr = NakedPocTracker(cfg)
    for i in range(10):
        tr.update(TradeTick(ts=float(i), price=100.0, size=1.0))
    tr.force_snapshot(ts=10.0, trade_price=105.0, mid=105.0)
    assert tr.naked_nodes() and tr.naked_nodes()[0].price == pytest.approx(100.0)

    # Trade stays at 105, but mid approaches within 1 tick.
    ev = tr.update(TradeTick(ts=11.0, price=105.0, size=1.0), mid=100.8)
    assert any(e.kind == "mitigated" for e in ev)


def test_update_from_trades_convenience():
    trades = [(float(i), 50_000.0, 1.0) for i in range(20)]
    trades += [(float(20 + i), 50_010.0, 0.1) for i in range(5)]
    tr, events = update_from_trades(
        trades,
        tick_size=0.5,
        lookback_trades=25,
        snapshot_every_trades=25,
        top_hvn=0,
    )
    assert any(e.kind == "born" for e in events)
    assert tr.last_poc is not None
    assert tr.last_poc.price == pytest.approx(50_000.0)


def test_config_rejects_bad_tick():
    with pytest.raises(ValueError):
        NakedPocConfig(tick_size=0.0)
