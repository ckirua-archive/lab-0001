"""Unit tests for options arb parity math + fee cap (no network)."""

from __future__ import annotations

import math

from options_arb.fees import FeeSchedule
from options_arb.structures import (
    cp_diff_parity_btc,
    syn_forward_from_cp,
)
from options_arb.data import ChainSnapshot, OptionMeta, Quote
from options_arb.structures import scan_pcp_conversion, scan_box


def test_parity_roundtrip():
    f, k = 100_000.0, 100_000.0
    diff = cp_diff_parity_btc(f, k)
    assert abs(diff - 0.0) < 1e-12
    # C-P = 1 - K/F = 0.05 → F = K / 0.95
    f2 = syn_forward_from_cp(0.15, 0.10, 95_000.0)
    assert f2 is not None
    assert abs(f2 - 95_000.0 / (1 - 0.05)) < 1e-6


def test_option_fee_cap():
    fees = FeeSchedule()
    # cheap OTM: uncapped 3 bps of 1 BTC = 0.0003; cap 12.5% of 0.001 = 0.000125
    fee = fees.option_fee_btc(1.0, 0.001, taker=True)
    assert abs(fee - 0.000125) < 1e-12
    # rich option: uncapped binds
    fee2 = fees.option_fee_btc(1.0, 0.05, taker=True)
    assert abs(fee2 - 0.0003) < 1e-12


def _q(name, bid, ask, oi=10.0, und=100000.0):
    mid = 0.5 * (bid + ask)
    return Quote(
        instrument=name,
        bid=bid,
        ask=ask,
        mid=mid,
        mark=mid,
        bid_size=0.5,
        ask_size=0.5,
        underlying=und,
        open_interest=oi,
        ts_ms=1_000,
    )


def test_pcp_detects_call_rich():
    exp = 2_000_000_000_000
    strike = 100_000.0
    # F=100k → model C-P=0. Make market C-P=0.01 (calls rich)
    snap = ChainSnapshot(
        ts_ms=1_000,
        index_price=100_000.0,
        options={
            "BTC-TEST-100000-C": _q("BTC-TEST-100000-C", 0.06, 0.07),
            "BTC-TEST-100000-P": _q("BTC-TEST-100000-P", 0.05, 0.06),
        },
        futures={
            "BTC-TESTFUT": Quote(
                instrument="BTC-TESTFUT",
                bid=99_990,
                ask=100_010,
                mid=100_000,
                mark=100_000,
                bid_size=10,
                ask_size=10,
                ts_ms=1_000,
            ),
            "BTC-PERPETUAL": Quote(
                instrument="BTC-PERPETUAL",
                bid=99_990,
                ask=100_010,
                mid=100_000,
                mark=100_000,
                ts_ms=1_000,
            ),
        },
        meta={
            "BTC-TEST-100000-C": OptionMeta("BTC-TEST-100000-C", exp, strike, "C"),
            "BTC-TEST-100000-P": OptionMeta("BTC-TEST-100000-P", exp, strike, "P"),
        },
    )
    # monkeypatch resolve by putting date token — use underlying path
    sigs = scan_pcp_conversion(snap, FeeSchedule(), hedge_mode="perp", min_oi=1.0)
    assert sigs
    conv = [s for s in sigs if s.direction == "conversion"]
    assert conv
    assert conv[0].edge_mid_btc > 0


def test_box_zero_when_perfect():
    exp = 2_000_000_000_000
    f = 100_000.0
    # Perfect parity C-P = 1 - K/F
    def cp(k):
        return 1.0 - k / f

    snaps_opts = {}
    meta = {}
    for k in (90_000.0, 100_000.0, 110_000.0):
        d = cp(k)
        # set C=0.1+d/2, P=0.1-d/2
        c = 0.10 + d / 2
        p = 0.10 - d / 2
        cn = f"BTC-T-{int(k)}-C"
        pn = f"BTC-T-{int(k)}-P"
        snaps_opts[cn] = _q(cn, c - 0.0005, c + 0.0005)
        snaps_opts[pn] = _q(pn, p - 0.0005, p + 0.0005)
        meta[cn] = OptionMeta(cn, exp, k, "C")
        meta[pn] = OptionMeta(pn, exp, k, "P")
    snap = ChainSnapshot(
        ts_ms=1_000,
        index_price=f,
        options=snaps_opts,
        futures={
            "BTC-PERPETUAL": Quote(
                instrument="BTC-PERPETUAL", bid=f-5, ask=f+5, mid=f, mark=f, ts_ms=1_000
            )
        },
        meta=meta,
    )
    sigs = scan_box(snap, FeeSchedule(), min_oi=1.0, max_spread_btc=0.01)
    # mid edges should be near 0 before fees
    assert sigs
    assert abs(sigs[0].details["market_box_mid"] - sigs[0].details["model_box"]) < 5e-4
