"""Unit tests for hedge-MM quote overlays."""

from __future__ import annotations

from deribit_mm.strategy.hedge_mm_overlays import (
    ImpactBetaTracker,
    MarkoutReadingTracker,
    OverlayConfig,
    apply_overlay_quotes,
    cont_phi,
    evaluate_overlays,
    phi_size_mults,
    queue_ahead_join_next,
    skew_dampen_factor,
)


def test_cont_phi_extremes():
    assert abs(cont_phi(100.0, 0.0) - 1.0) < 1e-12
    assert abs(cont_phi(0.0, 100.0) - 0.0) < 1e-12
    assert abs(cont_phi(0.0, 0.0) - 0.5) < 1e-12


def test_phi_size_soft_not_pause():
    bm, am = phi_size_mults(1.0, floor=0.35)
    assert bm == 1.0
    assert abs(am - 0.35) < 1e-12
    bm, am = phi_size_mults(0.0, floor=0.35)
    assert abs(bm - 0.35) < 1e-12
    assert am == 1.0


def test_queue_ahead_whale():
    assert queue_ahead_join_next(touch_sz=100.0, clip_usd=10.0, q_max=8.0) is True
    assert queue_ahead_join_next(touch_sz=50.0, clip_usd=10.0, q_max=8.0) is False


def test_skew_dampen_monotone():
    d0 = skew_dampen_factor(0.0, lam=2.0)
    d1 = skew_dampen_factor(0.05, lam=2.0)
    d2 = skew_dampen_factor(0.25, lam=2.0)
    assert abs(d0 - 1.0) < 1e-12
    assert d1 < d0
    assert d2 < d1


def test_reading_tracker_adverse():
    tr = MarkoutReadingTracker(halflife_s=10.0)
    tr.push_fill_markout(0.0, -0.1)
    assert tr.reading > 0.0
    tr.push_fill_markout(10.0, 0.05)  # good fill → adverse 0
    # ewma should decay toward 0 but stay >= 0
    assert tr.reading >= 0.0


def test_impact_beta_moves():
    tr = ImpactBetaTracker(kappa=0.5)
    tr.on_print(100.0, "buy")
    tr.on_print(100.1, "buy")  # up after buy → β rises
    assert tr.beta > 0.0
    assert tr.n_updates >= 1


def test_evaluate_skew_damp_long():
    cfg = OverlayConfig(skew_damp=True, skew_lambda=2.0)
    d = evaluate_overlays(
        config=cfg, reading=0.1, local_btc=0.001, net_delta=0.001
    )
    assert d.bid_size_mult < 1.0
    assert abs(d.ask_size_mult - 1.0) < 1e-12


def test_apply_join_next_and_widen():
    from deribit_mm.strategy.hedge_mm_overlays import OverlayDecision

    dec = OverlayDecision(
        bid_size_mult=0.5,
        ask_size_mult=1.0,
        widen_bps=1.0,
        join_next_bid=True,
        join_next_ask=False,
    )
    bids = [(0, 100.0, 20.0, False)]
    asks = [(0, 100.5, 20.0, False)]
    ob, oa = apply_overlay_quotes(
        bids, asks, decision=dec, mid=100.25, tick=0.5, best_bid=100.0, best_ask=100.5
    )
    assert len(ob) == 1
    assert ob[0][2] == 10.0  # size half
    assert ob[0][1] < 100.0  # joined next / widened below best bid
    assert len(oa) == 1


def test_step_contract_usd_floors_rejects():
    """Cont-φ soft sizes like 7/5/4/9 must not reach the venue."""
    from deribit_mm.strategy.hedge_mm_overlays import _step_contract_usd

    assert _step_contract_usd(10.0) == 10.0
    assert _step_contract_usd(20.0) == 20.0
    assert _step_contract_usd(14.0) == 10.0  # floor, not round-up
    for bad in (7.0, 5.0, 4.0, 9.0, 0.0, 9.9):
        assert _step_contract_usd(bad) is None
    # keep_one_lot holds a placeable clip at the venue minimum, still stepped.
    for thinned in (7.0, 5.0, 4.0, 9.0, 3.5):
        assert _step_contract_usd(thinned, keep_one_lot=True) == 10.0
    assert _step_contract_usd(0.0, keep_one_lot=True) is None


def test_cont_phi_never_thins_a_one_lot_clip_out_of_existence():
    """Soft size must not become a hard pause on a min-size clip.

    The LIVE micro-equity profile quotes exactly one 10 USD lot per layer, so
    any φ mult below 1.0 used to floor to zero and blank the whole book.
    """
    from deribit_mm.strategy.hedge_mm_overlays import OverlayDecision

    dec = OverlayDecision(bid_size_mult=0.7, ask_size_mult=0.35)
    ob, oa = apply_overlay_quotes(
        [(0, 77000.0, 10.0, False)],
        [(0, 77010.0, 10.0, False)],
        decision=dec,
        mid=77005.0,
        tick=0.5,
        best_bid=77000.0,
        best_ask=77010.0,
        contract_step=10.0,
        min_order=10.0,
    )
    assert len(ob) == 1 and ob[0][2] == 10.0
    assert len(oa) == 1 and oa[0][2] == 10.0


def test_cont_phi_drops_sub_lot_input_layers():
    """A layer that was never placeable stays dropped."""
    from deribit_mm.strategy.hedge_mm_overlays import OverlayDecision

    dec = OverlayDecision(bid_size_mult=1.0, ask_size_mult=1.0)
    ob, oa = apply_overlay_quotes(
        [(0, 77000.0, 6.0, False)],
        [(0, 77010.0, 0.0, False)],
        decision=dec,
        mid=77005.0,
        tick=0.5,
        best_bid=77000.0,
        best_ask=77010.0,
        contract_step=10.0,
        min_order=10.0,
    )
    assert ob == []
    assert oa == []


def test_cont_phi_soft_size_snapped_to_contract():
    """φ size mult after _usd_amount must re-step to contract multiples."""
    from deribit_mm.strategy.hedge_mm_overlays import OverlayDecision

    # 20 * 0.7 → 14 → floor to 10 (valid multiple).
    dec2 = OverlayDecision(bid_size_mult=0.7, ask_size_mult=1.0)
    ob2, oa2 = apply_overlay_quotes(
        [(0, 77000.0, 20.0, False)],
        [(0, 77010.0, 20.0, True)],  # RO ask keeps full size (no soft-thin)
        decision=dec2,
        mid=77005.0,
        tick=0.5,
        best_bid=77000.0,
        best_ask=77010.0,
        contract_step=10.0,
        min_order=10.0,
    )
    assert len(ob2) == 1 and ob2[0][2] == 10.0
    assert len(oa2) == 1 and oa2[0][2] == 20.0 and oa2[0][3] is True
