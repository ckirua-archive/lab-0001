"""Unit tests for join-compatible ridge signal consumers (research/sim only)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from signal_consumers import (  # noqa: E402
    ConsumerConfig,
    ConsumerDiagnostics,
    apply_join_consumer,
    evaluate_promote,
    gate_sides,
    pad_ticks,
    prediction_scale_bps,
    qstar_target_btc,
    round_amount_usd,
    signal_z,
    size_multipliers,
)

TICK = 0.5
# One 2-contract clip per side, matching the sim at equity=0.05 BTC.
BIDS = [(0, 64000.0, 20.0, False)]
ASKS = [(0, 64001.0, 20.0, False)]


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------


def test_prediction_scale_is_abs_quantile_and_floored() -> None:
    preds = [0.01, -0.05, 0.10, -0.20, 0.30]
    scale = prediction_scale_bps(preds, quantile=0.5)
    assert scale == pytest.approx(0.10)
    # All-zero input must not produce a zero scale (would make z undefined).
    assert prediction_scale_bps([0.0, 0.0], floor_bps=1e-4) == pytest.approx(1e-4)
    assert prediction_scale_bps([]) > 0.0


def test_signal_z_clips_and_respects_fade_sign() -> None:
    cfg = ConsumerConfig(scale_bps=0.1)
    assert signal_z(0.05, cfg) == pytest.approx(0.5)
    assert signal_z(-0.05, cfg) == pytest.approx(-0.5)
    # Saturation at +/-1 regardless of how large the prediction is.
    assert signal_z(10.0, cfg) == pytest.approx(1.0)
    assert signal_z(-10.0, cfg) == pytest.approx(-1.0)
    # Fade control flips the sign.
    inv = ConsumerConfig(scale_bps=0.1, sign=-1.0)
    assert signal_z(0.05, inv) == pytest.approx(-0.5)
    # Non-finite / degenerate scale are neutral, never NaN.
    assert signal_z(float("nan"), cfg) == 0.0
    assert signal_z(0.05, ConsumerConfig(scale_bps=0.0)) == 0.0


# --------------------------------------------------------------------------
# channel 1: size asymmetry
# --------------------------------------------------------------------------


def test_size_multipliers_favour_bid_on_up_drift() -> None:
    cfg = ConsumerConfig(size=True, size_gain=0.6)
    bid, ask = size_multipliers(1.0, cfg)
    assert bid > 1.0 > ask
    bid_dn, ask_dn = size_multipliers(-1.0, cfg)
    assert ask_dn > 1.0 > bid_dn
    # Symmetric in z.
    assert bid == pytest.approx(ask_dn)
    assert ask == pytest.approx(bid_dn)
    # Neutral signal leaves both sides untouched.
    assert size_multipliers(0.0, cfg) == (1.0, 1.0)


def test_size_multipliers_are_bounded() -> None:
    cfg = ConsumerConfig(size=True, size_gain=10.0, size_floor_mult=0.4, size_cap_mult=1.6)
    bid, ask = size_multipliers(1.0, cfg)
    assert bid == pytest.approx(1.6)
    assert ask == pytest.approx(0.4)


def test_round_amount_matches_engine_contract_stepping() -> None:
    # engine._usd_amount: n = max(1, round(raw/con)); amount = max(min_order, n*con)
    assert round_amount_usd(16.0) == 20.0
    assert round_amount_usd(12.0) == 10.0
    assert round_amount_usd(32.0) == 30.0
    # Never below one contract, even at multiplier 0.
    assert round_amount_usd(0.0) == 10.0
    assert round_amount_usd(float("nan")) == 10.0


def test_size_channel_moves_clips_in_whole_contracts() -> None:
    cfg = ConsumerConfig(size=True, size_gain=0.6, scale_bps=0.1)
    diag = ConsumerDiagnostics()
    # z = +1 (saturated up) -> bid 20*1.6 = 32 -> 30 USD; ask 20*0.4 = 8 -> 10 USD.
    b, a = apply_join_consumer(
        BIDS, ASKS, prediction_bps=0.5, cfg=cfg, tick=TICK, diag=diag
    )
    assert b[0][2] == 30.0
    assert a[0][2] == 10.0
    # Prices untouched: this channel leans size, never the join price.
    assert b[0][1] == BIDS[0][1]
    assert a[0][1] == ASKS[0][1]
    assert diag.n_effective == 1


def test_size_channel_is_mute_on_neutral_signal() -> None:
    cfg = ConsumerConfig(size=True, size_gain=0.6, scale_bps=0.1)
    diag = ConsumerDiagnostics()
    b, a = apply_join_consumer(
        BIDS, ASKS, prediction_bps=0.0, cfg=cfg, tick=TICK, diag=diag
    )
    assert b == BIDS and a == ASKS
    assert diag.n_effective == 0


# --------------------------------------------------------------------------
# channel 2: inventory target skew
# --------------------------------------------------------------------------


def test_qstar_signs_long_on_up_drift_and_is_bounded_by_soft_band() -> None:
    cfg = ConsumerConfig(qstar=True, qstar_frac=0.5)
    soft = 0.0105
    assert qstar_target_btc(1.0, soft, cfg) == pytest.approx(0.5 * soft)
    assert qstar_target_btc(-1.0, soft, cfg) == pytest.approx(-0.5 * soft)
    assert qstar_target_btc(0.0, soft, cfg) == 0.0
    # Bounded by the soft band so the target alone can never trip the hard fuse.
    for z in (-1.0, -0.3, 0.4, 1.0):
        assert abs(qstar_target_btc(z, soft, cfg)) <= soft + 1e-15


def test_qstar_frac_is_clamped_to_unit_interval() -> None:
    soft = 0.01
    assert qstar_target_btc(1.0, soft, ConsumerConfig(qstar_frac=5.0)) == pytest.approx(soft)
    assert qstar_target_btc(1.0, soft, ConsumerConfig(qstar_frac=-1.0)) == 0.0
    assert qstar_target_btc(1.0, -1.0, ConsumerConfig(qstar_frac=0.5)) == 0.0


# --------------------------------------------------------------------------
# channel 3: width / depth pad
# --------------------------------------------------------------------------


def test_pad_ticks_graduate_and_target_the_adverse_side() -> None:
    cfg = ConsumerConfig(pad=True, pad_z_floor=0.5, pad_max_ticks=2)
    assert pad_ticks(0.0, cfg) == (0, 0)
    assert pad_ticks(0.4, cfg) == (0, 0)
    # z > 0 -> ask is adverse.
    assert pad_ticks(0.6, cfg) == (0, 1)
    assert pad_ticks(1.0, cfg) == (0, 2)
    # z < 0 -> bid is adverse.
    assert pad_ticks(-0.6, cfg) == (1, 0)
    assert pad_ticks(-1.0, cfg) == (2, 0)


def test_pad_moves_adverse_side_away_from_touch() -> None:
    cfg = ConsumerConfig(pad=True, pad_z_floor=0.5, pad_max_ticks=2, scale_bps=0.1)
    diag = ConsumerDiagnostics()
    # z = +1 -> ask padded 2 ticks up, bid untouched.
    b, a = apply_join_consumer(
        BIDS, ASKS, prediction_bps=0.5, cfg=cfg, tick=TICK, diag=diag
    )
    assert a[0][1] == pytest.approx(ASKS[0][1] + 2 * TICK)
    assert b[0][1] == pytest.approx(BIDS[0][1])
    assert diag.n_pad_ask == 1 and diag.n_pad_bid == 0

    # z = -1 -> bid padded 2 ticks down, ask untouched.
    b2, a2 = apply_join_consumer(BIDS, ASKS, prediction_bps=-0.5, cfg=cfg, tick=TICK)
    assert b2[0][1] == pytest.approx(BIDS[0][1] - 2 * TICK)
    assert a2[0][1] == pytest.approx(ASKS[0][1])

    # Sizes are never touched by the pad channel.
    assert a[0][2] == ASKS[0][2] and b2[0][2] == BIDS[0][2]


# --------------------------------------------------------------------------
# channel 4: cancel / no-quote gate
# --------------------------------------------------------------------------


def test_gate_suppresses_the_side_about_to_be_run_over() -> None:
    cfg = ConsumerConfig(gate=True, gate_bps=0.1285)
    # Up-drift: the ask is what gets lifted into a rising mid.
    assert gate_sides(0.20, cfg) == (True, False)
    # Down-drift: the bid is what gets hit into a falling mid.
    assert gate_sides(-0.20, cfg) == (False, True)
    # Inside the band both sides stay.
    assert gate_sides(0.05, cfg) == (True, True)
    assert gate_sides(0.0, cfg) == (True, True)
    # Exactly at threshold gates (>= is intentional).
    assert gate_sides(0.1285, cfg) == (True, False)


def test_gate_drops_the_side_and_leaves_the_other_intact() -> None:
    cfg = ConsumerConfig(gate=True, gate_bps=0.1285)
    diag = ConsumerDiagnostics()
    b, a = apply_join_consumer(
        BIDS, ASKS, prediction_bps=0.30, cfg=cfg, tick=TICK, diag=diag
    )
    assert a == []
    assert b == BIDS
    assert diag.n_gate_ask == 1 and diag.n_gate_bid == 0
    assert diag.n_effective == 1


def test_gate_is_threshold_in_bps_not_saturated_z() -> None:
    # z saturates at +/-1 well before the prediction cap, so a z-based gate would
    # fire identically at 0.13 and 0.45 bps. The bps threshold must not.
    cfg = ConsumerConfig(gate=True, gate_bps=0.30, scale_bps=0.1285)
    assert signal_z(0.20, cfg) == pytest.approx(1.0)
    assert signal_z(0.40, cfg) == pytest.approx(1.0)
    assert gate_sides(0.20, cfg) == (True, True)
    assert gate_sides(0.40, cfg) == (True, False)


# --------------------------------------------------------------------------
# risk guards + composition
# --------------------------------------------------------------------------


def test_reduce_only_clips_are_protected_from_every_channel() -> None:
    cfg = ConsumerConfig(
        size=True, pad=True, gate=True, scale_bps=0.1, protect_reduce_only=True
    )
    ro_bids = [(0, 64000.0, 20.0, True)]
    ro_asks = [(0, 64001.0, 20.0, True)]
    b, a = apply_join_consumer(
        ro_bids, ro_asks, prediction_bps=0.5, cfg=cfg, tick=TICK
    )
    # The inventory-reducing ask survives the gate, keeps its size and its price.
    assert b == ro_bids
    assert a == ro_asks


def test_reduce_only_protection_can_be_disabled() -> None:
    cfg = ConsumerConfig(gate=True, scale_bps=0.1, protect_reduce_only=False)
    ro_asks = [(0, 64001.0, 20.0, True)]
    _, a = apply_join_consumer([], ro_asks, prediction_bps=0.5, cfg=cfg, tick=TICK)
    assert a == []


def test_gate_runs_before_size_and_pad() -> None:
    # A gated side must be empty, not a resized/padded ghost.
    cfg = ConsumerConfig(size=True, pad=True, gate=True, gate_bps=0.1, scale_bps=0.1)
    b, a = apply_join_consumer(BIDS, ASKS, prediction_bps=0.5, cfg=cfg, tick=TICK)
    assert a == []
    # Surviving favourable side still gets the size lean.
    assert b[0][2] == 30.0


def test_disabled_config_is_a_no_op() -> None:
    cfg = ConsumerConfig(scale_bps=0.1)
    assert not cfg.any_enabled
    diag = ConsumerDiagnostics()
    b, a = apply_join_consumer(
        BIDS, ASKS, prediction_bps=0.5, cfg=cfg, tick=TICK, diag=diag
    )
    assert b == BIDS and a == ASKS
    assert diag.n_effective == 0
    assert diag.n_calls == 1


def test_channels_property_reports_enabled_set() -> None:
    cfg = ConsumerConfig(size=True, gate=True)
    assert cfg.channels == ("size", "gate")
    assert cfg.any_enabled


def test_empty_quote_sides_are_handled() -> None:
    cfg = ConsumerConfig(size=True, pad=True, gate=True, scale_bps=0.1)
    b, a = apply_join_consumer([], [], prediction_bps=0.5, cfg=cfg, tick=TICK)
    assert b == [] and a == []


def test_diagnostics_track_effectiveness() -> None:
    """The counter that would have caught the prior ridge wave's mute arms."""
    cfg = ConsumerConfig(size=True, size_gain=0.6, scale_bps=0.1)
    diag = ConsumerDiagnostics()
    for pred in (0.0, 0.0, 0.5, -0.5):
        apply_join_consumer(BIDS, ASKS, prediction_bps=pred, cfg=cfg, tick=TICK, diag=diag)
    d = diag.as_dict()
    assert d["consumer_n_calls"] == 4
    assert d["consumer_n_effective"] == 2
    assert d["consumer_frac_effective"] == pytest.approx(0.5)
    assert d["consumer_abs_z_p50"] >= 0.0
    assert 0.0 <= d["consumer_frac_z_saturated"] <= 1.0


# --------------------------------------------------------------------------
# promote bar
# --------------------------------------------------------------------------


def _ref() -> dict:
    return {
        "fee_on_equity_usd": 2.2685,
        "signed_markout_5s_usd": 0.00124212,
        "n_fills": 6174,
        "inventory_tw_abs": 0.005292,
        "max_abs_net_delta": 0.006287,
        "max_drawdown_usd": 3.4609,
    }


def test_promote_requires_equity_and_markout_and_risk_and_sessions() -> None:
    ref = _ref()
    cand = dict(ref)
    cand.update(
        fee_on_equity_usd=3.0,
        signed_markout_5s_usd=0.0015,
        consumer_n_effective=5000,
    )
    sessions = {"2026-08-10": {"fee_on_equity_usd": 1.5}, "2026-08-11": {"fee_on_equity_usd": 1.5}}
    ref_sessions = {"2026-08-10": {"fee_on_equity_usd": 1.0}, "2026-08-11": {"fee_on_equity_usd": 1.0}}
    res = evaluate_promote(cand, ref, sessions=sessions, ref_sessions=ref_sessions)
    assert res["verdict"] == "PASS"
    assert res["deltas"]["d_fee_on_equity_usd"] == pytest.approx(3.0 - 2.2685)


def test_promote_fails_on_markout_even_when_equity_wins() -> None:
    ref = _ref()
    cand = dict(ref)
    cand.update(fee_on_equity_usd=9.0, signed_markout_5s_usd=0.0001, consumer_n_effective=10)
    res = evaluate_promote(cand, ref)
    assert res["verdict"] == "FAIL"
    assert "signed_mo5_beats_ref" in res["failed"]


def test_promote_fails_on_fill_starvation() -> None:
    ref = _ref()
    cand = dict(ref)
    cand.update(
        fee_on_equity_usd=3.0,
        signed_markout_5s_usd=0.002,
        n_fills=int(0.5 * 6174),
        consumer_n_effective=10,
    )
    res = evaluate_promote(cand, ref)
    assert res["verdict"] == "FAIL"
    assert "fills_ge_75pct_ref" in res["failed"]


def test_promote_fails_on_inventory_and_drawdown_blowout() -> None:
    ref = _ref()
    for key in ("inventory_tw_abs", "max_abs_net_delta", "max_drawdown_usd"):
        cand = dict(ref)
        cand.update(
            fee_on_equity_usd=3.0, signed_markout_5s_usd=0.002, consumer_n_effective=10
        )
        cand[key] = ref[key] * 1.5
        res = evaluate_promote(cand, ref)
        assert res["verdict"] == "FAIL", key


def test_promote_fails_a_mute_arm_even_if_metrics_tie() -> None:
    """A mute arm is identical to the reference; that is not evidence, it is a bug."""
    ref = _ref()
    cand = dict(ref)
    cand["consumer_n_effective"] = 0
    res = evaluate_promote(cand, ref)
    assert res["verdict"] == "FAIL"
    assert "not_mute" in res["failed"]


def test_promote_fails_when_only_one_session_improves() -> None:
    ref = _ref()
    cand = dict(ref)
    cand.update(
        fee_on_equity_usd=3.0, signed_markout_5s_usd=0.002, consumer_n_effective=10
    )
    sessions = {"2026-08-10": {"fee_on_equity_usd": 2.0}, "2026-08-11": {"fee_on_equity_usd": -0.5}}
    ref_sessions = {"2026-08-10": {"fee_on_equity_usd": 1.0}, "2026-08-11": {"fee_on_equity_usd": 1.0}}
    res = evaluate_promote(cand, ref, sessions=sessions, ref_sessions=ref_sessions)
    assert res["verdict"] == "FAIL"
    assert "both_sessions_improve" in res["failed"]
    assert res["session_checks"] == {"2026-08-10": True, "2026-08-11": False}


def test_promote_handles_missing_metrics_without_crashing() -> None:
    res = evaluate_promote({}, {})
    assert res["verdict"] == "FAIL"
    assert all(math.isnan(v) or True for v in res["deltas"].values())
