"""Unit tests for forward shadow validation (collectors / scorer / parity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stink_quoter.futures.binance_toxicity import LiveTradeToxicity, build_trade_toxicity
from stink_quoter.futures.fee_hurdle import FeeHurdlePolicy, expected_round_trip_bps
from stink_quoter.futures.live_engine import FutDesiredOrder
from stink_quoter.futures.shadow.l2_book import LocalL2Book
from stink_quoter.futures.shadow.scorer import ShadowScorer
from stink_quoter.futures.shadow.storage import ShadowStore


def test_l2_book_applies_diff_after_snapshot_straddle() -> None:
    book = LocalL2Book("BTCUSDT")
    book.bids = {100.0: 1.0}
    book.asks = {101.0: 1.0}
    book.last_update_id = 100
    book.resync_requested = False
    book.buffer_event(
        {
            "U": 99,
            "u": 101,
            "b": [["100.0", "2.0"], ["99.5", "1.5"]],
            "a": [["101.0", "0.0"], ["101.5", "3.0"]],
            "E": 1_000,
            "_recv_ms": 1_010,
        }
    )
    assert book._try_sync_locked()  # noqa: SLF001
    assert book.synced
    assert book.bids[100.0] == 2.0
    assert 101.0 not in book.asks
    assert book.asks[101.5] == 3.0
    top = book.top()
    assert top["synced"]
    assert top["latency_ms"] == 10


def test_l2_band_depths_valid_when_synced() -> None:
    book = LocalL2Book("ETHUSDT")
    book.bids = {99.0: 2.0, 98.0: 5.0}
    book.asks = {101.0: 2.0, 102.0: 5.0}
    book.last_update_id = 1
    book.synced = True
    bands = book.band_depths_pct(bands_pct=(1.0, 2.0))
    assert bands["valid"]
    assert bands["bid_depth"][0] > 0
    assert bands["ask_depth"][0] > 0


def test_shadow_scorer_models_emit_skip_half_full() -> None:
    scorer = ShadowScorer(
        fee_hurdle=FeeHurdlePolicy(
            expected_fee_bps=expected_round_trip_bps(maker_entry_p=0.7),
            reserve_bps=50.0,  # force skip for shallow edge
            hurdle_mult=1.0,
            full_mult=1.25,
            safety_bps=0.0,
        ),
        tox_skip=0.2,
        tox_full=0.05,
    )
    od = FutDesiredOrder(
        pair="PF_XRPUSD",
        side="buy",
        depth=0.012,
        limit=1.0,
        size=10.0,
        ref=1.02,
        risk_usd=10.0,
        sizing="fixed",
        mid=1.01,
    )
    tox = {"valid": True, "signed_notional_60": 5.0, "cvd_acceleration": 2.0, "side_run": 3.0}
    # Fill remaining trade names with zeros via LiveTradeToxicity path
    online = LiveTradeToxicity()
    online.on_agg_trade(
        transact_time_ms=1_000, price=1.0, quantity=1.0, is_buyer_maker=False
    )
    online.on_agg_trade(
        transact_time_ms=2_000, price=1.01, quantity=2.0, is_buyer_maker=False
    )
    snap = online.snapshot(2_000)
    score = scorer.score_order(od, mid_binance=1.015, tox_row=snap if snap.get("valid") else tox)
    # Deployed baseline now mirrors live fee hurdle (same size_mult family).
    assert score.models["deployed"].size_mult in (0.0, 0.5, 1.0)
    assert score.models["deployed"].size_mult == score.models["fee_hurdle"].size_mult
    assert score.models["fee_hurdle"].size_mult in (0.0, 0.5, 1.0)
    assert score.models["um_toxicity"].size_mult in (0.0, 0.5, 1.0)
    assert "fee_tox_mix" in score.models
    assert score.models["fee_tox_mix"].size_mult in (0.0, 0.5, 1.0)
    assert score.models["fee_tox_mix"].action in ("skip", "half", "full")
    assert "PF_XRPUSD" in scorer.concentration()["by_pair_share"]


def test_option_c_fee_tox_mix_composition() -> None:
    """Option C: tox hard-skip only when fee is marginal (half)."""
    from stink_quoter.futures.fee_tox_mix import compose_option_c, discrete_action

    # Fee skip stays 0 regardless of tox.
    assert compose_option_c(0.0, 0.0) == 0.0
    assert compose_option_c(0.0, 0.5) == 0.0
    assert compose_option_c(0.0, 1.0) == 0.0

    # Fee full ignores tox half (and tox skip does not apply under Option C
    # unless fee is marginal — fee full stays full even if tox votes skip).
    assert compose_option_c(1.0, 0.5) == 1.0
    assert compose_option_c(1.0, 0.0) == 1.0
    assert compose_option_c(1.0, 1.0) == 1.0

    # Fee half + tox skip → 0; fee half + tox full/half → 0.5.
    assert compose_option_c(0.5, 0.0) == 0.0
    assert compose_option_c(0.5, 1.0) == 0.5
    assert compose_option_c(0.5, 0.5) == 0.5

    assert discrete_action(0.0) == "skip"
    assert discrete_action(0.5) == "half"
    assert discrete_action(1.0) == "full"

    # Scorer wires mix and scales fill CF PnL by size_mult.
    od = FutDesiredOrder(
        pair="PF_SOLUSD",
        side="buy",
        depth=0.012,
        limit=100.0,
        size=1.0,
        ref=101.0,
        risk_usd=10.0,
        sizing="fixed",
        mid=100.0,
    )

    # Force fee skip via huge reserve → mix must stay 0 even with clean tox.
    scorer_skip = ShadowScorer(
        fee_hurdle=FeeHurdlePolicy(
            expected_fee_bps=10.0, reserve_bps=100.0, hurdle_mult=1.0, full_mult=1.25
        )
    )
    score_skip = scorer_skip.score_order(
        od, mid_binance=100.1, tox_row={"valid": False}
    )
    assert score_skip.models["fee_hurdle"].size_mult == 0.0
    assert score_skip.models["fee_tox_mix"].size_mult == 0.0
    assert score_skip.models["fee_tox_mix"].action == "skip"

    # Direct composition through mix_c_score_fields for half+tox paths.
    from stink_quoter.futures.fee_tox_mix import mix_c_score_fields

    half_tox_skip = mix_c_score_fields(fee_mult=0.5, tox_mult=0.0)
    assert half_tox_skip["size_mult"] == 0.0
    assert half_tox_skip["action"] == "skip"
    assert "mix_c_tox_skip_fee_marginal" in half_tox_skip["skip_reason"]

    half_tox_full = mix_c_score_fields(fee_mult=0.5, tox_mult=1.0)
    assert half_tox_full["size_mult"] == 0.5
    assert half_tox_full["action"] == "half"

    full_tox_half = mix_c_score_fields(fee_mult=1.0, tox_mult=0.5)
    assert full_tox_half["size_mult"] == 1.0
    assert full_tox_half["action"] == "full"

    # Scaled PnL on fill CF.
    score = scorer_skip.score_order(od, mid_binance=100.1, tox_row={"valid": False})
    # Inject a half-size mix for CF scaling check via annotate on fee_hurdle skip.
    annotated = scorer_skip.annotate_fill_counterfactual(
        score, realized_net_usd=-2.0, fill_ts=score.ts + 30
    )
    cf_mix = annotated.counterfactual["by_model"]["fee_tox_mix"]
    assert cf_mix["scaled_pnl_usd"] == pytest.approx(0.0)  # skip → 0
    assert cf_mix["action"] == "skip"
    assert "size_mult" in cf_mix


def test_shadow_store_mix_action_rates(tmp_path: Path) -> None:
    store = ShadowStore(tmp_path)
    store.write_score(
        {
            "ts": 1.0,
            "pair": "PF_XBTUSD",
            "models": {
                "deployed": {"size_mult": 1.0, "action": "full"},
                "fee_hurdle": {"size_mult": 0.5, "action": "half"},
                "um_toxicity": {"size_mult": 0.0, "action": "skip"},
                "fee_tox_mix": {"size_mult": 0.0, "action": "skip"},
            },
        }
    )
    store.write_score(
        {
            "ts": 2.0,
            "pair": "PF_ETHUSD",
            "models": {
                "deployed": {"size_mult": 1.0, "action": "full"},
                "fee_hurdle": {"size_mult": 1.0, "action": "full"},
                "um_toxicity": {"size_mult": 1.0, "action": "full"},
                "fee_tox_mix": {"size_mult": 1.0, "action": "full"},
            },
        }
    )
    path = store.flush_metrics()
    payload = json.loads(path.read_text())
    assert payload["skips_by_model"]["fee_tox_mix"] == 1
    assert payload["size_action_by_model"]["fee_tox_mix"]["skip"] == 1
    assert payload["size_action_by_model"]["fee_tox_mix"]["full"] == 1
    assert payload["size_action_rates_by_model"]["fee_tox_mix"]["skip"] == pytest.approx(
        0.5
    )
    store.close()


def test_counterfactual_marks_skip_loser() -> None:
    scorer = ShadowScorer()
    od = FutDesiredOrder(
        pair="PF_ADAUSD",
        side="sell",
        depth=0.02,
        limit=0.5,
        size=20.0,
        ref=0.49,
        risk_usd=10.0,
        sizing="fixed",
        mid=0.48,
    )
    score = scorer.score_order(
        od,
        mid_binance=0.481,
        tox_row={"valid": False},
    )
    # Force fee skip for annotation test by rebuilding with huge reserve.
    scorer2 = ShadowScorer(
        fee_hurdle=FeeHurdlePolicy(
            expected_fee_bps=10.0, reserve_bps=100.0, hurdle_mult=1.0, full_mult=1.25
        )
    )
    score = scorer2.score_order(od, mid_binance=0.481, tox_row={"valid": False})
    assert score.models["fee_hurdle"].size_mult == 0.0
    annotated = scorer2.annotate_fill_counterfactual(
        score, realized_net_usd=-0.5, fill_ts=score.ts + 60
    )
    cf = annotated.counterfactual["by_model"]["fee_hurdle"]
    assert cf["correct_skip_loser"] is True
    assert cf["missed_winner"] is False


def test_journal_realized_net_usd_prefers_net_pnl() -> None:
    from stink_quoter.futures.shadow.runner import journal_realized_net_usd

    # Live ``logs/futures_trades.jsonl`` schema.
    row = {
        "pair": "PF_ADAUSD",
        "side": "short",
        "gross_pnl": 0.03552,
        "net_pnl": -0.020632236,
        "exit_ts": 1786570633.464844,
    }
    assert journal_realized_net_usd(row) == pytest.approx(-0.020632236)
    # Explicit zero must not fall through falsy ``or`` chains.
    assert journal_realized_net_usd({"net_pnl": 0.0}) == 0.0
    # Aliases still accepted.
    assert journal_realized_net_usd({"net_pnl_usd": 1.25}) == pytest.approx(1.25)
    assert journal_realized_net_usd({"pnl_usd": -0.5}) == pytest.approx(-0.5)
    assert journal_realized_net_usd({}) == 0.0


def test_pick_pending_score_matches_trade_side() -> None:
    from stink_quoter.futures.shadow.runner import (
        append_pending_score,
        pick_pending_score_for_trade,
    )
    from types import SimpleNamespace

    pending: list[Any] = []
    append_pending_score(pending, SimpleNamespace(side="long", ts=100.0))
    append_pending_score(pending, SimpleNamespace(side="short", ts=110.0))
    append_pending_score(pending, SimpleNamespace(side="long", ts=120.0))  # replaces prior long
    assert len(pending) == 2

    score, rem = pick_pending_score_for_trade(
        pending, trade_side="short", target_ts=105.0
    )
    assert score is not None
    assert score.side == "short"
    assert [s.side for s in rem] == ["long"]

    # Opposite-only pending → no join (avoids long-vs-short CF mismatch).
    score2, rem2 = pick_pending_score_for_trade(
        rem, trade_side="short", target_ts=105.0
    )
    assert score2 is None
    assert rem2 == rem


def test_annotate_fill_counterfactual_uses_journal_net() -> None:
    from stink_quoter.futures.shadow.runner import journal_realized_net_usd

    scorer = ShadowScorer()
    od = FutDesiredOrder(
        pair="PF_ZECUSD",
        side="sell",
        depth=0.02,
        limit=498.0,
        size=0.08,
        ref=497.0,
        risk_usd=10.0,
        sizing="fixed",
        mid=496.5,
    )
    score = scorer.score_order(od, mid_binance=496.6, tox_row={"valid": False})
    journal = {
        "pair": "PF_ZECUSD",
        "side": "short",
        "net_pnl": 0.06024552,
        "gross_pnl": 0.116,
        "exit_ts": score.ts + 100,
    }
    net = journal_realized_net_usd(journal)
    annotated = scorer.annotate_fill_counterfactual(
        score, realized_net_usd=net, fill_ts=float(journal["exit_ts"])
    )
    cf = annotated.counterfactual
    assert cf["realized_net_usd"] == pytest.approx(0.06024552)
    assert cf["winner"] is True
    assert cf["by_model"]["deployed"]["kept_winner"] is True
    assert cf["by_model"]["deployed"]["kept_loser"] is False


def test_online_toxicity_parity_with_batch_helper() -> None:
    ts = np.asarray([1_000, 2_000, 3_000, 5_000], dtype=np.int64)
    px = np.asarray([10.0, 10.1, 10.05, 10.2])
    qty = np.asarray([1.0, 2.0, 1.5, 4.0])
    maker = np.asarray([True, False, True, False])
    batch = build_trade_toxicity(
        transact_time_ms=ts,
        price=px,
        quantity=qty,
        is_buyer_maker=maker,
        decision_time_ms=np.asarray([5_000], dtype=np.int64),
    ).asof(5_000)
    online = LiveTradeToxicity()
    for row in zip(ts, px, qty, maker):
        online.on_agg_trade(
            transact_time_ms=int(row[0]),
            price=float(row[1]),
            quantity=float(row[2]),
            is_buyer_maker=bool(row[3]),
        )
    live = online.snapshot(5_000)
    for name in ("signed_notional_60", "trade_intensity", "side_run", "burstiness"):
        assert np.isclose(batch[name], live[name], rtol=1e-9, atol=1e-9)


def test_shadow_store_writes_metrics(tmp_path: Path) -> None:
    store = ShadowStore(tmp_path)
    store.write_score(
        {
            "ts": 1.0,
            "pair": "PF_XBTUSD",
            "models": {
                "deployed": {"size_mult": 1.0},
                "fee_hurdle": {"size_mult": 0.0},
            },
        }
    )
    path = store.flush_metrics()
    payload = json.loads(path.read_text())
    assert payload["arms_scored"] == 1
    assert payload["skips_by_model"]["fee_hurdle"] == 1
    assert payload["would_arm_by_model"]["deployed"] == 1
    store.close()
