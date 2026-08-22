from __future__ import annotations

from kraken_mm.liq_feed import liq_apply_quotes, liq_reversal_enabled
from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.liq_reversal import (
    FADE_JOIN_CLIP_MULT,
    LiqDecision,
    LiqReversalConfig,
    apply_liq_reversal,
)


def test_liq_reversal_env_aliases(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_SHADOW", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIVE_ORDERS", raising=False)
    assert not liq_reversal_enabled()
    assert not liq_apply_quotes(paper=True)
    assert not liq_apply_quotes(paper=False)
    monkeypatch.setenv("LIQ_REVERSAL", "1")
    assert liq_reversal_enabled()
    # Track-only: master flag does not apply without APPLY_* .
    assert not liq_apply_quotes(paper=True)
    assert not liq_apply_quotes(paper=False)


def test_apply_paper_not_enabled_by_live_orders(monkeypatch):
    """LIVE_ORDERS alone must never enable overlay apply."""
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY", raising=False)
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    assert not liq_apply_quotes(paper=False)
    assert not liq_apply_quotes(paper=True)
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL", "1")
    assert liq_reversal_enabled()
    assert not liq_apply_quotes(paper=False)
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", "1")
    # Paper flag must not leak onto the live-orders path.
    assert not liq_apply_quotes(paper=False)
    assert liq_apply_quotes(paper=True)


def test_apply_live_explicit_flag(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL", "1")
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", raising=False)
    cfg = LiqReversalConfig.from_env()
    assert cfg.enabled
    assert not cfg.apply_live
    assert not liq_apply_quotes(paper=False)
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", "1")
    cfg2 = LiqReversalConfig.from_env()
    assert cfg2.apply_live
    assert liq_apply_quotes(paper=False)


def test_apply_paper_enables_track(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("LIQ_REVERSAL", raising=False)
    monkeypatch.delenv("KRAKEN_MM_LIVE_ORDERS", raising=False)
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", "1")
    assert liq_reversal_enabled()
    assert liq_apply_quotes(paper=True)


def test_log_only_blocks_apply(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", "1")
    monkeypatch.setenv("KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY", "1")
    monkeypatch.delenv("KRAKEN_MM_LIVE_ORDERS", raising=False)
    assert not liq_apply_quotes(paper=True)


def test_feed_evaluate_now_none():
    """LIVE runner omits now; must not TypeError on float(None)."""
    from kraken_mm.liq_feed import LiqReversalFeed

    feed = LiqReversalFeed(LiqReversalConfig(enabled=True))
    d = feed.evaluate("XBT", now=None, mid=100.0)
    assert d.enabled
    assert d.regime == "idle"


def test_feed_evaluate_omitted_now_mid_none():
    from kraken_mm.liq_feed import LiqReversalFeed

    feed = LiqReversalFeed(LiqReversalConfig(enabled=True))
    d = feed.evaluate("XBT")
    assert d.regime == "idle"
    d2 = feed.evaluate("ETH", now=None, mid=None)
    assert d2.regime == "idle"


def test_apply_withdraws_only():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 100.0, 0.001, 0)],
        asks=[QuoteLayer("sell", 101.0, 0.001, 0)],
    )
    decision = LiqDecision(
        True,
        True,
        "cascade",
        "buy",
        "buy",
        True,
        False,
        False,
        None,
        None,
        None,
        "cascade",
    )
    out, note = apply_liq_reversal(intent, decision)
    assert note == "withdraw_bid"
    assert not out.bids and out.asks


def test_fade_join_bumps_clip():
    intent = QuoteIntent(
        symbol="PF_ETHUSD",
        bids=[QuoteLayer("buy", 2400.0, 0.004, 0)],
        asks=[QuoteLayer("sell", 2401.0, 0.004, 0)],
    )
    decision = LiqDecision(
        True,
        True,
        "fade",
        "buy",
        "sell",
        False,
        True,
        True,
        None,
        None,
        None,
        "fade",
    )
    out, note = apply_liq_reversal(intent, decision)
    assert "withdraw_ask" in note
    assert "fade_join_clip" in note
    assert not out.asks
    assert abs(out.bids[0].size - 0.004 * FADE_JOIN_CLIP_MULT) < 1e-12
