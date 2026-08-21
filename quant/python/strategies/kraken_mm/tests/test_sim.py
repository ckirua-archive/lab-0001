"""End-to-end sim + live refuse + optional public MD."""

from __future__ import annotations

import os

import pytest

from kraken_mm.config import MmConfig, assert_paper_only, live_enabled
from kraken_mm.sim.runner import run_sim


def test_run_sim_offline():
    cfg = MmConfig(
        live=False,
        mode="sim",
        sim_steps=25,
        seed=99,
        max_net_delta_coin=0.001,
        clip_coin=0.0001,
        portfolio_max_n=3,
        portfolio_min_names=2,
        use_public_md=False,
    )
    summary = run_sim(cfg)
    assert summary.live is False
    assert summary.steps == 25
    assert summary.md_source == "synthetic"
    assert "PF_XBTUSD" in summary.symbols or any(s.startswith("PF_") for s in summary.symbols)
    assert isinstance(summary.total_fills, int)


def test_assert_paper_only_blocks_live(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_LIVE", "1")
    assert live_enabled() is True
    with pytest.raises(RuntimeError, match="live orders"):
        assert_paper_only()
    monkeypatch.delenv("KRAKEN_MM_LIVE", raising=False)
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    with pytest.raises(RuntimeError, match="live orders"):
        run_sim(MmConfig(sim_steps=2))


def test_sim_hard_fuse_flattens():
    cfg = MmConfig(
        live=False,
        sim_steps=5,
        seed=1,
        max_net_delta_coin=0.001,
        soft_net_delta_frac=0.6,
        clip_coin=0.0001,
        portfolio_max_n=3,
        portfolio_min_names=2,
        use_public_md=False,
        continuous=False,
    )
    summary = run_sim(cfg)
    assert summary.flatten_events >= 1
    assert abs(summary.final_nets.get("XBT", 0.0)) < cfg.max_net_delta_coin


def test_continuous_stops_on_flag(monkeypatch):
    """Continuous mode exits when the stop flag is set mid-loop."""
    import kraken_mm.sim.runner as runner_mod
    from kraken_mm.sim.gateway import SyntheticBookFeed

    steps_seen = {"n": 0}
    orig_step = SyntheticBookFeed.step

    def step_and_maybe_stop(self, dt: float):  # type: ignore[no-untyped-def]
        steps_seen["n"] += 1
        if steps_seen["n"] >= 4:
            runner_mod._STOP = True
        return orig_step(self, dt)

    monkeypatch.setattr(SyntheticBookFeed, "step", step_and_maybe_stop)
    cfg = MmConfig(
        live=False,
        continuous=True,
        use_public_md=False,
        sim_steps=80,
        seed=2,
        sim_dt_s=0.01,
        max_net_delta_coin=0.001,
        clip_coin=0.0001,
        portfolio_max_n=2,
        portfolio_min_names=1,
    )
    summary = run_sim(cfg, verbose=False)
    assert summary.live is False
    assert "loop" in summary.mode
    assert summary.steps >= 3
    assert summary.steps < 80



@pytest.mark.skipif(
    os.environ.get("KRAKEN_MM_NETWORK_TESTS", "").strip() not in ("1", "true", "yes", "on"),
    reason="set KRAKEN_MM_NETWORK_TESTS=1 to hit futures.kraken.com",
)
def test_public_md_tickers_and_short_sim():
    from kraken_mm.sim.public_md import PublicFuturesMd

    md = PublicFuturesMd(timeout=15.0)
    ticks = md.tickers(["PF_XBTUSD", "PF_ETHUSD", "FF_XBTUSD_260925"])
    assert "PF_XBTUSD" in ticks
    assert "PF_ETHUSD" in ticks
    assert ticks["PF_XBTUSD"].bid > 0
    assert ticks["PF_XBTUSD"].ask >= ticks["PF_XBTUSD"].bid

    cfg = MmConfig(
        live=False,
        mode="public",
        use_public_md=True,
        sim_steps=3,
        public_poll_sleep_s=0.2,
        public_poll_trades=False,
        max_net_delta_coin=0.001,
        clip_coin=0.0001,
        portfolio_max_n=3,
        portfolio_min_names=2,
        seed=3,
    )
    summary = run_sim(cfg)
    assert summary.live is False
    assert summary.md_source.startswith("public")
    assert summary.md_sources.get("PF_XBTUSD") == "public"
    assert summary.md_sources.get("PF_ETHUSD") == "public"
