"""Tests for SHM/REST mid freshness and LIVE cross-check gate."""

from __future__ import annotations

import time

import pytest

from kraken_mm import mid_source


@pytest.fixture(autouse=True)
def _clean_md(monkeypatch):
    mid_source.clear_md_cache()
    monkeypatch.setenv("KRAKEN_MD_VIA_GATEWAY", "1")
    monkeypatch.setenv("KRAKEN_MD_FALLBACK_REST", "1")
    monkeypatch.setenv("KRAKEN_MD_STALE_MS", "500")
    monkeypatch.setenv("KRAKEN_MD_MAX_AGE_S", "2")
    monkeypatch.setenv("KRAKEN_MD_CROSS_CHECK_BPS", "75")
    yield
    mid_source.clear_md_cache()


def _seed_shm(symbol: str, mid: float, *, age_s: float = 0.0) -> None:
    now = time.monotonic() - float(age_s)
    mid_source._md_cache[symbol] = {
        "bid": mid - 0.5,
        "ask": mid + 0.5,
        "mid": mid,
        "last": mid,
        "ts_mono": now,
    }


def test_stale_age_rejects_shm_for_live(monkeypatch):
    monkeypatch.setenv("KRAKEN_MD_STALE_MS", "100")
    monkeypatch.setenv("KRAKEN_MD_MAX_AGE_S", "0.2")
    _seed_shm("PF_XBTUSD", 73_000.0, age_s=1.0)
    row = mid_source.cached_row("PF_XBTUSD")
    assert row is not None
    assert row["source"] == "gateway_stale"
    ok, reason = mid_source.mid_usable_for_live(row)
    assert not ok
    assert reason == "gateway_stale"


def test_fresh_shm_agreeing_with_rest_allowed(monkeypatch):
    monkeypatch.setattr(mid_source, "drain_gateway_md", lambda max_n=128: 0)
    _seed_shm("PF_XBTUSD", 78_000.0, age_s=0.0)

    def rest(_syms):
        return {
            "PF_XBTUSD": {
                "bid": 77_999.0,
                "ask": 78_001.0,
                "mid": 78_000.0,
                "last": 78_000.0,
            }
        }

    out = mid_source.resolve_tickers(["PF_XBTUSD"], rest_tickers=rest)
    row = out["PF_XBTUSD"]
    assert row["source"] == "gateway"
    assert abs(float(row["mid"]) - 78_000.0) < 1e-6
    ok, reason = mid_source.mid_usable_for_live(row)
    assert ok
    assert reason == "gateway"


def test_divergent_shm_rejected_falls_back_to_rest(monkeypatch):
    monkeypatch.setattr(mid_source, "drain_gateway_md", lambda max_n=128: 0)
    # Overnight garbage ~73k vs live ~78k (~640 bps).
    _seed_shm("PF_XBTUSD", 73_250.0, age_s=0.0)

    def rest(_syms):
        return {
            "PF_XBTUSD": {
                "bid": 77_999.0,
                "ask": 78_001.0,
                "mid": 78_000.0,
                "last": 78_000.0,
            }
        }

    out = mid_source.resolve_tickers(["PF_XBTUSD"], rest_tickers=rest)
    row = out["PF_XBTUSD"]
    assert row["source"] == "rest_after_divergent_shm"
    assert abs(float(row["mid"]) - 78_000.0) < 1e-6
    assert float(row["rejected_shm_mid"]) == pytest.approx(73_250.0)
    assert float(row["cross_check_bps"]) > 75.0
    ok, _ = mid_source.mid_usable_for_live(row)
    assert ok  # REST substitute is LIVE-safe


def test_assert_mids_fresh_refuses_when_rest_after_diverge_disabled(monkeypatch):
    monkeypatch.setenv("KRAKEN_MD_LIVE_ALLOW_REST_AFTER_DIVERGE", "0")
    monkeypatch.setattr(mid_source, "drain_gateway_md", lambda max_n=256: 0)
    _seed_shm("PF_XBTUSD", 73_000.0, age_s=0.0)

    def rest(_syms):
        return {"PF_XBTUSD": {"bid": 78_000.0, "ask": 78_001.0, "mid": 78_000.5}}

    with pytest.raises(RuntimeError, match="mid freshness gate failed"):
        mid_source.assert_mids_fresh_for_live(
            ["PF_XBTUSD"], rest_tickers=rest
        )


def test_assert_mids_fresh_allows_agreeing_shm(monkeypatch):
    monkeypatch.setattr(mid_source, "drain_gateway_md", lambda max_n=256: 0)
    _seed_shm("PF_XBTUSD", 78_010.0, age_s=0.0)

    def rest(_syms):
        return {"PF_XBTUSD": {"bid": 78_000.0, "ask": 78_002.0, "mid": 78_001.0}}

    details = mid_source.assert_mids_fresh_for_live(
        ["PF_XBTUSD"], rest_tickers=rest
    )
    assert details["PF_XBTUSD"]["ok"] is True
    assert details["PF_XBTUSD"]["source"] == "gateway"


def test_mid_divergence_bps_helpers():
    # ~640 bps overnight gap
    div = mid_source.mid_divergence_bps(73_000.0, 78_000.0)
    assert div == pytest.approx(5000.0 / 78_000.0 * 1e4, rel=1e-6)
    assert mid_source.mid_divergence_bps(78_000.0, 78_000.0) == 0.0
