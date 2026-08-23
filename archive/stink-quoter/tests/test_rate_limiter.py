"""Unit tests for proactive Kraken REST token-bucket (no network)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.gateway.rate_limiter import (
    BucketConfig,
    TokenBucket,
    VenueRateLimiter,
    default_venue_configs,
    private_bucket_config,
    public_bucket_config,
)
from stink_quoter.live.market import KrakenPublicClient


def test_default_public_rps_burst_conservative():
    cfg = public_bucket_config()
    assert cfg.rate == pytest.approx(1.0)
    assert cfg.burst == pytest.approx(3.0)
    assert cfg.min_interval == pytest.approx(1.0)


def test_default_private_slightly_higher():
    cfg = private_bucket_config()
    assert cfg.rate == pytest.approx(1.5)
    assert cfg.burst == pytest.approx(4.0)


def test_default_venue_configs_include_aliases():
    cfgs = default_venue_configs()
    assert "kraken_public" in cfgs
    assert "spot_public" in cfgs
    assert "futures_public" in cfgs
    assert "spot_private" in cfgs
    assert "futures_private" in cfgs


def test_shared_public_bucket_drains_across_aliases():
    lim = VenueRateLimiter(
        {
            "spot_private": BucketConfig(rate=10.0, burst=10.0, min_interval=0.0),
            "futures_private": BucketConfig(rate=10.0, burst=10.0, min_interval=0.0),
            "kraken_public": BucketConfig(rate=0.01, burst=3.0, min_interval=0.0),
            "spot_public": BucketConfig(rate=0.01, burst=3.0, min_interval=0.0),
            "futures_public": BucketConfig(rate=0.01, burst=3.0, min_interval=0.0),
        }
    )
    pub = lim.bucket("kraken_public")
    assert lim.bucket("spot_public") is pub
    assert lim.bucket("futures_public") is pub
    for i in range(3):
        lim.acquire("spot_public" if i % 2 == 0 else "futures_public")
    assert pub.snapshot()["tokens"] < 0.5


def test_remote_limit_empties_bucket_and_blocks():
    b = TokenBucket(BucketConfig(rate=100.0, burst=5.0, min_interval=0.0), name="t")
    b.acquire()
    b.note_remote_limit("EAPI:Rate limit exceeded", cooldown_s=0.35)
    assert b.snapshot()["tokens"] == 0.0
    t0 = time.monotonic()
    waited = b.acquire(timeout=5.0)
    elapsed = time.monotonic() - t0
    assert waited >= 0.3
    assert elapsed >= 0.3


def test_sustained_rate_respects_min_interval():
    b = TokenBucket(BucketConfig(rate=2.0, burst=2.0, min_interval=0.5), name="t")
    t0 = time.monotonic()
    b.acquire()
    b.acquire()
    # burst allows 2 immediate; third must wait min_interval
    b.acquire()
    assert time.monotonic() - t0 >= 0.45


def test_public_client_calls_acquire_each_attempt():
    calls: list[str] = []
    notes: list[tuple[str, float]] = []

    def acquire() -> None:
        calls.append("acq")

    class _Resp:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    bodies = [
        b'{"error":["EAPI:Rate limit exceeded"],"result":{}}',
        b'{"error":[],"result":{"XXBTZUSD":{"b":["1"],"a":["2"],"c":["1.5"]}}}',
    ]
    idx = {"i": 0}

    def fake_urlopen(req, timeout=0):
        i = idx["i"]
        idx["i"] += 1
        return _Resp(bodies[i])

    client = KrakenPublicClient(
        acquire_fn=acquire,
        on_rate_limit=lambda m, c: notes.append((m, c)),
        max_retries=3,
        timeout=1.0,
    )
    with mock.patch(
        "stink_quoter.live.market.urllib.request.urlopen", side_effect=fake_urlopen
    ), mock.patch("stink_quoter.live.market.time.sleep", return_value=None):
        out = client.ticker("XBTUSD")
    assert out.mid > 0
    # acquire before each attempt (rate-limit + success)
    assert len(calls) >= 2
    assert notes and "rate" in notes[0][0].lower()


def test_wait_info_log_threshold(caplog):
    b = TokenBucket(
        BucketConfig(rate=10.0, burst=1.0, min_interval=2.1),
        name="kraken_public",
    )
    b.acquire()
    with caplog.at_level(logging.INFO, logger="stink_quoter.gateway.rate_limiter"):
        b.acquire(timeout=5.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("rate_limiter" in m and "wait" in m.lower() for m in msgs)


def test_short_wait_is_debug_not_info_flood(caplog):
    b = TokenBucket(
        BucketConfig(rate=10.0, burst=1.0, min_interval=0.55),
        name="kraken_public",
    )
    # Consume heartbeat allowance so a short wait stays DEBUG.
    b._last_wait_info_mono = time.monotonic()
    b.acquire()
    with caplog.at_level(logging.DEBUG, logger="stink_quoter.gateway.rate_limiter"):
        b.acquire(timeout=5.0)
    info = [
        r
        for r in caplog.records
        if r.levelno >= logging.INFO and "rate_limiter" in r.getMessage()
    ]
    debug = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG and "rate_limiter" in r.getMessage()
    ]
    assert not info
    assert debug
