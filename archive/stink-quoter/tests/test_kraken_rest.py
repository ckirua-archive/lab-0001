"""Unit tests for Kraken REST resilience (retries, rate limit, reconcile)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.kraken_rest import (
    KrakenAPIError,
    KrakenNonceError,
    KrakenRateLimitError,
    KrakenRestClient,
    OrderOutcome,
    RateLimitState,
    UncertainOrderOutcome,
    is_invalid_nonce_error,
    is_rate_limit_error,
    is_transient_kraken_error,
    make_cl_ord_id,
)
from stink_quoter.live.retry import BackoffPolicy


def _client() -> KrakenRestClient:
    return KrakenRestClient(
        api_key="k" * 16,
        api_secret="dGVzdC1zZWNyZXQtdmFsdWUtZm9yLXVuaXR0ZXN0cw==",  # b64
        max_retries=3,
        timeout=1.0,
        backoff=BackoffPolicy(base_s=0.01, factor=2.0, cap_s=0.05, jitter=0.0),
        rate_backoff=BackoffPolicy(base_s=0.02, factor=2.0, cap_s=0.1, jitter=0.0),
    )


def test_make_cl_ord_id_formats():
    cid = make_cl_ord_id("sk")
    assert cid.startswith("sk")
    assert len(cid) == 18
    assert all(c.isalnum() for c in cid)
    bare = make_cl_ord_id("")
    assert len(bare) == 32


def test_rate_limit_detection():
    assert is_rate_limit_error("EAPI:Rate limit exceeded")
    assert is_rate_limit_error("EGeneral:Temporary lockout")
    assert is_rate_limit_error("EGeneral:Too many requests")
    assert not is_rate_limit_error("EOrder:Insufficient funds")
    assert is_transient_kraken_error("EGeneral:Internal error")
    assert is_invalid_nonce_error("EAPI:Invalid nonce")
    assert is_transient_kraken_error("EAPI:Invalid nonce")


def test_nonce_is_strictly_increasing(tmp_path, monkeypatch):
    monkeypatch.setenv("STINK_NONCE_PATH", str(tmp_path / "nonce"))
    c = _client()
    a = int(c._next_nonce())
    b = int(c._next_nonce())
    c2 = _client()
    d = int(c2._next_nonce())
    assert b > a
    assert d > b
    assert int((tmp_path / "nonce").read_text()) == d


def test_query_retries_invalid_nonce_then_ok():
    c = _client()
    calls = {"n": 0}

    def fake_post(path, data):
        calls["n"] += 1
        if calls["n"] < 2:
            raise KrakenNonceError("EAPI:Invalid nonce", errors=["EAPI:Invalid nonce"])
        return {"ok": True}

    with (
        mock.patch.object(c, "_post_once", side_effect=fake_post),
        mock.patch("stink_quoter.live.kraken_rest.time.sleep", return_value=None),
    ):
        out = c.query("/0/private/Balance")
    assert out == {"ok": True}
    assert calls["n"] == 2


def test_rate_limit_state_slows_poll():
    st = RateLimitState()
    assert not st.should_slow_poll()
    assert st.poll_delay(15.0) == 15.0
    st.note("EAPI:Rate limit exceeded", cooldown_s=10.0)
    assert st.should_slow_poll()
    assert st.poll_delay(15.0) >= 15.0
    assert st.cooldown_remaining() > 0


def test_query_retries_transient_then_ok():
    c = _client()
    calls = {"n": 0}

    def fake_post(path, data):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("timed out")
        return {"ok": True}

    with mock.patch.object(c, "_post_once", side_effect=fake_post):
        out = c.query("/0/private/Balance")
    assert out == {"ok": True}
    assert calls["n"] == 3


def test_query_rate_limit_sets_signal():
    c = _client()

    def fake_post(path, data):
        raise KrakenRateLimitError("EAPI:Rate limit exceeded", errors=["EAPI:Rate limit exceeded"])

    with mock.patch.object(c, "_post_once", side_effect=fake_post):
        with pytest.raises(RuntimeError, match="failed after retries"):
            c.query("/0/private/Balance")
    assert c.rate_limit.hits >= 1
    assert c.rate_limit.should_slow_poll() or c.rate_limit.hits > 0


def test_add_order_safe_reconciles_on_timeout():
    c = _client()
    cid = "skabcdef012345678"
    open_row = {
        "cl_ord_id": cid,
        "userref": 0,
        "vol": "0.01",
        "vol_exec": "0",
        "opentm": 1.0,
        "descr": {"pair": "XBTUSDC", "type": "buy", "price": "50000.0"},
    }
    posts = {"n": 0}

    def fake_post(path, data):
        posts["n"] += 1
        if path.endswith("AddOrder"):
            raise TimeoutError("read timeout")
        raise AssertionError(f"unexpected post {path}")

    with (
        mock.patch.object(c, "_post_once", side_effect=fake_post),
        mock.patch.object(c, "find_open_by_cl_ord_id", return_value=("TX-1", open_row)),
        mock.patch("stink_quoter.live.kraken_rest.time.sleep", return_value=None),
    ):
        safe = c.add_order_safe(
            pair="XBTUSDC",
            side="buy",
            volume="0.01",
            price="50000.0",
            cl_ord_id=cid,
            idempotent=True,
        )
    assert safe.outcome == OrderOutcome.RECONCILED
    assert safe.txid == "TX-1"
    assert safe.cl_ord_id == cid
    # Must not have retried AddOrder after reconcile succeeded
    assert posts["n"] == 1


def test_add_order_safe_does_not_double_buy_when_still_missing():
    c = _client()
    cid = "skabcdef012345678"

    def fake_post(path, data):
        if path.endswith("AddOrder"):
            raise TimeoutError("read timeout")
        raise AssertionError(path)

    with (
        mock.patch.object(c, "_post_once", side_effect=fake_post),
        mock.patch.object(c, "find_open_by_cl_ord_id", return_value=None),
        mock.patch.object(c, "find_open_by_fingerprint", return_value=[]),
        mock.patch("stink_quoter.live.kraken_rest.time.sleep", return_value=None),
        mock.patch("stink_quoter.live.retry.time.sleep", return_value=None),
    ):
        with pytest.raises(UncertainOrderOutcome):
            c.add_order_safe(
                pair="XBTUSDC",
                side="buy",
                volume="0.01",
                price="50000.0",
                cl_ord_id=cid,
            )


def test_cancel_order_safe_already_done():
    c = _client()

    def fake_post(path, data):
        raise TimeoutError("cancel timeout")

    with (
        mock.patch.object(c, "_post_once", side_effect=fake_post),
        mock.patch.object(c, "_order_absent", return_value=True),
        mock.patch("stink_quoter.live.kraken_rest.time.sleep", return_value=None),
    ):
        safe = c.cancel_order_safe("TX-GONE")
    assert safe.outcome == OrderOutcome.ALREADY_DONE


def test_add_order_facade_returns_dict_shape():
    c = _client()
    with mock.patch.object(
        c,
        "add_order_safe",
        return_value=mock.Mock(
            result={"txid": ["ABC"], "descr": {"order": "buy"}},
            txid="ABC",
        ),
    ):
        out = c.add_order(
            pair="XBTUSDC",
            side="buy",
            volume="0.01",
            price="1.0",
            validate=False,
            userref=71001,
        )
    assert out["txid"] == ["ABC"]


def test_userref_cl_ord_id_mutex_on_validate():
    c = _client()
    with pytest.raises(ValueError, match="mutually exclusive"):
        c.add_order(
            pair="XBTUSDC",
            side="buy",
            volume="0.01",
            price="1",
            validate=True,
            userref=1,
            cl_ord_id="sk1234567890abcd",
        )


def test_post_once_maps_http_429():
    from io import BytesIO
    from urllib.error import HTTPError

    c = _client()

    def boom(req, timeout=0):
        raise HTTPError("http://x", 429, "rl", hdrs={}, fp=BytesIO(b"too many"))

    with mock.patch("stink_quoter.live.kraken_rest.urllib.request.urlopen", side_effect=boom):
        with pytest.raises(KrakenRateLimitError):
            c._post_once("/0/private/Balance", {})


def test_kraken_api_error_not_retried():
    c = _client()
    n = {"c": 0}

    def fake_post(path, data):
        n["c"] += 1
        raise KrakenAPIError("EOrder:Insufficient funds", errors=["EOrder:Insufficient funds"])

    with mock.patch.object(c, "_post_once", side_effect=fake_post):
        with pytest.raises(KrakenAPIError):
            c.query("/0/private/Balance")
    assert n["c"] == 1


def test_backoff_zero_jitter_deterministic():
    p = BackoffPolicy(base_s=1.0, factor=2.0, cap_s=10.0, jitter=0.0)
    assert p.delay(0) == 1.0
    assert p.delay(1) == 2.0
    assert p.delay(10) == 10.0
