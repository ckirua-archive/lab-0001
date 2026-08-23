"""Unit tests for Deribit WS client auth / subscribe / cache parse (no network)."""

from __future__ import annotations

import hashlib
import hmac

import pytest

from deribit_mm.ws_client import (
    BBO,
    MarketState,
    USER_ORDERS_CHANNEL,
    WS_PROD,
    WS_TESTNET,
    apply_notification_to_state,
    auth_grant_from_env,
    bbo_from_book_data,
    bbo_from_ticker_data,
    build_auth_params,
    build_refresh_params,
    build_signature_auth_params,
    credentials_from_env,
    filter_btc_futures,
    market_channels_for_instruments,
    parse_auth_result,
    parse_open_order,
    parse_position,
    parse_rpc_error,
    parse_subscribe_result,
    resolve_ws_url,
    sign_ws_auth,
    use_prod,
    user_channels,
)


class TestEnvKillSwitch:
    def test_default_testnet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DERIBIT_USE_PROD", raising=False)
        assert use_prod() is False
        assert resolve_ws_url() == WS_TESTNET

    def test_prod_requires_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DERIBIT_USE_PROD", "1")
        assert use_prod() is True
        assert resolve_ws_url() == WS_PROD

    def test_explicit_url_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DERIBIT_USE_PROD", "1")
        assert resolve_ws_url("wss://example.test/ws") == "wss://example.test/ws"


class TestCredentialsEnv:
    def test_prefers_api_key_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DERIBIT_API_KEY", "api-id")
        monkeypatch.setenv("DERIBIT_API_SECRET", "api-sec")
        monkeypatch.setenv("DERIBIT_KEY", "legacy-id")
        monkeypatch.setenv("DERIBIT_SECRET", "legacy-sec")
        assert credentials_from_env() == ("api-id", "api-sec")

    def test_falls_back_to_client_then_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in (
            "DERIBIT_API_KEY",
            "DERIBIT_API_SECRET",
            "DERIBIT_CLIENT_ID",
            "DERIBIT_CLIENT_SECRET",
            "DERIBIT_KEY",
            "DERIBIT_SECRET",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("DERIBIT_CLIENT_ID", "cid")
        monkeypatch.setenv("DERIBIT_CLIENT_SECRET", "csec")
        assert credentials_from_env() == ("cid", "csec")
        monkeypatch.delenv("DERIBIT_CLIENT_ID")
        monkeypatch.delenv("DERIBIT_CLIENT_SECRET")
        monkeypatch.setenv("DERIBIT_KEY", "kid")
        monkeypatch.setenv("DERIBIT_SECRET", "ksec")
        assert credentials_from_env() == ("kid", "ksec")

    def test_auth_grant_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DERIBIT_AUTH_GRANT", raising=False)
        assert auth_grant_from_env() == "client_credentials"
        monkeypatch.setenv("DERIBIT_AUTH_GRANT", "client_signature")
        assert auth_grant_from_env() == "client_signature"


class TestAuthParse:
    def test_parse_auth_result(self) -> None:
        tokens = parse_auth_result(
            {
                "access_token": "acc-token",
                "refresh_token": "ref-token",
                "expires_in": 3600,
                "token_type": "bearer",
                "scope": "connection trade:read",
            }
        )
        assert tokens.access_token == "acc-token"
        assert tokens.refresh_token == "ref-token"
        assert tokens.expires_in == 3600
        assert "trade:read" in tokens.scope

    def test_parse_auth_missing_token(self) -> None:
        with pytest.raises(ValueError):
            parse_auth_result({"expires_in": 1})

    def test_build_auth_params(self) -> None:
        params = build_auth_params("key", "secret")
        assert params == {
            "client_id": "key",
            "client_secret": "secret",
            "grant_type": "client_credentials",
        }

    def test_build_refresh_params(self) -> None:
        assert build_refresh_params("rtok") == {
            "grant_type": "refresh_token",
            "refresh_token": "rtok",
        }

    def test_sign_ws_auth_matches_deribit_formula(self) -> None:
        # Deribit docs example vector (AMANDA / AMANDASECRECT)
        ts = 1576074319000
        nonce = "1iqt2wls"
        data = ""
        expected = hmac.new(
            b"AMANDASECRECT",
            f"{ts}\n{nonce}\n{data}".encode(),
            hashlib.sha256,
        ).hexdigest()
        assert sign_ws_auth("AMANDASECRECT", ts, nonce, data) == expected
        assert (
            expected
            == "56590594f97921b09b18f166befe0d1319b198bbcdad7ca73382de2f88fe9aa1"
        )

    def test_build_signature_auth_params(self) -> None:
        params = build_signature_auth_params(
            "AMANDA",
            "AMANDASECRECT",
            timestamp_ms=1576074319000,
            nonce="1iqt2wls",
            data="",
        )
        assert params["grant_type"] == "client_signature"
        assert params["client_id"] == "AMANDA"
        assert params["timestamp"] == 1576074319000
        assert params["nonce"] == "1iqt2wls"
        assert (
            params["signature"]
            == "56590594f97921b09b18f166befe0d1319b198bbcdad7ca73382de2f88fe9aa1"
        )
        assert "client_secret" not in params


class TestSubscribeParse:
    def test_parse_subscribe_list(self) -> None:
        channels = parse_subscribe_result(
            ["book.BTC-PERPETUAL.100ms", "ticker.BTC-PERPETUAL.100ms"]
        )
        assert channels == [
            "book.BTC-PERPETUAL.100ms",
            "ticker.BTC-PERPETUAL.100ms",
        ]

    def test_parse_subscribe_empty(self) -> None:
        assert parse_subscribe_result(None) == []
        assert parse_subscribe_result([]) == []

    def test_market_channels(self) -> None:
        ch = market_channels_for_instruments(["BTC-PERPETUAL", "BTC-27MAR26"])
        assert "book.BTC-PERPETUAL.100ms" in ch
        assert "ticker.BTC-27MAR26.100ms" in ch
        assert len(ch) == 4

    def test_user_channels(self) -> None:
        ch = user_channels()
        assert USER_ORDERS_CHANNEL in ch
        assert any(c.startswith("user.trades") for c in ch)

    def test_rpc_error(self) -> None:
        assert parse_rpc_error({"error": {"code": 10000, "message": "auth"}}) == "10000: auth"
        assert parse_rpc_error({"result": 1}) is None


class TestBboParse:
    def test_book_snapshot_list_levels(self) -> None:
        bbo = bbo_from_book_data(
            {
                "instrument_name": "BTC-PERPETUAL",
                "timestamp": 1_700_000_000_000,
                "type": "snapshot",
                "bids": [[65000.0, 10.0], [64999.5, 5.0]],
                "asks": [[65001.0, 8.0]],
            }
        )
        assert bbo is not None
        assert bbo.bid == 65000.0
        assert bbo.ask == 65001.0
        assert bbo.bid_amount == 10.0
        assert bbo.source == "book"

    def test_book_dict_levels(self) -> None:
        bbo = bbo_from_book_data(
            {
                "instrument_name": "BTC-27MAR26",
                "bids": [{"price": 100.0, "amount": 1.0}],
                "asks": [{"price": 101.0, "amount": 2.0}],
            }
        )
        assert bbo is not None
        assert bbo.bid == 100.0 and bbo.ask == 101.0

    def test_ticker_bbo(self) -> None:
        bbo = bbo_from_ticker_data(
            {
                "instrument_name": "BTC-PERPETUAL",
                "best_bid_price": 1.0,
                "best_ask_price": 2.0,
                "best_bid_amount": 3.0,
                "best_ask_amount": 4.0,
                "timestamp": 42,
            }
        )
        assert bbo == BBO(
            instrument_name="BTC-PERPETUAL",
            bid=1.0,
            ask=2.0,
            bid_amount=3.0,
            ask_amount=4.0,
            ts_ms=42,
            source="ticker",
        )


class TestOrderPositionParse:
    def test_open_order(self) -> None:
        order = parse_open_order(
            {
                "order_id": "abc",
                "instrument_name": "BTC-PERPETUAL",
                "direction": "buy",
                "price": 65000,
                "amount": 10,
                "filled_amount": 0,
                "order_state": "open",
            }
        )
        assert order is not None
        assert order.is_open
        assert order.price == 65000.0

    def test_filled_order_not_open(self) -> None:
        order = parse_open_order(
            {
                "order_id": "x",
                "instrument_name": "BTC-PERPETUAL",
                "direction": "sell",
                "price": 1,
                "amount": 1,
                "order_state": "filled",
            }
        )
        assert order is not None
        assert not order.is_open

    def test_position(self) -> None:
        pos = parse_position(
            {
                "instrument_name": "BTC-PERPETUAL",
                "size": -20,
                "direction": "sell",
                "average_price": 64000,
            }
        )
        assert pos is not None
        assert pos.size == -20.0


class TestFilterFutures:
    def test_filter_btc_futures(self) -> None:
        names = filter_btc_futures(
            [
                {"instrument_name": "BTC-PERPETUAL", "kind": "future", "base_currency": "BTC", "is_active": True},
                {"instrument_name": "ETH-PERPETUAL", "kind": "future", "base_currency": "ETH", "is_active": True},
                {"instrument_name": "BTC-27MAR26", "kind": "future", "base_currency": "BTC", "is_active": False},
                {"instrument_name": "BTC-31DEC26", "kind": "option", "base_currency": "BTC", "is_active": True},
            ]
        )
        assert names == ["BTC-PERPETUAL"]


class TestMarketStateCaches:
    def test_thread_safe_upserts(self) -> None:
        state = MarketState()
        state.upsert_bbo(
            BBO(instrument_name="BTC-PERPETUAL", bid=1.0, ask=2.0, source="book")
        )
        order = parse_open_order(
            {
                "order_id": "1",
                "instrument_name": "BTC-PERPETUAL",
                "direction": "buy",
                "price": 1,
                "amount": 10,
                "order_state": "open",
            }
        )
        assert order is not None
        state.upsert_order(order)
        pos = parse_position({"instrument_name": "BTC-PERPETUAL", "size": 5})
        assert pos is not None
        state.upsert_position(pos)

        assert state.get_bbo("BTC-PERPETUAL").bid == 1.0  # type: ignore[union-attr]
        assert len(state.get_open_orders()) == 1
        assert state.get_positions("BTC-PERPETUAL").size == 5  # type: ignore[union-attr]

        # cancel removes from open cache
        filled = parse_open_order(
            {
                "order_id": "1",
                "instrument_name": "BTC-PERPETUAL",
                "direction": "buy",
                "price": 1,
                "amount": 10,
                "order_state": "cancelled",
            }
        )
        assert filled is not None
        state.upsert_order(filled)
        assert state.get_open_orders() == []

    def test_apply_book_notification(self) -> None:
        state = MarketState()
        apply_notification_to_state(
            state,
            {
                "jsonrpc": "2.0",
                "method": "subscription",
                "params": {
                    "channel": "book.BTC-PERPETUAL.100ms",
                    "data": {
                        "instrument_name": "BTC-PERPETUAL",
                        "type": "snapshot",
                        "bids": [[100.0, 1.0]],
                        "asks": [[101.0, 2.0]],
                        "timestamp": 9,
                    },
                },
            },
        )
        bbo = state.get_bbo("BTC-PERPETUAL")
        assert isinstance(bbo, BBO)
        assert bbo.bid == 100.0 and bbo.ask == 101.0

    def test_apply_user_order_notification(self) -> None:
        state = MarketState()
        apply_notification_to_state(
            state,
            {
                "method": "subscription",
                "params": {
                    "channel": USER_ORDERS_CHANNEL,
                    "data": {
                        "order_id": "oid-9",
                        "instrument_name": "BTC-27MAR26",
                        "direction": "sell",
                        "price": 70000,
                        "amount": 20,
                        "order_state": "open",
                    },
                },
            },
        )
        orders = state.get_open_orders("BTC-27MAR26")
        assert len(orders) == 1
        assert orders[0].order_id == "oid-9"
