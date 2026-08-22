#include "stink_gateway/spot_ws_trading.hpp"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace stink::gateway;

static void test_symbol_map() {
    assert(rest_altname_to_ws_symbol("XBTUSDC") == "BTC/USDC");
    assert(rest_altname_to_ws_symbol("ETHUSDC") == "ETH/USDC");
    assert(rest_altname_to_ws_symbol("XDGUSDC") == "DOGE/USDC");
    assert(rest_altname_to_ws_symbol("XBT/USD") == "BTC/USD");
    assert(rest_altname_to_ws_symbol("BTC/USD") == "BTC/USD");
    assert(rest_altname_to_ws_symbol("SOLUSD") == "SOL/USD");
}

static void test_normalize_rest_add_order() {
    nlohmann::json gw = {{"pair", "XBTUSDC"},
                         {"side", "buy"},
                         {"volume", "0.01"},
                         {"price", "50000.5"},
                         {"oflags", "post"},
                         {"validate", false},
                         {"userref", 100054},
                         {"idempotent", true},
                         {"prefix", "sk"}};
    auto rest = normalize_rest_add_order_params(gw);
    assert(rest["type"] == "buy");
    assert(!rest.contains("side"));
    assert(rest["ordertype"] == "limit");
    assert(rest["pair"] == "XBTUSDC");
    assert(rest["volume"] == "0.01");
    assert(rest["price"] == "50000.5");
    assert(rest["oflags"] == "post");
    assert(rest["userref"] == 100054);
    assert(!rest.contains("validate"));
    assert(!rest.contains("idempotent"));
    assert(!rest.contains("prefix"));

    nlohmann::json validate = {{"pair", "XBTUSDC"},
                               {"side", "sell"},
                               {"volume", "1"},
                               {"price", "1"},
                               {"validate", true}};
    auto v = normalize_rest_add_order_params(validate);
    assert(v["type"] == "sell");
    assert(v["validate"] == true);

    auto mkt = normalize_rest_add_order_params({{"pair", "ETHUSDC"}, {"side", "buy"}, {"volume", "1"}},
                                               "market");
    assert(mkt["ordertype"] == "market");
}

static void test_build_add_order() {
    nlohmann::json rest = {{"pair", "XBTUSDC"},
                           {"type", "buy"},
                           {"ordertype", "limit"},
                           {"volume", "0.01"},
                           {"price", "50000.5"},
                           {"cl_ord_id", "sk-test-001"},
                           {"oflags", "post"}};
    auto params = build_ws_add_order_params(rest, "tok-abc");
    assert(params["token"] == "tok-abc");
    assert(params["symbol"] == "BTC/USDC");
    assert(params["side"] == "buy");
    assert(params["order_type"] == "limit");
    assert(params["order_qty"].get<double>() == 0.01);
    assert(params["limit_price"].get<double>() == 50000.5);
    assert(params["cl_ord_id"] == "sk-test-001");
    assert(params["post_only"] == true);

    // Recorded WS request shape (method wrapper built by SpotPrivateWs).
    nlohmann::json wire = {{"method", "add_order"}, {"params", params}, {"req_id", 42}};
    assert(wire["method"] == "add_order");
    assert(wire["params"]["symbol"] == "BTC/USDC");
}

static void test_build_cancel() {
    auto c = build_ws_cancel_order_params("OM5CRX-N2HAL-GFGWE9", "", "tok");
    assert(c["order_id"].is_array());
    assert(c["order_id"][0] == "OM5CRX-N2HAL-GFGWE9");
    assert(c["token"] == "tok");

    auto c2 = build_ws_cancel_order_params("", "cl-1", "tok");
    assert(c2["cl_ord_id"][0] == "cl-1");

    auto all = build_ws_cancel_all_params("tok");
    assert(all["token"] == "tok");

    auto after = build_ws_cancel_after_params(60, "tok");
    assert(after["timeout"] == 60);
}

static void test_normalize_add_order_response() {
    // Fixture from Kraken Spot WS v2 docs.
    nlohmann::json ws = {
        {"method", "add_order"},
        {"req_id", 123456789},
        {"result", {{"order_id", "AA5JGQ-SBMRC-SCJ7J7"}, {"order_userref", 100054}}},
        {"success", true},
        {"time_in", "2023-09-21T14:15:07.197274Z"},
        {"time_out", "2023-09-21T14:15:07.205301Z"},
    };
    auto out = normalize_ws_trading_response(ws);
    assert(out["via"] == "ws");
    assert(out["txid"].is_array());
    assert(out["txid"][0] == "AA5JGQ-SBMRC-SCJ7J7");
    assert(out["order_id"] == "AA5JGQ-SBMRC-SCJ7J7");
}

static void test_normalize_cancel_responses() {
    nlohmann::json cancel = {
        {"method", "cancel_order"},
        {"req_id", 1},
        {"result", {{"order_id", "OLUMT4-UTEGU-ZYM7E9"}}},
        {"success", true},
    };
    auto c = normalize_ws_trading_response(cancel);
    assert(c["count"] == 1);
    assert(c["via"] == "ws");

    nlohmann::json cancel_all = {
        {"method", "cancel_all"},
        {"req_id", 2},
        {"result", {{"count", 3}}},
        {"success", true},
    };
    auto a = normalize_ws_trading_response(cancel_all);
    assert(a["count"] == 3);

    nlohmann::json after = {
        {"method", "cancel_all_orders_after"},
        {"req_id", 3},
        {"result",
         {{"currentTime", "2023-09-21T15:49:29Z"}, {"triggerTime", "2023-09-21T15:51:09Z"}}},
        {"success", true},
    };
    auto d = normalize_ws_trading_response(after);
    assert(d["currentTime"] == "2023-09-21T15:49:29Z");
    assert(d["trigger_time"] == "2023-09-21T15:51:09Z");
}

static void test_normalize_error() {
    nlohmann::json err = {
        {"error", "EOrder:Insufficient funds"},
        {"method", "add_order"},
        {"req_id", 9},
        {"success", false},
    };
    bool threw = false;
    try {
        normalize_ws_trading_response(err);
    } catch (const std::runtime_error& e) {
        threw = true;
        assert(std::string(e.what()).find("Insufficient") != std::string::npos);
    }
    assert(threw);
}

static void test_trading_env_default_off() {
    ::unsetenv("STINK_SPOT_WS_TRADING");
    assert(spot_ws_trading_enabled() == false);
    ::setenv("STINK_SPOT_WS_TRADING", "1", 1);
    assert(spot_ws_trading_enabled() == true);
    ::setenv("STINK_SPOT_WS_TRADING", "0", 1);
    assert(spot_ws_trading_enabled() == false);
    ::unsetenv("STINK_SPOT_WS_TRADING");
}

int main() {
    test_symbol_map();
    test_normalize_rest_add_order();
    test_build_add_order();
    test_build_cancel();
    test_normalize_add_order_response();
    test_normalize_cancel_responses();
    test_normalize_error();
    test_trading_env_default_off();
    std::cout << "test_spot_ws_trading ok\n";
    return 0;
}
