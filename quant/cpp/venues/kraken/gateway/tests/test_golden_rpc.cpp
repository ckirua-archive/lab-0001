#include "stink_gateway/futures_rest.hpp"
#include "stink_gateway/handlers.hpp"
#include "stink_gateway/rpc.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>

namespace fs = std::filesystem;
using nlohmann::json;
using stink::gateway::GatewayHandlers;
using stink::gateway::RpcError;
using stink::gateway::normalize_charts_ohlc;

namespace {

fs::path fixtures_dir() {
    // Prefer source-tree fixtures next to this test when run from build/.
    const fs::path candidates[] = {
        fs::path("tests/fixtures/golden"),
        fs::path("../tests/fixtures/golden"),
        fs::path("../../tests/fixtures/golden"),
        fs::path(STINK_GOLDEN_FIXTURES_DIR),
    };
    for (const auto& p : candidates) {
        if (fs::exists(p / "ping.json")) return p;
    }
    return fs::path(STINK_GOLDEN_FIXTURES_DIR);
}

json load_json(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("missing fixture: " + path.string());
    json j;
    in >> j;
    return j;
}

bool approx_eq(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

void assert_keys(const json& obj, const json& keys, const char* ctx) {
    assert(obj.is_object());
    for (const auto& k : keys) {
        const auto key = k.get<std::string>();
        if (!obj.contains(key)) {
            std::cerr << "missing key " << key << " in " << ctx << "\n";
            assert(false);
        }
    }
}

void assert_bar_shape(const json& bar) {
    assert(bar.is_object());
    for (const char* k : {"ts", "open", "high", "low", "close", "volume", "n_trades"}) {
        assert(bar.contains(k));
    }
    assert(bar["ts"].is_number());
    assert(bar["open"].is_number());
    assert(bar["high"].is_number());
    assert(bar["low"].is_number());
    assert(bar["close"].is_number());
    assert(bar["volume"].is_number());
    assert(bar["n_trades"].is_number_integer() || bar["n_trades"].is_number());
}

void assert_trade_shape(const json& t) {
    assert(t.is_object());
    for (const char* k : {"price", "volume", "ts", "side"}) {
        assert(t.contains(k));
    }
    assert(t["price"].is_number());
    assert(t["volume"].is_number());
    assert(t["ts"].is_number());
    assert(t["side"].is_string());
}

void check_bars_equal(const json& got, const json& expected) {
    assert(got.is_array());
    assert(expected.is_array());
    assert(got.size() == expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        assert_bar_shape(got[i]);
        assert(got[i]["ts"].get<std::int64_t>() == expected[i]["ts"].get<std::int64_t>());
        assert(approx_eq(got[i]["open"].get<double>(), expected[i]["open"].get<double>()));
        assert(approx_eq(got[i]["high"].get<double>(), expected[i]["high"].get<double>()));
        assert(approx_eq(got[i]["low"].get<double>(), expected[i]["low"].get<double>()));
        assert(approx_eq(got[i]["close"].get<double>(), expected[i]["close"].get<double>()));
        assert(approx_eq(got[i]["volume"].get<double>(), expected[i]["volume"].get<double>()));
        assert(got[i]["n_trades"].get<int>() == expected[i]["n_trades"].get<int>());
    }
}

}  // namespace

int main() {
    const fs::path dir = fixtures_dir();
    std::cout << "golden fixtures dir=" << dir << "\n";

    // --- ping / health (live handlers, no network) ---
    {
        const auto ping_fx = load_json(dir / "ping.json");
        const auto health_fx = load_json(dir / "health.json");
        GatewayHandlers h(/*own_deadman=*/false, 90);
        auto pong = h.dispatch("ping", ping_fx.value("params", json::object()));
        assert(pong.value("ok", false) == true);
        assert(pong.contains("ts"));

        auto health = h.dispatch("health", health_fx.value("params", json::object()));
        assert(health.value("ok", false) == true);
        assert(health.value("impl", "") == "cpp26");
        assert_keys(health, health_fx.at("expected_keys"), "health");
        assert(health.contains("deadman"));
        assert(health["deadman"].is_object());
        assert(health["deadman"].contains("armed"));
    }

    // --- futures.ohlc normalize parity (exchange payload → bars) ---
    {
        const auto fx = load_json(dir / "futures_ohlc.json");
        auto got = normalize_charts_ohlc(fx.at("exchange_payload"));
        check_bars_equal(got, fx.at("expected"));
    }

    // --- spot.ohlc / asset_pairs / history / spot_proxy shape goldens ---
    {
        const auto ohlc = load_json(dir / "spot_ohlc.json");
        assert(ohlc.at("fixture_result").is_array());
        for (const auto& bar : ohlc.at("fixture_result")) assert_bar_shape(bar);
        assert_keys(ohlc.at("fixture_result")[0], ohlc.at("expected_bar_keys"), "spot.ohlc bar");
    }
    {
        const auto ap = load_json(dir / "spot_asset_pairs.json");
        const auto& result = ap.at("fixture_result");
        assert(result.is_object());
        assert(result.contains("XBTUSDC"));
        assert_keys(result.at("XBTUSDC"), ap.at("expected_pair_meta_keys"), "spot.asset_pairs");
        assert(result.at("XBTUSDC").at("pair_key").is_string());
    }
    {
        const auto hist = load_json(dir / "futures_history_trades.json");
        for (const auto& t : hist.at("fixture_result")) {
            assert_trade_shape(t);
            assert_keys(t, hist.at("expected_trade_keys"), "futures.history_trades");
        }
    }
    {
        const auto proxy = load_json(dir / "futures_spot_proxy_trades.json");
        const auto& result = proxy.at("fixture_result");
        assert_keys(result, proxy.at("expected_keys"), "futures.spot_proxy_trades");
        assert(result.at("trades").is_array());
        for (const auto& t : result.at("trades")) {
            assert_trade_shape(t);
            assert_keys(t, proxy.at("expected_trade_keys"), "spot_proxy trade");
        }
        assert(result.at("since").is_string() || result.at("since").is_null());
    }

    // Unknown method still rejected.
    {
        GatewayHandlers h(false, 90);
        bool threw = false;
        try {
            h.dispatch("no.such.method", {});
        } catch (const RpcError& e) {
            threw = (e.code() == -32601);
        }
        assert(threw);
    }

    std::cout << "test_golden_rpc ok\n";
    return 0;
}
