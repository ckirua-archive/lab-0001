#include "stink_gateway/handlers.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/rpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace stink::gateway {
namespace {

nlohmann::json bucket_to_json(const BucketSnapshot& s) {
    return {{"tokens", s.tokens},
            {"burst", s.burst},
            {"rate", s.rate},
            {"hits", s.hits},
            {"cooldown_remaining", s.cooldown_remaining},
            {"last_error", s.last_error},
            {"name", s.name}};
}

nlohmann::json limiter_status_json(VenueRateLimiter& lim) {
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [k, v] : lim.status()) out[k] = bucket_to_json(v);
    return out;
}


#define GW_LOG(level_fn, fmt, ...) \
    do { \
        char _gw_buf[1024]; \
        std::snprintf(_gw_buf, sizeof(_gw_buf), fmt __VA_OPT__(,) __VA_ARGS__); \
        level_fn(_gw_buf); \
    } while (0)


double now_s() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool is_rate_msg(const std::string& m) {
    auto lower = m;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return lower.find("rate limit") != std::string::npos || lower.find("eapi:rate") != std::string::npos ||
           lower.find("too many") != std::string::npos || lower.find("429") != std::string::npos ||
           (lower.find("exceeded") != std::string::npos && lower.find("rate") != std::string::npos) ||
           lower.find("temporary lockout") != std::string::npos;
}

nlohmann::json ticker_dict_from_spot(const nlohmann::json& raw, const std::string& pair) {
    // Spot ticker() returns Kraken result map; normalize if needed.
    if (raw.contains("pair")) return raw;
    nlohmann::json out = {{"pair", pair}, {"mid", 0.0}, {"bid", 0.0}, {"ask", 0.0}, {"last", 0.0}, {"ts", now_s()}};
    if (raw.is_object()) {
        for (auto it = raw.begin(); it != raw.end(); ++it) {
            const auto& row = it.value();
            if (!row.is_object()) continue;
            auto num = [&](const char* k, int idx = 0) -> double {
                if (!row.contains(k)) return 0.0;
                const auto& v = row[k];
                if (v.is_array() && !v.empty()) return std::stod(v[idx].get<std::string>());
                if (v.is_string()) return std::stod(v.get<std::string>());
                if (v.is_number()) return v.get<double>();
                return 0.0;
            };
            double bid = num("b");
            double ask = num("a");
            double last = num("c");
            out["bid"] = bid;
            out["ask"] = ask;
            out["last"] = last;
            out["mid"] = (bid > 0 && ask > 0) ? 0.5 * (bid + ask) : last;
            out["pair"] = it.key();
            break;
        }
    }
    return out;
}

}  // namespace

GatewayHandlers::GatewayHandlers(bool own_deadman, int deadman_default_s)
    : own_deadman_(own_deadman),
      deadman_default_s_(deadman_default_s),
      enable_fut_ws_(futures_private_ws_enabled()),
      enable_spot_ws_(spot_private_ws_enabled()),
      oo_ttl_s_(std::max(0.0, getenv_double("STINK_OPEN_ORDERS_CACHE_TTL_S", 3.0))),
      fut_oo_ttl_s_(std::max(0.0, getenv_double("STINK_FUTURES_OPEN_ORDERS_CACHE_TTL_S", 3.0))),
      started_(now_s()) {}

GatewayHandlers::~GatewayHandlers() {
    try {
        shutdown();
    } catch (...) {
    }
}

KrakenSpotRest& GatewayHandlers::spot() {
    if (!spot_) {
        spot_ = std::make_unique<KrakenSpotRest>(
            std::nullopt, std::nullopt, 20.0,
            [this]() { limiter_.acquire("spot_private"); },
            [this](const std::string& msg, double cool) {
                limiter_.bucket("spot_private").note_remote_limit(msg, cool);
            });
        log_info("spot private client ready");
    }
    return *spot_;
}

KrakenFuturesRest& GatewayHandlers::futures() {
    if (!fut_) {
        fut_ = std::make_unique<KrakenFuturesRest>(
            std::nullopt, std::nullopt, 25.0,
            [this]() { limiter_.acquire("futures_private"); },
            [this](const std::string& msg, double cool) {
                limiter_.bucket("futures_private").note_remote_limit(msg, cool);
            });
        log_info("futures private client ready");
    }
    return *fut_;
}

void GatewayHandlers::invalidate_spot_oo() {
    std::lock_guard lock(oo_mu_);
    oo_cache_.reset();
    oo_cache_ts_ = 0.0;
}

void GatewayHandlers::invalidate_fut_oo() {
    std::lock_guard lock(fut_oo_mu_);
    fut_oo_cache_.reset();
    fut_oo_cache_ts_ = 0.0;
}

void GatewayHandlers::start_futures_ws() {
    if (fut_ws_ || !enable_fut_ws_) {
        if (!enable_fut_ws_) log_info("futures private WS disabled (env)");
        return;
    }
    try {
        fut_ws_ = std::make_unique<FuturesPrivateWs>(
            std::nullopt, std::nullopt, FuturesPrivateWs::kDefaultUrl,
            std::vector<std::string>{"fills", "open_orders", "open_positions", "account_log"}, 90.0, 2000,
            2000, [this](const std::string& last) { return futures().fills(last); });
        fut_ws_->start();
        log_info("futures private WS started");
    } catch (const std::exception& e) {
        GW_LOG(log_error, "futures private WS failed to start: %s", e.what());
        fut_ws_.reset();
    }
}

void GatewayHandlers::start_spot_ws() {
    if (spot_ws_ || !enable_spot_ws_) {
        if (!enable_spot_ws_) log_info("spot private WS disabled (env)");
        return;
    }
    try {
        spot_ws_ = std::make_unique<SpotPrivateWs>([this]() {
            auto tok = spot().get_websockets_token();
            if (tok.is_object() && tok.contains("token")) return tok["token"].get<std::string>();
            if (tok.is_string()) return tok.get<std::string>();
            throw std::runtime_error("GetWebSocketsToken missing token");
        });
        spot_ws_->start();
        log_info("spot private WS started");
    } catch (const std::exception& e) {
        GW_LOG(log_error, "spot private WS failed to start: %s", e.what());
        spot_ws_.reset();
    }
}

void GatewayHandlers::start_background() {
    if (own_deadman_ && !deadman_thread_.joinable()) {
        deadman_stop_ = false;
        deadman_thread_ = std::thread([this] { deadman_loop(); });
    }
    start_futures_ws();
    start_spot_ws();
}

void GatewayHandlers::deadman_loop() {
    while (!deadman_stop_) {
        for (int i = 0; i < 150 && !deadman_stop_; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (deadman_stop_) break;
        int timeout = 0;
        bool armed = false;
        {
            std::lock_guard lock(deadman_mu_);
            armed = deadman_armed_;
            timeout = deadman_s_;
        }
        if (!armed || timeout <= 0) continue;
        try {
            futures().cancel_all_orders_after(timeout);
            GW_LOG(log_debug, "deadman renewed timeout=%ds", timeout);
        } catch (const std::exception& e) {
            GW_LOG(log_error, "gateway deadman renew failed: %s", e.what());
        }
    }
}

void GatewayHandlers::shutdown() {
    if (shutting_down_.exchange(true)) return;
    log_info("gateway handlers shutdown — cancel-all + disarm deadman");
    deadman_stop_ = true;
    {
        std::lock_guard lock(deadman_mu_);
        deadman_armed_ = false;
        deadman_s_ = 0;
    }
    if (deadman_thread_.joinable()) deadman_thread_.join();
    if (fut_ws_) {
        try {
            fut_ws_->stop();
        } catch (...) {
        }
        fut_ws_.reset();
    }
    if (spot_ws_) {
        try {
            spot_ws_->stop();
        } catch (...) {
        }
        spot_ws_.reset();
    }
    try {
        if (fut_) {
            fut_->cancel_all_orders();
            fut_->cancel_all_orders_after(0);
        }
    } catch (const std::exception& e) {
        GW_LOG(log_error, "futures cancel-all on shutdown failed: %s", e.what());
    }
    try {
        if (spot_) spot_->cancel_all();
    } catch (const std::exception& e) {
        GW_LOG(log_error, "spot cancel-all on shutdown failed: %s", e.what());
    }
}

nlohmann::json GatewayHandlers::dispatch(const std::string& method, const nlohmann::json& params) {
    using Handler = nlohmann::json (GatewayHandlers::*)(const nlohmann::json&);
    static const std::unordered_map<std::string, Handler> table = {
        {"ping", &GatewayHandlers::ping},
        {"health", &GatewayHandlers::health},
        {"rate_limit.status", &GatewayHandlers::rate_status},
        {"spot.balance", &GatewayHandlers::spot_balance},
        {"spot.open_orders", &GatewayHandlers::spot_open_orders},
        {"spot.query_orders", &GatewayHandlers::spot_query_orders},
        {"spot.add_order", &GatewayHandlers::spot_add_order},
        {"spot.add_market_order", &GatewayHandlers::spot_add_market_order},
        {"spot.cancel_order", &GatewayHandlers::spot_cancel_order},
        {"spot.cancel_all", &GatewayHandlers::spot_cancel_all},
        {"spot.asset_pairs", &GatewayHandlers::spot_asset_pairs},
        {"spot.rate_limit", &GatewayHandlers::spot_rate_limit},
        {"spot.ticker", &GatewayHandlers::spot_ticker},
        {"spot.ohlc", &GatewayHandlers::spot_ohlc},
        {"spot.trades", &GatewayHandlers::spot_trades},
        {"spot.fills_since", &GatewayHandlers::spot_fills_since},
        {"spot.private_ws.status", &GatewayHandlers::spot_private_ws_status},
        {"futures.flex_margin", &GatewayHandlers::fut_flex_margin},
        {"futures.open_positions", &GatewayHandlers::fut_open_positions},
        {"futures.open_orders", &GatewayHandlers::fut_open_orders},
        {"futures.send_order", &GatewayHandlers::fut_send_order},
        {"futures.cancel_order", &GatewayHandlers::fut_cancel_order},
        {"futures.cancel_all_orders", &GatewayHandlers::fut_cancel_all},
        {"futures.cancel_all_orders_after", &GatewayHandlers::fut_deadman_once},
        {"futures.arm_deadman", &GatewayHandlers::fut_arm_deadman},
        {"futures.disarm_deadman", &GatewayHandlers::fut_disarm_deadman},
        {"futures.instrument_meta", &GatewayHandlers::fut_instrument_meta},
        {"futures.fills", &GatewayHandlers::fut_fills},
        {"futures.fills_since", &GatewayHandlers::fut_fills_since},
        {"futures.account_log_since", &GatewayHandlers::fut_account_log_since},
        {"futures.private_ws.status", &GatewayHandlers::fut_private_ws_status},
        {"futures.rate_limit", &GatewayHandlers::fut_rate_limit},
        {"futures.tickers", &GatewayHandlers::fut_tickers},
        {"futures.ohlc", &GatewayHandlers::fut_ohlc},
        {"futures.history_trades", &GatewayHandlers::fut_history},
        {"futures.spot_proxy_trades", &GatewayHandlers::fut_spot_proxy},
    };
    auto it = table.find(method);
    if (it == table.end()) throw RpcError(-32601, "Method not found: " + method);
    try {
        return (this->*(it->second))(params.is_null() ? nlohmann::json::object() : params);
    } catch (const RpcError&) {
        throw;
    } catch (const std::exception& e) {
        if (is_rate_msg(e.what())) {
            GW_LOG(log_warn, "handler rate-limited method=%s err=%s", method.c_str(), e.what());
            throw RpcError(-32029, e.what());
        }
        GW_LOG(log_error, "handler error method=%s: %s", method.c_str(), e.what());
        throw RpcError(-32000, e.what());
    }
}

nlohmann::json GatewayHandlers::ping(const nlohmann::json&) {
    ScopedTimer t("ping");
    return {{"ok", true}, {"ts", now_s()}};
}

nlohmann::json GatewayHandlers::health(const nlohmann::json&) {
    nlohmann::json dm;
    {
        std::lock_guard lock(deadman_mu_);
        dm = {{"armed", deadman_armed_}, {"timeout_s", deadman_s_}};
    }
    nlohmann::json priv = nullptr;
    if (fut_ws_) {
        try {
            priv = fut_ws_->status();
        } catch (const std::exception& e) {
            priv = {{"error", e.what()}};
        }
    }
    nlohmann::json spot_priv = nullptr;
    if (spot_ws_) {
        try {
            spot_priv = spot_ws_->status();
        } catch (const std::exception& e) {
            spot_priv = {{"error", e.what()}};
        }
    }
    return {{"ok", true},
            {"uptime_s", std::round((now_s() - started_) * 10.0) / 10.0},
            {"spot_private", spot_ != nullptr},
            {"futures_private", fut_ != nullptr},
            {"private_ws", priv},
            {"spot_private_ws", spot_priv},
            {"deadman", dm},
            {"rate_limit", limiter_status_json(limiter_)},
            {"impl", "cpp26"}};
}

nlohmann::json GatewayHandlers::rate_status(const nlohmann::json&) { return limiter_status_json(limiter_); }

nlohmann::json GatewayHandlers::spot_balance(const nlohmann::json&) {
    if (spot_ws_ && spot_ws_->is_healthy()) return spot_ws_->balance();
    return spot().balance();
}

nlohmann::json GatewayHandlers::spot_open_orders(const nlohmann::json&) {
    ScopedTimer t("open_orders");
    if (spot_ws_ && spot_ws_->is_healthy()) return spot_ws_->open_orders();
    const double ttl = oo_ttl_s_;
    const double now = now_s();
    if (ttl > 0) {
        std::lock_guard lock(oo_mu_);
        if (oo_cache_ && (now - oo_cache_ts_) < ttl) return *oo_cache_;
    }
    try {
        auto result = spot().open_orders();
        nlohmann::json out = result.is_null() ? nlohmann::json::object() : result;
        {
            std::lock_guard lock(oo_mu_);
            oo_cache_ = out;
            oo_cache_ts_ = now_s();
        }
        return out;
    } catch (const std::exception& e) {
        if (is_rate_msg(e.what())) {
            limiter_.bucket("spot_private").note_remote_limit(e.what(), 5.0);
            std::lock_guard lock(oo_mu_);
            if (oo_cache_) {
                log_warn("spot OpenOrders rate-limited; serving stale cache");
                return *oo_cache_;
            }
            log_warn("spot OpenOrders rate-limited; returning empty");
            return nlohmann::json::object();
        }
        throw;
    }
}

nlohmann::json GatewayHandlers::spot_query_orders(const nlohmann::json& p) {
    std::vector<std::string> txids;
    if (p.contains("txids") && p["txids"].is_array()) {
        for (const auto& x : p["txids"]) txids.push_back(x.get<std::string>());
    }
    return spot().query_orders(txids);
}

nlohmann::json GatewayHandlers::spot_add_order(const nlohmann::json& p) {
    auto out = spot().add_order(p);
    invalidate_spot_oo();
    return out;
}

nlohmann::json GatewayHandlers::spot_add_market_order(const nlohmann::json& p) {
    auto out = spot().add_market_order(p);
    invalidate_spot_oo();
    return out;
}

nlohmann::json GatewayHandlers::spot_cancel_order(const nlohmann::json& p) {
    std::string txid = p.value("txid", "");
    std::string cl;
    if (p.contains("cl_ord_id") && !p["cl_ord_id"].is_null()) cl = p["cl_ord_id"].get<std::string>();
    auto out = spot().cancel_order(txid, cl);
    invalidate_spot_oo();
    return out;
}

nlohmann::json GatewayHandlers::spot_cancel_all(const nlohmann::json&) {
    auto out = spot().cancel_all();
    invalidate_spot_oo();
    return out;
}

nlohmann::json GatewayHandlers::spot_asset_pairs(const nlohmann::json& p) {
    std::vector<std::string> pairs;
    if (p.contains("pairs") && p["pairs"].is_array()) {
        for (const auto& x : p["pairs"]) pairs.push_back(x.get<std::string>());
    }
    limiter_.acquire("kraken_public");
    return spot().asset_pairs(pairs);
}

nlohmann::json GatewayHandlers::spot_rate_limit(const nlohmann::json&) {
    return bucket_to_json(limiter_.bucket("spot_private").snapshot());
}

nlohmann::json GatewayHandlers::spot_ticker(const nlohmann::json& p) {
    limiter_.acquire("kraken_public");
    std::string pair = p.at("pair").get<std::string>();
    return ticker_dict_from_spot(spot().ticker(pair), pair);
}

nlohmann::json GatewayHandlers::spot_ohlc(const nlohmann::json& p) {
    limiter_.acquire("kraken_public");
    std::string pair = p.at("pair").get<std::string>();
    int interval = p.value("interval", 1);
    std::optional<int> since;
    if (p.contains("since") && !p["since"].is_null()) since = p["since"].get<int>();
    auto raw = spot().ohlc(pair, interval, since);
    // Pass through; Python maps to bars — keep exchange shape if already list of objects.
    if (raw.is_array()) return raw;
    nlohmann::json bars = nlohmann::json::array();
    if (raw.is_object()) {
        for (auto it = raw.begin(); it != raw.end(); ++it) {
            if (!it.value().is_array()) continue;
            for (const auto& row : it.value()) {
                if (!row.is_array() || row.size() < 7) continue;
                bars.push_back({{"ts", std::stoll(row[0].get<std::string>())},
                                {"open", std::stod(row[1].get<std::string>())},
                                {"high", std::stod(row[2].get<std::string>())},
                                {"low", std::stod(row[3].get<std::string>())},
                                {"close", std::stod(row[4].get<std::string>())},
                                {"volume", std::stod(row[6].get<std::string>())},
                                {"n_trades", row.size() > 7 ? std::stoi(row[7].get<std::string>()) : 0}});
            }
        }
    }
    return bars;
}

nlohmann::json GatewayHandlers::spot_trades(const nlohmann::json& p) {
    limiter_.acquire("kraken_public");
    std::string pair = p.at("pair").get<std::string>();
    std::string since = p.value("since", "");
    auto raw = spot().trades(pair, since);
    nlohmann::json trades = nlohmann::json::array();
    std::string next_since = since;
    if (raw.is_object()) {
        if (raw.contains("last")) next_since = raw["last"].is_string() ? raw["last"].get<std::string>()
                                                                       : std::to_string(raw["last"].get<std::int64_t>());
        for (auto it = raw.begin(); it != raw.end(); ++it) {
            if (it.key() == "last" || !it.value().is_array()) continue;
            for (const auto& row : it.value()) {
                if (!row.is_array() || row.size() < 3) continue;
                std::string side = row.size() > 3 && row[3].get<std::string>() == "b" ? "buy" : "sell";
                trades.push_back({{"price", std::stod(row[0].get<std::string>())},
                                  {"volume", std::stod(row[1].get<std::string>())},
                                  {"ts", row[2].is_number() ? row[2].get<double>() : std::stod(row[2].get<std::string>())},
                                  {"side", side}});
            }
        }
    }
    return {{"trades", trades}, {"since", next_since}};
}

nlohmann::json GatewayHandlers::spot_fills_since(const nlohmann::json& p) {
    int cursor = 0;
    if (p.contains("cursor") && !p["cursor"].is_null()) cursor = p["cursor"].get<int>();
    if (spot_ws_ && spot_ws_->connected()) return spot_ws_->fills_since(cursor);
    return {{"cursor", cursor}, {"fills", nlohmann::json::array()}, {"source", "rest_unavailable"}};
}

nlohmann::json GatewayHandlers::spot_private_ws_status(const nlohmann::json&) {
    if (!spot_ws_) {
        return {{"enabled", enable_spot_ws_},
                {"connected", false},
                {"healthy", false},
                {"reason", "not_started"}};
    }
    auto st = spot_ws_->status();
    st["enabled"] = true;
    return st;
}

nlohmann::json GatewayHandlers::fut_flex_margin(const nlohmann::json&) { return futures().flex_margin(); }

nlohmann::json GatewayHandlers::fut_open_positions(const nlohmann::json&) {
    if (fut_ws_ && fut_ws_->is_healthy()) return fut_ws_->open_positions();
    return futures().open_positions();
}

nlohmann::json GatewayHandlers::fut_open_orders(const nlohmann::json&) {
    ScopedTimer t("open_orders");
    if (fut_ws_ && fut_ws_->is_healthy()) return fut_ws_->open_orders();
    const double ttl = fut_oo_ttl_s_;
    const double now = now_s();
    if (ttl > 0) {
        std::lock_guard lock(fut_oo_mu_);
        if (fut_oo_cache_ && (now - fut_oo_cache_ts_) < ttl) return *fut_oo_cache_;
    }
    try {
        auto result = futures().open_orders();
        nlohmann::json out = result.is_null() ? nlohmann::json::array() : result;
        {
            std::lock_guard lock(fut_oo_mu_);
            fut_oo_cache_ = out;
            fut_oo_cache_ts_ = now_s();
        }
        return out;
    } catch (const std::exception& e) {
        if (is_rate_msg(e.what())) {
            limiter_.bucket("futures_private").note_remote_limit(e.what(), 5.0);
            std::lock_guard lock(fut_oo_mu_);
            if (fut_oo_cache_) return *fut_oo_cache_;
            return nlohmann::json::array();
        }
        throw;
    }
}

nlohmann::json GatewayHandlers::fut_send_order(const nlohmann::json& p) {
    ScopedTimer t("send_order");
    auto out = futures().send_order(p);
    invalidate_fut_oo();
    return out;
}

nlohmann::json GatewayHandlers::fut_cancel_order(const nlohmann::json& p) {
    std::string oid = p.value("order_id", "");
    std::string cli = p.value("cli_ord_id", "");
    if (cli.empty() && p.contains("cliOrdId")) cli = p.value("cliOrdId", "");
    auto out = futures().cancel_order(oid, cli);
    invalidate_fut_oo();
    return out;
}

nlohmann::json GatewayHandlers::fut_cancel_all(const nlohmann::json& p) {
    std::string sym = p.value("symbol", "");
    auto out = futures().cancel_all_orders(sym);
    invalidate_fut_oo();
    return out;
}

nlohmann::json GatewayHandlers::fut_deadman_once(const nlohmann::json& p) {
    int timeout = 0;
    if (p.contains("timeout_s") && !p["timeout_s"].is_null()) timeout = p["timeout_s"].get<int>();
    else if (p.contains("timeout") && !p["timeout"].is_null()) timeout = p["timeout"].get<int>();
    return futures().cancel_all_orders_after(timeout);
}

nlohmann::json GatewayHandlers::fut_arm_deadman(const nlohmann::json& p) {
    int timeout = p.value("timeout_s", deadman_default_s_);
    bool already = false;
    {
        std::lock_guard lock(deadman_mu_);
        already = deadman_armed_ && deadman_s_ == timeout;
        deadman_s_ = timeout;
        deadman_armed_ = true;
    }
    if (already) {
        return {{"armed", true}, {"timeout_s", timeout}, {"result", {{"status", "already_armed"}}}};
    }
    auto result = futures().cancel_all_orders_after(timeout);
    return {{"armed", true}, {"timeout_s", timeout}, {"result", result}};
}

nlohmann::json GatewayHandlers::fut_disarm_deadman(const nlohmann::json&) {
    {
        std::lock_guard lock(deadman_mu_);
        deadman_armed_ = false;
        deadman_s_ = 0;
    }
    nlohmann::json result;
    try {
        result = futures().cancel_all_orders_after(0);
    } catch (const std::exception& e) {
        result = {{"error", e.what()}};
    }
    return {{"armed", false}, {"result", result}};
}

nlohmann::json GatewayHandlers::fut_instrument_meta(const nlohmann::json& p) {
    std::vector<std::string> symbols;
    if (p.contains("symbols") && p["symbols"].is_array()) {
        for (const auto& x : p["symbols"]) symbols.push_back(x.get<std::string>());
    }
    auto metas = futures().instrument_meta(symbols);
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [k, v] : metas) {
        out[k] = {{"symbol", v.symbol},
                  {"tick_size", v.tick_size},
                  {"size_decimals", v.size_decimals},
                  {"contract_size", v.contract_size},
                  {"initial_margin", v.initial_margin},
                  {"tradeable", v.tradeable}};
    }
    return out;
}

nlohmann::json GatewayHandlers::fut_fills(const nlohmann::json& p) {
    std::string last = p.value("last_fill_time", "");
    return futures().fills(last);
}

nlohmann::json GatewayHandlers::fut_fills_since(const nlohmann::json& p) {
    int cursor = 0;
    if (p.contains("cursor") && !p["cursor"].is_null()) cursor = p["cursor"].get<int>();
    if (fut_ws_ && fut_ws_->connected()) return fut_ws_->fills_since(cursor);
    return {{"cursor", cursor}, {"fills", nlohmann::json::array()}, {"source", "rest_unavailable"}};
}

nlohmann::json GatewayHandlers::fut_account_log_since(const nlohmann::json& p) {
    int cursor = 0;
    if (p.contains("cursor") && !p["cursor"].is_null()) cursor = p["cursor"].get<int>();
    if (fut_ws_ && fut_ws_->connected()) return fut_ws_->account_log_since(cursor);
    return {{"cursor", cursor}, {"logs", nlohmann::json::array()}, {"source", "rest_unavailable"}};
}

nlohmann::json GatewayHandlers::fut_private_ws_status(const nlohmann::json&) {
    if (!fut_ws_) {
        return {{"enabled", enable_fut_ws_},
                {"connected", false},
                {"healthy", false},
                {"reason", "not_started"}};
    }
    auto st = fut_ws_->status();
    st["enabled"] = true;
    return st;
}

nlohmann::json GatewayHandlers::fut_rate_limit(const nlohmann::json&) {
    return bucket_to_json(limiter_.bucket("futures_private").snapshot());
}

nlohmann::json GatewayHandlers::fut_tickers(const nlohmann::json& p) {
    limiter_.acquire("kraken_public");
    auto all = futures().tickers();
    nlohmann::json want;
    if (p.contains("symbols") && p["symbols"].is_array() && !p["symbols"].empty()) {
        std::set<std::string> syms;
        for (const auto& x : p["symbols"]) syms.insert(x.get<std::string>());
        nlohmann::json out = nlohmann::json::object();
        auto arr = all.is_array() ? all : (all.contains("tickers") ? all["tickers"] : nlohmann::json::array());
        for (const auto& row : arr) {
            std::string sym = row.value("symbol", "");
            if (!syms.count(sym)) continue;
            double bid = row.value("bid", 0.0);
            double ask = row.value("ask", 0.0);
            double last = row.value("last", 0.0);
            out[sym] = {{"pair", sym},
                        {"bid", bid},
                        {"ask", ask},
                        {"last", last},
                        {"mid", (bid > 0 && ask > 0) ? 0.5 * (bid + ask) : last},
                        {"ts", now_s()}};
        }
        return out;
    }
    return all;
}

nlohmann::json GatewayHandlers::fut_ohlc(const nlohmann::json& p) {
    // Futures charts often via separate endpoint; return empty with note if not wired.
    limiter_.acquire("kraken_public");
    (void)p;
    return nlohmann::json::array();
}

nlohmann::json GatewayHandlers::fut_history(const nlohmann::json& p) {
    limiter_.acquire("kraken_public");
    std::string sym = p.at("symbol").get<std::string>();
    auto hist = futures().history(sym);
    nlohmann::json trades = nlohmann::json::array();
    auto arr = hist.is_array() ? hist : nlohmann::json::array();
    for (const auto& row : arr) {
        trades.push_back({{"price", row.value("price", 0.0)},
                          {"volume", row.value("size", row.value("qty", 0.0))},
                          {"ts", row.value("time", 0.0)},
                          {"side", row.value("side", "")}});
    }
    return trades;
}

nlohmann::json GatewayHandlers::fut_spot_proxy(const nlohmann::json& p) {
    // Proxy via spot public trades for the mapped pair if provided; else empty.
    limiter_.acquire("kraken_public");
    std::string pair = p.value("pair", p.value("symbol", ""));
    if (pair.empty()) return {{"trades", nlohmann::json::array()}, {"since", p.value("since", "")}};
    return spot_trades({{"pair", pair}, {"since", p.value("since", "")}});
}

}  // namespace stink::gateway
