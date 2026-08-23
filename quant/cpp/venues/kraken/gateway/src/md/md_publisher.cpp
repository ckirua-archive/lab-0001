#include "stink_gateway/md_publisher.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/md_shm_ring.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/ws_multiplexer.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <sstream>
#include <thread>

namespace stink::gateway {

namespace {


std::vector<std::string> split_csv(std::string_view csv) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : csv) {
        if (c == ',' || c == ' ' || c == '\t') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
            continue;
        }
        cur.push_back(c);
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

double json_number(const nlohmann::json& obj, const char* key, double fallback = 0.0) {
    if (!obj.contains(key) || obj[key].is_null()) return fallback;
    const auto& v = obj[key];
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) {
        try {
            return std::stod(v.get<std::string>());
        } catch (...) {
            return fallback;
        }
    }
    return fallback;
}

double json_first_number(const nlohmann::json& obj, std::initializer_list<const char*> keys,
                         double fallback = 0.0) {
    for (const char* k : keys) {
        if (!obj.contains(k) || obj[k].is_null()) continue;
        return json_number(obj, k, fallback);
    }
    return fallback;
}

double parse_epoch_s(const nlohmann::json& v, double fallback) {
    if (v.is_number()) {
        double ts = v.get<double>();
        return ts > 1e12 ? ts / 1000.0 : ts;
    }
    if (v.is_string()) {
        const std::string raw = v.get<std::string>();
        if (raw.empty()) return fallback;
        std::tm tm{};
        std::istringstream ss(raw);
        ss >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%S");
        if (!ss.fail()) {
            return static_cast<double>(timegm(&tm));
        }
    }
    return fallback;
}

std::uint64_t epoch_s_to_ns(double epoch_s) {
    if (epoch_s <= 0.0) return chrono_now_ns();
    return static_cast<std::uint64_t>(epoch_s * 1e9);
}

std::string spot_to_ws_symbol(const std::string& pair) {
    if (pair.find('/') != std::string::npos) {
        auto slash = pair.find('/');
        std::string base = pair.substr(0, slash);
        std::string quote = pair.substr(slash + 1);
        if (base == "XBT" || base == "XXBT") base = "BTC";
        if (quote == "XBT" || quote == "XXBT") quote = "BTC";
        if (quote == "ZUSD") quote = "USD";
        return base + "/" + quote;
    }
    return pair;
}

std::optional<MdTick> parse_ticker_row(const nlohmann::json& row, std::string_view venue,
                                         std::uint64_t fallback_ts_ns) {
    try {
        const double bid = json_number(row, "bid");
        const double ask = json_number(row, "ask");
        const double last = json_first_number(row, {"last", "markPrice"});
        double use_bid = bid;
        double use_ask = ask;
        if (use_bid <= 0.0 || use_ask <= 0.0) {
            const double mark = json_first_number(row, {"markPrice", "last"}, last);
            if (use_bid <= 0.0) use_bid = mark > 0.0 ? mark : last;
            if (use_ask <= 0.0) use_ask = mark > 0.0 ? mark : last;
        }
        double mid = (use_bid > 0.0 && use_ask > 0.0) ? 0.5 * (use_bid + use_ask) : last;
        if (mid <= 0.0) return std::nullopt;

        std::string symbol;
        if (row.contains("symbol")) {
            symbol = row["symbol"].get<std::string>();
        } else if (row.contains("product_id")) {
            symbol = row["product_id"].get<std::string>();
        }
        if (symbol.empty()) return std::nullopt;

        std::uint64_t ts_ns = fallback_ts_ns;
        if (row.contains("timestamp")) {
            ts_ns = epoch_s_to_ns(parse_epoch_s(row["timestamp"], 0.0));
        } else if (row.contains("time")) {
            ts_ns = epoch_s_to_ns(parse_epoch_s(row["time"], 0.0));
        }
        if (ts_ns == 0) ts_ns = chrono_now_ns();

        MdTick tick;
        tick.venue = std::string(venue);
        tick.symbol = std::move(symbol);
        tick.bid = use_bid;
        tick.ask = use_ask;
        tick.mid = mid;
        tick.ts_ns = ts_ns;
        return tick;
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace

bool md_via_gateway_enabled() { return getenv_feat_bool("MD_VIA_GATEWAY", false); }

std::optional<MdTick> md_parse_spot_ticker_json(std::string_view json_text,
                                                std::uint64_t fallback_ts_ns) {
    try {
        const auto msg = nlohmann::json::parse(json_text);
        if (!msg.is_object()) return std::nullopt;
        if (msg.value("channel", "") != "ticker") return std::nullopt;
        if (!msg.contains("data") || !msg["data"].is_array()) return std::nullopt;
        for (const auto& row : msg["data"]) {
            if (!row.is_object()) continue;
            if (auto tick = parse_ticker_row(row, "spot", fallback_ts_ns)) {
                return tick;
            }
        }
    } catch (...) {
    }
    return std::nullopt;
}

std::optional<MdTick> md_parse_futures_ticker_json(std::string_view json_text,
                                                   std::uint64_t fallback_ts_ns) {
    try {
        const auto msg = nlohmann::json::parse(json_text);
        if (!msg.is_object()) return std::nullopt;
        const std::string feed = msg.value("feed", "");
        if (feed == "ticker" || (feed.empty() && msg.contains("product_id") && msg.contains("bid"))) {
            return parse_ticker_row(msg, "futures", fallback_ts_ns);
        }
    } catch (...) {
    }
    return std::nullopt;
}

MdPublisher::MdPublisher(std::vector<std::string> spot_pairs,
                           std::vector<std::string> futures_symbols)
    : spot_pairs_(std::move(spot_pairs)), futures_symbols_(std::move(futures_symbols)) {
    // Empty KRAKEN_MD_SPOT_PAIRS= must mean "no spot MD" (drop-in). getenv_feat
    // treats empty as unset and would otherwise fall back to XBT/USD.
    if (const char* raw = std::getenv("KRAKEN_MD_SPOT_PAIRS")) {
        spot_pairs_ = split_csv(raw);
    } else if (spot_pairs_.empty()) {
        spot_pairs_ = split_csv(getenv_feat("MD_SPOT_PAIRS", "XBT/USD"));
    }
    if (futures_symbols_.empty()) {
        futures_symbols_ = split_csv(getenv_feat("MD_FUTURES_SYMBOLS", "PF_XBTUSD"));
    }
}

void MdPublisher::publish_tick(const MdTick& tick) {
    if (md_ring_ && md_ring_->active()) {
        md_ring_->try_publish(tick);
    }
    ++ticks_;
    if (on_tick_) on_tick_(tick);
}

void MdPublisher::start() {
    if (running_) return;
    md_ring_ = std::make_unique<MdRingPublisher>(md_ring_config_from_env());
    if (!md_ring_->start()) {
        log_error("MdPublisher: md ring start failed");
        md_ring_.reset();
        return;
    }
    running_ = true;
    worker_ = std::thread([this] { thread_main(); });
    log_info("MdPublisher started (STINK_MD_VIA_GATEWAY=1); WSS ticker -> stink_gateway_md");
}

void MdPublisher::stop() {
    if (stopped_) return;
    stopped_ = true;
    running_ = false;
    if (worker_.joinable()) worker_.join();
    if (md_ring_) {
        md_ring_->stop();
        md_ring_.reset();
    }
    log_info("MdPublisher stopped");
}

MdPublisher::~MdPublisher() { stop(); }

void MdPublisher::thread_main() {
    struct SessionState {
        std::atomic<double> last_msg_s{0.0};
        std::atomic<bool> subscribed{false};
    };

    auto now_s = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };

    SessionState spot_state;
    SessionState fut_state;

    std::unique_ptr<WsSessionLoop> spot_loop;
    std::unique_ptr<WsSessionLoop> fut_loop;

    if (!spot_pairs_.empty()) {
        std::vector<std::string> ws_symbols;
        ws_symbols.reserve(spot_pairs_.size());
        for (const auto& p : spot_pairs_) {
            ws_symbols.push_back(spot_to_ws_symbol(p));
        }

        WsSessionLoop::Config cfg;
        cfg.url = getenv_feat("MD_SPOT_WS_URL", "wss://ws.kraken.com/v2");
        cfg.read_timeout_s = 0.005;
        cfg.on_connected = [ws_symbols](WsSessionLoop& loop) {
            nlohmann::json params = {{"channel", "ticker"},
                                     {"symbol", ws_symbols},
                                     {"event_trigger", "bbo"}};
            nlohmann::json sub = {{"method", "subscribe"}, {"params", std::move(params)}};
            loop.write_text(sub.dump());
        };
        cfg.on_text = [this, &spot_state](const std::string& text) {
            if (auto tick = md_parse_spot_ticker_json(text)) {
                spot_state.last_msg_s.store(
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count(),
                    std::memory_order_relaxed);
                spot_state.subscribed.store(true, std::memory_order_relaxed);
                publish_tick(*tick);
            }
        };
        cfg.should_stop = [this]() { return !running_; };
        cfg.is_healthy = [&spot_state, now_s]() {
            const double age = now_s() - spot_state.last_msg_s.load(std::memory_order_relaxed);
            return spot_state.subscribed.load(std::memory_order_relaxed) && age < 20.0;
        };
        spot_loop = std::make_unique<WsSessionLoop>(std::move(cfg));
    }

    if (!futures_symbols_.empty()) {
        WsSessionLoop::Config cfg;
        cfg.url = getenv_feat("MD_FUTURES_WS_URL", "wss://futures.kraken.com/ws/v1");
        cfg.read_timeout_s = 0.005;
        cfg.on_connected = [symbols = futures_symbols_](WsSessionLoop& loop) {
            nlohmann::json sub = {{"event", "subscribe"},
                                  {"feed", "ticker"},
                                  {"product_ids", symbols}};
            loop.write_text(sub.dump());
        };
        cfg.on_text = [this, &fut_state](const std::string& text) {
            if (auto tick = md_parse_futures_ticker_json(text)) {
                fut_state.last_msg_s.store(
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count(),
                    std::memory_order_relaxed);
                fut_state.subscribed.store(true, std::memory_order_relaxed);
                publish_tick(*tick);
            }
        };
        cfg.should_stop = [this]() { return !running_; };
        cfg.is_healthy = [&fut_state, now_s]() {
            const double age = now_s() - fut_state.last_msg_s.load(std::memory_order_relaxed);
            return fut_state.subscribed.load(std::memory_order_relaxed) && age < 20.0;
        };
        fut_loop = std::make_unique<WsSessionLoop>(std::move(cfg));
    }

    while (running_) {
        if (spot_loop) {
            if (!spot_loop->tick()) {
                spot_state.subscribed.store(false, std::memory_order_relaxed);
            }
        }
        if (fut_loop) {
            if (!fut_loop->tick()) {
                fut_state.subscribed.store(false, std::memory_order_relaxed);
            }
        }
        if (!spot_loop && !fut_loop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            continue;
        }
        // Ticker sockets stay readable; without a yield this thread pins a core
        // (mercat and TlsSocket both did). 5ms caps loop rate; mercat pump has a
        // 2ms epoll floor (see mercat_ws.cpp).
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

}  // namespace stink::gateway
