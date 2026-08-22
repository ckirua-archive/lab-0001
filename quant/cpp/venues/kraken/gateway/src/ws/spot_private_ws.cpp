#include "stink_gateway/spot_private_ws.hpp"
#include "stink_gateway/env.hpp"

#include "stink_gateway/io_uring_reactor.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/shm_notify.hpp"
#include "stink_gateway/tls_socket.hpp"
#include "stink_gateway/ws_frame.hpp"
#include "stink_gateway/ws_multiplexer.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


bool is_open_exec_type(const std::string& exec_type) {
    static const char* open_types[] = {"pending_new", "new", "partially_filled", "restated", "status"};
    for (const char* t : open_types) {
        if (exec_type == t) return true;
    }
    return false;
}

/** Kraken v2 mixes strings and numbers; nlohmann::value(key, typed_default) throws on mismatch. */
std::string json_to_string(const nlohmann::json& v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<std::int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<std::uint64_t>());
    if (v.is_number_float()) {
        std::ostringstream ss;
        ss << v.get<double>();
        return ss.str();
    }
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return v.dump();
}

std::string json_str(const nlohmann::json& obj, const char* key, const std::string& fallback = {}) {
    if (!obj.contains(key) || obj[key].is_null()) return fallback;
    return json_to_string(obj[key]);
}

double json_num(const nlohmann::json& obj, const char* key, double fallback = 0.0) {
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

double json_ts(const nlohmann::json& obj, const char* key) {
    if (!obj.contains(key) || obj[key].is_null()) return 0.0;
    const auto& v = obj[key];
    if (v.is_number()) {
        const double x = v.get<double>();
        return x > 1e12 ? x / 1000.0 : x;
    }
    if (v.is_string()) {
        // RFC3339 wall time — keep as 0 for cache keys; runners use REST shape loosely.
        return 0.0;
    }
    return 0.0;
}

bool is_trading_method(const std::string& method) {
    return method == "add_order" || method == "cancel_order" || method == "cancel_all" ||
           method == "cancel_all_orders_after";
}

}  // namespace

bool spot_private_ws_enabled() { return getenv_feat_bool("SPOT_PRIVATE_WS", true); }

nlohmann::json normalize_spot_fill(const nlohmann::json& exec, int seq) {
    const std::string exec_type = json_str(exec, "exec_type");
    if (exec_type != "trade") return nlohmann::json();

    std::string exec_id = json_str(exec, "exec_id");
    if (exec_id.empty()) exec_id = json_str(exec, "trade_id");
    const std::string order_id = json_str(exec, "order_id");
    if (exec_id.empty() && order_id.empty()) return nlohmann::json();

    std::string side = json_str(exec, "side");
    for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    double ts = json_ts(exec, "timestamp");
    if (ts <= 0.0) ts = json_ts(exec, "last_update_time");

    std::string cl = json_str(exec, "cl_ord_id");
    if (cl.empty()) cl = json_str(exec, "client_order_id");
    std::string pair = json_str(exec, "symbol");
    if (pair.empty()) pair = json_str(exec, "pair");

    double price = json_num(exec, "last_price");
    if (price == 0.0) price = json_num(exec, "price");
    if (price == 0.0) price = json_num(exec, "avg_price");

    double qty = json_num(exec, "last_qty");
    if (qty == 0.0) qty = json_num(exec, "vol");
    if (qty == 0.0) qty = json_num(exec, "cum_qty");

    return nlohmann::json{
        {"seq", seq},
        {"exec_id", exec_id.empty() ? ("seq-" + std::to_string(seq)) : exec_id},
        {"order_id", order_id},
        {"cl_ord_id", cl},
        {"pair", pair},
        {"price", price},
        {"qty", qty},
        {"side", side},
        {"fee", exec.contains("fee") ? exec["fee"] : nlohmann::json()},
        {"cost", exec.contains("cost") ? exec["cost"] : nlohmann::json()},
        {"time", ts},
        {"exec_type", exec_type},
    };
}

nlohmann::json spot_exec_to_open_order(const nlohmann::json& exec) {
    const std::string order_id = json_str(exec, "order_id");
    if (order_id.empty()) return nlohmann::json();

    const std::string exec_type = json_str(exec, "exec_type");
    if (!is_open_exec_type(exec_type)) return nlohmann::json();

    const std::string side = json_str(exec, "side");
    std::string pair = json_str(exec, "symbol");
    if (pair.empty()) pair = json_str(exec, "pair");

    nlohmann::json descr = nlohmann::json::object();
    descr["pair"] = pair;
    descr["type"] = side;
    double limit = json_num(exec, "limit_price");
    if (limit == 0.0) limit = json_num(exec, "price");
    descr["price"] = limit;
    std::string otype = json_str(exec, "order_type");
    if (otype.empty()) otype = json_str(exec, "ordertype", "limit");
    descr["order"] = otype;

    std::string cl = json_str(exec, "cl_ord_id");
    if (cl.empty()) cl = json_str(exec, "client_order_id");

    double vol = json_num(exec, "order_qty");
    if (vol == 0.0) vol = json_num(exec, "qty");
    if (vol == 0.0) vol = json_num(exec, "vol");
    double vol_exec = json_num(exec, "cum_qty");
    if (vol_exec == 0.0) vol_exec = json_num(exec, "vol_exec");

    double opentm = json_ts(exec, "timestamp");
    if (opentm <= 0.0) opentm = json_ts(exec, "last_update_time");

    nlohmann::json out = {
        {"refid", exec.contains("order_userref") ? exec["order_userref"] : nlohmann::json(nullptr)},
        {"userref", exec.contains("userref") ? exec["userref"] : nlohmann::json(0)},
        {"cl_ord_id", cl},
        {"status", "open"},
        {"opentm", opentm},
        {"vol", vol},
        {"vol_exec", vol_exec},
        {"descr", descr},
    };
    return out;
}

SpotPrivateWs::SpotPrivateWs(WsTokenFn token_fn,
                             std::string url,
                             double stale_after_s,
                             int fill_ring,
                             bool enabled,
                             bool trading_enabled)
    : token_fn_(std::move(token_fn)),
      url_(std::move(url)),
      stale_after_s_(stale_after_s),
      fill_ring_(std::max(100, fill_ring)),
      enabled_(enabled),
      trading_enabled_(trading_enabled) {}

SpotPrivateWs::~SpotPrivateWs() { stop(); }

void SpotPrivateWs::start() {
    if (!enabled_) return;
    if (mux_handle_ || thread_.joinable()) return;
    stop_ = false;
    if (ws_multiplexer_unified()) {
        mux_handle_ = WsMultiplexer::instance().add_session(build_session_loop());
        return;
    }
    thread_ = std::thread([this] { thread_main(); });
}

void SpotPrivateWs::stop(double /*timeout_s*/) {
    stop_ = true;
    fail_pending("spot private WS stopping");
    if (mux_handle_) {
        WsMultiplexer::instance().remove_session(mux_handle_);
        mux_handle_ = nullptr;
    }
    if (thread_.joinable()) thread_.join();
    std::lock_guard lock(mutex_);
    connected_ = false;
    subscribed_.clear();
    session_token_.clear();
}

void SpotPrivateWs::set_token_fn(WsTokenFn fn) { token_fn_ = std::move(fn); }

bool SpotPrivateWs::connected() const {
    std::lock_guard lock(mutex_);
    return connected_ && subscribed_.count("executions") && subscribed_.count("balances");
}

bool SpotPrivateWs::is_healthy(std::optional<double> max_age_s) const {
    const double age_lim = max_age_s ? *max_age_s : stale_after_s_;
    std::lock_guard lock(mutex_);
    if (!connected_) return false;
    if (!subscribed_.count("executions") || !subscribed_.count("balances")) return false;
    if (balances_snapshot_ok_ && executions_snapshot_ok_) return true;
    if (last_msg_ts_ <= 0) return false;
    return (now_s() - last_msg_ts_) <= age_lim;
}

bool SpotPrivateWs::trading_ready() const {
    if (!trading_enabled_) return false;
    std::lock_guard lock(mutex_);
    if (session_token_.empty()) return false;
    if (!connected_) return false;
    if (!subscribed_.count("executions") || !subscribed_.count("balances")) return false;
    if (balances_snapshot_ok_ && executions_snapshot_ok_) return true;
    if (last_msg_ts_ <= 0) return false;
    return (now_s() - last_msg_ts_) <= stale_after_s_;
}

double SpotPrivateWs::last_msg_age_s() const {
    std::lock_guard lock(mutex_);
    if (last_msg_ts_ <= 0) return 1e9;
    return std::max(0.0, now_s() - last_msg_ts_);
}

nlohmann::json SpotPrivateWs::balance() const {
    std::lock_guard lock(mutex_);
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [asset, amt] : balances_) out[asset] = amt;
    return out;
}

nlohmann::json SpotPrivateWs::open_orders() const {
    std::lock_guard lock(mutex_);
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [oid, row] : open_orders_) out[oid] = row;
    return out;
}

nlohmann::json SpotPrivateWs::fills_since(std::optional<int> cursor) const {
    const int cur = cursor.value_or(0);
    std::lock_guard lock(mutex_);
    nlohmann::json fills = nlohmann::json::array();
    int new_cur = cur;
    for (const auto& f : fills_) {
        if (f.value("seq", 0) > cur) {
            fills.push_back(f);
            new_cur = std::max(new_cur, f.value("seq", 0));
        }
    }
    if (fills.empty() && !fills_.empty()) {
        new_cur = std::max(new_cur, fills_.back().value("seq", cur));
    }
    return nlohmann::json{{"cursor", new_cur}, {"fills", fills}};
}

nlohmann::json SpotPrivateWs::status() const {
    std::lock_guard lock(mutex_);
    nlohmann::json subs = nlohmann::json::array();
    for (const auto& s : subscribed_) subs.push_back(s);

    bool healthy = false;
    if (connected_ && subscribed_.count("executions") && subscribed_.count("balances")) {
        if (balances_snapshot_ok_ && executions_snapshot_ok_) healthy = true;
        else if (last_msg_ts_ > 0) healthy = (now_s() - last_msg_ts_) <= stale_after_s_;
    }

    const bool trade_ready =
        trading_enabled_ && healthy && !session_token_.empty();

    const int fill_cursor = fills_.empty() ? 0 : fills_.back().value("seq", 0);
    return nlohmann::json{
        {"enabled", enabled_},
        {"connected", connected_},
        {"subscribed", subs},
        {"healthy", healthy},
        {"last_msg_age_s", last_msg_ts_ > 0 ? (now_s() - last_msg_ts_) : 1e9},
        {"n_balances", balances_.size()},
        {"n_open_orders", open_orders_.size()},
        {"n_fills_buffered", fills_.size()},
        {"fill_cursor", fill_cursor},
        {"balances_snapshot_ok", balances_snapshot_ok_},
        {"executions_snapshot_ok", executions_snapshot_ok_},
        {"connect_count", connect_count_},
        {"last_error", last_error_},
        {"ws_trading_enabled", trading_enabled_},
        {"ws_trading_ready", trade_ready},
        {"trading_ok", trading_ok_},
        {"trading_fail", trading_fail_},
        {"trading_timeout", trading_timeout_},
        {"tls_io_backend", tls_io_backend_},
        {"ws_iouring", IoUringReactor::prefer_uring()},
        {"ws_unified", ws_multiplexer_unified()},
    };
}

void SpotPrivateWs::fail_pending(const std::string& err) {
    std::unordered_map<std::int64_t, std::shared_ptr<PendingTrade>> copy;
    {
        std::lock_guard lock(trade_mu_);
        copy.swap(pending_);
        outbound_.clear();
    }
    for (auto& [id, p] : copy) {
        {
            std::lock_guard plock(p->mu);
            if (!p->done) {
                p->done = true;
                p->error = err;
            }
        }
        p->cv.notify_all();
    }
}

void SpotPrivateWs::drain_outbound(TlsSocket& sock) {
    std::deque<std::string> batch;
    {
        std::lock_guard lock(trade_mu_);
        batch.swap(outbound_);
    }
    for (const auto& text : batch) {
        const auto frame = ws_build_text(text);
        sock.write_all(frame.data(), frame.size());
    }
}

nlohmann::json SpotPrivateWs::trading_request(const std::string& method,
                                              nlohmann::json params,
                                              double timeout_s) {
    if (!trading_enabled_) throw std::runtime_error("spot WS trading disabled (STINK_SPOT_WS_TRADING)");
    if (!trading_ready()) throw std::runtime_error("spot WS trading not ready");

    const std::int64_t req_id = next_req_id_.fetch_add(1);
    auto pending = std::make_shared<PendingTrade>();
    {
        std::lock_guard lock(trade_mu_);
        pending_[req_id] = pending;
        nlohmann::json msg = {{"method", method}, {"params", std::move(params)}, {"req_id", req_id}};
        outbound_.push_back(msg.dump());
    }

    std::unique_lock plock(pending->mu);
    const bool ok = pending->cv.wait_for(plock, std::chrono::duration<double>(timeout_s),
                                         [&] { return pending->done || stop_.load(); });
    if (!ok || (!pending->done && stop_)) {
        plock.unlock();
        {
            std::lock_guard lock(trade_mu_);
            pending_.erase(req_id);
            ++trading_timeout_;
        }
        throw std::runtime_error("spot WS trading timeout method=" + method);
    }
    if (!pending->error.empty()) {
        plock.unlock();
        {
            std::lock_guard lock(trade_mu_);
            ++trading_fail_;
        }
        throw std::runtime_error(pending->error);
    }
    nlohmann::json resp = pending->response;
    plock.unlock();
    try {
        auto out = normalize_ws_trading_response(resp);
        {
            std::lock_guard lock(trade_mu_);
            ++trading_ok_;
        }
        return out;
    } catch (...) {
        {
            std::lock_guard lock(trade_mu_);
            ++trading_fail_;
        }
        throw;
    }
}

nlohmann::json SpotPrivateWs::add_order(const nlohmann::json& rest_like, double timeout_s) {
    std::string token;
    {
        std::lock_guard lock(mutex_);
        token = session_token_;
    }
    if (token.empty()) throw std::runtime_error("spot WS trading: no session token");
    auto params = build_ws_add_order_params(rest_like, token);
    return trading_request("add_order", std::move(params), timeout_s);
}

nlohmann::json SpotPrivateWs::cancel_order(const std::string& txid,
                                           const std::string& cl_ord_id,
                                           double timeout_s) {
    std::string token;
    {
        std::lock_guard lock(mutex_);
        token = session_token_;
    }
    if (token.empty()) throw std::runtime_error("spot WS trading: no session token");
    auto params = build_ws_cancel_order_params(txid, cl_ord_id, token);
    return trading_request("cancel_order", std::move(params), timeout_s);
}

nlohmann::json SpotPrivateWs::cancel_all(double timeout_s) {
    std::string token;
    {
        std::lock_guard lock(mutex_);
        token = session_token_;
    }
    if (token.empty()) throw std::runtime_error("spot WS trading: no session token");
    return trading_request("cancel_all", build_ws_cancel_all_params(token), timeout_s);
}

nlohmann::json SpotPrivateWs::cancel_after(int timeout_s, double wait_s) {
    std::string token;
    {
        std::lock_guard lock(mutex_);
        token = session_token_;
    }
    if (token.empty()) throw std::runtime_error("spot WS trading: no session token");
    auto params = build_ws_cancel_after_params(timeout_s, token);
    return trading_request("cancel_all_orders_after", std::move(params), wait_s);
}

bool SpotPrivateWs::ingest_fill_unlocked(const nlohmann::json& exec) {
    std::string eid = json_str(exec, "exec_id");
    if (eid.empty()) eid = json_str(exec, "trade_id");
    if (!eid.empty() && seen_exec_ids_.count(eid)) return false;
    ++fill_seq_;
    auto norm = normalize_spot_fill(exec, fill_seq_);
    if (norm.is_null()) {
        --fill_seq_;
        return false;
    }
    if (!eid.empty()) seen_exec_ids_.insert(eid);
    fills_.push_back(norm);
    while (static_cast<int>(fills_.size()) > fill_ring_) fills_.pop_front();
    return true;
}

void SpotPrivateWs::remove_open_order_unlocked(const std::string& order_id) {
    open_orders_.erase(order_id);
}

void SpotPrivateWs::update_open_order_unlocked(const nlohmann::json& exec) {
    const std::string exec_type = json_str(exec, "exec_type");
    const std::string order_id = json_str(exec, "order_id");
    if (order_id.empty()) return;

    if (exec_type == "canceled" || exec_type == "filled" || exec_type == "expired") {
        remove_open_order_unlocked(order_id);
        return;
    }

    auto row = spot_exec_to_open_order(exec);
    if (row.is_null()) return;
    open_orders_[order_id] = row;
}

void SpotPrivateWs::handle_message(const nlohmann::json& msg) {
    const double now = now_s();

    if (msg.contains("method") && msg.contains("req_id") && !msg.contains("channel")) {
        const std::string method = msg["method"].get<std::string>();
        if (is_trading_method(method) || msg.contains("success")) {
            std::int64_t req_id = 0;
            if (msg["req_id"].is_number_integer()) req_id = msg["req_id"].get<std::int64_t>();
            else if (msg["req_id"].is_number()) req_id = static_cast<std::int64_t>(msg["req_id"].get<double>());
            std::shared_ptr<PendingTrade> pending;
            {
                std::lock_guard lock(trade_mu_);
                auto it = pending_.find(req_id);
                if (it != pending_.end()) {
                    pending = it->second;
                    pending_.erase(it);
                }
            }
            if (pending) {
                {
                    std::lock_guard plock(pending->mu);
                    pending->response = msg;
                    pending->done = true;
                }
                pending->cv.notify_all();
                std::lock_guard lock(mutex_);
                last_msg_ts_ = now;
                return;
            }
        }
    }

    if (msg.contains("method")) {
        const std::string method = msg["method"].get<std::string>();
        if (method == "subscribe") {
            const bool ok = msg.value("success", false);
            const std::string channel = msg.contains("result") ? msg["result"].value("channel", "") : "";
            std::lock_guard lock(mutex_);
            last_msg_ts_ = now;
            if (ok && !channel.empty()) subscribed_.insert(channel);
            else if (!ok) last_error_ = msg.dump();
            return;
        }
    }

    if (msg.contains("channel")) {
        const std::string channel = msg["channel"].get<std::string>();
        bool notify_balance = false;
        bool notify_oo = false;
        bool notify_fill = false;
        std::string fill_hint;
        std::string oo_hint;
        {
            std::lock_guard lock(mutex_);
            last_msg_ts_ = now;
            last_error_.clear();

            if (channel == "balances") {
                if (msg.contains("data") && msg["data"].is_array()) {
                    for (const auto& row : msg["data"]) {
                        if (!row.is_object()) continue;
                        const std::string asset = json_str(row, "asset");
                        if (asset.empty()) continue;
                        double bal = json_num(row, "balance");
                        if (bal == 0.0 && row.contains("quantity")) bal = json_num(row, "quantity");
                        balances_[asset] = bal;
                        notify_balance = true;
                    }
                    balances_snapshot_ok_ =
                        json_str(msg, "type") == "snapshot" || balances_snapshot_ok_;
                }
            } else if (channel == "executions") {
                const auto& data = msg.contains("data") ? msg["data"] : nlohmann::json::array();
                if (data.is_array()) {
                    for (const auto& exec : data) {
                        if (!exec.is_object()) continue;
                        try {
                            const std::string oid = json_str(exec, "order_id");
                            update_open_order_unlocked(exec);
                            notify_oo = true;
                            if (!oid.empty()) oo_hint = oid;
                            if (ingest_fill_unlocked(exec)) {
                                notify_fill = true;
                                std::string eid = json_str(exec, "exec_id");
                                if (eid.empty()) eid = json_str(exec, "trade_id");
                                fill_hint = eid.empty() ? oid : eid;
                            }
                        } catch (const std::exception& e) {
                            last_error_ = e.what();
                        }
                    }
                }
                if (json_str(msg, "type") == "snapshot") executions_snapshot_ok_ = true;
            }
        }
        if (notify_balance) try_publish_notify(NotifyKind::SpotBalance, "");
        if (notify_oo) try_publish_notify(NotifyKind::SpotOpenOrders, oo_hint);
        if (notify_fill) try_publish_notify(NotifyKind::SpotFill, fill_hint);
        if (channel == "balances" || channel == "executions") return;
    }

    if (msg.contains("error")) {
        std::lock_guard lock(mutex_);
        last_error_ = msg["error"].is_string() ? msg["error"].get<std::string>() : msg["error"].dump();
        last_msg_ts_ = now;
    }
}

void SpotPrivateWs::thread_main() {
    auto loop = build_session_loop();
    loop->run_until_stopped();
}

std::unique_ptr<WsSessionLoop> SpotPrivateWs::build_session_loop() {
    if (!token_fn_) throw std::runtime_error("spot private WS missing token_fn");

    WsSessionLoop::Config cfg;
    cfg.url = url_;
    cfg.ping_interval = std::chrono::seconds(50);
    cfg.read_timeout_s = 0.05;
    cfg.health_check_interval_s = 25.0;
    cfg.should_stop = [this] { return stop_.load() || !enabled_; };
    cfg.is_healthy = [this] { return is_healthy(std::max(stale_after_s_ * 2.0, 120.0)); };
    cfg.on_activity = [this] {
        std::lock_guard lock(mutex_);
        last_msg_ts_ = now_s();
    };
    cfg.before_read = [this](WsSessionLoop& loop) { drain_outbound(loop.socket()); };
    cfg.on_connected = [this](WsSessionLoop& loop) {
        const std::string token = token_fn_();
        if (token.empty()) throw std::runtime_error("spot private WS empty token");
        {
            std::lock_guard lock(mutex_);
            tls_io_backend_ = TlsSocket::io_backend();
            connected_ = true;
            ++connect_count_;
            subscribed_.clear();
            balances_snapshot_ok_ = false;
            executions_snapshot_ok_ = false;
            last_error_.clear();
            session_token_ = token;
        }
        const nlohmann::json subs[] = {
            nlohmann::json{{"method", "subscribe"},
                           {"params",
                            {{"channel", "executions"},
                             {"token", token},
                             {"snap_orders", true},
                             {"snap_trades", true}}}},
            nlohmann::json{{"method", "subscribe"},
                           {"params", {{"channel", "balances"}, {"token", token}, {"snapshot", true}}}},
        };
        for (const auto& sub : subs) loop.write_text(sub.dump());
    };
    cfg.on_text = [this](const std::string& text) {
        nlohmann::json msg = nlohmann::json::parse(text);
        handle_message(msg);
    };
    cfg.on_session_end = [this](const std::exception* e) {
        if (e) fail_pending(std::string("spot private WS disconnect: ") + e->what());
        else fail_pending("spot private WS session ended");
        std::lock_guard lock(mutex_);
        if (e) last_error_ = e->what();
        connected_ = false;
        subscribed_.clear();
        session_token_.clear();
    };
    return std::make_unique<WsSessionLoop>(std::move(cfg));
}

}  // namespace stink::gateway
