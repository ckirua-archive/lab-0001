#include "stink_gateway/spot_private_ws.hpp"

#include "stink_gateway/tls_socket.hpp"
#include "stink_gateway/ws_frame.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>

namespace stink::gateway {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool env_truthy(const char* name, bool default_on) {
    const char* raw = std::getenv(name);
    if (!raw) return default_on;
    std::string s(raw);
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return !(s == "0" || s == "false" || s == "no" || s == "off");
}

void parse_wss_url(const std::string& url, std::string& host, std::string& path, int& port) {
    host.clear();
    path = "/";
    port = 443;
    std::string u = url;
    if (u.rfind("wss://", 0) == 0) u = u.substr(6);
    else if (u.rfind("ws://", 0) == 0) {
        u = u.substr(5);
        port = 80;
    }
    const auto slash = u.find('/');
    const std::string hostport = slash == std::string::npos ? u : u.substr(0, slash);
    if (slash != std::string::npos) path = u.substr(slash);
    const auto colon = hostport.find(':');
    if (colon == std::string::npos) host = hostport;
    else {
        host = hostport.substr(0, colon);
        port = std::stoi(hostport.substr(colon + 1));
    }
}

bool is_open_exec_type(const std::string& exec_type) {
    static const char* open_types[] = {"pending_new", "new", "partially_filled", "restated", "status"};
    for (const char* t : open_types) {
        if (exec_type == t) return true;
    }
    return false;
}

}  // namespace

bool spot_private_ws_enabled() { return env_truthy("STINK_SPOT_PRIVATE_WS", true); }

nlohmann::json normalize_spot_fill(const nlohmann::json& exec, int seq) {
    const std::string exec_type = exec.value("exec_type", "");
    if (exec_type != "trade") return nlohmann::json();

    const std::string exec_id = exec.value("exec_id", exec.value("trade_id", ""));
    const std::string order_id = exec.value("order_id", "");
    if (exec_id.empty() && order_id.empty()) return nlohmann::json();

    std::string side = exec.value("side", "");
    for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    double ts = 0.0;
    if (exec.contains("timestamp")) ts = exec["timestamp"].get<double>();
    else if (exec.contains("last_update_time")) ts = exec["last_update_time"].get<double>();

    return nlohmann::json{
        {"seq", seq},
        {"exec_id", exec_id.empty() ? ("seq-" + std::to_string(seq)) : exec_id},
        {"order_id", order_id},
        {"cl_ord_id", exec.value("cl_ord_id", exec.value("client_order_id", ""))},
        {"pair", exec.value("symbol", exec.value("pair", ""))},
        {"price", exec.value("last_price", exec.value("price", exec.value("avg_price", 0.0)))},
        {"qty", exec.value("last_qty", exec.value("vol", exec.value("cum_qty", 0.0)))},
        {"side", side},
        {"fee", exec.value("fee", nlohmann::json())},
        {"cost", exec.value("cost", nlohmann::json())},
        {"time", ts},
        {"exec_type", exec_type},
    };
}

nlohmann::json spot_exec_to_open_order(const nlohmann::json& exec) {
    const std::string order_id = exec.value("order_id", "");
    if (order_id.empty()) return nlohmann::json();

    const std::string exec_type = exec.value("exec_type", "");
    if (!is_open_exec_type(exec_type)) return nlohmann::json();

    const std::string side = exec.value("side", "");
    const std::string pair = exec.value("symbol", exec.value("pair", ""));

    nlohmann::json descr = nlohmann::json::object();
    descr["pair"] = pair;
    descr["type"] = side;
    descr["price"] = exec.value("limit_price", exec.value("price", "0"));
    descr["order"] = exec.value("order_type", exec.value("ordertype", "limit"));

    return nlohmann::json{
        {"refid", exec.value("order_userref", nullptr)},
        {"userref", exec.value("userref", 0)},
        {"cl_ord_id", exec.value("cl_ord_id", exec.value("client_order_id", ""))},
        {"status", "open"},
        {"opentm", exec.value("timestamp", exec.value("last_update_time", 0.0))},
        {"vol", exec.value("order_qty", exec.value("qty", exec.value("vol", "0")))},
        {"vol_exec", exec.value("cum_qty", exec.value("vol_exec", "0"))},
        {"descr", descr},
    };
}

SpotPrivateWs::SpotPrivateWs(WsTokenFn token_fn,
                             std::string url,
                             double stale_after_s,
                             int fill_ring,
                             bool enabled)
    : token_fn_(std::move(token_fn)),
      url_(std::move(url)),
      stale_after_s_(stale_after_s),
      fill_ring_(std::max(100, fill_ring)),
      enabled_(enabled) {}

SpotPrivateWs::~SpotPrivateWs() { stop(); }

void SpotPrivateWs::start() {
    if (!enabled_ || thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] { thread_main(); });
}

void SpotPrivateWs::stop(double timeout_s) {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    std::lock_guard lock(mutex_);
    connected_ = false;
    subscribed_.clear();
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
    };
}

bool SpotPrivateWs::ingest_fill_unlocked(const nlohmann::json& exec) {
    const std::string eid = exec.value("exec_id", exec.value("trade_id", ""));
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
    const std::string exec_type = exec.value("exec_type", "");
    const std::string order_id = exec.value("order_id", "");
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
        std::lock_guard lock(mutex_);
        last_msg_ts_ = now;
        last_error_.clear();

        if (channel == "balances") {
            if (msg.contains("data") && msg["data"].is_array()) {
                for (const auto& row : msg["data"]) {
                    const std::string asset = row.value("asset", "");
                    if (asset.empty()) continue;
                    balances_[asset] = row.value("balance", row.value("quantity", 0.0));
                }
                balances_snapshot_ok_ = msg.value("type", "") == "snapshot" || balances_snapshot_ok_;
            }
            return;
        }

        if (channel == "executions") {
            const auto& data = msg.contains("data") ? msg["data"] : nlohmann::json::array();
            if (data.is_array()) {
                for (const auto& exec : data) {
                    update_open_order_unlocked(exec);
                    ingest_fill_unlocked(exec);
                }
            }
            if (msg.value("type", "") == "snapshot") executions_snapshot_ok_ = true;
            return;
        }
    }

    if (msg.contains("error")) {
        std::lock_guard lock(mutex_);
        last_error_ = msg["error"].dump();
        last_msg_ts_ = now;
    }
}

void SpotPrivateWs::thread_main() {
    double backoff = 1.0;
    while (!stop_ && enabled_) {
        try {
            run_session();
            backoff = 1.0;
        } catch (const std::exception& e) {
            {
                std::lock_guard lock(mutex_);
                last_error_ = e.what();
                connected_ = false;
                subscribed_.clear();
            }
        }
        if (stop_) break;
        std::this_thread::sleep_for(std::chrono::duration<double>(backoff));
        backoff = std::min(30.0, backoff * 1.7);
    }
}

void SpotPrivateWs::run_session() {
    if (!token_fn_) throw std::runtime_error("spot private WS missing token_fn");
    const std::string token = token_fn_();
    if (token.empty()) throw std::runtime_error("spot private WS empty token");

    std::string host, path;
    int port = 443;
    parse_wss_url(url_, host, path, port);

    TlsSocket sock;
    sock.connect(host, port, 20.0);

    auto [req, ws_key] = ws_client_handshake(host, path);
    sock.write_all(req);
    const std::string resp = sock.read_until_headers(20.0);
    ws_validate_handshake_response(resp, ws_key);

    {
        std::lock_guard lock(mutex_);
        connected_ = true;
        ++connect_count_;
        subscribed_.clear();
        balances_snapshot_ok_ = false;
        executions_snapshot_ok_ = false;
        last_error_.clear();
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

    for (const auto& sub : subs) {
        const auto frame = ws_build_text(sub.dump());
        sock.write_all(frame.data(), frame.size());
    }

    std::vector<std::uint8_t> rx_buf;
    auto last_ping = std::chrono::steady_clock::now();
    auto last_health = std::chrono::steady_clock::now();

    while (!stop_) {
        auto chunk = sock.read_some(8192, 1.0);
        if (!chunk.empty()) {
            rx_buf.insert(rx_buf.end(), chunk.begin(), chunk.end());
            std::vector<WsFrame> frames;
            std::string err;
            const std::size_t consumed = ws_parse_frames(rx_buf.data(), rx_buf.size(), frames, err);
            if (consumed > 0) {
                rx_buf.erase(rx_buf.begin(), rx_buf.begin() + static_cast<std::ptrdiff_t>(consumed));
            }
            for (const auto& fr : frames) {
                if (fr.opcode == WsOpcode::Ping) {
                    const auto pong = ws_build_pong(fr.payload.data(), fr.payload.size());
                    sock.write_all(pong.data(), pong.size());
                    continue;
                }
                if (fr.opcode == WsOpcode::Close) throw std::runtime_error("spot WS closed by server");
                if (fr.opcode != WsOpcode::Text) continue;
                nlohmann::json msg = nlohmann::json::parse(
                    std::string(reinterpret_cast<const char*>(fr.payload.data()), fr.payload.size()));
                handle_message(msg);
            }
        }

        const auto now_tp = std::chrono::steady_clock::now();
        if (now_tp - last_ping > std::chrono::seconds(50)) {
            // Kraken v2: protocol ping only (no app JSON ping).
            const auto ping = ws_build_ping();
            sock.write_all(ping.data(), ping.size());
            last_ping = now_tp;
        }
        if (now_tp - last_health > std::chrono::seconds(25)) {
            if (!is_healthy(std::max(stale_after_s_ * 2.0, 120.0))) {
                throw std::runtime_error("spot private WS stale; forcing reconnect");
            }
            last_health = now_tp;
        }
    }

    sock.close();
    std::lock_guard lock(mutex_);
    connected_ = false;
    subscribed_.clear();
}

}  // namespace stink::gateway
