#include "stink_gateway/ws_multiplexer.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"
#ifndef ULL_HAS_MERCAT_WS
#include "stink_gateway/ws_frame.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace stink::gateway {


bool ws_multiplexer_unified() { return getenv_gw_bool("WS_UNIFIED", false); }

const char* ws_backend_name() noexcept {
#ifdef ULL_HAS_MERCAT_WS
    return ull::mercat_ws_backend_name();
#else
    return "ull";
#endif
}

namespace ws_multiplexer_detail {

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

}  // namespace ws_multiplexer_detail

WsSessionLoop::WsSessionLoop(Config cfg) : cfg_(std::move(cfg)) {
    const auto now = std::chrono::steady_clock::now();
    last_ping_ = now;
    last_health_ = now;
}

#ifndef ULL_HAS_MERCAT_WS
void WsSessionLoop::write_all(const std::uint8_t* data, std::size_t len) {
    if (!connected_) return;
    sock_.write_all(data, len);
}

void WsSessionLoop::write_all(const std::vector<std::uint8_t>& data) {
    write_all(data.data(), data.size());
}
#endif

void WsSessionLoop::write_text(const std::string& text) {
#ifdef ULL_HAS_MERCAT_WS
    // Mercat frames the payload. Do not wrap with ws_build_text (double-frame
    // was a previous cutover bug: venue never parsed challenge, on_text idle).
    if (!connected_ || !sess_) return;
    sess_->send_text(text);
#else
    const auto frame = ws_build_text(text);
    write_all(frame.data(), frame.size());
#endif
}

void WsSessionLoop::mark_disconnected() {
    connected_ = false;
#ifdef ULL_HAS_MERCAT_WS
    if (sess_) {
        try {
            sess_->disconnect();
        } catch (...) {
        }
        sess_.reset();
    }
#else
    sock_.close();
#endif
}

bool WsSessionLoop::connect_and_handshake() {
#ifdef ULL_HAS_MERCAT_WS
    // Fresh session each connect: adapter is one live client at a time.
    sess_ = std::make_unique<ull::MercatWsSession>();
    // on_text BEFORE connect — leftover frames after 101 are dispatched
    // inside mercat connect() and would be dropped otherwise.
    sess_->set_on_text([this](std::string_view text) {
        if (cfg_.on_text) cfg_.on_text(std::string(text));
        if (cfg_.on_activity) cfg_.on_activity();
    });
    sess_->connect(cfg_.url);
    connected_ = true;
    const auto now = std::chrono::steady_clock::now();
    last_ping_ = now;
    last_health_ = now;
    log_info(std::string("WS backend=") + ws_backend_name() + " url=" + cfg_.url);
    // Auth / subscribe AFTER the socket is open. Sending from on_ws_connected
    // before state=open (or before set_on_text) was the auth-before-open spin.
    if (cfg_.on_connected) cfg_.on_connected(*this);
    return true;
#else
    std::string host, path;
    int port = 443;
    ws_multiplexer_detail::parse_wss_url(cfg_.url, host, path, port);
    sock_.connect(host, port, 20.0);
    auto [req, ws_key] = ws_client_handshake(host, path);
    sock_.write_all(req);
    const std::string resp = sock_.read_until_headers(20.0);
    ws_validate_handshake_response(resp, ws_key);
    connected_ = true;
    const auto now = std::chrono::steady_clock::now();
    last_ping_ = now;
    last_health_ = now;
    log_info(std::string("WS backend=") + ws_backend_name() + " url=" + cfg_.url);
    if (cfg_.on_connected) cfg_.on_connected(*this);
    return true;
#endif
}

void WsSessionLoop::process_rx() {
#ifdef ULL_HAS_MERCAT_WS
    if (!sess_) throw std::runtime_error("WS not connected");
    // Short slice only. A 1s TlsSocket-style timeout + level-triggered
    // EPOLLIN/SSL leftover busy-spins the whole second (0 voluntary csw).
    sess_->pump(std::chrono::milliseconds(2));
    if (!sess_->is_connected()) {
        throw std::runtime_error("WS disconnected");
    }
#else
    auto chunk = sock_.read_some(8192, cfg_.read_timeout_s);
    if (chunk.empty()) return;
    rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
    std::vector<WsFrame> frames;
    std::string err;
    const std::size_t consumed = ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
    if (consumed > 0) {
        rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
    }
    for (const auto& fr : frames) {
        if (fr.opcode == WsOpcode::Ping) {
            const auto pong = ws_build_pong(fr.payload.data(), fr.payload.size());
            write_all(pong.data(), pong.size());
            if (cfg_.on_activity) cfg_.on_activity();
            continue;
        }
        if (fr.opcode == WsOpcode::Pong) {
            if (cfg_.on_activity) cfg_.on_activity();
            continue;
        }
        if (fr.opcode == WsOpcode::Close) {
            throw std::runtime_error("WS closed by server");
        }
        if (fr.opcode != WsOpcode::Text) continue;
        const std::string text(reinterpret_cast<const char*>(fr.payload.data()), fr.payload.size());
        if (cfg_.on_text) cfg_.on_text(text);
        if (cfg_.on_activity) cfg_.on_activity();
    }
#endif
}

void WsSessionLoop::maybe_ping() {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_ping_ < cfg_.ping_interval) return;
#ifdef ULL_HAS_MERCAT_WS
    if (sess_) sess_->send_ping();
#else
    const auto ping = ws_build_ping();
    write_all(ping.data(), ping.size());
#endif
    last_ping_ = now;
}

void WsSessionLoop::maybe_health_check() {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_health_ <
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(cfg_.health_check_interval_s))) {
        return;
    }
    if (cfg_.is_healthy && !cfg_.is_healthy()) {
        throw std::runtime_error("WS session stale; forcing reconnect");
    }
    last_health_ = now;
}

void WsSessionLoop::end_session(const std::exception* err) {
    mark_disconnected();
#ifndef ULL_HAS_MERCAT_WS
    rx_buf_.clear();
#endif
    if (cfg_.on_session_end) cfg_.on_session_end(err);
}

bool WsSessionLoop::tick() {
    if (cfg_.should_stop && cfg_.should_stop()) return false;

    if (in_backoff_) {
        if (std::chrono::steady_clock::now() < backoff_until_) return true;
        in_backoff_ = false;
    }

    if (!connected_) {
        try {
            connect_and_handshake();
            backoff_s_ = 1.0;
        } catch (const std::exception& e) {
            end_session(&e);
            backoff_s_ = std::min(30.0, backoff_s_ * 1.7);
            backoff_until_ = std::chrono::steady_clock::now() +
                             std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                 std::chrono::duration<double>(backoff_s_));
            in_backoff_ = true;
            MetricsRegistry::instance().inc_counter("ws_reconnect_total");
            return true;
        }
    }

    try {
        if (cfg_.before_read) cfg_.before_read(*this);
        process_rx();
        maybe_ping();
        maybe_health_check();
    } catch (const std::exception& e) {
        end_session(&e);
        backoff_s_ = std::min(30.0, backoff_s_ * 1.7);
        backoff_until_ = std::chrono::steady_clock::now() +
                         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(backoff_s_));
        in_backoff_ = true;
        MetricsRegistry::instance().inc_counter("ws_reconnect_total");
    }
    return !(cfg_.should_stop && cfg_.should_stop());
}

void WsSessionLoop::run_until_stopped() {
    while (tick()) {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(in_backoff_ ? 20 : 1));
    }
}

WsMultiplexer& WsMultiplexer::instance() {
    static WsMultiplexer mux;
    return mux;
}

WsMultiplexer::~WsMultiplexer() { shutdown(); }

void WsMultiplexer::ensure_started() {
    std::lock_guard lock(mu_);
    if (thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] { thread_main(); });
}

void WsMultiplexer::shutdown() {
    if (shut_down_.exchange(true)) return;
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    std::lock_guard lock(mu_);
    sessions_.clear();
}

void* WsMultiplexer::add_session(std::unique_ptr<WsSessionLoop> loop) {
    ensure_started();
    void* handle = loop.get();
    std::lock_guard lock(mu_);
    sessions_.push_back(Entry{.handle = handle, .loop = std::move(loop)});
    return handle;
}

void WsMultiplexer::remove_session(void* handle) {
    std::lock_guard lock(mu_);
    sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(),
                                   [handle](const Entry& e) { return e.handle == handle; }),
                    sessions_.end());
}

std::size_t WsMultiplexer::session_count() const {
    std::lock_guard lock(mu_);
    return sessions_.size();
}

void WsMultiplexer::thread_main() {
    while (!stop_) {
        std::vector<WsSessionLoop*> loops;
        {
            std::lock_guard lock(mu_);
            loops.reserve(sessions_.size());
            for (auto& entry : sessions_) {
                if (entry.loop) loops.push_back(entry.loop.get());
            }
        }
        if (loops.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        for (auto* loop : loops) {
            if (stop_) break;
            loop->tick();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

}  // namespace stink::gateway
