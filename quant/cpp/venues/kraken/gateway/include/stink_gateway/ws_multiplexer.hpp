#pragma once

#ifndef ULL_HAS_MERCAT_WS
#include "stink_gateway/tls_socket.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef ULL_HAS_MERCAT_WS
#include "ull/mercat_ws.hpp"
#endif

namespace stink::gateway {

/** True when STINK_GATEWAY_WS_UNIFIED=1 (default off until soak). */
bool ws_multiplexer_unified();

/** "mercat" (epoll + TCP_NODELAY) or "ull" (TlsSocket leftover). */
const char* ws_backend_name() noexcept;

/**
 * One private WSS session: TLS connect, RFC6455 read/write, ping, health probe.
 * Protocol parsing stays in venue callbacks (on_text).
 */
class WsSessionLoop {
public:
    struct Config {
        std::string url;
        std::chrono::milliseconds ping_interval{20000};
        double read_timeout_s{1.0};
        double health_check_interval_s{25.0};

        std::function<void(WsSessionLoop&)> on_connected;
        std::function<void(WsSessionLoop&)> before_read;
        std::function<void(const std::string& text)> on_text;
        std::function<void()> on_activity;
        std::function<bool()> is_healthy;
        std::function<void(const std::exception* err)> on_session_end;
        std::function<bool()> should_stop;
    };

    explicit WsSessionLoop(Config cfg);

    /** One poll/read/write/ping iteration. Returns false when session ended. */
    bool tick();

    /** Blocking session until should_stop or fatal disconnect. */
    void run_until_stopped();

#ifndef ULL_HAS_MERCAT_WS
    TlsSocket& socket() { return sock_; }
    void write_all(const std::uint8_t* data, std::size_t len);
    void write_all(const std::vector<std::uint8_t>& data);
#endif
    void write_text(const std::string& text);

    bool connected() const { return connected_; }
    void mark_disconnected();

private:
    bool connect_and_handshake();
    void process_rx();
    void maybe_ping();
    void maybe_health_check();
    void end_session(const std::exception* err);

    Config cfg_;
#ifdef ULL_HAS_MERCAT_WS
    std::unique_ptr<ull::MercatWsSession> sess_;
#else
    TlsSocket sock_;
    std::vector<std::uint8_t> rx_buf_;
#endif
    bool connected_{false};
    std::chrono::steady_clock::time_point last_ping_{};
    std::chrono::steady_clock::time_point last_health_{};
    double backoff_s_{1.0};
    std::chrono::steady_clock::time_point backoff_until_{};
    bool in_backoff_{false};
};

/**
 * Single I/O thread driving multiple WsSessionLoop instances (futures + spot).
 */
class WsMultiplexer {
public:
    static WsMultiplexer& instance();

    void ensure_started();
    void shutdown();

    /** Register a session; returns opaque handle for unregister. */
    void* add_session(std::unique_ptr<WsSessionLoop> loop);
    void remove_session(void* handle);

    std::size_t session_count() const;

private:
    WsMultiplexer() = default;
    ~WsMultiplexer();
    WsMultiplexer(const WsMultiplexer&) = delete;
    WsMultiplexer& operator=(const WsMultiplexer&) = delete;

    void thread_main();

    struct Entry {
        void* handle{nullptr};
        std::unique_ptr<WsSessionLoop> loop;
    };

    mutable std::mutex mu_;
    std::vector<Entry> sessions_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> shut_down_{false};
    std::thread thread_;
};

namespace ws_multiplexer_detail {

void parse_wss_url(const std::string& url, std::string& host, std::string& path, int& port);

}  // namespace ws_multiplexer_detail

}  // namespace stink::gateway
