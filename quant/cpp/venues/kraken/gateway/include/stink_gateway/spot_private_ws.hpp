#pragma once

#include "stink_gateway/spot_ws_trading.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace stink::gateway {

using WsTokenFn = std::function<std::string()>;

bool spot_private_ws_enabled();

/** Normalize v2 execution trade row for fills_since drain. */
nlohmann::json normalize_spot_fill(const nlohmann::json& exec, int seq);

/** Build open-order REST-ish row keyed by order_id from execution snapshot/update. */
nlohmann::json spot_exec_to_open_order(const nlohmann::json& exec);

class SpotPrivateWs {
public:
    static constexpr const char* kDefaultUrl = "wss://ws-auth.kraken.com/v2";

    SpotPrivateWs(WsTokenFn token_fn,
                  std::string url = kDefaultUrl,
                  double stale_after_s = 90.0,
                  int fill_ring = 2000,
                  bool enabled = spot_private_ws_enabled(),
                  bool trading_enabled = spot_ws_trading_enabled());

    ~SpotPrivateWs();

    void start();
    void stop(double timeout_s = 3.0);

    bool connected() const;
    bool is_healthy(std::optional<double> max_age_s = std::nullopt) const;
    double last_msg_age_s() const;

    /** Trading kill-switch on and private WS healthy with a live session token. */
    bool trading_ready() const;
    bool trading_enabled() const { return trading_enabled_; }

    nlohmann::json balance() const;
    nlohmann::json open_orders() const;
    nlohmann::json fills_since(std::optional<int> cursor = std::nullopt) const;
    nlohmann::json status() const;

    /**
     * WS v2 trading (requires ``trading_ready()``).
     * REST-shaped params in / REST-compatible results out (``txid`` etc.).
     */
    nlohmann::json add_order(const nlohmann::json& rest_like, double timeout_s = 15.0);
    nlohmann::json cancel_order(const std::string& txid = "",
                                const std::string& cl_ord_id = "",
                                double timeout_s = 15.0);
    nlohmann::json cancel_all(double timeout_s = 15.0);
    nlohmann::json cancel_after(int timeout_s, double wait_s = 15.0);

    void set_token_fn(WsTokenFn fn);
    void set_enabled(bool on) { enabled_ = on; }
    void set_trading_enabled(bool on) { trading_enabled_ = on; }

private:
    struct PendingTrade {
        std::mutex mu;
        std::condition_variable cv;
        bool done{false};
        nlohmann::json response;
        std::string error;
    };

    std::unique_ptr<class WsSessionLoop> build_session_loop();
    void thread_main();
    void run_session();
    void handle_message(const nlohmann::json& msg);
    bool ingest_fill_unlocked(const nlohmann::json& exec);
    void update_open_order_unlocked(const nlohmann::json& exec);
    void remove_open_order_unlocked(const std::string& order_id);

    nlohmann::json trading_request(const std::string& method,
                                   nlohmann::json params,
                                   double timeout_s);
    void fail_pending(const std::string& err);
    void drain_outbound(class WsSessionLoop& loop);

    WsTokenFn token_fn_;
    std::string url_;
    double stale_after_s_;
    int fill_ring_;
    bool enabled_;
    bool trading_enabled_;

    mutable std::mutex mutex_;
    std::map<std::string, double> balances_;
    std::map<std::string, nlohmann::json> open_orders_;
    std::deque<nlohmann::json> fills_;
    int fill_seq_{0};
    std::set<std::string> seen_exec_ids_;
    bool connected_{false};
    std::set<std::string> subscribed_;
    bool balances_snapshot_ok_{false};
    bool executions_snapshot_ok_{false};
    double last_msg_ts_{0.0};
    std::string last_error_;
    int connect_count_{0};
    std::string session_token_;

    std::mutex trade_mu_;
    std::deque<std::string> outbound_;
    std::unordered_map<std::int64_t, std::shared_ptr<PendingTrade>> pending_;
    std::atomic<std::int64_t> next_req_id_{1};
    int trading_ok_{0};
    int trading_fail_{0};
    int trading_timeout_{0};
    std::string tls_io_backend_{"poll"};

    void* mux_handle_{nullptr};

    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace stink::gateway
