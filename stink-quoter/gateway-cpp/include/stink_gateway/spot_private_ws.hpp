#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <thread>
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
                  bool enabled = spot_private_ws_enabled());

    ~SpotPrivateWs();

    void start();
    void stop(double timeout_s = 3.0);

    bool connected() const;
    bool is_healthy(std::optional<double> max_age_s = std::nullopt) const;
    double last_msg_age_s() const;

    nlohmann::json balance() const;
    nlohmann::json open_orders() const;
    nlohmann::json fills_since(std::optional<int> cursor = std::nullopt) const;
    nlohmann::json status() const;

    void set_token_fn(WsTokenFn fn);
    void set_enabled(bool on) { enabled_ = on; }

private:
    void thread_main();
    void run_session();
    void handle_message(const nlohmann::json& msg);
    bool ingest_fill_unlocked(const nlohmann::json& exec);
    void update_open_order_unlocked(const nlohmann::json& exec);
    void remove_open_order_unlocked(const std::string& order_id);

    WsTokenFn token_fn_;
    std::string url_;
    double stale_after_s_;
    int fill_ring_;
    bool enabled_;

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

    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace stink::gateway
