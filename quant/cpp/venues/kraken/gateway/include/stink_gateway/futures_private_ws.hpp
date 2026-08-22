#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace stink::gateway {

using RestFillsFn = std::function<nlohmann::json(const std::string& last_fill_time)>;

bool futures_private_ws_enabled();

std::string sign_futures_ws_challenge(const std::string& api_secret_b64, const std::string& challenge);

/** Coerce JSON string-or-null (Kraken / Python None) to std::string. */
std::string json_string_or_empty(const nlohmann::json& v);
/** Missing / null / non-string field → empty. */
std::string json_field_string(const nlohmann::json& obj, const char* key);
/** First non-empty json_field_string among keys. */
std::string json_first_string(const nlohmann::json& obj, std::initializer_list<const char*> keys);

nlohmann::json rest_fill_to_ws_row(const nlohmann::json& row);
nlohmann::json normalize_futures_order(const nlohmann::json& row);
nlohmann::json normalize_futures_position(const nlohmann::json& row);
nlohmann::json normalize_futures_fill(const nlohmann::json& row, int seq);
nlohmann::json normalize_account_log(const nlohmann::json& row, int seq);

class FuturesPrivateWs {
public:
    static constexpr const char* kDefaultUrl = "wss://futures.kraken.com/ws/v1";

    FuturesPrivateWs(std::optional<std::string> api_key = std::nullopt,
                     std::optional<std::string> api_secret = std::nullopt,
                     std::string url = kDefaultUrl,
                     std::vector<std::string> feeds = {"fills", "open_orders", "open_positions",
                                                       "account_log"},
                     double stale_after_s = 90.0,
                     int fill_ring = 2000,
                     int acct_log_ring = 2000,
                     RestFillsFn rest_fills_fn = {});

    ~FuturesPrivateWs();

    void start();
    void stop(double timeout_s = 3.0);

    bool connected() const;
    bool is_healthy(std::optional<double> max_age_s = std::nullopt) const;
    double last_msg_age_s() const;

    nlohmann::json open_orders() const;
    nlohmann::json open_positions() const;
    nlohmann::json fills_since(std::optional<int> cursor = std::nullopt) const;
    nlohmann::json account_log_since(std::optional<int> cursor = std::nullopt) const;
    nlohmann::json status() const;

    void set_rest_fills_fn(RestFillsFn fn);
    int backfill_rest_fills(const nlohmann::json& rows = nlohmann::json());
    /** Drop a ghost/cancelled order from the WS cache (by orderId and/or cliOrdId). */
    int forget_order(const std::string& order_id, const std::string& cli_ord_id = "");
    /** Replace WS open-orders map from a REST openOrders array. */
    int replace_orders_from_rest(const nlohmann::json& rows);

private:
    std::unique_ptr<class WsSessionLoop> build_session_loop();
    void maybe_send_subscriptions();
    void thread_main();
    void run_session();
    void handle_message(const nlohmann::json& msg);
    bool ingest_fill(const nlohmann::json& row);
    bool ingest_account_log(const nlohmann::json& row);
    void reconcile_rest_fills();

    std::string api_key_;
    std::string api_secret_;
    std::string url_;
    std::vector<std::string> feeds_;
    double stale_after_s_;
    int fill_ring_;
    int acct_log_ring_;
    RestFillsFn rest_fills_fn_;

    mutable std::mutex mutex_;
    std::map<std::string, nlohmann::json> orders_;
    std::map<std::string, nlohmann::json> positions_;
    std::deque<nlohmann::json> fills_;
    std::deque<nlohmann::json> account_log_;
    int fill_seq_{0};
    int acct_log_seq_{0};
    std::set<std::string> seen_fill_ids_;
    std::set<std::string> seen_acct_log_keys_;
    bool connected_{false};
    bool authenticated_{false};
    std::set<std::string> subscribed_;
    std::string challenge_;
    std::string signed_challenge_;
    double last_msg_ts_{0.0};
    std::string last_error_;
    int connect_count_{0};
    bool orders_snapshot_ok_{false};
    bool positions_snapshot_ok_{false};
    double last_rest_reconcile_ts_{0.0};
    int last_rest_reconcile_n_{0};
    int rest_reconcile_count_{0};
    std::string tls_io_backend_{"poll"};

    class WsSessionLoop* active_loop_{nullptr};
    bool ws_subscriptions_sent_{false};
    double challenge_start_ts_{0.0};
    void* mux_handle_{nullptr};

    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace stink::gateway
