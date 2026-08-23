#pragma once

#include "deribit_gateway/core.hpp"
#include "deribit_gateway/market_cache.hpp"
#include "deribit_gateway/rate_limiter.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace deribit::gateway {

class HotRequoter;

inline constexpr const char* kWsTestnet = "wss://test.deribit.com/ws/api/v2";
inline constexpr const char* kWsProd = "wss://www.deribit.com/ws/api/v2";

struct DeribitWsConfig {
  std::string ws_url;
  std::string client_id;
  std::string client_secret;
  std::string currency{"BTC"};
  std::string book_interval{"100ms"};
  std::string ticker_interval{"100ms"};
  /** trades.{instrument}.{interval}; "raw" needs auth. Empty => auto. */
  std::string trades_interval;
  bool subscribe_trades{true};
  bool enable_cancel_on_disconnect{true};
};

DeribitWsConfig config_from_env();

/**
 * Deribit JSON-RPC over WSS. Owns reconnect loop on a background thread.
 * Venue wire format is Deribit-specific (not a Kraken gateway fork).
 */
class DeribitWsClient {
 public:
  explicit DeribitWsClient(DeribitWsConfig cfg);
  ~DeribitWsClient();

  DeribitWsClient(const DeribitWsClient&) = delete;
  DeribitWsClient& operator=(const DeribitWsClient&) = delete;

  void start();
  void begin_shutdown();
  void stop();
  bool wait_ready(double timeout_s = 30.0);

  bool connected() const { return ready_.load(std::memory_order_acquire); }
  bool is_ready() const { return connected(); }
  bool authed() const { return cache_.authed(); }
  const std::string& url() const { return cfg_.ws_url; }
  std::optional<std::string> last_error() const;

  MarketCache& cache() { return cache_; }
  const MarketCache& cache() const { return cache_; }

  VenueRateLimiter& limiter() { return limiter_; }
  const VenueRateLimiter& limiter() const { return limiter_; }

  /** Sync JSON-RPC against the live WS (blocks until response or timeout). */
  nlohmann::json request(const std::string& method, const nlohmann::json& params = {},
                         double timeout_s = 15.0);

  nlohmann::json buy(const nlohmann::json& params);
  nlohmann::json sell(const nlohmann::json& params);
  nlohmann::json edit(const nlohmann::json& params);
  nlohmann::json cancel(const nlohmann::json& params);
  nlohmann::json cancel_all(const nlohmann::json& params = {});

  /** Non-owning; set by GatewayHandlers when Wave-3 hot requote is on. */
  void set_hot_requoter(HotRequoter* hr) { hot_ = hr; }

 private:
  void thread_main();
  void run_session();
  void on_connected();
  void handle_text(const std::string& text);
  void handle_subscription(const nlohmann::json& msg);
  void send_raw(const std::string& text);
  void send_ping_if_due();
  void drain_incoming();
  nlohmann::json wait_pending(int id, std::future<nlohmann::json>& fut, double timeout_s,
                              const char* what);
  void refresh_token_if_due();
  void apply_auth_tokens(const AuthTokens& tokens, const char* via);
  void handle_heartbeat(const nlohmann::json& msg);
  int next_id();
  void resolve_host_path(std::string& host, std::string& path, int& port) const;
  std::string resolve_trades_interval() const;

  DeribitWsConfig cfg_;
  MarketCache cache_;
  VenueRateLimiter limiter_;

  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> shutting_down_{false};
  std::atomic<bool> ready_{false};
  mutable std::mutex err_mu_;
  std::optional<std::string> last_error_;

  std::mutex send_mu_;
  /** WS-thread `ull::MercatWsSession*`. */
  void* ws_io_{nullptr};

  std::mutex pending_mu_;
  std::unordered_map<int, std::promise<nlohmann::json>> pending_;
  std::atomic<int> req_id_{0};

  std::mutex ready_mu_;
  std::condition_variable ready_cv_;

  std::string access_token_;
  std::string refresh_token_;
  double token_expires_at_{0};
  int refresh_req_id_{0};
  bool refresh_in_flight_{false};
  std::vector<std::uint8_t> rx_buf_;
  double last_ping_mono_{0};

  HotRequoter* hot_{nullptr};
};

}  // namespace deribit::gateway
