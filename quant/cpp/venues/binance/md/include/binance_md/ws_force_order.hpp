#pragma once
#include "binance_md/force_order.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace binance::md {

struct ForceOrderWsConfig {
  std::string host{kUmForceOrderHost};
  std::string path{kUmForceOrderPath};
  int port{443};
  ForceSource source{ForceSource::Um};
  std::uint64_t log_every{50};
  /** Empty = all symbols. Default from env is BTCUSDT,ETHUSDT. */
  std::unordered_set<std::string> symbols{default_force_order_symbols()};
};

ForceOrderWsConfig force_order_ws_config_from_env();

class ForceOrderWsClient {
 public:
  explicit ForceOrderWsClient(ForceOrderWsConfig cfg);
  ~ForceOrderWsClient();
  ForceOrderWsClient(const ForceOrderWsClient&) = delete;
  ForceOrderWsClient& operator=(const ForceOrderWsClient&) = delete;
  void start();
  void stop();
  bool wait_ready(double timeout_s = 30.0);
  bool connected() const { return ready_.load(std::memory_order_acquire); }
  std::optional<std::string> last_error() const;
  std::uint64_t published() const { return published_.load(std::memory_order_relaxed); }
  std::uint64_t parsed() const { return parsed_.load(std::memory_order_relaxed); }

 private:
  void thread_main();
  void run_session();
  void handle_text(const std::string& text);
  void send_ping_if_due();

  ForceOrderWsConfig cfg_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> ready_{false};
  mutable std::mutex err_mu_;
  std::optional<std::string> last_error_;
  std::mutex send_mu_;
  /** WS-thread `ull::MercatWsSession*`. */
  void* ws_io_{nullptr};
  std::mutex ready_mu_;
  std::condition_variable ready_cv_;
  std::vector<std::uint8_t> rx_buf_;
  double last_ping_mono_{0};
  std::atomic<std::uint64_t> published_{0};
  std::atomic<std::uint64_t> parsed_{0};
};

}  // namespace binance::md
