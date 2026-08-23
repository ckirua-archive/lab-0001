#pragma once

#include "okx_gateway/core.hpp"
#include "okx_gateway/market_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace okx::gateway {

inline constexpr const char* kOkxWsPublicProd = "wss://ws.okx.com:8443/ws/v5/public";
inline constexpr const char* kOkxWsPublicDemo = "wss://wspap.okx.com:8443/ws/v5/public";

struct OkxWsConfig {
  std::string ws_url{kOkxWsPublicProd};
  /** Instruments from OKX_INST_IDS (CSV). Default BTC-USDT-SWAP when empty. */
  std::vector<std::string> inst_ids;
  /** Top-of-book tick channel (public JSON). Default bbo-tbt. */
  std::string bbo_channel{"bbo-tbt"};
  /**
   * Optional depth channel: books5 (public snapshots), books (public deltas),
   * or books-l2-tbt (VIP + login — usually leave empty for Wave-1 public MD).
   */
  std::string book_channel;
  bool subscribe_bbo{true};
  bool subscribe_trades{true};
  bool subscribe_book{false};
};

/** Build config from env (OKX_WS_URL, OKX_INST_IDS, OKX_MD_BBO_CHANNEL, OKX_MD_BOOK_CHANNEL). */
OkxWsConfig okx_ws_config_from_env();

/**
 * OKX public MD over WSS: bbo-tbt (and/or books*) + trades for OKX_INST_IDS.
 * Reconnect with exponential backoff. Read-only — never signs or places orders.
 */
class OkxWsPublicClient {
 public:
  explicit OkxWsPublicClient(OkxWsConfig cfg);
  ~OkxWsPublicClient();

  OkxWsPublicClient(const OkxWsPublicClient&) = delete;
  OkxWsPublicClient& operator=(const OkxWsPublicClient&) = delete;

  void start();
  void stop();
  bool wait_ready(double timeout_s = 30.0);
  /** Wait until at least one book/BBO update lands in cache (prod smoke). */
  bool wait_book(double timeout_s = 30.0);

  bool connected() const { return ready_.load(std::memory_order_acquire); }
  const std::string& url() const { return cfg_.ws_url; }
  const std::vector<std::string>& inst_ids() const { return cfg_.inst_ids; }
  std::optional<std::string> last_error() const;

  MarketCache& cache() { return cache_; }
  const MarketCache& cache() const { return cache_; }

 private:
  void thread_main();
  void run_session();
  void resolve_instruments();
  void on_connected();
  void handle_text(const std::string& text);
  void send_raw(const std::string& text);
  void send_ping_if_due();
  void resolve_host_path(std::string& host, std::string& path, int& port) const;

  OkxWsConfig cfg_;
  MarketCache cache_;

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
};

}  // namespace okx::gateway
