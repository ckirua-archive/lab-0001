#pragma once

#include "hip3_gateway/core.hpp"
#include "hip3_gateway/market_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace hip3::gateway {

inline constexpr const char* kHlWsProd = "wss://api.hyperliquid.xyz/ws";
inline constexpr const char* kHlInfoProd = "https://api.hyperliquid.xyz/info";

struct HlWsConfig {
  std::string ws_url{kHlWsProd};
  std::string info_host{"api.hyperliquid.xyz"};
  std::string info_path{"/info"};
  int info_port{443};
  /** Empty = native/main HL perps (coin "HYPE"). Non-empty = HIP-3 dex (e.g. "xyz"). */
  std::string dex{"xyz"};
  /** Empty → fetch universe via POST /info meta(+dex). Override with HL_COINS. */
  std::vector<std::string> coins;
  bool l2_fast{true};
  bool subscribe_l2{true};
  bool subscribe_trades{true};
};

/** Build config from env (HL_WS_URL, HL_DEX, HL_COINS, HL_L2_FAST).
 *  HL_DEX=native|main|hl|-|none → empty dex (native books). Unset → "xyz". */
HlWsConfig hl_ws_config_from_env();

/**
 * POST /info body and return parsed JSON (read-only; no orders).
 * Uses TlsSocket — Agent H may later replace with http_iouring keep-alive.
 */
nlohmann::json post_info_json(const HlWsConfig& cfg, const nlohmann::json& body,
                              double timeout_s = 20.0);

/** Fetch HIP-3 coin list: `{"type":"meta","dex":"..."}` → `xyz:*` names. */
std::vector<std::string> fetch_dex_coins(const HlWsConfig& cfg, double timeout_s = 20.0);

/**
 * Hyperliquid public MD over WSS: l2Book(fast) + trades for configured coins.
 * Reconnect with exponential backoff. Read-only — never signs or posts /exchange.
 */
class HlWsClient {
 public:
  explicit HlWsClient(HlWsConfig cfg);
  ~HlWsClient();

  HlWsClient(const HlWsClient&) = delete;
  HlWsClient& operator=(const HlWsClient&) = delete;

  void start();
  void stop();
  bool wait_ready(double timeout_s = 30.0);
  /** Wait until at least one l2Book update lands in cache (prod smoke). */
  bool wait_book(double timeout_s = 30.0);

  bool connected() const { return ready_.load(std::memory_order_acquire); }
  const std::string& url() const { return cfg_.ws_url; }
  /** Empty string when subscribed to native/main HL books. */
  const std::string& dex() const { return cfg_.dex; }
  const std::vector<std::string>& coins() const { return cfg_.coins; }
  std::optional<std::string> last_error() const;

  MarketCache& cache() { return cache_; }
  const MarketCache& cache() const { return cache_; }

 private:
  void thread_main();
  void run_session();
  void resolve_coins();
  void on_connected();
  void handle_text(const std::string& text);
  void send_raw(const std::string& text);
  void send_ping_if_due();
  void resolve_host_path(std::string& host, std::string& path, int& port) const;

  HlWsConfig cfg_;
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

}  // namespace hip3::gateway
