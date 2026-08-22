#pragma once

/**
 * Wave 3 — in-gateway hot requote thread.
 *
 * MD book/ticker → wake → read BBO from MarketCache → apply HotControl params →
 * edit/place (gated). Default is dry (log + TSC metrics only). LIVE OE requires
 * DERIBIT_GATEWAY_HOT_REQUOTE_LIVE=1 AND DERIBIT_MM_LIVE_ORDERS=1.
 */

#include "deribit_gateway/deribit_ws.hpp"
#include "deribit_gateway/hot_control.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace deribit::gateway {

class HotRequoter {
 public:
  explicit HotRequoter(std::shared_ptr<DeribitWsClient> ws);
  ~HotRequoter();

  HotRequoter(const HotRequoter&) = delete;
  HotRequoter& operator=(const HotRequoter&) = delete;

  void start();
  void stop();

  /** Called from WS subscription path on book/ticker (non-blocking). */
  void wake(std::string_view instrument_hint, std::uint64_t wake_ns = 0);

  nlohmann::json status_json() const;

  static bool enabled_from_env();
  static bool live_from_env();

 private:
  void thread_main();
  void process_wake(const std::string& hint, std::uint64_t wake_ns);
  void requote_instrument(const HotInstrumentParams& ip, const HotControlSnapshot& ctrl,
                          std::uint64_t wake_ns);
  double round_to_tick(double px, double tick) const;
  bool within_tick(double opx, double oamt, double px, double amt, double tick) const;

  void emit_oe(const std::string& method, const nlohmann::json& params, std::uint64_t wake_ns);

  std::shared_ptr<DeribitWsClient> ws_;
  HotControlReader ctrl_;

  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> running_{false};
  bool pending_{false};
  std::string pending_hint_;
  std::uint64_t pending_wake_ns_{0};

  bool live_oe_{false};

  mutable std::mutex stats_mu_;
  std::uint64_t wakes_{0};
  std::uint64_t cycles_{0};
  std::uint64_t dry_edits_{0};
  std::uint64_t dry_places_{0};
  std::uint64_t live_edits_{0};
  std::uint64_t live_places_{0};
  std::uint64_t skips_{0};
  std::uint64_t ctrl_seq_{0};
  std::unordered_map<std::string, std::uint64_t> last_quote_ns_;
};

}  // namespace deribit::gateway
