#pragma once

#include "okx_gateway/core.hpp"
#include "okx_gateway/okx_auth.hpp"

#include <atomic>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace okx::gateway {

inline constexpr const char* kOkxWsPrivateProd = "wss://ws.okx.com:8443/ws/v5/private";
inline constexpr const char* kOkxWsPrivateDemo = "wss://wspap.okx.com:8443/ws/v5/private";

struct OkxWsPrivateConfig {
  std::string url{kOkxWsPrivateProd};
  /** When false, start() does not open a socket (offline / dry-only). */
  bool connect{true};
};

OkxWsPrivateConfig okx_ws_private_config_from_env();

/**
 * Private WSS: login via okx_auth + place/amend/cancel ops.
 * OKX_LIVE_ORDERS=0 → build/sign wire msgs but never post (dry-run).
 */
class OkxWsPrivate {
 public:
  explicit OkxWsPrivate(OkxWsPrivateConfig cfg = {});
  ~OkxWsPrivate();

  OkxWsPrivate(const OkxWsPrivate&) = delete;
  OkxWsPrivate& operator=(const OkxWsPrivate&) = delete;

  void set_auth(std::shared_ptr<OkxAuth> auth) { auth_ = std::move(auth); }
  std::shared_ptr<OkxAuth> auth() const { return auth_; }

  void start();
  void stop();
  bool wait_logged_in(double timeout_s = 30.0);

  bool connected() const { return connected_.load(std::memory_order_acquire); }
  bool logged_in() const { return logged_in_.load(std::memory_order_acquire); }
  std::optional<std::string> last_error() const;
  const std::string& url() const { return cfg_.url; }

  /** Build WS op payloads; dry unless LIVE=1 and logged in. */
  nlohmann::json place_dry(const nlohmann::json& params);
  nlohmann::json cancel_dry(const nlohmann::json& params);
  nlohmann::json amend_dry(const nlohmann::json& params);

  /** Explicit aliases used by handlers. */
  nlohmann::json place(const nlohmann::json& params) { return place_dry(params); }
  nlohmann::json cancel(const nlohmann::json& params) { return cancel_dry(params); }
  nlohmann::json amend(const nlohmann::json& params) { return amend_dry(params); }

 private:
  void thread_main();
  void run_session();
  void on_connected();
  void handle_text(const std::string& text);
  void send_raw(const std::string& text);
  void send_ping_if_due();
  void resolve_host_path(std::string& host, std::string& path, int& port) const;
  std::string next_req_id();
  nlohmann::json build_place_op(const nlohmann::json& params, std::string id);
  nlohmann::json build_cancel_op(const nlohmann::json& params, std::string id);
  nlohmann::json build_amend_op(const nlohmann::json& params, std::string id);
  nlohmann::json submit_or_dry(const std::string& method, nlohmann::json wire,
                               const nlohmann::json& params);
  void try_load_auth();

  OkxWsPrivateConfig cfg_;
  std::shared_ptr<OkxAuth> auth_;

  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> logged_in_{false};
  mutable std::mutex err_mu_;
  std::optional<std::string> last_error_;

  std::mutex send_mu_;
  /** WS-thread `ull::MercatWsSession*`. */
  void* ws_io_{nullptr};

  std::mutex ready_mu_;
  std::condition_variable ready_cv_;

  std::mutex pending_mu_;
  std::unordered_map<std::string, std::promise<nlohmann::json>> pending_;
  std::atomic<std::uint64_t> req_seq_{1};

  std::vector<std::uint8_t> rx_buf_;
  double last_ping_mono_{0};
};

}  // namespace okx::gateway
