#pragma once

#include "hip3/hl_sign.hpp"
#include "hip3_gateway/core.hpp"
#include "hip3_gateway/hl_http.hpp"
#include "hip3_gateway/hl_ws.hpp"

#include <chrono>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace hip3::gateway {

/**
 * Unix JSON-RPC handlers.
 *
 * health / info / place / cancel (dry when HL_LIVE_ORDERS=0);
 * bbo / book / instruments from WS market cache.
 */
class GatewayHandlers : public ull::RpcHandlers {
 public:
  explicit GatewayHandlers(std::shared_ptr<HlHttp> http = nullptr);

  void set_http(std::shared_ptr<HlHttp> http) { http_ = std::move(http); }
  void set_ws(std::shared_ptr<HlWsClient> ws) { ws_ = std::move(ws); }
  void set_signer(std::shared_ptr<HlSigner> signer) { signer_ = std::move(signer); }

  void start_background() override;
  void shutdown() override;

  nlohmann::json dispatch(const std::string& method, const nlohmann::json& params) override;

 private:
  nlohmann::json handle_ping(const nlohmann::json& params);
  nlohmann::json handle_health(const nlohmann::json& params);
  nlohmann::json handle_info(const nlohmann::json& params);
  nlohmann::json handle_instruments(const nlohmann::json& params);
  nlohmann::json handle_bbo(const nlohmann::json& params);
  nlohmann::json handle_book(const nlohmann::json& params);
  nlohmann::json handle_place(const nlohmann::json& params);
  nlohmann::json handle_cancel(const nlohmann::json& params);

  /** Build signed `/exchange` body; dry-run unless HL_LIVE_ORDERS=1. */
  nlohmann::json submit_or_dry(const std::string& method, const ActionWire& action,
                               const nlohmann::json& params);

  std::shared_ptr<HlHttp> http_;
  std::shared_ptr<HlWsClient> ws_;
  std::shared_ptr<HlSigner> signer_;
  std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
};

}  // namespace hip3::gateway
