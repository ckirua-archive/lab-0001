#pragma once

#include "okx_gateway/core.hpp"
#include "okx_gateway/okx_rest.hpp"
#include "okx_gateway/okx_ws_private.hpp"
#include "okx_gateway/okx_ws_public.hpp"

#include <chrono>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>

namespace okx::gateway {

/**
 * Unix JSON-RPC handlers.
 * health / place / amend / cancel (dry when OKX_LIVE_ORDERS=0);
 * instruments / time via REST.
 */
class GatewayHandlers : public ull::RpcHandlers {
 public:
  GatewayHandlers() = default;

  void set_ws_public(std::shared_ptr<OkxWsPublic> ws) { ws_public_ = std::move(ws); }
  void set_ws_private(std::shared_ptr<OkxWsPrivate> ws) { ws_private_ = std::move(ws); }
  void set_rest(std::shared_ptr<OkxRest> rest) { rest_ = std::move(rest); }

  void start_background() override;
  void shutdown() override;

  nlohmann::json dispatch(const std::string& method, const nlohmann::json& params) override;

 private:
  nlohmann::json handle_ping(const nlohmann::json& params);
  nlohmann::json handle_health(const nlohmann::json& params);
  nlohmann::json handle_instruments(const nlohmann::json& params);
  nlohmann::json handle_time(const nlohmann::json& params);
  nlohmann::json handle_bbo(const nlohmann::json& params);
  nlohmann::json handle_book(const nlohmann::json& params);
  nlohmann::json handle_place(const nlohmann::json& params);
  nlohmann::json handle_cancel(const nlohmann::json& params);
  nlohmann::json handle_amend(const nlohmann::json& params);

  std::shared_ptr<OkxWsPublic> ws_public_;
  std::shared_ptr<OkxWsPrivate> ws_private_;
  std::shared_ptr<OkxRest> rest_;
  std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
};

}  // namespace okx::gateway
