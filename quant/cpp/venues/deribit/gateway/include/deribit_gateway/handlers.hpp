#pragma once

#include "deribit_gateway/core.hpp"
#include "deribit_gateway/deribit_ws.hpp"
#include "deribit_gateway/hot_requote.hpp"

#include <chrono>
#include <memory>
#include <nlohmann/json.hpp>

namespace deribit::gateway {

class GatewayHandlers : public ull::RpcHandlers {
 public:
  explicit GatewayHandlers(std::shared_ptr<DeribitWsClient> ws = nullptr);

  void start_background() override;
  void shutdown() override;

  nlohmann::json dispatch(const std::string& method, const nlohmann::json& params) override;

 private:
  nlohmann::json handle_health(const nlohmann::json& params);
  nlohmann::json handle_metrics(const nlohmann::json& params);
  nlohmann::json handle_instruments(const nlohmann::json& params);
  nlohmann::json handle_bbo(const nlohmann::json& params);
  nlohmann::json handle_book(const nlohmann::json& params);
  nlohmann::json handle_positions(const nlohmann::json& params);
  nlohmann::json handle_account_summary(const nlohmann::json& params);
  nlohmann::json handle_open_orders(const nlohmann::json& params);
  nlohmann::json handle_trades(const nlohmann::json& params);
  nlohmann::json handle_liquidations(const nlohmann::json& params);
  nlohmann::json order_mut(const std::string& method, const nlohmann::json& params);

  std::shared_ptr<DeribitWsClient> ws_;
  std::unique_ptr<HotRequoter> hot_;
  std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
};

}  // namespace deribit::gateway
