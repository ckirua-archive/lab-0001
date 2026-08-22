#include "hip3_gateway/core.hpp"
#include "hip3_gateway/env.hpp"
#include "hip3_gateway/handlers.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

// Hardhat #0 — offline dry-run only; never used for LIVE submits in this test.
constexpr const char* kTestKey =
    "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  using namespace hip3::gateway;
  ull::set_core_config(make_core_config());

  // Force dry-run; never enable LIVE in unit tests.
  ::setenv("HL_LIVE_ORDERS", "0", 1);
  ::setenv("HL_AGENT_KEY", kTestKey, 1);
  ::unsetenv("HL_GATEWAY_HTTP_BACKEND");

  require(!live_orders_enabled(), "HL_LIVE_ORDERS must be false");

  GatewayHandlers handlers;
  const auto health = handlers.dispatch("health", nlohmann::json::object());
  require(health.at("ok").get<bool>(), "health.ok");
  require(health.at("live_orders").get<bool>() == false, "health.live_orders");
  require(health.at("authed").get<bool>(), "health.authed");
  require(health.contains("wallet") && health["wallet"].is_string(), "health.wallet");
  require(health.contains("http_backend"), "health.http_backend");

  nlohmann::json place_params = {
      {"asset", 0},
      {"is_buy", true},
      {"limit_px", 100.5},
      {"sz", 0.01},
      {"reduce_only", false},
      {"tif", "Gtc"},
      {"nonce", 1700000000000ULL},
  };
  const auto place = handlers.dispatch("place", place_params);
  require(place.at("dry_run").get<bool>(), "place.dry_run");
  require(place.at("posted").get<bool>() == false, "place.posted");
  require(place.at("live_orders").get<bool>() == false, "place.live_orders");
  require(place.contains("exchange_body"), "place.exchange_body");
  require(place.at("exchange_body").contains("signature"), "place.signature");
  require(place.at("exchange_body").contains("action"), "place.action");
  require(place.at("exchange_body").at("action").at("type").get<std::string>() == "order",
          "place.action.type");

  nlohmann::json cancel_params = {
      {"asset", 0},
      {"oid", 123456789},
      {"nonce", 1700000000001ULL},
  };
  const auto cancel = handlers.dispatch("cancel", cancel_params);
  require(cancel.at("dry_run").get<bool>(), "cancel.dry_run");
  require(cancel.at("posted").get<bool>() == false, "cancel.posted");
  require(cancel.at("exchange_body").at("action").at("type").get<std::string>() == "cancel",
          "cancel.action.type");

  // Confirm LIVE still off after handlers ran.
  require(!live_orders_enabled(), "HL_LIVE_ORDERS still 0");

  std::cout << "test_hl_http_dry: ok\n";
  return 0;
}
