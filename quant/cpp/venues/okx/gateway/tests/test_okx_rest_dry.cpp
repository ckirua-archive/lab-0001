#include "okx_gateway/core.hpp"
#include "okx_gateway/env.hpp"
#include "okx_gateway/handlers.hpp"
#include "okx_gateway/okx_auth.hpp"
#include "okx_gateway/okx_rest.hpp"
#include "okx_gateway/okx_ws_private.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  using namespace okx::gateway;

  ull::set_core_config(make_core_config());

  // Force dry-run; never enable LIVE in unit tests. No private socket.
  ::setenv("OKX_LIVE_ORDERS", "0", 1);
  ::setenv("OKX_WS_PRIVATE_CONNECT", "0", 1);
  ::unsetenv("OKX_GATEWAY_HTTP_BACKEND");

  // Synthetic credentials for offline dry signing — never used for LIVE.
  ::setenv("OKX_API_KEY", "test-api-key", 1);
  ::setenv("OKX_API_SECRET", "test-api-secret", 1);
  ::setenv("OKX_API_PASSPHRASE", "test-passphrase", 1);

  require(!live_orders_enabled(), "OKX_LIVE_ORDERS must be false");

  auto rest = std::make_shared<OkxRest>();
  auto ws_priv = std::make_shared<OkxWsPrivate>(okx_ws_private_config_from_env());
  ws_priv->set_auth(std::make_shared<OkxAuth>(OkxAuth::from_env()));

  GatewayHandlers handlers;
  handlers.set_rest(rest);
  handlers.set_ws_private(ws_priv);

  const auto health = handlers.dispatch("health", nlohmann::json::object());
  require(health.at("ok").get<bool>(), "health.ok");
  require(health.at("live_orders").get<bool>() == false, "health.live_orders");
  require(health.at("authed").get<bool>(), "health.authed");
  require(health.at("ws_logged_in").get<bool>() == false, "health.ws_logged_in offline");
  require(health.contains("http_backend"), "health.http_backend");
  require(HttpClient::backend_name() == "iouring" || HttpClient::backend_name() == "curl",
          "http backend name");

  // Offline dry place/amend/cancel — build WS ops, never post.
  nlohmann::json place_params = {
      {"instId", "BTC-USDT-SWAP"},
      {"side", "buy"},
      {"ordType", "limit"},
      {"px", "10000.5"},
      {"sz", "1"},
      {"tdMode", "cross"},
      {"clOrdId", "drytest001"},
  };
  const auto place = handlers.dispatch("place", place_params);
  require(place.at("dry_run").get<bool>(), "place.dry_run");
  require(place.at("posted").get<bool>() == false, "place.posted");
  require(place.at("live_orders").get<bool>() == false, "place.live_orders");
  require(place.contains("ws_op"), "place.ws_op");
  require(place.at("ws_op").at("op").get<std::string>() == "order", "place.op");
  require(place.at("ws_op").at("args").is_array() && !place.at("ws_op").at("args").empty(),
          "place.args");
  require(place.at("ws_op").at("args").at(0).at("instId").get<std::string>() == "BTC-USDT-SWAP",
          "place.instId");

  nlohmann::json amend_params = {
      {"instId", "BTC-USDT-SWAP"},
      {"ordId", "123456789"},
      {"newPx", "10001"},
      {"newSz", "2"},
  };
  const auto amend = handlers.dispatch("amend", amend_params);
  require(amend.at("dry_run").get<bool>(), "amend.dry_run");
  require(amend.at("ws_op").at("op").get<std::string>() == "amend-order", "amend.op");

  nlohmann::json cancel_params = {
      {"instId", "BTC-USDT-SWAP"},
      {"ordId", "123456789"},
  };
  const auto cancel = handlers.dispatch("cancel", cancel_params);
  require(cancel.at("dry_run").get<bool>(), "cancel.dry_run");
  require(cancel.at("ws_op").at("op").get<std::string>() == "cancel-order", "cancel.op");

  // Login message shape from okx_auth (consumed by private WS).
  const auto login = OkxAuth::from_env().ws_login_message("1700000000");
  require(login.at("op").get<std::string>() == "login", "login.op");
  require(login.at("args").is_array() && login.at("args").size() == 1, "login.args");
  require(login.at("args").at(0).contains("sign"), "login.sign");
  require(login.at("args").at(0).at("apiKey").get<std::string>() == "test-api-key", "login.key");

  require(!live_orders_enabled(), "OKX_LIVE_ORDERS still 0");

  // Optional live REST smoke (instruments/time) — off by default (no soak).
  if (std::getenv("OKX_REST_SMOKE") && std::string(std::getenv("OKX_REST_SMOKE")) == "1") {
    const auto t = rest->get_server_time();
    require(t.at("ok").get<bool>(), "rest time ok");
    require(t.at("body").contains("data"), "rest time data");
    const auto inst = rest->get_instruments("SWAP");
    require(inst.at("ok").get<bool>(), "rest instruments ok");
    std::cout << "test_okx_rest_dry: REST smoke ok\n";
  }

  std::cout << "test_okx_rest_dry: ok\n";
  return 0;
}
