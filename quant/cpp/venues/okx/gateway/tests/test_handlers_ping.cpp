#include "okx_gateway/env.hpp"
#include "okx_gateway/handlers.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, \
                    __LINE__);                                              \
      std::abort();                                                         \
    }                                                                       \
  } while (0)

int main() {
  using namespace okx::gateway;

  ull::set_core_config(make_core_config());

  // Offline: no credentials / no network. LIVE must stay off.
  ::setenv("OKX_LIVE_ORDERS", "0", /*overwrite=*/1);
  CHECK(!live_orders_enabled());

  GatewayHandlers h;
  auto pong = h.dispatch("ping", nlohmann::json::object());
  CHECK(pong.value("ok", false) == true);
  CHECK(pong.contains("ts"));

  auto health = h.dispatch("health", nlohmann::json::object());
  CHECK(health.value("ok", false) == true);
  CHECK(health.value("impl", "") == "cpp26");
  CHECK(health.value("live_orders", true) == false);
  CHECK(health.value("venue", "") == "okx");
  CHECK(health.contains("io_backend"));

  bool threw = false;
  try {
    h.dispatch("no.such.method", {});
  } catch (const RpcError& e) {
    threw = (e.code() == -32601);
  }
  CHECK(threw);

  std::cout << "test_handlers_ping ok\n";
  return 0;
}
