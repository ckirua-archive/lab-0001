/**
 * Optional read-only prod WSS smoke (no orders).
 *
 * Enable with: HL_WS_SMOKE=1 ctest -R test_hl_ws_smoke --output-on-failure
 * Defaults: dex=xyz, single coin xyz:AAPL (override HL_COINS).
 */

#include "hip3_gateway/core.hpp"
#include "hip3_gateway/env.hpp"
#include "hip3_gateway/hl_ws.hpp"

#include <cstdlib>
#include <iostream>

using namespace hip3::gateway;

int main() {
  ull::set_core_config(make_core_config());
  load_dotenv();
  if (!getenv_bool("HL_WS_SMOKE", false)) {
    std::cout << "test_hl_ws_smoke skipped (set HL_WS_SMOKE=1)\n";
    return 0;
  }

  auto cfg = hl_ws_config_from_env();
  if (cfg.coins.empty()) {
    // Keep smoke bounded — full universe is for the long-running gateway.
    cfg.coins = {"xyz:AAPL"};
  }

  HlWsClient client(std::move(cfg));
  client.start();
  if (!client.wait_ready(30.0)) {
    std::cerr << "WS not ready\n";
    return 1;
  }
  if (!client.wait_book(45.0)) {
    std::cerr << "no l2Book update within timeout\n";
    return 1;
  }

  const auto& coin = client.coins().front();
  auto bbo = client.cache().get_bbo(coin);
  if (!bbo) {
    std::cerr << "missing BBO for " << coin << "\n";
    return 1;
  }
  std::cout << "smoke ok coin=" << coin << " bid=" << bbo->bid.value_or(0)
            << " ask=" << bbo->ask.value_or(0)
            << " books=" << client.cache().book_update_count()
            << " msgs=" << client.cache().message_count() << "\n";
  client.stop();
  return 0;
}
