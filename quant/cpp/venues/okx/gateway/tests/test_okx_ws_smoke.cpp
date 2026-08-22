/**
 * Optional read-only prod WSS smoke (no orders).
 *
 * Enable with: OKX_WS_SMOKE=1 ctest -R test_okx_ws_smoke --output-on-failure
 * Defaults: OKX_INST_IDS=BTC-USDT-SWAP (override as needed).
 */

#include "okx_gateway/core.hpp"
#include "okx_gateway/env.hpp"
#include "okx_gateway/okx_ws.hpp"

#include <cstdlib>
#include <iostream>

using namespace okx::gateway;

int main() {
  ull::set_core_config(make_core_config());
  load_dotenv();
  if (!getenv_bool("OKX_WS_SMOKE", false)) {
    std::cout << "test_okx_ws_smoke skipped (set OKX_WS_SMOKE=1)\n";
    return 0;
  }

  auto cfg = okx_ws_config_from_env();
  if (cfg.inst_ids.empty()) {
    cfg.inst_ids = {"BTC-USDT-SWAP"};
  }

  OkxWsPublicClient client(std::move(cfg));
  client.start();
  if (!client.wait_ready(30.0)) {
    std::cerr << "WS not ready\n";
    return 1;
  }
  if (!client.wait_book(45.0)) {
    std::cerr << "no bbo/book update within timeout\n";
    return 1;
  }

  const auto& inst = client.inst_ids().front();
  auto bbo = client.cache().get_bbo(inst);
  if (!bbo) {
    std::cerr << "missing BBO for " << inst << "\n";
    return 1;
  }
  std::cout << "smoke ok inst=" << inst << " bid=" << bbo->bid.value_or(0)
            << " ask=" << bbo->ask.value_or(0)
            << " books=" << client.cache().book_update_count()
            << " trades=" << client.cache().trade_update_count()
            << " msgs=" << client.cache().message_count() << "\n";
  client.stop();
  return 0;
}
