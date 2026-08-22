
#include "binance_md/core.hpp"
#include "binance_md/force_order_shm.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  using namespace binance::md;
  ull::set_core_config(make_core_config());

  ForceOrderRingConfig cfg;
  cfg.name = "binance_force_order_test";
  cfg.slot_count = 64;
  cfg.slot_size = 128;
  ull::SpscRing::unlink(cfg.name);

  ForceOrderPublisher pub(cfg);
  assert(pub.start());
  ForceOrderConsumer cons(cfg);
  assert(cons.attach());

  ForceOrderEvent ev;
  ev.ts_ns = 1'700'000'000'400'000'000ULL;
  ev.recv_ns = 1'700'000'000'500'000'000ULL;
  ev.symbol = "BTCUSDT";
  ev.side = ForceSide::Sell;
  ev.source = ForceSource::Um;
  ev.qty = 0.014;
  ev.price = 9910.0;
  ev.notional = 9910.0 * 0.014;
  assert(pub.try_publish(ev));

  assert(cons.wait(100));
  auto got = cons.try_consume();
  assert(got);
  assert(got->symbol == "BTCUSDT");
  assert(got->side == ForceSide::Sell);
  assert(std::fabs(got->price - 9910.0) < 1e-9);
  assert(std::fabs(got->qty - 0.014) < 1e-9);
  assert(got->seq == 1);

  pub.stop();
  ull::SpscRing::unlink(cfg.name);
  std::cout << "test_force_order_shm_roundtrip ok\n";
  return 0;
}
