/** Tiny notify publisher for wake→Python bench (DERIBIT_BENCH_SELF=1). */

#include "deribit_gateway/core.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

int main(int argc, char** argv) {
  using namespace deribit::gateway;
  ull::set_core_config(make_core_config());  // DBTG magic so the Python binder can attach
  const std::string name = argc > 1 ? argv[1] : "deribit_bench_notify";
  const int n = argc > 2 ? std::atoi(argv[2]) : 500;
  const double interval_s = argc > 3 ? std::atof(argv[3]) : 0.002;

  NotifyRingConfig cfg;
  cfg.name = name;
  NotifyPublisher pub(cfg);
  if (!pub.start()) {
    std::fprintf(stderr, "publisher start failed\n");
    return 1;
  }
  // Let consumer attach.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  for (int i = 0; i < n; ++i) {
    NotifyEvent ev;
    ev.kind = NotifyKind::Ticker;
    ev.hint = "bench";
    pub.try_publish(ev);
    std::this_thread::sleep_for(std::chrono::duration<double>(interval_s));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  pub.stop();
  return 0;
}
