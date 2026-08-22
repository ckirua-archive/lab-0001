#include "binance_md/core.hpp"
#include "binance_md/force_order_shm.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
  using namespace binance::md;
  ull::set_core_config(make_core_config());
  load_dotenv();
  int max_n = 0;
  int timeout_ms = 90000;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--max" && i + 1 < argc) max_n = std::atoi(argv[++i]);
    else if (a == "--timeout-ms" && i + 1 < argc) timeout_ms = std::atoi(argv[++i]);
  }
  ForceOrderConsumer c(force_order_ring_config_from_env());
  if (!c.attach()) {
    std::fprintf(stderr, "attach failed\n");
    return 1;
  }
  std::fprintf(stderr, "listening timeout_ms=%d\n", timeout_ms);
  int seen = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!c.wait(500)) continue;
    for (const auto& e : c.drain(64)) {
      ++seen;
      std::printf("%llu %s %s qty=%.8g px=%.8g notional=%.8g\n",
                  static_cast<unsigned long long>(e.ts_ns), e.symbol.c_str(),
                  force_side_name(e.side), e.qty, e.price, e.notional);
      std::fflush(stdout);
      if (max_n > 0 && seen >= max_n) return 0;
    }
  }
  std::fprintf(stderr, "done seen=%d\n", seen);
  return seen > 0 ? 0 : 2;
}
