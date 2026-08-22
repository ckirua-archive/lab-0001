#include "binance_md/core.hpp"
#include "binance_md/force_order_jsonl.hpp"
#include "binance_md/force_order_shm.hpp"
#include "binance_md/ws_force_order.hpp"
#include <atomic>
#include <csignal>
#include <cstdio>
#include <sstream>
#include <thread>

namespace {
std::atomic<bool> g_run{true};
void on_signal(int) { g_run = false; }
}  // namespace

int main(int argc, char** argv) {
  using namespace binance::md;
  ull::set_core_config(make_core_config());
  load_dotenv();

  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
      std::fprintf(stderr,
                   "binance-md-cpp — Binance UM !forceOrder@arr → SHM + JSONL (MD-only)\n"
                   "Env: BINANCE_MD_IO_URING BINANCE_MD_SHM BINANCE_MD_SHM_NOTIFY\n"
                   "     BINANCE_MD_WS_URL BINANCE_MD_MD_RING_NAME BINANCE_MD_LOG_EVERY\n"
                   "     BINANCE_MD_SYMBOLS BINANCE_MD_JSONL (path|off; default research/out)\n");
      return 0;
    }
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  const bool shm = start_shared_force_order_publisher();
  const bool notify = start_shared_notify_publisher();
  const auto ring = force_order_ring_config_from_env();
  auto& jsonl = shared_force_order_jsonl_writer();
  const auto ws_cfg = force_order_ws_config_from_env();
  std::ostringstream syms;
  if (ws_cfg.symbols.empty()) {
    syms << "*";
  } else {
    bool first = true;
    for (const auto& s : ws_cfg.symbols) {
      if (!first) syms << ',';
      first = false;
      syms << s;
    }
  }
  std::fprintf(stderr,
               "[binance-md-cpp] starting url=%s shm=%d notify=%d io=%s ring=%s "
               "jsonl=%s symbols=%s\n",
               kUmForceOrderUrl, shm ? 1 : 0, notify ? 1 : 0,
               TlsSocket::io_backend().c_str(), ring.name.c_str(),
               jsonl.active() ? jsonl.path().c_str() : "(off)", syms.str().c_str());

  ForceOrderWsClient ws(ws_cfg);
  ws.start();
  try {
    ws.wait_ready(30.0);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[binance-md-cpp] initial connect: %s (retrying)\n", ex.what());
  }

  while (g_run.load()) std::this_thread::sleep_for(std::chrono::seconds(1));

  ws.stop();
  stop_shared_force_order_publisher();
  stop_shared_notify_publisher();
  std::fprintf(stderr, "[binance-md-cpp] stopped published=%llu parsed=%llu\n",
               static_cast<unsigned long long>(ws.published()),
               static_cast<unsigned long long>(ws.parsed()));
  return 0;
}
