#include "binance_md/core.hpp"
#include "binance_md/force_order_shm.hpp"
#include "ull/shm_binder.hpp"
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace {
const bool g_cfg = [] {
  ull::set_core_config(binance::md::make_core_config());
  return true;
}();
std::mutex g_fo_mu;
std::unique_ptr<binance::md::ForceOrderConsumer> g_fo;
thread_local std::string g_err;
}  // namespace

ULL_DEFINE_SHM_BINDER(binance_md_shm)

extern "C" {

int binance_md_shm_force_order_open(const char* name) {
  std::lock_guard lock(g_fo_mu);
  auto cfg = binance::md::force_order_ring_config_from_env();
  if (name && name[0]) cfg.name = name;
  g_fo = std::make_unique<binance::md::ForceOrderConsumer>(cfg);
  if (!g_fo->attach()) {
    g_err = "force_order attach failed";
    g_fo.reset();
    return 0;
  }
  g_err.clear();
  return 1;
}

void binance_md_shm_force_order_close() {
  std::lock_guard lock(g_fo_mu);
  if (g_fo) g_fo->detach();
  g_fo.reset();
}

int binance_md_shm_force_order_attached() {
  std::lock_guard lock(g_fo_mu);
  return g_fo && g_fo->attached() ? 1 : 0;
}

int binance_md_shm_force_order_wait(int timeout_ms) {
  std::lock_guard lock(g_fo_mu);
  if (!g_fo || !g_fo->attached()) return 0;
  return g_fo->wait(timeout_ms) ? 1 : 0;
}

int binance_md_shm_force_order_poll_json(char* buf, unsigned buf_len, unsigned max_n) {
  if (!buf || buf_len < 3) return -1;
  std::lock_guard lock(g_fo_mu);
  if (!g_fo || !g_fo->attached()) {
    std::snprintf(buf, buf_len, "[]");
    return 0;
  }
  const auto events = g_fo->drain(max_n == 0 ? 64 : max_n);
  std::string json = "[";
  for (std::size_t i = 0; i < events.size(); ++i) {
    if (i) json += ',';
    const auto& e = events[i];
    char item[512];
    std::snprintf(
        item, sizeof(item),
        "{\"seq\":%llu,\"ts_ns\":%llu,\"recv_ns\":%llu,\"symbol\":\"%s\","
        "\"side\":\"%s\",\"source\":\"%s\",\"qty\":%.10g,\"price\":%.10g,"
        "\"notional\":%.10g}",
        static_cast<unsigned long long>(e.seq),
        static_cast<unsigned long long>(e.ts_ns),
        static_cast<unsigned long long>(e.recv_ns), e.symbol.c_str(),
        binance::md::force_side_name(e.side), binance::md::force_source_name(e.source),
        e.qty, e.price, e.notional);
    json += item;
  }
  json += ']';
  if (json.size() + 1 > buf_len) {
    g_err = "buffer too small";
    return -1;
  }
  std::memcpy(buf, json.data(), json.size() + 1);
  return static_cast<int>(events.size());
}

}  // extern "C"
