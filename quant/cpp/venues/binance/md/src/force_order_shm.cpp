#include "binance_md/force_order_shm.hpp"
#include "ull/config.hpp"
#include "ull/env.hpp"
#include "ull/notify_ring.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <span>

namespace binance::md {
namespace {

std::mutex g_mu;
std::unique_ptr<ForceOrderPublisher> g_pub;

void wu64(std::byte* p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
}
void wf64(std::byte* p, double v) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(v));
  wu64(p, bits);
}
std::uint64_t ru64(const std::byte* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(p[i])) << (8 * i);
  return v;
}
double rf64(const std::byte* p) {
  const std::uint64_t bits = ru64(p);
  double v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}
std::uint64_t now_ns() {
  using clock = std::chrono::system_clock;
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
          .count());
}

std::vector<std::byte> encode(const ForceOrderEvent& ev) {
  std::vector<std::byte> buf(kForceOrderEventBytes, std::byte{0});
  wu64(buf.data() + 0, ev.seq);
  wu64(buf.data() + 8, ev.ts_ns);
  wu64(buf.data() + 16, ev.recv_ns);
  wf64(buf.data() + 24, ev.qty);
  wf64(buf.data() + 32, ev.price);
  wf64(buf.data() + 40, ev.notional);
  const std::size_t n = std::min(ev.symbol.size(), kForceOrderSymbolBytes - 1);
  if (n) std::memcpy(buf.data() + 48, ev.symbol.data(), n);
  buf[72] = static_cast<std::byte>(ev.side);
  buf[73] = static_cast<std::byte>(ev.source);
  return buf;
}

std::optional<ForceOrderEvent> decode(std::span<const std::byte> bytes) {
  if (bytes.size() < kForceOrderEventBytes) return std::nullopt;
  ForceOrderEvent ev;
  ev.seq = ru64(bytes.data() + 0);
  ev.ts_ns = ru64(bytes.data() + 8);
  ev.recv_ns = ru64(bytes.data() + 16);
  ev.qty = rf64(bytes.data() + 24);
  ev.price = rf64(bytes.data() + 32);
  ev.notional = rf64(bytes.data() + 40);
  const char* name = reinterpret_cast<const char*>(bytes.data() + 48);
  std::size_t len = 0;
  while (len < kForceOrderSymbolBytes && name[len] != '\0') ++len;
  ev.symbol.assign(name, len);
  ev.side = static_cast<ForceSide>(std::to_integer<unsigned char>(bytes[72]));
  ev.source = static_cast<ForceSource>(std::to_integer<unsigned char>(bytes[73]));
  return ev;
}

std::string resolved(const ForceOrderRingConfig& cfg) {
  return cfg.name.empty() ? ull::core_config().md_ring_name : cfg.name;
}

ull::SpscRing::Config to_ring(const ForceOrderRingConfig& cfg) {
  ull::SpscRing::Config c;
  c.name = resolved(cfg);
  c.slot_count = cfg.slot_count;
  c.slot_size = std::max(cfg.slot_size, static_cast<std::uint32_t>(kForceOrderEventBytes + 16));
  c.schema_id = kForceOrderSchemaId;
  c.version = kForceOrderSchemaVersion;
  return c;
}

}  // namespace

bool force_order_shm_enabled_from_env() { return ull::shm_enabled_from_env(); }

ForceOrderRingConfig force_order_ring_config_from_env() {
  ForceOrderRingConfig cfg;
  cfg.name = ull::getenv_string(ull::env_name("MD_RING_NAME"), ull::core_config().md_ring_name);
  if (auto alt = ull::getenv_string(ull::env_name("FORCE_ORDER_RING_NAME"))) cfg.name = *alt;
  cfg.slot_count = static_cast<std::uint32_t>(ull::getenv_int(ull::env_name("MD_RING_SLOTS"), 1024));
  cfg.slot_size =
      static_cast<std::uint32_t>(ull::getenv_int(ull::env_name("MD_RING_SLOT_SIZE"), 128));
  return cfg;
}

ForceOrderPublisher::ForceOrderPublisher(ForceOrderRingConfig cfg) : cfg_(std::move(cfg)) {}
ForceOrderPublisher::~ForceOrderPublisher() { stop(); }

bool ForceOrderPublisher::start_with(ForceOrderRingConfig cfg) {
  stop();
  cfg_ = std::move(cfg);
  return start();
}

bool ForceOrderPublisher::start() {
  stop();
  if (resolved(cfg_).empty()) return false;
  try {
    ring_ = std::make_unique<ull::SpscRing>(to_ring(cfg_), true);
    active_ = true;
    return true;
  } catch (...) {
    ring_.reset();
    active_ = false;
    return false;
  }
}

void ForceOrderPublisher::stop() {
  if (ring_) ull::SpscRing::unlink(ring_->name());
  ring_.reset();
  active_ = false;
}

bool ForceOrderPublisher::try_publish(const ForceOrderEvent& ev) {
  if (!active_ || !ring_) return false;
  ForceOrderEvent out = ev;
  if (out.seq == 0) out.seq = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  if (out.recv_ns == 0) out.recv_ns = now_ns();
  if (out.ts_ns == 0) out.ts_ns = out.recv_ns;
  if (!ring_->try_publish(encode(out))) {
    drops_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  publishes_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

ForceOrderConsumer::ForceOrderConsumer(ForceOrderRingConfig cfg) : cfg_(std::move(cfg)) {}
ForceOrderConsumer::~ForceOrderConsumer() { detach(); }

bool ForceOrderConsumer::attach() {
  detach();
  if (resolved(cfg_).empty()) return false;
  try {
    ring_ = std::make_unique<ull::SpscRing>(to_ring(cfg_), false);
    attached_ = true;
    return true;
  } catch (...) {
    ring_.reset();
    attached_ = false;
    return false;
  }
}

void ForceOrderConsumer::detach() {
  ring_.reset();
  attached_ = false;
}

std::optional<ForceOrderEvent> ForceOrderConsumer::try_consume() {
  if (!attached_ || !ring_) return std::nullopt;
  auto bytes = ring_->try_consume();
  if (!bytes) return std::nullopt;
  return decode(*bytes);
}

std::vector<ForceOrderEvent> ForceOrderConsumer::drain(std::size_t max_n) {
  std::vector<ForceOrderEvent> out;
  out.reserve(max_n);
  for (std::size_t i = 0; i < max_n; ++i) {
    auto ev = try_consume();
    if (!ev) break;
    out.push_back(std::move(*ev));
  }
  return out;
}

bool ForceOrderConsumer::wait(int timeout_ms) {
  if (!attached_ || !ring_) return false;
  return ring_->wait_readable(std::chrono::milliseconds(timeout_ms));
}

ForceOrderPublisher& shared_force_order_publisher() {
  std::lock_guard lock(g_mu);
  if (!g_pub) g_pub = std::make_unique<ForceOrderPublisher>(force_order_ring_config_from_env());
  return *g_pub;
}

bool start_shared_force_order_publisher() {
  std::lock_guard lock(g_mu);
  if (!force_order_shm_enabled_from_env()) {
    if (g_pub) g_pub->stop();
    return false;
  }
  if (!g_pub) g_pub = std::make_unique<ForceOrderPublisher>(force_order_ring_config_from_env());
  return g_pub->start();
}

void stop_shared_force_order_publisher() {
  std::lock_guard lock(g_mu);
  if (g_pub) g_pub->stop();
}

bool try_publish_force_order(const ForceOrderEvent& ev) {
  if (!force_order_shm_enabled_from_env()) return false;
  return shared_force_order_publisher().try_publish(ev);
}

}  // namespace binance::md
