/** Packed SPSC notify ring — book/ticker/order/fill wakes. */

#include "ull/notify_ring.hpp"

#include "ull/config.hpp"
#include "ull/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <span>

namespace ull {

namespace {

std::mutex g_shared_mu;
std::unique_ptr<NotifyPublisher> g_shared;

void write_u64_le(std::byte* p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    p[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
  }
}

std::uint64_t read_u64_le(const std::byte* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(p[i])) << (8 * i);
  }
  return v;
}

std::uint64_t now_ns() {
  using clock = std::chrono::system_clock;
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
          .count());
}

std::vector<std::byte> encode_event(const NotifyEvent& ev) {
  std::vector<std::byte> buf(kNotifyEventBytes, std::byte{0});
  buf[0] = static_cast<std::byte>(static_cast<std::uint8_t>(ev.kind));
  write_u64_le(buf.data() + 8, ev.seq);
  write_u64_le(buf.data() + 16, ev.ts_ns);
  const std::size_t n = std::min(ev.hint.size(), kNotifyHintBytes);
  if (n > 0) {
    std::memcpy(buf.data() + 24, ev.hint.data(), n);
  }
  return buf;
}

std::optional<NotifyEvent> decode_event(std::span<const std::byte> bytes) {
  if (bytes.size() < kNotifyEventBytes) {
    return std::nullopt;
  }
  NotifyEvent ev;
  ev.kind = static_cast<NotifyKind>(std::to_integer<std::uint8_t>(bytes[0]));
  ev.seq = read_u64_le(bytes.data() + 8);
  ev.ts_ns = read_u64_le(bytes.data() + 16);
  const char* hint = reinterpret_cast<const char*>(bytes.data() + 24);
  std::size_t len = 0;
  while (len < kNotifyHintBytes && hint[len] != '\0') {
    ++len;
  }
  ev.hint.assign(hint, len);
  return ev;
}

std::string resolved_name(const NotifyRingConfig& cfg) {
  return cfg.name.empty() ? core_config().notify_ring_name : cfg.name;
}

SpscRing::Config ring_cfg(const NotifyRingConfig& cfg) {
  SpscRing::Config c;
  c.name = resolved_name(cfg);
  c.slot_count = cfg.slot_count;
  c.slot_size = std::max(cfg.slot_size, static_cast<std::uint32_t>(kNotifyEventBytes + 16));
  c.schema_id = kNotifySchemaId;
  c.version = kNotifySchemaVersion;
  return c;
}

}  // namespace

const char* notify_kind_name(NotifyKind kind) {
  switch (kind) {
    case NotifyKind::Book:
      return "book";
    case NotifyKind::Ticker:
      return "ticker";
    case NotifyKind::Order:
      return "order";
    case NotifyKind::Fill:
      return "fill";
    case NotifyKind::Position:
      return "position";
    case NotifyKind::Trade:
      return "trade";
    case NotifyKind::Liquidation:
      return "liquidation";
    default:
      return "none";
  }
}

bool shm_enabled_from_env() { return getenv_bool(env_name("SHM"), /*default=*/true); }

bool notify_enabled_from_env() {
  if (auto v = getenv_string(env_name("SHM_NOTIFY"))) {
    return getenv_bool(env_name("SHM_NOTIFY"), true);
  }
  return shm_enabled_from_env();
}

NotifyRingConfig notify_ring_config_from_env() {
  NotifyRingConfig cfg;
  cfg.name = getenv_string(env_name("SHM_NOTIFY_NAME"), core_config().notify_ring_name);
  cfg.slot_count = static_cast<std::uint32_t>(getenv_int(env_name("SHM_NOTIFY_SLOTS"), 256));
  cfg.slot_size =
      static_cast<std::uint32_t>(getenv_int(env_name("SHM_NOTIFY_SLOT_SIZE"), 256));
  return cfg;
}

NotifyPublisher::NotifyPublisher(NotifyRingConfig cfg) : cfg_(std::move(cfg)) {}

NotifyPublisher::~NotifyPublisher() { stop(); }

bool NotifyPublisher::start_with(NotifyRingConfig cfg) {
  stop();
  cfg_ = std::move(cfg);
  return start();
}

bool NotifyPublisher::start() {
  stop();
  if (resolved_name(cfg_).empty()) {
    return false;
  }
  try {
    ring_ = std::make_unique<SpscRing>(ring_cfg(cfg_), /*create=*/true);
    active_ = true;
    return true;
  } catch (...) {
    ring_.reset();
    active_ = false;
    return false;
  }
}

void NotifyPublisher::stop() {
  if (ring_) {
    SpscRing::unlink(ring_->name());
  }
  ring_.reset();
  active_ = false;
}

bool NotifyPublisher::try_publish(const NotifyEvent& ev) {
  if (!active_ || !ring_) {
    return false;
  }
  NotifyEvent out = ev;
  if (out.seq == 0) {
    out.seq = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  if (out.ts_ns == 0) {
    out.ts_ns = now_ns();
  }
  const auto payload = encode_event(out);
  if (!ring_->try_publish(payload)) {
    drops_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  publishes_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

NotifyConsumer::NotifyConsumer(NotifyRingConfig cfg) : cfg_(std::move(cfg)) {}

NotifyConsumer::~NotifyConsumer() { detach(); }

bool NotifyConsumer::attach() {
  detach();
  if (resolved_name(cfg_).empty()) {
    return false;
  }
  try {
    ring_ = std::make_unique<SpscRing>(ring_cfg(cfg_), /*create=*/false);
    attached_ = true;
    return true;
  } catch (...) {
    ring_.reset();
    attached_ = false;
    return false;
  }
}

void NotifyConsumer::detach() {
  ring_.reset();
  attached_ = false;
}

std::optional<NotifyEvent> NotifyConsumer::try_consume() {
  if (!attached_ || !ring_) {
    return std::nullopt;
  }
  auto bytes = ring_->try_consume();
  if (!bytes) {
    return std::nullopt;
  }
  return decode_event(*bytes);
}

std::vector<NotifyEvent> NotifyConsumer::drain(std::size_t max_n) {
  std::vector<NotifyEvent> out;
  out.reserve(max_n);
  for (std::size_t i = 0; i < max_n; ++i) {
    auto ev = try_consume();
    if (!ev) {
      break;
    }
    out.push_back(std::move(*ev));
  }
  return out;
}

bool NotifyConsumer::wait(int timeout_ms) {
  if (!attached_ || !ring_) {
    return false;
  }
  return ring_->wait_readable(std::chrono::milliseconds(timeout_ms));
}

NotifyPublisher& shared_notify_publisher() {
  std::lock_guard lock(g_shared_mu);
  if (!g_shared) {
    g_shared = std::make_unique<NotifyPublisher>(notify_ring_config_from_env());
  }
  return *g_shared;
}

bool start_shared_notify_publisher() {
  std::lock_guard lock(g_shared_mu);
  if (!notify_enabled_from_env()) {
    if (g_shared) {
      g_shared->stop();
    }
    return false;
  }
  if (!g_shared) {
    g_shared = std::make_unique<NotifyPublisher>(notify_ring_config_from_env());
  }
  return g_shared->start();
}

void stop_shared_notify_publisher() {
  std::lock_guard lock(g_shared_mu);
  if (g_shared) {
    g_shared->stop();
  }
}

bool try_publish_notify(NotifyKind kind, std::string_view hint) {
  if (!notify_enabled_from_env()) {
    return false;
  }
  NotifyEvent ev;
  ev.kind = kind;
  ev.hint.assign(hint);
  return shared_notify_publisher().try_publish(ev);
}

bool NotifyRing::start(const std::string& name) {
  NotifyRingConfig cfg = notify_ring_config_from_env();
  if (!name.empty()) {
    cfg.name = name;
  }
  return shared_notify_publisher().start_with(std::move(cfg));
}

void NotifyRing::stop() { stop_shared_notify_publisher(); }

bool NotifyRing::active() const { return shared_notify_publisher().active(); }

bool NotifyRing::notify(std::uint8_t kind) {
  return try_publish_notify(static_cast<NotifyKind>(kind));
}

std::uint64_t NotifyRing::seq() const {
  return shared_notify_publisher().publish_count();
}

NotifyRing& shared_notify_ring() {
  static NotifyRing ring;
  return ring;
}

}  // namespace ull
