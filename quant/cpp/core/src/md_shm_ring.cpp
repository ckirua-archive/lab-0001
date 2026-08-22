/** Dedicated SPSC ring for public MD BBO ticks. */

#include "ull/md_shm_ring.hpp"

#include "ull/config.hpp"
#include "ull/env.hpp"
#include "ull/notify_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <span>

namespace ull {

namespace {

std::mutex g_md_mu;
std::unique_ptr<MdRingPublisher> g_md;

void write_u64_le(std::byte* p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    p[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
  }
}

void write_f64_le(std::byte* p, double v) {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v));
  std::memcpy(&bits, &v, sizeof(v));
  write_u64_le(p, bits);
}

std::uint64_t read_u64_le(const std::byte* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(p[i])) << (8 * i);
  }
  return v;
}

double read_f64_le(const std::byte* p) {
  const std::uint64_t bits = read_u64_le(p);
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

std::vector<std::byte> encode_tick(const MdTick& tick) {
  std::vector<std::byte> buf(kMdTickBytes, std::byte{0});
  write_u64_le(buf.data() + 0, tick.seq);
  write_u64_le(buf.data() + 8, tick.ts_ns);
  write_f64_le(buf.data() + 16, tick.bid);
  write_f64_le(buf.data() + 24, tick.ask);
  write_f64_le(buf.data() + 32, tick.mid);
  const std::size_t n = std::min(tick.instrument.size(), kMdInstrumentBytes - 1);
  if (n > 0) {
    std::memcpy(buf.data() + 40, tick.instrument.data(), n);
  }
  return buf;
}

std::optional<MdTick> decode_tick(std::span<const std::byte> bytes) {
  if (bytes.size() < kMdTickBytes) {
    return std::nullopt;
  }
  MdTick tick;
  tick.seq = read_u64_le(bytes.data() + 0);
  tick.ts_ns = read_u64_le(bytes.data() + 8);
  tick.bid = read_f64_le(bytes.data() + 16);
  tick.ask = read_f64_le(bytes.data() + 24);
  tick.mid = read_f64_le(bytes.data() + 32);
  const char* name = reinterpret_cast<const char*>(bytes.data() + 40);
  std::size_t len = 0;
  while (len < kMdInstrumentBytes && name[len] != '\0') {
    ++len;
  }
  tick.instrument.assign(name, len);
  return tick;
}

std::string resolved_name(const MdRingConfig& cfg) {
  return cfg.name.empty() ? core_config().md_ring_name : cfg.name;
}

SpscRing::Config ring_cfg(const MdRingConfig& cfg) {
  SpscRing::Config c;
  c.name = resolved_name(cfg);
  c.slot_count = cfg.slot_count;
  c.slot_size = std::max(cfg.slot_size, static_cast<std::uint32_t>(kMdTickBytes + 16));
  c.schema_id = kMdRingSchemaId;
  c.version = kMdRingSchemaVersion;
  return c;
}

}  // namespace

bool md_shm_enabled_from_env() { return shm_enabled_from_env(); }

MdRingConfig md_ring_config_from_env() {
  MdRingConfig cfg;
  cfg.name = getenv_string(env_name("MD_RING_NAME"), core_config().md_ring_name);
  cfg.slot_count = static_cast<std::uint32_t>(getenv_int(env_name("MD_RING_SLOTS"), 512));
  cfg.slot_size =
      static_cast<std::uint32_t>(getenv_int(env_name("MD_RING_SLOT_SIZE"), 256));
  return cfg;
}

MdRingPublisher::MdRingPublisher(MdRingConfig cfg) : cfg_(std::move(cfg)) {}

MdRingPublisher::~MdRingPublisher() { stop(); }

bool MdRingPublisher::start_with(MdRingConfig cfg) {
  stop();
  cfg_ = std::move(cfg);
  return start();
}

bool MdRingPublisher::start() {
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

void MdRingPublisher::stop() {
  if (ring_) {
    SpscRing::unlink(ring_->name());
  }
  ring_.reset();
  active_ = false;
}

bool MdRingPublisher::try_publish(const MdTick& tick) {
  if (!active_ || !ring_) {
    return false;
  }
  MdTick out = tick;
  if (out.seq == 0) {
    out.seq = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  if (out.ts_ns == 0) {
    out.ts_ns = now_ns();
  }
  if (out.mid == 0.0 && (out.bid > 0.0 || out.ask > 0.0)) {
    if (out.bid > 0.0 && out.ask > 0.0) {
      out.mid = 0.5 * (out.bid + out.ask);
    } else {
      out.mid = out.bid > 0.0 ? out.bid : out.ask;
    }
  }
  const auto payload = encode_tick(out);
  if (!ring_->try_publish(payload)) {
    drops_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  publishes_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

MdRingConsumer::MdRingConsumer(MdRingConfig cfg) : cfg_(std::move(cfg)) {}

MdRingConsumer::~MdRingConsumer() { detach(); }

bool MdRingConsumer::attach() {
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

void MdRingConsumer::detach() {
  ring_.reset();
  attached_ = false;
}

std::optional<MdTick> MdRingConsumer::try_consume() {
  if (!attached_ || !ring_) {
    return std::nullopt;
  }
  auto bytes = ring_->try_consume();
  if (!bytes) {
    return std::nullopt;
  }
  return decode_tick(*bytes);
}

std::vector<MdTick> MdRingConsumer::drain(std::size_t max_n) {
  std::vector<MdTick> out;
  out.reserve(max_n);
  for (std::size_t i = 0; i < max_n; ++i) {
    auto t = try_consume();
    if (!t) {
      break;
    }
    out.push_back(std::move(*t));
  }
  return out;
}

bool MdRingConsumer::wait(int timeout_ms) {
  if (!attached_ || !ring_) {
    return false;
  }
  return ring_->wait_readable(std::chrono::milliseconds(timeout_ms));
}

MdRingPublisher& shared_md_publisher() {
  std::lock_guard lock(g_md_mu);
  if (!g_md) {
    g_md = std::make_unique<MdRingPublisher>(md_ring_config_from_env());
  }
  return *g_md;
}

bool start_shared_md_publisher() {
  std::lock_guard lock(g_md_mu);
  if (!md_shm_enabled_from_env()) {
    if (g_md) {
      g_md->stop();
    }
    return false;
  }
  if (!g_md) {
    g_md = std::make_unique<MdRingPublisher>(md_ring_config_from_env());
  }
  return g_md->start();
}

void stop_shared_md_publisher() {
  std::lock_guard lock(g_md_mu);
  if (g_md) {
    g_md->stop();
  }
}

bool try_publish_md(const MdTick& tick) {
  if (!md_shm_enabled_from_env()) {
    return false;
  }
  return shared_md_publisher().try_publish(tick);
}

}  // namespace ull
