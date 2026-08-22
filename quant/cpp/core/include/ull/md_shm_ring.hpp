#pragma once

/** Gateway → strategy BBO ticks over a dedicated SPSC ring (name from core_config). */

#include "ull/spsc_ring.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ull {

inline constexpr std::uint16_t kMdRingSchemaId = 3;
inline constexpr std::uint16_t kMdRingSchemaVersion = 0;
inline constexpr std::size_t kMdInstrumentBytes = 48;
inline constexpr std::size_t kMdTickBytes = 96;

struct MdTick {
  std::string instrument;
  double bid{0.0};
  double ask{0.0};
  double mid{0.0};
  std::uint64_t ts_ns{0};
  std::uint64_t seq{0};
};

struct MdRingConfig {
  /** Empty → ull::core_config().md_ring_name. */
  std::string name;
  std::uint32_t slot_count = 512;
  std::uint32_t slot_size = 256;
};

class MdRingPublisher {
 public:
  explicit MdRingPublisher(MdRingConfig cfg = {});
  ~MdRingPublisher();

  MdRingPublisher(const MdRingPublisher&) = delete;
  MdRingPublisher& operator=(const MdRingPublisher&) = delete;

  bool start();
  bool start_with(MdRingConfig cfg);
  void stop();
  bool active() const { return active_; }

  bool try_publish(const MdTick& tick);

  std::uint64_t drop_count() const { return drops_.load(std::memory_order_relaxed); }
  std::uint64_t publish_count() const { return publishes_.load(std::memory_order_relaxed); }

 private:
  MdRingConfig cfg_;
  std::unique_ptr<SpscRing> ring_;
  std::atomic<std::uint64_t> drops_{0};
  std::atomic<std::uint64_t> publishes_{0};
  std::atomic<std::uint64_t> seq_{0};
  bool active_ = false;
};

class MdRingConsumer {
 public:
  explicit MdRingConsumer(MdRingConfig cfg = {});
  ~MdRingConsumer();

  MdRingConsumer(const MdRingConsumer&) = delete;
  MdRingConsumer& operator=(const MdRingConsumer&) = delete;

  bool attach();
  void detach();
  bool attached() const { return attached_; }

  std::optional<MdTick> try_consume();
  std::vector<MdTick> drain(std::size_t max_n = 64);
  bool wait(int timeout_ms);

 private:
  MdRingConfig cfg_;
  std::unique_ptr<SpscRing> ring_;
  bool attached_ = false;
};

MdRingConfig md_ring_config_from_env();
bool md_shm_enabled_from_env();

MdRingPublisher& shared_md_publisher();
bool start_shared_md_publisher();
void stop_shared_md_publisher();
bool try_publish_md(const MdTick& tick);

}  // namespace ull
