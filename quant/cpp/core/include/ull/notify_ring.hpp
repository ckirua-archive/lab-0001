#pragma once

/**
 * Packed SPSC notify ring (book/ticker/fill/order wakes) over POSIX shm + futex.
 *
 * Enabled when <prefix>_SHM_NOTIFY=1 (default on when <prefix>_SHM=1);
 * env prefix + default ring name come from ull::core_config().
 */

#include "ull/spsc_ring.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ull {

inline constexpr std::uint16_t kNotifySchemaId = 2;
inline constexpr std::uint16_t kNotifySchemaVersion = 0;
inline constexpr std::size_t kNotifyHintBytes = 64;
inline constexpr std::size_t kNotifyEventBytes = 88;

enum class NotifyKind : std::uint8_t {
  None = 0,
  Book = 1,
  Ticker = 2,
  Order = 3,
  Fill = 4,
  Position = 5,
  Trade = 6,
  Liquidation = 7,
};

struct NotifyEvent {
  NotifyKind kind = NotifyKind::None;
  std::uint64_t seq = 0;
  std::uint64_t ts_ns = 0;
  std::string hint;
};

struct NotifyRingConfig {
  /** Empty → ull::core_config().notify_ring_name. */
  std::string name;
  std::uint32_t slot_count = 256;
  std::uint32_t slot_size = 256;
};

/** Publisher side (gateway). */
class NotifyPublisher {
 public:
  explicit NotifyPublisher(NotifyRingConfig cfg = {});
  ~NotifyPublisher();

  NotifyPublisher(const NotifyPublisher&) = delete;
  NotifyPublisher& operator=(const NotifyPublisher&) = delete;

  bool start();
  bool start_with(NotifyRingConfig cfg);
  void stop();
  bool active() const { return active_; }

  bool try_publish(const NotifyEvent& ev);

  std::uint64_t drop_count() const { return drops_.load(std::memory_order_relaxed); }
  std::uint64_t publish_count() const { return publishes_.load(std::memory_order_relaxed); }

 private:
  NotifyRingConfig cfg_;
  std::unique_ptr<SpscRing> ring_;
  std::atomic<std::uint64_t> seq_{0};
  std::atomic<std::uint64_t> drops_{0};
  std::atomic<std::uint64_t> publishes_{0};
  bool active_ = false;
};

/** Consumer side (Python binder / tests). */
class NotifyConsumer {
 public:
  explicit NotifyConsumer(NotifyRingConfig cfg = {});
  ~NotifyConsumer();

  NotifyConsumer(const NotifyConsumer&) = delete;
  NotifyConsumer& operator=(const NotifyConsumer&) = delete;

  bool attach();
  void detach();
  bool attached() const { return attached_; }

  std::optional<NotifyEvent> try_consume();
  std::vector<NotifyEvent> drain(std::size_t max_n = 64);
  bool wait(int timeout_ms);

 private:
  NotifyRingConfig cfg_;
  std::unique_ptr<SpscRing> ring_;
  bool attached_ = false;
};

NotifyRingConfig notify_ring_config_from_env();
bool notify_enabled_from_env();
bool shm_enabled_from_env();

NotifyPublisher& shared_notify_publisher();
bool start_shared_notify_publisher();
void stop_shared_notify_publisher();

/** Best-effort publish via shared publisher (no-op when inactive). */
bool try_publish_notify(NotifyKind kind, std::string_view hint = {});

const char* notify_kind_name(NotifyKind kind);

/** Legacy alias used by older call sites — maps to try_publish_notify(Book). */
class NotifyRing {
 public:
  bool start(const std::string& name = {});
  void stop();
  bool active() const;
  bool notify(std::uint8_t kind = 1);
  std::uint64_t seq() const;
};

NotifyRing& shared_notify_ring();

}  // namespace ull
