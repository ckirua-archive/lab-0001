#pragma once

/** Gateway → strategy push notifications over dedicated per-strategy SPSC rings.
 *
 * Wake hints only: authoritative state remains shm `fills_since` / `open_orders`.
 * Default off (`STINK_GATEWAY_SHM_NOTIFY=0`). See gateway-cpp/docs/SHM_NOTIFY.md.
 */

#include "stink_gateway/shm_ring.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stink::gateway {

inline constexpr std::uint16_t kNotifySchemaId = 2;
inline constexpr std::uint16_t kNotifySchemaVersion = 0;
inline constexpr std::size_t kNotifyHintBytes = 64;
inline constexpr std::size_t kNotifyEventBytes = 88;  // packed wire size

enum class NotifyKind : std::uint8_t {
    None = 0,
    FuturesFill = 1,
    SpotFill = 2,
    FuturesOpenOrders = 3,
    SpotOpenOrders = 4,
    SpotBalance = 5,
};

struct NotifyEvent {
    NotifyKind kind = NotifyKind::None;
    std::uint64_t seq = 0;
    std::uint64_t ts_ns = 0;
    /** Opaque venue cursor / order id hint (UTF-8, truncated). */
    std::string hint;
};

struct NotifyRingConfig {
    /** Consumer / single-ring name (POSIX shm, without leading slash ok). */
    std::string name = "kraken_gateway_notify";
    /** Publisher fan-out: one ring per strategy (e.g. notify_spot, notify_futures). */
    std::vector<std::string> names;
    std::uint32_t slot_count = 256;
    std::uint32_t slot_size = 256;
};

/** Publisher side (gateway). Creates rings when STINK_GATEWAY_SHM_NOTIFY=1. */
class NotifyPublisher {
  public:
    explicit NotifyPublisher(NotifyRingConfig cfg = {});
    ~NotifyPublisher();

    NotifyPublisher(const NotifyPublisher&) = delete;
    NotifyPublisher& operator=(const NotifyPublisher&) = delete;

    /** Create/map ring(s) using current config. Returns false on create fail. */
    bool start();
    /** Replace config and start (or stop if cfg has no names). */
    bool start_with(NotifyRingConfig cfg);
    void stop();
    bool active() const { return active_; }

    /** Best-effort fan-out publish. Returns false if inactive or all rings full. */
    bool try_publish(const NotifyEvent& ev);

    std::uint64_t drop_count() const { return drops_.load(std::memory_order_relaxed); }
    std::uint64_t publish_count() const { return publishes_.load(std::memory_order_relaxed); }

  private:
    NotifyRingConfig cfg_;
    std::vector<std::unique_ptr<SpscRing>> rings_;
    std::atomic<std::uint64_t> seq_{0};
    std::atomic<std::uint64_t> drops_{0};
    std::atomic<std::uint64_t> publishes_{0};
    bool active_ = false;
};

/** Consumer side (strategy binder). Attach one named ring. */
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

    /** Futex wait until a slot is readable or timeout. Returns true if data may be ready. */
    bool wait(int timeout_ms);

  private:
    NotifyRingConfig cfg_;
    std::unique_ptr<SpscRing> ring_;
    bool attached_ = false;
};

NotifyRingConfig notify_ring_config_from_env();
/** Resolve a strategy suffix or full name to a POSIX shm ring name. */
std::string notify_ring_name_for(std::string_view name_or_suffix);

bool notify_enabled_from_env();

/** Process-global publisher used by private-WS mutation hooks. */
NotifyPublisher& shared_notify_publisher();
bool start_shared_notify_publisher();
void stop_shared_notify_publisher();

/** Best-effort publish via the shared publisher (no-op when inactive). */
bool try_publish_notify(NotifyKind kind, std::string_view hint = {});

std::uint64_t shm_notify_drop_count();

const char* notify_kind_name(NotifyKind kind);

}  // namespace stink::gateway
