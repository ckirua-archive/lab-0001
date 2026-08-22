#pragma once

/** Gateway → strategy public MD ticks over dedicated SPSC ring ``stink_gateway_md``.
 *
 * Separate from req/resp/notify rings. Enabled when ``STINK_MD_VIA_GATEWAY=1``.
 */

#include "stink_gateway/md_publisher.hpp"
#include "stink_gateway/shm_ring.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace stink::gateway {

inline constexpr std::uint16_t kMdRingSchemaId = 3;
inline constexpr std::uint16_t kMdRingSchemaVersion = 0;

struct MdRingConfig {
    std::string name = "kraken_gateway_md";
    std::uint32_t slot_count = 512;
    std::uint32_t slot_size = 256;
};

/** Publisher side (gateway MdPublisher). Creates ring when MD path is active. */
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

    /** Encode ``MdTick`` as SBE and publish. Returns false when ring full/inactive. */
    bool try_publish(const MdTick& tick);

    std::uint64_t drop_count() const { return drops_.load(std::memory_order_relaxed); }
    std::uint64_t publish_count() const { return publishes_.load(std::memory_order_relaxed); }

private:
    MdRingConfig cfg_;
    std::unique_ptr<SpscRing> ring_;
    std::atomic<std::uint64_t> drops_{0};
    std::atomic<std::uint64_t> publishes_{0};
    bool active_ = false;
};

/** Consumer side (Python binder / tests). Attach one named ring. */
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

    /** Futex wait until a slot is readable or timeout. Returns true if data may be ready. */
    bool wait(int timeout_ms);

private:
    MdRingConfig cfg_;
    std::unique_ptr<SpscRing> ring_;
    bool attached_ = false;
};

MdRingConfig md_ring_config_from_env();

}  // namespace stink::gateway
