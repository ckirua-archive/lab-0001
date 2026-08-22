#pragma once

#include "stink_gateway/sbe_messages.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace stink::gateway {

class SpscRing {
  public:
    struct Config {
        std::string name = "kraken_gateway_ring";
        std::uint32_t slot_count = 64;
        std::uint32_t slot_size = 8192;
        std::uint16_t schema_id = sbe::kSchemaId;
        std::uint16_t version = sbe::kSchemaVersion;
    };

    SpscRing(Config cfg, bool create);
    ~SpscRing();

    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    std::span<std::byte> claim();
    void publish(std::size_t length);
    /** Encode into a claimed slot and publish. Returns false if ring full. */
    bool try_publish(std::span<const std::byte> payload);
    std::optional<std::vector<std::byte>> try_consume();

    bool encode_ping_req(std::uint64_t timestamp_ns, std::uint64_t corr_id = 0);
    std::optional<sbe::PingReq> try_consume_ping_req();

    /** Wake futex waiters on write_seq. Called from publish(); safe to call again. */
    void wake();
    /** Block until write_seq advances past the current empty state, or timeout. */
    bool wait_readable(std::chrono::milliseconds timeout);

    static void unlink(const std::string& name);

    std::uint16_t schema_id() const { return schema_id_; }
    std::uint32_t slot_count() const { return slot_count_; }
    std::uint32_t slot_size() const { return slot_size_; }
    const std::string& name() const { return cfg_.name; }
    std::uint32_t write_seq() const;
    std::uint32_t read_seq() const;

  private:
    struct RingHeader {
        std::uint32_t magic;
        std::uint16_t schema_id;
        std::uint16_t version;
        std::uint32_t slot_count;
        std::uint32_t slot_size;
        std::uint32_t header_bytes;
    };

    struct SlotHeader {
        std::uint32_t length;
        std::uint32_t reserved;
    };

    static constexpr std::uint32_t kMagic = 0x4B4E5453;  // "STNK" little-endian

    std::size_t region_size() const;
    SlotHeader* slot_at(std::uint32_t index);
    const SlotHeader* slot_at(std::uint32_t index) const;
    std::span<std::byte> slot_payload(SlotHeader* slot);
    std::span<const std::byte> slot_payload(const SlotHeader* slot) const;
    void check_schema() const;
    static std::string posix_name(const std::string& name);

    Config cfg_;
    int fd_ = -1;
    void* region_ = nullptr;
    std::size_t mapped_size_ = 0;
    RingHeader* header_ = nullptr;
    /** Plain u32 in shared memory — futex-safe across processes (not std::atomic). */
    volatile std::uint32_t* write_seq_ = nullptr;
    volatile std::uint32_t* read_seq_ = nullptr;
    std::byte* slots_base_ = nullptr;
    std::uint32_t slot_count_ = 0;
    std::uint32_t slot_size_ = 0;
    std::uint16_t schema_id_ = 0;
    std::uint32_t claimed_index_ = 0;
    bool has_claim_ = false;
};

}  // namespace stink::gateway
