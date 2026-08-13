#include "stink_gateway/shm_ring.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace stink::gateway {

namespace {

constexpr std::size_t kCacheLine = 64;

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace

SpscRing::SpscRing(Config cfg, bool create) : cfg_(std::move(cfg)) {
    if (cfg_.slot_count < 2) {
        throw std::invalid_argument("slot_count must be >= 2");
    }
    if (cfg_.slot_size < 16) {
        throw std::invalid_argument("slot_size too small");
    }

    slot_count_ = cfg_.slot_count;
    slot_size_ = cfg_.slot_size;
    schema_id_ = cfg_.schema_id;
    mapped_size_ = region_size();

    const std::string shm_name = cfg_.name.starts_with('/') ? cfg_.name : "/" + cfg_.name;

    if (create) {
        fd_ = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd_ < 0) {
            throw std::runtime_error("shm_open(create) failed");
        }
        if (ftruncate(fd_, static_cast<off_t>(mapped_size_)) != 0) {
            throw std::runtime_error("ftruncate failed");
        }
    } else {
        fd_ = shm_open(shm_name.c_str(), O_RDWR, 0600);
        if (fd_ < 0) {
            throw std::runtime_error("shm_open(open) failed");
        }
    }

    region_ = mmap(nullptr, mapped_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (region_ == MAP_FAILED) {
        region_ = nullptr;
        throw std::runtime_error("mmap failed");
    }

    header_ = static_cast<RingHeader*>(region_);
    const std::size_t seq_off = align_up(sizeof(RingHeader), kCacheLine);
    const std::size_t slots_off = align_up(seq_off + 2 * kCacheLine, kCacheLine);

    if (create) {
        std::memset(region_, 0, mapped_size_);
        header_->magic = kMagic;
        header_->schema_id = cfg_.schema_id;
        header_->version = cfg_.version;
        header_->slot_count = slot_count_;
        header_->slot_size = slot_size_;
        header_->header_bytes = static_cast<std::uint32_t>(slots_off);
    } else {
        if (header_->magic != kMagic) {
            throw std::runtime_error("invalid shm ring magic");
        }
        if (header_->schema_id != cfg_.schema_id) {
            throw std::runtime_error("schema_id mismatch");
        }
        slot_count_ = header_->slot_count;
        slot_size_ = header_->slot_size;
        schema_id_ = header_->schema_id;
    }

    write_seq_ = reinterpret_cast<std::atomic<std::uint32_t>*>(
        static_cast<std::byte*>(region_) + seq_off);
    read_seq_ = reinterpret_cast<std::atomic<std::uint32_t>*>(
        static_cast<std::byte*>(region_) + seq_off + kCacheLine);
    slots_base_ = static_cast<std::byte*>(region_) + slots_off;
}

SpscRing::~SpscRing() {
    if (region_ != nullptr) {
        munmap(region_, mapped_size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
}

std::size_t SpscRing::region_size() const {
    const std::size_t seq_off = align_up(sizeof(RingHeader), kCacheLine);
    const std::size_t slots_off = align_up(seq_off + 2 * kCacheLine, kCacheLine);
    return slots_off + static_cast<std::size_t>(slot_count_) * slot_size_;
}

SpscRing::SlotHeader* SpscRing::slot_at(std::uint32_t index) {
    return reinterpret_cast<SlotHeader*>(slots_base_ + static_cast<std::size_t>(index) * slot_size_);
}

const SpscRing::SlotHeader* SpscRing::slot_at(std::uint32_t index) const {
    return reinterpret_cast<const SlotHeader*>(slots_base_ +
                                               static_cast<std::size_t>(index) * slot_size_);
}

std::span<std::byte> SpscRing::slot_payload(SlotHeader* slot) {
    const std::size_t payload_size = slot_size_ - sizeof(SlotHeader);
    return {reinterpret_cast<std::byte*>(slot) + sizeof(SlotHeader), payload_size};
}

std::span<const std::byte> SpscRing::slot_payload(const SlotHeader* slot) const {
    const std::size_t payload_size = slot_size_ - sizeof(SlotHeader);
    return {reinterpret_cast<const std::byte*>(slot) + sizeof(SlotHeader), payload_size};
}

void SpscRing::check_schema() const {
    if (header_->schema_id != schema_id_) {
        throw std::runtime_error("schema_id mismatch in ring header");
    }
}

std::span<std::byte> SpscRing::claim() {
    if (has_claim_) {
        throw std::runtime_error("slot already claimed");
    }

    check_schema();
    const std::uint32_t write = write_seq_->load(std::memory_order_relaxed);
    const std::uint32_t read = read_seq_->load(std::memory_order_acquire);
    if (write - read >= slot_count_) {
        return {};
    }

    claimed_index_ = write % slot_count_;
    SlotHeader* slot = slot_at(claimed_index_);
    slot->length = 0;
    slot->reserved = 0;
    has_claim_ = true;
    return slot_payload(slot);
}

void SpscRing::publish(std::size_t length) {
    if (!has_claim_) {
        throw std::runtime_error("publish without claim");
    }

    SlotHeader* slot = slot_at(claimed_index_);
    if (length > slot_payload(slot).size()) {
        throw std::runtime_error("publish length exceeds slot payload");
    }
    slot->length = static_cast<std::uint32_t>(length);
    write_seq_->store(write_seq_->load(std::memory_order_relaxed) + 1, std::memory_order_release);
    has_claim_ = false;
}

std::optional<std::vector<std::byte>> SpscRing::try_consume() {
    check_schema();
    const std::uint32_t read = read_seq_->load(std::memory_order_relaxed);
    const std::uint32_t write = write_seq_->load(std::memory_order_acquire);
    if (read >= write) {
        return std::nullopt;
    }

    const SlotHeader* slot = slot_at(read % slot_count_);
    const std::uint32_t length = slot->length;
    if (length == 0) {
        return std::nullopt;
    }

    auto payload = slot_payload(slot);
    if (length > payload.size()) {
        return std::nullopt;
    }

    std::vector<std::byte> out(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(length));
    read_seq_->store(read + 1, std::memory_order_release);
    return out;
}

bool SpscRing::encode_ping_req(std::uint64_t timestamp_ns) {
    const auto payload = claim();
    if (payload.empty()) {
        return false;
    }

    sbe::PingReq req{timestamp_ns};
    sbe::encode_ping_req(payload, req);
    publish(sbe::kPingReqSize);
    return true;
}

std::optional<sbe::PingReq> SpscRing::try_consume_ping_req() {
    auto bytes = try_consume();
    if (!bytes.has_value()) {
        return std::nullopt;
    }
    if (bytes->size() < sbe::kPingReqSize) {
        throw std::runtime_error("ping req slot too small");
    }
    return sbe::decode_ping_req(std::span<const std::byte>(*bytes));
}

}  // namespace stink::gateway
