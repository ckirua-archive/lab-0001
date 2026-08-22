/** Dedicated SPSC ring for public MD ticks (``stink_gateway_md``). */

#include "stink_gateway/md_shm_ring.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/sbe_messages.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <vector>

namespace stink::gateway {

namespace {

SpscRing::Config ring_cfg(const MdRingConfig& cfg) {
    SpscRing::Config c;
    c.name = cfg.name;
    c.slot_count = cfg.slot_count;
    c.slot_size = std::max(cfg.slot_size, static_cast<std::uint32_t>(sbe::kMdTickSize + 16));
    c.schema_id = kMdRingSchemaId;
    c.version = kMdRingSchemaVersion;
    return c;
}

sbe::MdTickMsg to_sbe(const MdTick& tick) {
    sbe::MdTickMsg msg;
    msg.venue = tick.venue;
    msg.symbol = tick.symbol;
    msg.bid = tick.bid;
    msg.ask = tick.ask;
    msg.mid = tick.mid;
    msg.ts_ns = tick.ts_ns;
    return msg;
}

MdTick from_sbe(const sbe::MdTickMsg& msg) {
    MdTick tick;
    tick.venue = msg.venue;
    tick.symbol = msg.symbol;
    tick.bid = msg.bid;
    tick.ask = msg.ask;
    tick.mid = msg.mid;
    tick.ts_ns = msg.ts_ns;
    return tick;
}

std::vector<std::byte> encode_tick(const MdTick& tick) {
    std::vector<std::byte> buf(sbe::kMdTickSize);
    sbe::encode_md_tick(buf, to_sbe(tick));
    return buf;
}

std::optional<MdTick> decode_tick(std::span<const std::byte> bytes) {
    if (bytes.size() < sbe::kMessageHeaderSize) return std::nullopt;
    try {
        if (sbe::peek_template_id(bytes) != sbe::kTemplateMdTick) return std::nullopt;
        return from_sbe(sbe::decode_md_tick(bytes));
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace

MdRingConfig md_ring_config_from_env() {
    MdRingConfig cfg;
    cfg.name = getenv_gw("MD_RING_NAME", "kraken_gateway_md");
    cfg.slot_count = static_cast<std::uint32_t>(getenv_gw_int("MD_RING_SLOTS", 512));
    cfg.slot_size = static_cast<std::uint32_t>(getenv_gw_int("MD_RING_SLOT_SIZE", 256));
    return cfg;
}

MdRingPublisher::MdRingPublisher(MdRingConfig cfg) : cfg_(std::move(cfg)) {}

MdRingPublisher::~MdRingPublisher() { stop(); }

bool MdRingPublisher::start_with(MdRingConfig cfg) {
    stop();
    cfg_ = std::move(cfg);
    if (cfg_.name.empty()) return false;
    try {
        ring_ = std::make_unique<SpscRing>(ring_cfg(cfg_), true);
        active_ = true;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "MdRingPublisher started name=%s slots=%u",
                      cfg_.name.c_str(), cfg_.slot_count);
        log_info(buf);
        return true;
    } catch (const std::exception& e) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "MdRingPublisher start failed: %s", e.what());
        log_error(buf);
        ring_.reset();
        active_ = false;
        return false;
    }
}

bool MdRingPublisher::start() { return start_with(cfg_); }

void MdRingPublisher::stop() {
    if (ring_) {
        SpscRing::unlink(ring_->name());
    }
    ring_.reset();
    active_ = false;
}

bool MdRingPublisher::try_publish(const MdTick& tick) {
    if (!active_ || !ring_) return false;
    const auto payload = encode_tick(tick);
    if (!ring_->try_publish(payload)) {
        drops_.fetch_add(1, std::memory_order_relaxed);
        MetricsRegistry::instance().inc_counter("md_shm_drop");
        return false;
    }
    publishes_.fetch_add(1, std::memory_order_relaxed);
    MetricsRegistry::instance().inc_counter("md_shm_publish");
    return true;
}

MdRingConsumer::MdRingConsumer(MdRingConfig cfg) : cfg_(std::move(cfg)) {}

MdRingConsumer::~MdRingConsumer() { detach(); }

bool MdRingConsumer::attach() {
    detach();
    if (cfg_.name.empty()) return false;
    try {
        ring_ = std::make_unique<SpscRing>(ring_cfg(cfg_), false);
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
    if (!attached_ || !ring_) return std::nullopt;
    const auto bytes = ring_->try_consume();
    if (!bytes) return std::nullopt;
    return decode_tick(*bytes);
}

std::vector<MdTick> MdRingConsumer::drain(std::size_t max_n) {
    std::vector<MdTick> out;
    if (!attached_ || !ring_ || max_n == 0) return out;
    out.reserve(max_n);
    for (std::size_t i = 0; i < max_n; ++i) {
        auto tick = try_consume();
        if (!tick) break;
        out.push_back(std::move(*tick));
    }
    return out;
}

bool MdRingConsumer::wait(int timeout_ms) {
    if (!attached_ || !ring_) return false;
    return ring_->wait_readable(std::chrono::milliseconds(std::max(0, timeout_ms)));
}

}  // namespace stink::gateway
