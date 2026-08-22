/** Per-strategy SHM notify rings (Phase 6b) — wake hints for fill/OO/balance. */

#include "stink_gateway/shm_notify.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>

namespace stink::gateway {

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
    if (bytes.size() < kNotifyEventBytes) return std::nullopt;
    NotifyEvent ev;
    ev.kind = static_cast<NotifyKind>(std::to_integer<std::uint8_t>(bytes[0]));
    ev.seq = read_u64_le(bytes.data() + 8);
    ev.ts_ns = read_u64_le(bytes.data() + 16);
    const char* hint = reinterpret_cast<const char*>(bytes.data() + 24);
    std::size_t len = 0;
    while (len < kNotifyHintBytes && hint[len] != '\0') ++len;
    ev.hint.assign(hint, len);
    return ev;
}

std::vector<std::string> split_csv(std::string_view csv) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : csv) {
        if (c == ',' || c == ' ' || c == '\t') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
            continue;
        }
        cur.push_back(c);
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

SpscRing::Config ring_cfg(const std::string& name, const NotifyRingConfig& cfg) {
    SpscRing::Config c;
    c.name = name;
    c.slot_count = cfg.slot_count;
    c.slot_size = std::max(cfg.slot_size, static_cast<std::uint32_t>(kNotifyEventBytes + 16));
    c.schema_id = kNotifySchemaId;
    c.version = kNotifySchemaVersion;
    return c;
}

}  // namespace

const char* notify_kind_name(NotifyKind kind) {
    switch (kind) {
        case NotifyKind::FuturesFill:
            return "futures_fill";
        case NotifyKind::SpotFill:
            return "spot_fill";
        case NotifyKind::FuturesOpenOrders:
            return "futures_open_orders";
        case NotifyKind::SpotOpenOrders:
            return "spot_open_orders";
        case NotifyKind::SpotBalance:
            return "spot_balance";
        default:
            return "none";
    }
}

std::string notify_ring_name_for(std::string_view name_or_suffix) {
    std::string s(name_or_suffix);
    while (!s.empty() && (s.front() == '/' || s.front() == ' ')) s.erase(s.begin());
    if (s.empty()) return "kraken_gateway_notify";
    if (s.find("kraken_gateway_notify") != std::string::npos || s.find("stink_gateway_notify") != std::string::npos) return s;
    return "kraken_gateway_notify_" + s;
}

bool notify_enabled_from_env() { return getenv_gw_bool("SHM_NOTIFY", false); }

NotifyRingConfig notify_ring_config_from_env() {
    NotifyRingConfig cfg;
    cfg.slot_count = static_cast<std::uint32_t>(getenv_gw_int("SHM_NOTIFY_SLOTS", 512));
    cfg.slot_size =
        static_cast<std::uint32_t>(getenv_gw_int("SHM_NOTIFY_SLOT_SIZE", 256));

    const std::string names_csv = getenv_gw("SHM_NOTIFY_NAMES", "");
    if (!names_csv.empty()) {
        for (const auto& part : split_csv(names_csv)) {
            cfg.names.push_back(notify_ring_name_for(part));
        }
    }

    cfg.name = notify_ring_name_for(
        getenv_gw("SHM_NOTIFY_NAME", "kraken_gateway_notify"));

    if (cfg.names.empty()) {
        cfg.names.push_back(cfg.name);
    }
    return cfg;
}

NotifyPublisher::NotifyPublisher(NotifyRingConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.names.empty() && !cfg_.name.empty()) {
        cfg_.names.push_back(cfg_.name);
    }
}

NotifyPublisher::~NotifyPublisher() { stop(); }

bool NotifyPublisher::start_with(NotifyRingConfig cfg) {
    stop();
    cfg_ = std::move(cfg);
    if (cfg_.names.empty() && !cfg_.name.empty()) {
        cfg_.names.push_back(cfg_.name);
    }
    return start();
}

bool NotifyPublisher::start() {
    stop();
    if (cfg_.names.empty()) {
        if (!cfg_.name.empty()) cfg_.names.push_back(cfg_.name);
        else return false;
    }
    try {
        for (const auto& name : cfg_.names) {
            rings_.push_back(std::make_unique<SpscRing>(ring_cfg(name, cfg_), /*create=*/true));
        }
        active_ = true;
        std::ostringstream oss;
        oss << "shm notify publisher active rings=";
        for (std::size_t i = 0; i < cfg_.names.size(); ++i) {
            if (i) oss << ",";
            oss << cfg_.names[i];
        }
        log_info(oss.str().c_str());
        return true;
    } catch (const std::exception& e) {
        rings_.clear();
        active_ = false;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "shm notify publisher start failed: %s", e.what());
        log_warn(buf);
        return false;
    }
}

void NotifyPublisher::stop() {
    active_ = false;
    rings_.clear();
}

bool NotifyPublisher::try_publish(const NotifyEvent& ev) {
    if (!active_ || rings_.empty()) return false;

    NotifyEvent out = ev;
    if (out.seq == 0) {
        out.seq = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    if (out.ts_ns == 0) {
        out.ts_ns = chrono_now_ns();
    }
    const auto payload = encode_event(out);

    bool any = false;
    bool any_drop = false;
    for (auto& ring : rings_) {
        if (!ring) continue;
        if (ring->try_publish(payload)) {
            any = true;
        } else {
            any_drop = true;
        }
    }
    if (any_drop) {
        drops_.fetch_add(1, std::memory_order_relaxed);
    }
    if (any) {
        publishes_.fetch_add(1, std::memory_order_relaxed);
    }
    return any;
}

NotifyConsumer::NotifyConsumer(NotifyRingConfig cfg) : cfg_(std::move(cfg)) {}
NotifyConsumer::~NotifyConsumer() { detach(); }

bool NotifyConsumer::attach() {
    detach();
    const std::string name = cfg_.name.empty() ? "kraken_gateway_notify" : cfg_.name;
    try {
        ring_ = std::make_unique<SpscRing>(ring_cfg(name, cfg_), /*create=*/false);
        attached_ = true;
        return true;
    } catch (const std::exception&) {
        ring_.reset();
        attached_ = false;
        return false;
    }
}

void NotifyConsumer::detach() {
    attached_ = false;
    ring_.reset();
}

std::optional<NotifyEvent> NotifyConsumer::try_consume() {
    if (!attached_ || !ring_) return std::nullopt;
    auto bytes = ring_->try_consume();
    if (!bytes) return std::nullopt;
    return decode_event(*bytes);
}

std::vector<NotifyEvent> NotifyConsumer::drain(std::size_t max_n) {
    std::vector<NotifyEvent> out;
    for (std::size_t i = 0; i < max_n; ++i) {
        auto ev = try_consume();
        if (!ev) break;
        out.push_back(std::move(*ev));
    }
    return out;
}

bool NotifyConsumer::wait(int timeout_ms) {
    if (!attached_ || !ring_) return false;
    if (ring_->write_seq() > ring_->read_seq()) return true;
    return ring_->wait_readable(std::chrono::milliseconds(std::max(0, timeout_ms)));
}

NotifyPublisher& shared_notify_publisher() {
    std::lock_guard lock(g_shared_mu);
    if (!g_shared) {
        g_shared = std::make_unique<NotifyPublisher>();
    }
    return *g_shared;
}

bool start_shared_notify_publisher() {
    std::lock_guard lock(g_shared_mu);
    if (!notify_enabled_from_env()) {
        if (g_shared) g_shared->stop();
        g_shared.reset();
        return false;
    }
    g_shared = std::make_unique<NotifyPublisher>(notify_ring_config_from_env());
    return g_shared->start();
}

void stop_shared_notify_publisher() {
    std::lock_guard lock(g_shared_mu);
    if (g_shared) {
        g_shared->stop();
        g_shared.reset();
    }
}

bool try_publish_notify(NotifyKind kind, std::string_view hint) {
    std::lock_guard lock(g_shared_mu);
    if (!g_shared || !g_shared->active()) return false;
    NotifyEvent ev;
    ev.kind = kind;
    const std::size_t n = std::min(hint.size(), kNotifyHintBytes);
    ev.hint.assign(hint.data(), n);
    return g_shared->try_publish(ev);
}

std::uint64_t shm_notify_drop_count() {
    std::lock_guard lock(g_shared_mu);
    if (!g_shared) return 0;
    return g_shared->drop_count();
}

}  // namespace stink::gateway
