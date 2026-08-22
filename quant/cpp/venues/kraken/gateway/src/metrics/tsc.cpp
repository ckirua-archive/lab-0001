#include "stink_gateway/metrics.hpp"

#include "stink_gateway/env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <x86intrin.h>
#define STINK_GATEWAY_HAS_RDTSC 1
#endif

namespace stink::gateway {

namespace {

std::uint64_t calibrate_tsc_hz() {
#if defined(STINK_GATEWAY_HAS_RDTSC)
    using clock = std::chrono::steady_clock;
    constexpr int kSamples = 5;
    double total = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const auto t0 = clock::now();
        const std::uint64_t c0 = __rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto t1 = clock::now();
        const std::uint64_t c1 = __rdtsc();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        if (secs > 0.0) {
            total += static_cast<double>(c1 - c0) / secs;
        }
    }
    if (total > 0.0) {
        return static_cast<std::uint64_t>(total / kSamples);
    }
#endif
    return 0;
}

double percentile_us(const std::vector<std::uint64_t>& sorted_ns, double pct) {
    if (sorted_ns.empty()) {
        return 0.0;
    }
    const double rank = pct * static_cast<double>(sorted_ns.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(rank));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(rank));
    const double frac = rank - static_cast<double>(lo);
    const double ns =
        static_cast<double>(sorted_ns[lo]) * (1.0 - frac) + static_cast<double>(sorted_ns[hi]) * frac;
    return ns / 1000.0;
}

}  // namespace

std::uint64_t chrono_now_ns() {
    using clock = std::chrono::steady_clock;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
            .count());
}

std::uint64_t tsc_now_ns() {
#if defined(STINK_GATEWAY_HAS_RDTSC)
    static const std::uint64_t tsc_hz = calibrate_tsc_hz();
    if (tsc_hz > 0) {
        return (__rdtsc() * 1'000'000'000ULL) / tsc_hz;
    }
#endif
    return chrono_now_ns();
}

MetricsRegistry& MetricsRegistry::instance() {
    static MetricsRegistry registry;
    return registry;
}

MetricsRegistry::MetricsRegistry() : enabled_(getenv_gw_bool("METRICS", false)) {}

void MetricsRegistry::record_ns(std::string_view op, std::uint64_t elapsed_ns) {
    if (!enabled_) {
        return;
    }

    std::lock_guard lock(mutex_);
    auto& hist = ops_[std::string(op)];
    ++hist.count;
    hist.max_ns = std::max(hist.max_ns, elapsed_ns);
    hist.samples.push_back(elapsed_ns);
    constexpr std::size_t kMaxSamples = 4096;
    if (hist.samples.size() > kMaxSamples) {
        hist.samples.erase(hist.samples.begin(), hist.samples.begin() + (hist.samples.size() / 2));
    }
}

void MetricsRegistry::inc_counter(std::string_view name, std::uint64_t n) {
    if (n == 0 || name.empty()) {
        return;
    }
    std::lock_guard lock(mutex_);
    counters_[std::string(name)] += n;
}

std::uint64_t MetricsRegistry::counter(std::string_view name) const {
    std::lock_guard lock(mutex_);
    auto it = counters_.find(std::string(name));
    return it == counters_.end() ? 0 : it->second;
}

std::map<std::string, std::uint64_t> MetricsRegistry::counters_snapshot() const {
    std::lock_guard lock(mutex_);
    return counters_;
}

std::map<std::string, OpSnapshot> MetricsRegistry::snapshot() const {
    std::lock_guard lock(mutex_);
    std::map<std::string, OpSnapshot> out;
    for (const auto& [name, hist] : ops_) {
        OpSnapshot snap;
        snap.count = hist.count;
        snap.max_us = static_cast<double>(hist.max_ns) / 1000.0;
        if (!hist.samples.empty()) {
            std::vector<std::uint64_t> sorted = hist.samples;
            std::sort(sorted.begin(), sorted.end());
            snap.p50_us = percentile_us(sorted, 0.50);
            snap.p99_us = percentile_us(sorted, 0.99);
        }
        out[name] = snap;
    }
    return out;
}

nlohmann::json MetricsRegistry::snapshot_json() const {
    nlohmann::json out = nlohmann::json::object();
    out["enabled"] = enabled_;
    nlohmann::json ops = nlohmann::json::object();
    for (const auto& [name, snap] : snapshot()) {
        ops[name] = {
            {"count", snap.count},
            {"p50_us", snap.p50_us},
            {"p99_us", snap.p99_us},
            {"max_us", snap.max_us},
        };
    }
    out["ops"] = std::move(ops);
    nlohmann::json counters = nlohmann::json::object();
    for (const auto& [name, value] : counters_snapshot()) {
        counters[name] = value;
    }
    // Always advertise ops counters even when zero so watchdogs can rely on keys.
    if (!counters.contains("ws_reconnect_total")) counters["ws_reconnect_total"] = 0;
    if (!counters.contains("deadman_renew_fail")) counters["deadman_renew_fail"] = 0;
    if (!counters.contains("rpc_handler_error")) counters["rpc_handler_error"] = 0;
    if (!counters.contains("http_pool_reuse")) counters["http_pool_reuse"] = 0;
    out["counters"] = std::move(counters);
    out["ws_reconnect_total"] = out["counters"]["ws_reconnect_total"];
    out["deadman_renew_fail"] = out["counters"]["deadman_renew_fail"];
    out["rpc_handler_error"] = out["counters"]["rpc_handler_error"];
    return out;
}

ScopedTimer::ScopedTimer(std::string_view op)
    : op_(op), start_ns_(tsc_now_ns()), active_(MetricsRegistry::instance().enabled()) {}

ScopedTimer::~ScopedTimer() {
    if (!active_) {
        return;
    }
    const std::uint64_t end_ns = tsc_now_ns();
    MetricsRegistry::instance().record_ns(op_, end_ns - start_ns_);
}

}  // namespace stink::gateway
