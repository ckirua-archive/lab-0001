#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace stink::gateway {

struct OpSnapshot {
    std::uint64_t count = 0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

class MetricsRegistry {
  public:
    static MetricsRegistry& instance();

    void record_ns(std::string_view op, std::uint64_t elapsed_ns);
    /** Always-on monotonic counters (independent of STINK_GATEWAY_METRICS). */
    void inc_counter(std::string_view name, std::uint64_t n = 1);
    std::uint64_t counter(std::string_view name) const;
    std::map<std::string, std::uint64_t> counters_snapshot() const;
    std::map<std::string, OpSnapshot> snapshot() const;
    nlohmann::json snapshot_json() const;
    bool enabled() const { return enabled_; }

  private:
    MetricsRegistry();

    struct OpHist {
        std::vector<std::uint64_t> samples;
        std::uint64_t count = 0;
        std::uint64_t max_ns = 0;
    };

    mutable std::mutex mutex_;
    bool enabled_;
    std::map<std::string, OpHist> ops_;
    std::map<std::string, std::uint64_t> counters_;
};

class ScopedTimer {
  public:
    explicit ScopedTimer(std::string_view op);
    ~ScopedTimer();

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

  private:
    std::string op_;
    std::uint64_t start_ns_;
    bool active_;
};

std::uint64_t tsc_now_ns();
std::uint64_t chrono_now_ns();

}  // namespace stink::gateway
