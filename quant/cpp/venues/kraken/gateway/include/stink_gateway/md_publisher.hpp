#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace stink::gateway {

class MdRingPublisher;

/** True when STINK_MD_VIA_GATEWAY=1 (default **off** — Python picows path). */
bool md_via_gateway_enabled();

struct MdTick {
    std::string venue;  // "spot" | "futures"
    std::string symbol;
    double bid{0.0};
    double ask{0.0};
    double mid{0.0};
    std::uint64_t ts_ns{0};
};

/**
 * Phase 13: public market data via gateway WSS + dedicated shm ring.
 * Target gate: p99 local tick-to-strategy wake < 1 ms (see PHASE_HANDOFF.md).
 */
class MdPublisher {
public:
    using TickFn = std::function<void(const MdTick&)>;

    explicit MdPublisher(std::vector<std::string> spot_pairs = {},
                         std::vector<std::string> futures_symbols = {});

    void set_on_tick(TickFn fn) { on_tick_ = std::move(fn); }

    void start();
    void stop();

    ~MdPublisher();

    bool running() const { return running_; }
    std::uint64_t ticks_published() const { return ticks_; }

private:
    void thread_main();
    void publish_tick(const MdTick& tick);

    std::vector<std::string> spot_pairs_;
    std::vector<std::string> futures_symbols_;
    TickFn on_tick_;
    std::unique_ptr<MdRingPublisher> md_ring_;
    std::thread worker_;
    std::uint64_t ticks_{0};
    std::atomic<bool> running_{false};
    bool stopped_{false};
};

/** Parse helpers (unit tests + parity tooling). */
std::optional<MdTick> md_parse_spot_ticker_json(std::string_view json_text,
                                                std::uint64_t fallback_ts_ns = 0);
std::optional<MdTick> md_parse_futures_ticker_json(std::string_view json_text,
                                                   std::uint64_t fallback_ts_ns = 0);

}  // namespace stink::gateway
