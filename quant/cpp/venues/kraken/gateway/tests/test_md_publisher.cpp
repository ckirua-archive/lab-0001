#include "stink_gateway/md_publisher.hpp"
#include "stink_gateway/md_shm_ring.hpp"
#include "stink_gateway/shm_ring.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {

void require(bool c, const char* m) {
    if (!c) throw std::runtime_error(m);
}

}  // namespace

int main() {
    using stink::gateway::MdPublisher;
    using stink::gateway::MdRingConsumer;
    using stink::gateway::MdRingPublisher;
    using stink::gateway::MdTick;
    using stink::gateway::md_parse_futures_ticker_json;
    using stink::gateway::md_parse_spot_ticker_json;
    using stink::gateway::md_via_gateway_enabled;

    ::unsetenv("STINK_MD_VIA_GATEWAY");
    require(!md_via_gateway_enabled(), "md default off");

    const char* spot_json = R"({"channel":"ticker","data":[{"symbol":"XBT/USD","bid":100.0,"ask":101.0,"last":100.5}]})";
    auto spot = md_parse_spot_ticker_json(spot_json, 1);
    require(spot.has_value(), "spot parse");
    require(spot->mid == 100.5, "spot mid");

    const char* fut_json = R"({"feed":"ticker","product_id":"PF_XBTUSD","bid":95000.0,"ask":95001.0})";
    auto fut = md_parse_futures_ticker_json(fut_json, 1);
    require(fut.has_value(), "fut parse");
    require(fut->symbol == "PF_XBTUSD", "fut symbol");

    const std::string ring = "stink_gateway_md_test_" + std::to_string(::getpid());
    stink::gateway::MdRingConfig cfg;
    cfg.name = ring;
    cfg.slot_count = 16;

    {
        MdRingPublisher pub(cfg);
        require(pub.start(), "pub start");
        MdRingConsumer cons(cfg);
        require(cons.attach(), "cons attach");
        MdTick tick;
        tick.venue = "spot";
        tick.symbol = "XBT/USD";
        tick.bid = 100.0;
        tick.ask = 101.0;
        tick.mid = 100.5;
        tick.ts_ns = 99;
        require(pub.try_publish(tick), "publish");
        auto got = cons.try_consume();
        require(got.has_value(), "consume");
        require(got->symbol == tick.symbol, "cons symbol");
        pub.stop();
        stink::gateway::SpscRing::unlink(ring);
    }

    ::setenv("STINK_GATEWAY_MD_RING_NAME", ring.c_str(), 1);
    int cb_ticks = 0;
    MdPublisher pub({}, {});
    pub.set_on_tick([&](const MdTick&) { ++cb_ticks; });
    pub.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    pub.stop();
    stink::gateway::SpscRing::unlink(ring);

    std::cout << "test_md_publisher ok (ring+scaffold ticks=" << cb_ticks << ")\n";
    return 0;
}
