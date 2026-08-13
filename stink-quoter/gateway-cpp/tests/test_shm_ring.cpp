#include "stink_gateway/shm_ring.hpp"

#include <cassert>
#include <iostream>

#include <sys/mman.h>

int main() {
    stink::gateway::SpscRing::Config cfg;
    cfg.name = "/stink_gateway_test_ring";
    cfg.slot_count = 16;
    cfg.slot_size = 512;

    {
        stink::gateway::SpscRing producer(cfg, true);
        stink::gateway::SpscRing consumer(cfg, false);

        const std::uint64_t ts = 42'000'000'000ULL;
        assert(producer.encode_ping_req(ts));

        const auto req = consumer.try_consume_ping_req();
        assert(req.has_value());
        assert(req->timestamp_ns == ts);
    }

    shm_unlink(cfg.name.c_str());

    std::cout << "test_shm_ring ok\n";
    return 0;
}
