#include "stink_gateway/shm_ring.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
void require(bool c, const char* m) {
    if (!c) throw std::runtime_error(m);
}
}  // namespace

int main() {
    stink::gateway::SpscRing::Config cfg;
    cfg.name = "/stink_gateway_test_ring";
    cfg.slot_count = 16;
    cfg.slot_size = 512;

    {
        stink::gateway::SpscRing producer(cfg, true);
        stink::gateway::SpscRing consumer(cfg, false);

        const std::uint64_t ts = 42'000'000'000ULL;
        require(producer.encode_ping_req(ts, /*corr_id=*/99), "encode publish");

        const auto req = consumer.try_consume_ping_req();
        require(req.has_value(), "consume");
        require(req->timestamp_ns == ts, "ts");
        require(req->corr_id == 99, "corr");
    }

    stink::gateway::SpscRing::unlink(cfg.name);

    // Cross-process futex wake: child waits, parent publishes after attach.
    {
        cfg.name = "/stink_gateway_test_ring_xproc";
        stink::gateway::SpscRing::unlink(cfg.name);

        const pid_t pid = fork();
        require(pid >= 0, "fork");

        if (pid == 0) {
            try {
                stink::gateway::SpscRing consumer(cfg, false);
                const auto t0 = std::chrono::steady_clock::now();
                require(consumer.wait_readable(std::chrono::milliseconds(500)), "child wait");
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
                require(ms < 200, "cross-process wake too slow");
                const auto req = consumer.try_consume_ping_req();
                require(req.has_value(), "child consume");
                require(req->corr_id == 7, "child corr");
            } catch (...) {
                _exit(2);
            }
            _exit(0);
        }

        // Parent: create ring, give child time to attach, publish.
        stink::gateway::SpscRing producer(cfg, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        require(producer.encode_ping_req(1, /*corr_id=*/7), "parent publish");

        int status = 0;
        require(waitpid(pid, &status, 0) == pid, "waitpid");
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child failed cross-process wake");

        stink::gateway::SpscRing::unlink(cfg.name);
    }

    std::cout << "test_shm_ring ok\n";
    return 0;
}
