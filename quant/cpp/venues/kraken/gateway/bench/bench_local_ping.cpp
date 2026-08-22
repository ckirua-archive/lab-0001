#include "stink_gateway/handlers.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/rpc.hpp"
#include "stink_gateway/sbe_ping.hpp"
#include "stink_gateway/server.hpp"
#include "stink_gateway/shm_ring.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(p * (v.size() - 1));
    return v[i];
}

}  // namespace

int main(int argc, char** argv) {
    using namespace stink::gateway;
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 2000;

    // --- SBE ping microbench ---
    {
        std::vector<double> us;
        us.reserve(iters);
        alignas(8) std::byte buf[64];
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            sbe::encode_ping_req(buf, sbe::PingReq{.corr_id = static_cast<std::uint64_t>(i),
                                                    .timestamp_ns = static_cast<std::uint64_t>(i)});
            auto decoded = sbe::decode_ping_req(buf);
            (void)decoded;
            auto t1 = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::printf("sbe_ping_encode_decode  n=%d  p50=%.3fµs  p99=%.3fµs  max=%.3fµs\n", iters,
                    percentile(us, 0.50), percentile(us, 0.99), percentile(us, 1.0));
    }

    // --- shm+SBE ---
    {
        SpscRing::Config cfg;
        cfg.name = "stink_bench_ping_" + std::to_string(::getpid());
        SpscRing ring(cfg, /*create=*/true);
        std::vector<double> us;
        us.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            assert(ring.encode_ping_req(static_cast<std::uint64_t>(i)));
            auto got = ring.try_consume_ping_req();
            assert(got.has_value());
            auto t1 = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::printf("shm_sbe_ping  n=%d  p50=%.3fµs  p99=%.3fµs  max=%.3fµs\n", iters,
                    percentile(us, 0.50), percentile(us, 0.99), percentile(us, 1.0));
        std::printf("  target: shm+SBE p99 < 5–10µs (phase 2)\n");
    }

    // --- JSON-RPC local ping via Unix socket ---
    {
        std::string sock = "/tmp/stink-gw-bench-" + std::to_string(::getpid()) + ".sock";
        ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
        ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
        ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);
        GatewayServer server("unix://" + sock, std::make_unique<GatewayHandlers>(false, 90));
        std::thread th([&] {
            try {
                server.bind();
                server.serve_forever();
            } catch (...) {
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::perror("connect");
            server.stop();
            th.join();
            return 1;
        }
        std::vector<double> us;
        us.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto req = encode_request("ping", {}, i);
            auto t0 = std::chrono::steady_clock::now();
            ::send(fd, req.data(), req.size(), 0);
            char buf[512];
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            auto t1 = std::chrono::steady_clock::now();
            if (n <= 0) break;
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        ::close(fd);
        server.stop();
        th.join();
        if (!us.empty()) {
            std::printf("jsonrpc_unix_ping  n=%zu  p50=%.3fµs  p99=%.3fµs  max=%.3fµs\n", us.size(),
                        percentile(us, 0.50), percentile(us, 0.99), percentile(us, 1.0));
            std::printf("  target: JSON-RPC p99 < 100µs (phase 1)\n");
        }
        ::unlink(sock.c_str());
    }
    return 0;
}
