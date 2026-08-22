#include "stink_gateway/rate_limiter.hpp"

#include <cassert>
#include <chrono>
#include <iostream>

int main() {
    stink::gateway::BucketConfig cfg;
    cfg.rate = 1000.0;
    cfg.burst = 100.0;
    cfg.min_interval = 0.0;

    std::map<std::string, stink::gateway::BucketConfig> venues{
        {"spot_private", cfg},
        {"futures_private", cfg},
        {"kraken_public", cfg},
        {"spot_public", cfg},
        {"futures_public", cfg},
    };

    stink::gateway::VenueRateLimiter limiter(&venues);

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i) {
        limiter.acquire("spot_public", 1.0, 5.0);
    }
    const auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    assert(elapsed < 4.0);

    auto& pub = limiter.bucket("spot_public");
    auto& alias = limiter.bucket("futures_public");
    assert(&pub == &alias);

    const auto status = limiter.status();
    assert(status.contains("kraken_public"));

    std::cout << "test_rate_limiter ok elapsed=" << elapsed << "s\n";
    return 0;
}
