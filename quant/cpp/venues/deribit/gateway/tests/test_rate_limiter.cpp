#include "deribit_gateway/rate_limiter.hpp"

#include <cassert>
#include <chrono>
#include <iostream>

int main() {
  using namespace deribit::gateway;

  assert(VenueRateLimiter::bucket_for_method("private/buy") == "matching");
  assert(VenueRateLimiter::bucket_for_method("private/cancel_all") == "matching");
  assert(VenueRateLimiter::bucket_for_method("private/get_positions") == "private");
  assert(VenueRateLimiter::bucket_for_method("private/subscribe").empty());
  assert(VenueRateLimiter::bucket_for_method("public/subscribe").empty());

  BucketConfig cfg;
  cfg.rate = 1000.0;
  cfg.burst = 100.0;
  cfg.min_interval = 0.0;
  TokenBucket bucket(cfg, "test");
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 50; ++i) {
    bucket.acquire(1.0, 5.0);
  }
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  assert(elapsed < 4.0);

  VenueRateLimiter lim;
  lim.acquire("matching", 1.0, 5.0);
  const auto st = lim.status();
  assert(st.count("matching") == 1);
  assert(st.count("private") == 1);

  std::cout << "test_rate_limiter ok elapsed=" << elapsed << "s\n";
  return 0;
}
