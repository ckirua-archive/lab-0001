#pragma once

/** Venue-local token bucket (Kraken-style). Gates costed private WS RPCs only. */

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace deribit::gateway {

struct BucketConfig {
  double rate = 5.0;
  double burst = 10.0;
  double min_interval = 0.05;
};

struct BucketSnapshot {
  double tokens = 0.0;
  double burst = 0.0;
  double rate = 0.0;
  std::int64_t hits = 0;
  double cooldown_remaining = 0.0;
  std::string last_error;
  std::string name;
};

BucketConfig matching_bucket_config();
BucketConfig private_bucket_config();

class TokenBucket {
 public:
  explicit TokenBucket(BucketConfig cfg, std::string name = "");

  void note_remote_limit(std::string_view message, double cooldown_s);
  double cooldown_remaining() const;
  double acquire(double tokens = 1.0, double timeout_s = 60.0);
  BucketSnapshot snapshot();

  const std::string& name() const { return name_; }

 private:
  using Clock = std::chrono::steady_clock;
  using WallClock = std::chrono::system_clock;

  void refill(Clock::time_point now);
  void log_wait(double waited, std::optional<double> est, bool remote, bool done);

  std::string name_;
  double rate_;
  double burst_;
  double min_interval_;
  double tokens_;
  Clock::time_point updated_;
  Clock::time_point last_take_;
  mutable std::mutex mutex_;
  WallClock::time_point limited_until_{};
  std::int64_t hits_ = 0;
  std::string last_error_;
  Clock::time_point last_wait_info_{};
};

/** Named buckets: "matching" (OE) and "private" (non-matching private RPCs). */
class VenueRateLimiter {
 public:
  VenueRateLimiter();

  TokenBucket& bucket(std::string_view name);
  double acquire(std::string_view name, double tokens = 1.0, double timeout_s = 60.0);
  std::map<std::string, BucketSnapshot> status();

  /** Classify a Deribit JSON-RPC method; empty -> do not gate. */
  static std::string_view bucket_for_method(std::string_view method);

 private:
  std::unordered_map<std::string, std::unique_ptr<TokenBucket>> owned_;
  std::unordered_map<std::string, TokenBucket*> buckets_;
};

}  // namespace deribit::gateway
