#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace stink::gateway {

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

BucketConfig public_bucket_config();
BucketConfig private_bucket_config();
std::map<std::string, BucketConfig> default_venue_configs();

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
    WallClock::time_point limited_until_;
    std::int64_t hits_ = 0;
    std::string last_error_;
    Clock::time_point last_wait_info_;
};

class VenueRateLimiter {
  public:
    explicit VenueRateLimiter(const std::map<std::string, BucketConfig>* venues = nullptr);

    TokenBucket& bucket(std::string_view venue);
    double acquire(std::string_view venue, double tokens = 1.0, double timeout_s = 60.0);
    std::map<std::string, BucketSnapshot> status();

  private:
    std::unordered_map<std::string, TokenBucket*> buckets_;
    std::unordered_map<std::string, std::unique_ptr<TokenBucket>> owned_;
    TokenBucket* public_bucket_ = nullptr;
};

}  // namespace stink::gateway
