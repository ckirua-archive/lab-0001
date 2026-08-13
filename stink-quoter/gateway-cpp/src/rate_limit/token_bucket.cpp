#include "stink_gateway/rate_limiter.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace stink::gateway {

namespace {

using SteadyClock = std::chrono::steady_clock;
using WallClock = std::chrono::system_clock;

constexpr double kWaitDebugS = 0.05;
constexpr double kWaitInfoS = 2.0;
constexpr double kWaitInfoIntervalS = 30.0;

const std::unordered_set<std::string> kPublicVenueAliases = {
    "kraken_public", "spot_public", "futures_public",
};

template <typename Rep, typename Period>
double duration_seconds(std::chrono::duration<Rep, Period> d) {
    return std::chrono::duration<double>(d).count();
}

}  // namespace

BucketConfig public_bucket_config() {
    const double rps = std::max(0.05, getenv_double("STINK_KRAKEN_REST_RPS", 1.0));
    const double burst = std::max(1.0, getenv_double("STINK_KRAKEN_REST_BURST", 3.0));
    const double min_interval = std::max(0.05, 1.0 / rps);
    return BucketConfig{rps, burst, min_interval};
}

BucketConfig private_bucket_config() {
    const double rps = std::max(0.05, getenv_double("STINK_KRAKEN_PRIVATE_REST_RPS", 1.5));
    const double burst = std::max(1.0, getenv_double("STINK_KRAKEN_PRIVATE_REST_BURST", 4.0));
    const double min_interval = std::max(0.05, 1.0 / rps);
    return BucketConfig{rps, burst, min_interval};
}

std::map<std::string, BucketConfig> default_venue_configs() {
    const BucketConfig pub = public_bucket_config();
    const BucketConfig priv = private_bucket_config();
    return {
        {"spot_private", priv},
        {"futures_private", priv},
        {"kraken_public", pub},
        {"spot_public", pub},
        {"futures_public", pub},
    };
}

TokenBucket::TokenBucket(BucketConfig cfg, std::string name)
    : name_(name.empty() ? "bucket" : std::move(name)),
      rate_(cfg.rate),
      burst_(cfg.burst),
      min_interval_(cfg.min_interval),
      tokens_(cfg.burst),
      updated_(Clock::now()),
      last_take_(Clock::time_point{}),
      limited_until_(WallClock::time_point{}),
      last_wait_info_(Clock::time_point{}) {}

void TokenBucket::refill(Clock::time_point now) {
    const double elapsed = std::max(0.0, duration_seconds(now - updated_));
    tokens_ = std::min(burst_, tokens_ + elapsed * rate_);
    updated_ = now;
}

void TokenBucket::log_wait(double waited, std::optional<double> est, bool remote, bool done) {
    const double amount = done ? waited : (est.has_value() ? *est : waited);
    if (amount < kWaitDebugS && !remote) {
        return;
    }

    const auto now = Clock::now();
    const bool heartbeat = duration_seconds(now - last_wait_info_) >= kWaitInfoIntervalS;
    const bool use_info = remote || amount >= kWaitInfoS || heartbeat;
    if (use_info) {
        last_wait_info_ = now;
    }

    std::ostringstream oss;
    if (done) {
        oss << "rate_limiter wait=" << waited << "s venue=" << name_ << " rate=" << rate_
            << " burst=" << burst_;
        if (remote) {
            oss << " (remote cooldown)";
        }
    } else {
        oss << "rate_limiter waiting venue=" << name_ << " est=" << amount << "s ("
            << (remote ? "remote cooldown" : "local pace / cooldown") << ")";
    }

    if (use_info) {
        log_info(oss.str());
    } else {
        log_debug(oss.str());
    }
}

void TokenBucket::note_remote_limit(std::string_view message, double cooldown_s) {
    std::lock_guard lock(mutex_);
    ++hits_;
    last_error_ = std::string(message);
    const auto until =
        WallClock::now() + std::chrono::duration_cast<WallClock::duration>(
                               std::chrono::duration<double>(std::max(0.0, cooldown_s)));
    if (until > limited_until_) {
        limited_until_ = until;
    }
    tokens_ = 0.0;
    updated_ = Clock::now();
}

double TokenBucket::cooldown_remaining() const {
    std::lock_guard lock(mutex_);
    const double rem = duration_seconds(limited_until_ - WallClock::now());
    return std::max(0.0, rem);
}

double TokenBucket::acquire(double tokens, double timeout_s) {
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                              std::chrono::duration<double>(std::max(0.0, timeout_s)));
    double waited = 0.0;
    bool logged_wait = false;
    bool saw_remote = false;

    while (true) {
        double sleep_for = 0.01;
        {
            std::lock_guard lock(mutex_);
            const double remote =
                std::max(0.0, duration_seconds(limited_until_ - WallClock::now()));
            const auto now = Clock::now();
            refill(now);
            const double since = duration_seconds(now - last_take_);
            const double need_gap = std::max(0.0, min_interval_ - since);

            if (remote <= 0.0 && tokens_ >= tokens && need_gap <= 0.0) {
                tokens_ -= tokens;
                last_take_ = now;
                if (waited > kWaitDebugS) {
                    log_wait(waited, std::nullopt, saw_remote, true);
                }
                return waited;
            }

            if (remote > 0.0) {
                saw_remote = true;
            }

            sleep_for = std::max({remote, need_gap, 0.01});
            if (tokens_ < tokens && rate_ > 0.0) {
                sleep_for = std::max(sleep_for, (tokens - tokens_) / rate_);
            }
        }

        if (Clock::now() + std::chrono::duration_cast<Clock::duration>(
                               std::chrono::duration<double>(sleep_for)) > deadline) {
            throw std::runtime_error("rate limiter acquire timeout after " +
                                     std::to_string(timeout_s) + "s venue=" + name_);
        }

        if (!logged_wait && waited + sleep_for > kWaitDebugS) {
            log_wait(waited, waited + sleep_for, saw_remote, false);
            logged_wait = true;
        }

        const double chunk = std::min(sleep_for, 0.25);
        std::this_thread::sleep_for(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(chunk)));
        waited += chunk;
    }
}

BucketSnapshot TokenBucket::snapshot() {
    std::lock_guard lock(mutex_);
    refill(Clock::now());
    BucketSnapshot snap;
    snap.tokens = std::round(tokens_ * 1000.0) / 1000.0;
    snap.burst = burst_;
    snap.rate = rate_;
    snap.hits = hits_;
    snap.cooldown_remaining =
        std::max(0.0, duration_seconds(limited_until_ - WallClock::now()));
    snap.last_error = last_error_;
    snap.name = name_;
    return snap;
}

VenueRateLimiter::VenueRateLimiter(const std::map<std::string, BucketConfig>* venues) {
    const std::map<std::string, BucketConfig> defaults = default_venue_configs();
    const auto& cfgs = venues != nullptr ? *venues : defaults;

    for (const auto& [name, cfg] : cfgs) {
        if (kPublicVenueAliases.contains(name)) {
            if (public_bucket_ == nullptr) {
                auto bucket = std::make_unique<TokenBucket>(cfg, "kraken_public");
                public_bucket_ = bucket.get();
                owned_.emplace("kraken_public", std::move(bucket));
            }
            buckets_[name] = public_bucket_;
        } else {
            auto bucket = std::make_unique<TokenBucket>(cfg, name);
            buckets_[name] = bucket.get();
            owned_.emplace(name, std::move(bucket));
        }
    }

    if (public_bucket_ == nullptr) {
        auto bucket = std::make_unique<TokenBucket>(public_bucket_config(), "kraken_public");
        public_bucket_ = bucket.get();
        owned_.emplace("kraken_public", std::move(bucket));
    }

    for (const auto& alias : kPublicVenueAliases) {
        buckets_.try_emplace(alias, public_bucket_);
    }
}

TokenBucket& VenueRateLimiter::bucket(std::string_view venue) {
    const std::string key(venue);
    if (auto it = buckets_.find(key); it != buckets_.end()) {
        return *it->second;
    }

    if (kPublicVenueAliases.contains(key)) {
        buckets_[key] = public_bucket_;
        return *public_bucket_;
    }

    auto bucket = std::make_unique<TokenBucket>(BucketConfig{}, key);
    TokenBucket* ptr = bucket.get();
    owned_.emplace(key, std::move(bucket));
    buckets_[key] = ptr;
    return *ptr;
}

double VenueRateLimiter::acquire(std::string_view venue, double tokens, double timeout_s) {
    return bucket(venue).acquire(tokens, timeout_s);
}

std::map<std::string, BucketSnapshot> VenueRateLimiter::status() {
    std::map<std::string, BucketSnapshot> out;
    for (const auto& [name, bucket] : buckets_) {
        out[name] = bucket->snapshot();
    }
    return out;
}

}  // namespace stink::gateway
