#include "deribit_gateway/rate_limiter.hpp"

#include "deribit_gateway/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace deribit::gateway {
namespace {

using SteadyClock = std::chrono::steady_clock;
using WallClock = std::chrono::system_clock;

constexpr double kWaitDebugS = 0.05;
constexpr double kWaitInfoS = 2.0;
constexpr double kWaitInfoIntervalS = 30.0;

template <typename Rep, typename Period>
double duration_seconds(std::chrono::duration<Rep, Period> d) {
  return std::chrono::duration<double>(d).count();
}

double getenv_gw_double(std::string_view suffix, double default_value) {
  const std::string key = std::string("DERIBIT_GATEWAY_") + std::string(suffix);
  if (auto v = getenv_string(key)) {
    try {
      return std::stod(*v);
    } catch (...) {
      return default_value;
    }
  }
  return default_value;
}

void log_rl(bool info, const std::string& msg) {
  std::fprintf(stderr, "[deribit-gateway-cpp] %s%s\n", info ? "" : "(debug) ", msg.c_str());
}

const std::unordered_set<std::string> kMatchingMethods = {
    "private/buy",
    "private/sell",
    "private/edit",
    "private/edit_by_label",
    "private/cancel",
    "private/cancel_by_label",
    "private/cancel_all",
    "private/cancel_all_by_instrument",
    "private/cancel_all_by_currency",
    "private/cancel_all_by_kind_or_type",
    "private/close_position",
};

}  // namespace

BucketConfig matching_bucket_config() {
  const double rps = std::max(0.05, getenv_gw_double("MATCHING_RPS", 4.0));
  const double burst = std::max(1.0, getenv_gw_double("MATCHING_BURST", 10.0));
  const double min_interval = std::max(0.0, getenv_gw_double("MATCHING_MIN_INTERVAL", 1.0 / rps));
  return BucketConfig{rps, burst, min_interval};
}

BucketConfig private_bucket_config() {
  const double rps = std::max(0.05, getenv_gw_double("PRIVATE_RPS", 8.0));
  const double burst = std::max(1.0, getenv_gw_double("PRIVATE_BURST", 20.0));
  const double min_interval = std::max(0.0, getenv_gw_double("PRIVATE_MIN_INTERVAL", 1.0 / rps));
  return BucketConfig{rps, burst, min_interval};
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
  log_rl(use_info, oss.str());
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
  return std::max(0.0, duration_seconds(limited_until_ - WallClock::now()));
}

double TokenBucket::acquire(double tokens, double timeout_s) {
  const auto deadline =
      Clock::now() + std::chrono::duration_cast<Clock::duration>(
                         std::chrono::duration<double>(std::max(0.0, timeout_s)));
  double waited = 0.0;
  bool logged_wait = false;
  bool saw_remote = false;

  while (true) {
    double sleep_for = 0.01;
    {
      std::lock_guard lock(mutex_);
      const double remote = std::max(0.0, duration_seconds(limited_until_ - WallClock::now()));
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
                           std::chrono::duration<double>(sleep_for)) >
        deadline) {
      throw std::runtime_error("rate limiter acquire timeout after " + std::to_string(timeout_s) +
                               "s venue=" + name_);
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
  snap.cooldown_remaining = std::max(0.0, duration_seconds(limited_until_ - WallClock::now()));
  snap.last_error = last_error_;
  snap.name = name_;
  return snap;
}

VenueRateLimiter::VenueRateLimiter() {
  auto matching = std::make_unique<TokenBucket>(matching_bucket_config(), "matching");
  buckets_["matching"] = matching.get();
  owned_.emplace("matching", std::move(matching));

  auto priv = std::make_unique<TokenBucket>(private_bucket_config(), "private");
  buckets_["private"] = priv.get();
  owned_.emplace("private", std::move(priv));
}

TokenBucket& VenueRateLimiter::bucket(std::string_view name) {
  const std::string key(name);
  if (auto it = buckets_.find(key); it != buckets_.end()) {
    return *it->second;
  }
  auto b = std::make_unique<TokenBucket>(BucketConfig{}, key);
  TokenBucket* ptr = b.get();
  owned_.emplace(key, std::move(b));
  buckets_[key] = ptr;
  return *ptr;
}

double VenueRateLimiter::acquire(std::string_view name, double tokens, double timeout_s) {
  return bucket(name).acquire(tokens, timeout_s);
}

std::map<std::string, BucketSnapshot> VenueRateLimiter::status() {
  std::map<std::string, BucketSnapshot> out;
  for (const auto& [name, b] : buckets_) {
    out[name] = b->snapshot();
  }
  return out;
}

std::string_view VenueRateLimiter::bucket_for_method(std::string_view method) {
  if (kMatchingMethods.contains(std::string(method))) {
    return "matching";
  }
  if (method.rfind("private/", 0) == 0) {
    if (method == "private/subscribe" || method == "private/unsubscribe" ||
        method == "private/enable_cancel_on_disconnect" ||
        method == "private/disable_cancel_on_disconnect") {
      return {};
    }
    return "private";
  }
  return {};
}

}  // namespace deribit::gateway
