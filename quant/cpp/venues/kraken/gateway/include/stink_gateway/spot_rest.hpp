#pragma once

#include "stink_gateway/types.hpp"

#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace stink::gateway {

/** Load KRAKEN_SPOT_KEY/SECRET then KRAKEN_KEY/SECRET from the environment. */
std::pair<std::string, std::string> load_spot_credentials();

class KrakenSpotRest {
public:
    static constexpr const char* kApiHost = "https://api.kraken.com";
    static constexpr const char* kUserAgent = "stink-quoter-gateway-cpp/0.1";

    KrakenSpotRest(std::optional<std::string> api_key = std::nullopt,
                   std::optional<std::string> api_secret = std::nullopt,
                   double timeout_s = 20.0,
                   AcquireFn acquire_fn = {},
                   RateLimitHook on_rate_limit = {});

    const std::string& api_key() const { return api_key_; }

    // --- private REST ---
    nlohmann::json balance();
    nlohmann::json open_orders();
    nlohmann::json query_orders(const std::vector<std::string>& txids);
    nlohmann::json add_order(const nlohmann::json& params);
    nlohmann::json add_market_order(const nlohmann::json& params);
    nlohmann::json cancel_order(const std::string& txid = "",
                                const std::string& cl_ord_id = "");
    nlohmann::json cancel_all();
    /** Spot REST dead-man (CancelAllOrdersAfter). timeout_s=0 disarms. */
    nlohmann::json cancel_all_orders_after(int timeout_s);
    nlohmann::json get_websockets_token();

    // --- public REST ---
    nlohmann::json asset_pairs(const std::vector<std::string>& pairs = {});
    nlohmann::json ticker(const std::string& pair);
    nlohmann::json ohlc(const std::string& pair, int interval = 1, std::optional<int> since = std::nullopt);
    nlohmann::json trades(const std::string& pair, const std::string& since = "");

    void set_acquire_fn(AcquireFn fn) { acquire_fn_ = std::move(fn); }
    void set_on_rate_limit(RateLimitHook fn) { on_rate_limit_ = std::move(fn); }

private:
    nlohmann::json query_private(const std::string& path, const nlohmann::json& data = {});
    nlohmann::json public_get(const std::string& path, const std::map<std::string, std::string>& params = {});

    std::string next_nonce();
    void bump_nonce(std::int64_t jump = 1'000'000'000LL);
    std::string sign(const std::string& path, const std::string& postdata, const std::string& nonce) const;

    static bool is_rate_limit_error(const std::string& msg);
    static bool is_invalid_nonce_error(const std::string& msg);
    static bool is_transient_error(const std::string& msg);

    std::string api_key_;
    std::vector<unsigned char> secret_;
    double timeout_s_;
    AcquireFn acquire_fn_;
    RateLimitHook on_rate_limit_;
    std::mutex nonce_mutex_;
    std::int64_t nonce_last_{0};
    std::string nonce_path_;
};

}  // namespace stink::gateway
