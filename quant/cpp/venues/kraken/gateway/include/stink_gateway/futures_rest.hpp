#pragma once

#include "stink_gateway/types.hpp"

#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace stink::gateway {

struct FutInstrumentMeta {
    std::string symbol;
    double tick_size{0.01};
    int size_decimals{4};
    double contract_size{1.0};
    double initial_margin{0.01};
    bool tradeable{false};
};

/** Load KRAKEN_KEY/SECRET then FUTURES variants from the environment. */
std::pair<std::string, std::string> load_futures_credentials();

class KrakenFuturesRest {
public:
    static constexpr const char* kHost = "https://futures.kraken.com";
    static constexpr const char* kUserAgent = "stink-quoter-gateway-cpp/0.1";

    KrakenFuturesRest(std::optional<std::string> api_key = std::nullopt,
                      std::optional<std::string> api_secret = std::nullopt,
                      double timeout_s = 25.0,
                      AcquireFn acquire_fn = {},
                      RateLimitHook on_rate_limit = {});

    // --- private ---
    nlohmann::json flex_margin();
    nlohmann::json open_positions();
    nlohmann::json open_orders();
    nlohmann::json fills(const std::string& last_fill_time = "");
    nlohmann::json send_order(const nlohmann::json& params);
    nlohmann::json edit_order(const nlohmann::json& params);
    nlohmann::json cancel_order(const std::string& order_id = "",
                                const std::string& cli_ord_id = "");
    nlohmann::json cancel_all_orders(const std::string& symbol = "");
    nlohmann::json cancel_all_orders_after(int timeout_s);

    // --- public ---
    nlohmann::json instruments();
    nlohmann::json tickers();
    nlohmann::json history(const std::string& symbol);
    /** Charts API candles → list of {ts,open,high,low,close,volume,n_trades}. */
    nlohmann::json ohlc(const std::string& symbol,
                        int lookback_m = 200,
                        const std::string& resolution = "1m");
    std::map<std::string, FutInstrumentMeta> instrument_meta(const std::vector<std::string>& symbols);

    void set_acquire_fn(AcquireFn fn) { acquire_fn_ = std::move(fn); }
    void set_on_rate_limit(RateLimitHook fn) { on_rate_limit_ = std::move(fn); }

private:
    nlohmann::json request(const std::string& method,
                           const std::string& url_path,
                           const nlohmann::json& params = {},
                           bool priv = false);

    std::string next_nonce();
    std::string sign(const std::string& postdata, const std::string& nonce, const std::string& url_path) const;

    static nlohmann::json json_params(const nlohmann::json& params);

    std::string api_key_;
    std::string api_secret_;
    double timeout_s_;
    AcquireFn acquire_fn_;
    RateLimitHook on_rate_limit_;
    std::int64_t last_nonce_{0};
};

/** Normalize Kraken Futures charts `/api/charts/v1/...` payload to OHLC bar list. */
nlohmann::json normalize_charts_ohlc(const nlohmann::json& payload);

/** Build ``POST /editorder`` body: orderId or cliOrdId, size, limitPrice, qtyMode=RELATIVE.
 *  Rejects missing identity. Does not forward postOnly (venue inherits it). */
nlohmann::json build_edit_order_params(const nlohmann::json& params);

}  // namespace stink::gateway
