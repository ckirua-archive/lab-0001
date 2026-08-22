#pragma once

#include "stink_gateway/futures_private_ws.hpp"
#include "stink_gateway/futures_rest.hpp"
#include "stink_gateway/rate_limiter.hpp"
#include "stink_gateway/spot_private_ws.hpp"
#include "stink_gateway/spot_rest.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>

namespace stink::gateway {

class GatewayHandlers {
public:
    explicit GatewayHandlers(bool own_deadman = true, int deadman_default_s = 90);

    ~GatewayHandlers();

    void start_background();
    void shutdown();

    nlohmann::json dispatch(const std::string& method, const nlohmann::json& params);

    VenueRateLimiter& limiter() { return limiter_; }

private:
    nlohmann::json ping(const nlohmann::json&);
    nlohmann::json health(const nlohmann::json&);
    nlohmann::json metrics(const nlohmann::json&);
    nlohmann::json rate_status(const nlohmann::json&);

    nlohmann::json spot_balance(const nlohmann::json&);
    nlohmann::json spot_open_orders(const nlohmann::json&);
    nlohmann::json spot_query_orders(const nlohmann::json&);
    nlohmann::json spot_add_order(const nlohmann::json&);
    nlohmann::json spot_add_market_order(const nlohmann::json&);
    nlohmann::json spot_cancel_order(const nlohmann::json&);
    nlohmann::json spot_cancel_all(const nlohmann::json&);
    nlohmann::json spot_cancel_after(const nlohmann::json&);
    nlohmann::json spot_asset_pairs(const nlohmann::json&);
    nlohmann::json spot_rate_limit(const nlohmann::json&);
    nlohmann::json spot_ticker(const nlohmann::json&);
    nlohmann::json spot_ohlc(const nlohmann::json&);
    nlohmann::json spot_trades(const nlohmann::json&);
    nlohmann::json spot_fills_since(const nlohmann::json&);
    nlohmann::json spot_private_ws_status(const nlohmann::json&);

    nlohmann::json fut_flex_margin(const nlohmann::json&);
    nlohmann::json fut_open_positions(const nlohmann::json&);
    nlohmann::json fut_open_orders(const nlohmann::json&);
    nlohmann::json fut_send_order(const nlohmann::json&);
    nlohmann::json fut_edit_order(const nlohmann::json&);
    nlohmann::json fut_cancel_order(const nlohmann::json&);
    nlohmann::json fut_cancel_all(const nlohmann::json&);
    nlohmann::json fut_deadman_once(const nlohmann::json&);
    nlohmann::json fut_arm_deadman(const nlohmann::json&);
    nlohmann::json fut_disarm_deadman(const nlohmann::json&);
    nlohmann::json fut_instrument_meta(const nlohmann::json&);
    nlohmann::json fut_fills(const nlohmann::json&);
    nlohmann::json fut_fills_since(const nlohmann::json&);
    nlohmann::json fut_account_log_since(const nlohmann::json&);
    nlohmann::json fut_private_ws_status(const nlohmann::json&);
    nlohmann::json fut_rate_limit(const nlohmann::json&);
    nlohmann::json fut_tickers(const nlohmann::json&);
    nlohmann::json fut_ohlc(const nlohmann::json&);
    nlohmann::json fut_history(const nlohmann::json&);
    nlohmann::json fut_spot_proxy(const nlohmann::json&);

    KrakenSpotRest& spot();
    KrakenFuturesRest& futures();

    void start_futures_ws();
    void start_spot_ws();
    void deadman_loop();
    void invalidate_spot_oo();
    void invalidate_fut_oo();

    VenueRateLimiter limiter_;
    bool own_deadman_;
    int deadman_default_s_;

    std::unique_ptr<KrakenSpotRest> spot_;
    std::unique_ptr<KrakenFuturesRest> fut_;
    std::unique_ptr<FuturesPrivateWs> fut_ws_;
    std::unique_ptr<SpotPrivateWs> spot_ws_;
    bool enable_fut_ws_{true};
    bool enable_spot_ws_{true};

    std::mutex deadman_mu_;
    int deadman_s_{0};
    bool deadman_armed_{false};
    std::atomic<bool> deadman_stop_{false};
    std::thread deadman_thread_;

    std::mutex oo_mu_;
    std::optional<nlohmann::json> oo_cache_;
    double oo_cache_ts_{0.0};
    double oo_ttl_s_{3.0};

    std::mutex fut_oo_mu_;
    std::optional<nlohmann::json> fut_oo_cache_;
    double fut_oo_cache_ts_{0.0};
    double fut_oo_ttl_s_{3.0};

    double started_{0.0};
    std::atomic<bool> shutting_down_{false};
};

}  // namespace stink::gateway
