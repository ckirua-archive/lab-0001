#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace stink::gateway {

/** Env ``STINK_SPOT_WS_TRADING`` — default **off** (safe). */
bool spot_ws_trading_enabled();

/** Map REST altname (``XBTUSDC``) / slash pair to Spot WS v2 symbol (``BTC/USDC``). */
std::string rest_altname_to_ws_symbol(const std::string& altname);

/**
 * Build WS v2 ``add_order`` params from gateway/REST-shaped fields
 * (``pair``, ``type``, ``volume``, ``price``, ``ordertype``, ``cl_ord_id``, …).
 * Inserts ``token``. Does not include ``req_id`` / ``method``.
 */
nlohmann::json build_ws_add_order_params(const nlohmann::json& rest_like, const std::string& token);

/**
 * Normalize gateway / python kwargs into Kraken REST ``AddOrder`` form
 * (``type``, ``ordertype``, strip ``validate=false``, drop WS-only keys).
 */
nlohmann::json normalize_rest_add_order_params(const nlohmann::json& gateway_like,
                                               const std::string& default_ordertype = "limit");

/** Build WS v2 ``cancel_order`` params from txid and/or cl_ord_id. */
nlohmann::json build_ws_cancel_order_params(const std::string& txid,
                                            const std::string& cl_ord_id,
                                            const std::string& token);

nlohmann::json build_ws_cancel_all_params(const std::string& token);

nlohmann::json build_ws_cancel_after_params(int timeout_s, const std::string& token);

/**
 * Normalize a WS v2 method response into a REST-compatible result for strategies
 * (e.g. ``txid`` array for add_order). Throws if ``success`` is false.
 * Adds ``via": "ws"``.
 */
nlohmann::json normalize_ws_trading_response(const nlohmann::json& ws_msg);

}  // namespace stink::gateway
