#include "hip3_gateway/handlers.hpp"

#include "hip3_gateway/env.hpp"

#include <cstdio>
#include <utility>

namespace hip3::gateway {
namespace {

int require_int(const nlohmann::json& params, const char* key) {
  if (!params.contains(key)) {
    throw RpcError(-32602, std::string(key) + " required");
  }
  const auto& v = params.at(key);
  if (v.is_number_integer()) return v.get<int>();
  if (v.is_number_unsigned()) return static_cast<int>(v.get<unsigned>());
  if (v.is_number_float()) return static_cast<int>(v.get<double>());
  if (v.is_string()) {
    try {
      return std::stoi(v.get<std::string>());
    } catch (...) {
    }
  }
  throw RpcError(-32602, std::string(key) + " must be int");
}

std::int64_t require_i64(const nlohmann::json& params, const char* key) {
  if (!params.contains(key)) {
    throw RpcError(-32602, std::string(key) + " required");
  }
  const auto& v = params.at(key);
  if (v.is_number_integer()) return v.get<std::int64_t>();
  if (v.is_number_unsigned()) return static_cast<std::int64_t>(v.get<std::uint64_t>());
  if (v.is_number_float()) return static_cast<std::int64_t>(v.get<double>());
  if (v.is_string()) {
    try {
      return std::stoll(v.get<std::string>());
    } catch (...) {
    }
  }
  throw RpcError(-32602, std::string(key) + " must be int");
}

double require_double(const nlohmann::json& params, const char* key) {
  if (!params.contains(key)) {
    throw RpcError(-32602, std::string(key) + " required");
  }
  const auto& v = params.at(key);
  if (v.is_number()) return v.get<double>();
  if (v.is_string()) {
    try {
      return std::stod(v.get<std::string>());
    } catch (...) {
    }
  }
  throw RpcError(-32602, std::string(key) + " must be number");
}

bool require_bool(const nlohmann::json& params, const char* key) {
  if (!params.contains(key)) {
    throw RpcError(-32602, std::string(key) + " required");
  }
  const auto& v = params.at(key);
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) return v.get<int>() != 0;
  if (v.is_string()) {
    const auto s = v.get<std::string>();
    if (s == "1" || s == "true" || s == "True" || s == "TRUE") return true;
    if (s == "0" || s == "false" || s == "False" || s == "FALSE") return false;
  }
  throw RpcError(-32602, std::string(key) + " must be bool");
}

bool opt_bool(const nlohmann::json& params, const char* key, bool def) {
  if (!params.contains(key)) return def;
  const auto& v = params.at(key);
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) return v.get<int>() != 0;
  return def;
}

std::string opt_string(const nlohmann::json& params, const char* key, std::string def) {
  if (!params.contains(key) || !params.at(key).is_string()) return def;
  return params.at(key).get<std::string>();
}

}  // namespace

GatewayHandlers::GatewayHandlers(std::shared_ptr<HlHttp> http) : http_(std::move(http)) {
  if (!http_) {
    http_ = std::make_shared<HlHttp>();
  }
  if (auto key = hip3::load_agent_key_from_env()) {
    try {
      signer_ = std::make_shared<HlSigner>(*key);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[hip3-gateway-cpp] HL_AGENT_KEY present but invalid: %s\n", ex.what());
    }
  }
}

void GatewayHandlers::start_background() {
  if (ws_) {
    ws_->start();
  }
}

void GatewayHandlers::shutdown() {
  if (ws_) {
    ws_->stop();
  }
}

nlohmann::json GatewayHandlers::dispatch(const std::string& method, const nlohmann::json& params) {
  if (method == "ping") {
    return handle_ping(params);
  }
  if (method == "health") {
    return handle_health(params);
  }
  if (method == "info") {
    return handle_info(params);
  }
  if (method == "instruments") {
    return handle_instruments(params);
  }
  if (method == "bbo") {
    return handle_bbo(params);
  }
  if (method == "book") {
    return handle_book(params);
  }
  if (method == "place" || method == "order") {
    return handle_place(params);
  }
  if (method == "cancel") {
    return handle_cancel(params);
  }
  throw RpcError(-32601, "Method not found: " + method);
}

nlohmann::json GatewayHandlers::handle_ping(const nlohmann::json&) {
  const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
  return nlohmann::json{{"ok", true}, {"ts", now_ms}};
}

nlohmann::json GatewayHandlers::handle_health(const nlohmann::json&) {
  const auto uptime =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
  const bool authed = static_cast<bool>(signer_);
  const bool ws_connected = ws_ && ws_->connected();
  // dex="" → native/main HL (e.g. coin HYPE); "xyz" → HIP-3 TradFi. Never conflate.
  const std::string dex = ws_ ? ws_->dex() : std::string{};
  nlohmann::json out = {
      {"ok", true},
      {"impl", "cpp26"},
      {"venue", "hyperliquid"},
      {"dex", dex.empty() ? nlohmann::json("native") : nlohmann::json(dex)},
      {"dex_wire", dex},
      {"native_books", dex.empty()},
      {"live_orders", live_orders_enabled()},
      {"io_backend", tls_io_backend()},
      {"http_backend", HttpClient::backend_name()},
      {"uptime_s", uptime},
      {"connected", ws_connected || (http_ && http_->ready())},
      {"ws_connected", ws_connected},
      {"authed", authed},
      {"instruments", ws_ ? static_cast<int>(ws_->cache().instruments().size()) : 0},
      {"book_updates", ws_ ? ws_->cache().book_update_count() : 0},
      {"trade_updates", ws_ ? ws_->cache().trade_update_count() : 0},
  };
  if (signer_) {
    out["wallet"] = signer_->wallet_address();
  } else {
    out["wallet"] = nullptr;
  }
  if (ws_) {
    out["ws_url"] = ws_->url();
    if (auto err = ws_->last_error()) {
      out["ws_last_error"] = *err;
    }
  }
  if (http_) {
    out["info_url"] = http_->info_url();
    out["exchange_url"] = http_->exchange_url();
  }
  return out;
}

nlohmann::json GatewayHandlers::handle_instruments(const nlohmann::json&) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  return ws_->cache().instruments();
}

nlohmann::json GatewayHandlers::handle_bbo(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  std::string name;
  if (params.contains("instrument_name") && params["instrument_name"].is_string()) {
    name = params["instrument_name"].get<std::string>();
  } else if (params.contains("coin") && params["coin"].is_string()) {
    name = params["coin"].get<std::string>();
  } else {
    throw RpcError(-32602, "instrument_name (or coin) required");
  }
  auto bbo = ws_->cache().get_bbo(name);
  if (!bbo) {
    return nlohmann::json{{"instrument_name", name}, {"coin", name}, {"bid", nullptr},
                          {"ask", nullptr}};
  }
  nlohmann::json out = {{"instrument_name", bbo->instrument_name}, {"coin", bbo->coin}};
  out["bid"] = bbo->bid ? nlohmann::json(*bbo->bid) : nlohmann::json(nullptr);
  out["ask"] = bbo->ask ? nlohmann::json(*bbo->ask) : nlohmann::json(nullptr);
  out["bid_amount"] = bbo->bid_amount ? nlohmann::json(*bbo->bid_amount) : nlohmann::json(nullptr);
  out["ask_amount"] = bbo->ask_amount ? nlohmann::json(*bbo->ask_amount) : nlohmann::json(nullptr);
  out["timestamp"] = bbo->ts_ms ? nlohmann::json(*bbo->ts_ms) : nlohmann::json(nullptr);
  out["fast"] = bbo->fast;
  return out;
}

nlohmann::json GatewayHandlers::handle_book(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  std::string name;
  if (params.contains("instrument_name") && params["instrument_name"].is_string()) {
    name = params["instrument_name"].get<std::string>();
  } else if (params.contains("coin") && params["coin"].is_string()) {
    name = params["coin"].get<std::string>();
  } else {
    throw RpcError(-32602, "instrument_name (or coin) required");
  }
  if (auto book = ws_->cache().get_book(name)) {
    nlohmann::json bids = nlohmann::json::array();
    nlohmann::json asks = nlohmann::json::array();
    for (const auto& lvl : book->bids) {
      bids.push_back(nlohmann::json{{"px", lvl.px}, {"sz", lvl.sz}, {"n", lvl.n}});
    }
    for (const auto& lvl : book->asks) {
      asks.push_back(nlohmann::json{{"px", lvl.px}, {"sz", lvl.sz}, {"n", lvl.n}});
    }
    return nlohmann::json{{"instrument_name", book->coin},
                          {"coin", book->coin},
                          {"timestamp", book->ts_ms},
                          {"fast", book->fast},
                          {"bids", bids},
                          {"asks", asks}};
  }
  auto bbo = ws_->cache().get_bbo(name);
  nlohmann::json bids = nlohmann::json::array();
  nlohmann::json asks = nlohmann::json::array();
  if (bbo && bbo->bid) {
    bids.push_back(nlohmann::json{{"px", *bbo->bid},
                                  {"sz", bbo->bid_amount ? *bbo->bid_amount : 0.0}});
  }
  if (bbo && bbo->ask) {
    asks.push_back(nlohmann::json{{"px", *bbo->ask},
                                  {"sz", bbo->ask_amount ? *bbo->ask_amount : 0.0}});
  }
  return nlohmann::json{{"instrument_name", name}, {"coin", name}, {"bids", bids}, {"asks", asks}};
}

nlohmann::json GatewayHandlers::handle_info(const nlohmann::json& params) {
  if (!http_) {
    throw RpcError(-32000, "http client not attached");
  }
  nlohmann::json body;
  if (params.contains("body") && params["body"].is_object()) {
    body = params["body"];
  } else if (params.is_object() && params.contains("type")) {
    body = params;
  } else {
    const std::string dex = opt_string(params, "dex", "xyz");
    body = hl_info::meta_and_asset_ctxs(dex);
  }
  const auto resp = http_->post_info(body);
  nlohmann::json parsed = nullptr;
  try {
    parsed = nlohmann::json::parse(resp.body);
  } catch (...) {
    parsed = resp.body;
  }
  return nlohmann::json{
      {"ok", resp.ok()},
      {"status", resp.status},
      {"body", parsed},
  };
}

nlohmann::json GatewayHandlers::submit_or_dry(const std::string& method, const ActionWire& action,
                                              const nlohmann::json& params) {
  if (!signer_) {
    throw RpcError(-32003, "not authenticated: set HL_AGENT_KEY");
  }

  const bool is_mainnet = getenv_bool("HL_MAINNET", /*default=*/true);
  std::optional<std::string_view> vault;
  std::string vault_owned;
  if (params.contains("vault_address") && params["vault_address"].is_string()) {
    vault_owned = params["vault_address"].get<std::string>();
    vault = vault_owned;
  }
  std::optional<std::uint64_t> nonce;
  if (params.contains("nonce") && params["nonce"].is_number_unsigned()) {
    nonce = params["nonce"].get<std::uint64_t>();
  } else if (params.contains("nonce") && params["nonce"].is_number_integer()) {
    nonce = static_cast<std::uint64_t>(params["nonce"].get<std::int64_t>());
  }

  const std::string exchange_body =
      signer_->build_exchange_request(action, vault, nonce, std::nullopt, is_mainnet);

  nlohmann::json action_json = nullptr;
  try {
    action_json = nlohmann::json::parse(action.json);
  } catch (...) {
    action_json = action.json;
  }
  nlohmann::json signed_body = nullptr;
  try {
    signed_body = nlohmann::json::parse(exchange_body);
  } catch (...) {
    signed_body = exchange_body;
  }

  if (!live_orders_enabled()) {
    std::fprintf(stderr, "[hip3-gateway-cpp] dry-run %s (HL_LIVE_ORDERS=0)\n", method.c_str());
    return nlohmann::json{
        {"dry_run", true},
        {"method", method},
        {"params", params},
        {"live_orders", false},
        {"action", action_json},
        {"exchange_body", signed_body},
        {"wallet", signer_->wallet_address()},
        {"posted", false},
    };
  }

  // LIVE=1 path — POST /exchange (Wave-1 keeps LIVE=0 in tests/ops).
  if (!http_) {
    throw RpcError(-32000, "http client not attached");
  }
  const auto resp = http_->post_exchange(exchange_body);
  nlohmann::json parsed = nullptr;
  try {
    parsed = nlohmann::json::parse(resp.body);
  } catch (...) {
    parsed = resp.body;
  }
  return nlohmann::json{
      {"dry_run", false},
      {"method", method},
      {"live_orders", true},
      {"posted", true},
      {"status", resp.status},
      {"ok", resp.ok()},
      {"body", parsed},
      {"wallet", signer_->wallet_address()},
  };
}

nlohmann::json GatewayHandlers::handle_place(const nlohmann::json& params) {
  const int asset = require_int(params, "asset");
  const bool is_buy = params.contains("is_buy") ? require_bool(params, "is_buy")
                                                : require_bool(params, "buy");
  const double limit_px =
      params.contains("limit_px") ? require_double(params, "limit_px") : require_double(params, "px");
  const double sz =
      params.contains("sz") ? require_double(params, "sz") : require_double(params, "size");
  const bool reduce_only = opt_bool(params, "reduce_only", false);
  const std::string tif = opt_string(params, "tif", "Gtc");

  const ActionWire action =
      hip3::build_order_action(asset, is_buy, limit_px, sz, reduce_only, tif);
  return submit_or_dry("place", action, params);
}

nlohmann::json GatewayHandlers::handle_cancel(const nlohmann::json& params) {
  const int asset = params.contains("asset") ? require_int(params, "asset")
                                             : require_int(params, "a");
  const std::int64_t oid = params.contains("oid")   ? require_i64(params, "oid")
                           : params.contains("o")   ? require_i64(params, "o")
                           : params.contains("order_id") ? require_i64(params, "order_id")
                                                         : require_i64(params, "id");

  const ActionWire action = hip3::build_cancel_action(asset, oid);
  return submit_or_dry("cancel", action, params);
}

}  // namespace hip3::gateway
