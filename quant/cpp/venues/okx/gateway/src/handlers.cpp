#include "okx_gateway/handlers.hpp"

#include "okx_gateway/env.hpp"
#include "okx_gateway/okx_auth.hpp"

#include <cstdio>

namespace okx::gateway {
namespace {

std::string opt_string(const nlohmann::json& params, const char* key, std::string def) {
  if (!params.contains(key) || !params.at(key).is_string()) return def;
  return params.at(key).get<std::string>();
}

}  // namespace

void GatewayHandlers::start_background() {
  if (ws_public_) {
    ws_public_->start();
  }
  if (ws_private_) {
    ws_private_->start();
  }
}

void GatewayHandlers::shutdown() {
  if (ws_private_) {
    ws_private_->stop();
  }
  if (ws_public_) {
    ws_public_->stop();
  }
}

nlohmann::json GatewayHandlers::dispatch(const std::string& method, const nlohmann::json& params) {
  if (method == "ping") {
    return handle_ping(params);
  }
  if (method == "health") {
    return handle_health(params);
  }
  if (method == "instruments") {
    return handle_instruments(params);
  }
  if (method == "time" || method == "server_time") {
    return handle_time(params);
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
  if (method == "amend") {
    return handle_amend(params);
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
  const auto creds = load_okx_credentials_from_env();
  const bool has_key = creds.complete();
  const bool ws_pub = ws_public_ && ws_public_->connected();
  const bool ws_priv = ws_private_ && ws_private_->connected();
  const bool logged_in = ws_private_ && ws_private_->logged_in();

  nlohmann::json out = {
      {"ok", true},
      {"impl", "cpp26"},
      {"venue", "okx"},
      {"live_orders", live_orders_enabled()},
      {"io_backend", tls_io_backend()},
      {"http_backend", HttpClient::backend_name()},
      {"uptime_s", uptime},
      {"connected", ws_pub || ws_priv || (rest_ && rest_->ready())},
      {"ws_public_connected", ws_pub},
      {"ws_private_connected", ws_priv},
      {"ws_logged_in", logged_in},
      {"authed", has_key},
      {"instruments", ws_public_ ? static_cast<int>(ws_public_->cache().instruments().size()) : 0},
      {"book_updates", ws_public_ ? ws_public_->cache().book_update_count() : 0},
      {"trade_updates", ws_public_ ? ws_public_->cache().trade_update_count() : 0},
      {"shm", shm_enabled_from_env()},
      {"notify", notify_enabled_from_env()},
  };
  if (ws_public_) {
    out["ws_public_url"] = ws_public_->url();
    if (auto err = ws_public_->last_error()) {
      out["ws_public_last_error"] = *err;
    }
  }
  if (ws_private_) {
    out["ws_private_url"] = ws_private_->url();
    if (auto err = ws_private_->last_error()) {
      out["ws_private_last_error"] = *err;
    }
  }
  if (rest_) {
    out["rest_url"] = rest_->base_url();
  }
  return out;
}

nlohmann::json GatewayHandlers::handle_instruments(const nlohmann::json& params) {
  if (!rest_) {
    throw RpcError(-32000, "rest client not attached");
  }
  const std::string inst_type = opt_string(params, "instType", opt_string(params, "inst_type", "SWAP"));
  try {
    return rest_->get_instruments(inst_type);
  } catch (const std::exception& ex) {
    throw RpcError(-32000, std::string("instruments: ") + ex.what());
  }
}

nlohmann::json GatewayHandlers::handle_time(const nlohmann::json&) {
  if (!rest_) {
    throw RpcError(-32000, "rest client not attached");
  }
  try {
    return rest_->get_server_time();
  } catch (const std::exception& ex) {
    throw RpcError(-32000, std::string("time: ") + ex.what());
  }
}

nlohmann::json GatewayHandlers::handle_bbo(const nlohmann::json& params) {
  if (!ws_public_) {
    throw RpcError(-32000, "ws_public not attached");
  }
  const std::string inst =
      opt_string(params, "instId", opt_string(params, "inst_id",
                                              opt_string(params, "instrument", "")));
  if (inst.empty()) {
    throw RpcError(-32602, "instId required");
  }
  auto bbo = ws_public_->cache().get_bbo(inst);
  if (!bbo) {
    throw RpcError(-32004, "no bbo for " + inst);
  }
  return nlohmann::json{
      {"ok", true},
      {"instId", bbo->inst_id},
      {"instrument_name", bbo->instrument_name},
      {"bid", bbo->bid},
      {"ask", bbo->ask},
      {"bid_sz", bbo->bid_sz},
      {"ask_sz", bbo->ask_sz},
      {"ts_ms", bbo->ts_ms},
      {"source", bbo->source},
  };
}

nlohmann::json GatewayHandlers::handle_book(const nlohmann::json& params) {
  if (!ws_public_) {
    throw RpcError(-32000, "ws_public not attached");
  }
  const std::string inst =
      opt_string(params, "instId", opt_string(params, "inst_id",
                                              opt_string(params, "instrument", "")));
  if (inst.empty()) {
    throw RpcError(-32602, "instId required");
  }
  auto book = ws_public_->cache().get_book(inst);
  if (!book) {
    throw RpcError(-32004, "no book for " + inst);
  }
  nlohmann::json bids = nlohmann::json::array();
  nlohmann::json asks = nlohmann::json::array();
  for (const auto& lvl : book->bids) {
    bids.push_back(nlohmann::json{{"px", lvl.px}, {"sz", lvl.sz}, {"orders", lvl.orders}});
  }
  for (const auto& lvl : book->asks) {
    asks.push_back(nlohmann::json{{"px", lvl.px}, {"sz", lvl.sz}, {"orders", lvl.orders}});
  }
  return nlohmann::json{
      {"ok", true},
      {"instId", book->inst_id},
      {"ts_ms", book->ts_ms},
      {"channel", book->channel},
      {"action", book->action},
      {"bids", bids},
      {"asks", asks},
  };
}

nlohmann::json GatewayHandlers::handle_place(const nlohmann::json& params) {
  if (!ws_private_) {
    throw RpcError(-32000, "ws_private not attached");
  }
  try {
    return ws_private_->place_dry(params);
  } catch (const std::exception& ex) {
    throw RpcError(-32003, ex.what());
  }
}

nlohmann::json GatewayHandlers::handle_cancel(const nlohmann::json& params) {
  if (!ws_private_) {
    throw RpcError(-32000, "ws_private not attached");
  }
  try {
    return ws_private_->cancel_dry(params);
  } catch (const std::exception& ex) {
    throw RpcError(-32003, ex.what());
  }
}

nlohmann::json GatewayHandlers::handle_amend(const nlohmann::json& params) {
  if (!ws_private_) {
    throw RpcError(-32000, "ws_private not attached");
  }
  try {
    return ws_private_->amend_dry(params);
  } catch (const std::exception& ex) {
    throw RpcError(-32003, ex.what());
  }
}

}  // namespace okx::gateway
