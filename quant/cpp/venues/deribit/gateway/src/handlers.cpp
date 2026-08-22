#include "deribit_gateway/handlers.hpp"

#include "deribit_gateway/env.hpp"
#include "deribit_gateway/metrics.hpp"

#include <cstdio>

namespace deribit::gateway {

GatewayHandlers::GatewayHandlers(std::shared_ptr<DeribitWsClient> ws) : ws_(std::move(ws)) {
  if (ws_ && HotRequoter::enabled_from_env()) {
    hot_ = std::make_unique<HotRequoter>(ws_);
    ws_->set_hot_requoter(hot_.get());
  }
}

void GatewayHandlers::start_background() {
  if (ws_) {
    ws_->start();
  }
  if (hot_) {
    hot_->start();
  }
}

void GatewayHandlers::shutdown() {
  if (hot_) {
    hot_->stop();
  }
  if (!ws_) {
    return;
  }
  try {
    ws_->begin_shutdown();
    if (live_orders_enabled()) {
      try {
        ws_->cancel_all();
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "[deribit-gateway-cpp] cancel_all on shutdown failed: %s\n",
                     ex.what());
      }
    }
    ws_->stop();
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[deribit-gateway-cpp] ws stop failed: %s\n", ex.what());
  }
}

nlohmann::json GatewayHandlers::dispatch(const std::string& method, const nlohmann::json& params) {
  if (method == "health") {
    return handle_health(params);
  }
  if (method == "metrics") {
    return handle_metrics(params);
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
  if (method == "positions") {
    return handle_positions(params);
  }
  if (method == "account_summary") {
    return handle_account_summary(params);
  }
  if (method == "open_orders") {
    return handle_open_orders(params);
  }
  if (method == "trades") {
    return handle_trades(params);
  }
  if (method == "liquidations") {
    return handle_liquidations(params);
  }
  if (method == "buy") {
    return order_mut("buy", params);
  }
  if (method == "sell") {
    return order_mut("sell", params);
  }
  if (method == "edit") {
    return order_mut("edit", params);
  }
  if (method == "cancel") {
    return order_mut("cancel", params);
  }
  if (method == "cancel_all") {
    return order_mut("cancel_all", params);
  }
  throw RpcError(-32601, "Method not found: " + method);
}

nlohmann::json GatewayHandlers::handle_health(const nlohmann::json&) {
  const bool connected = ws_ && ws_->connected();
  const bool authed = ws_ && ws_->authed();
  const auto uptime =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
  nlohmann::json out = {
      {"ok", connected},
      {"connected", connected},
      {"authed", authed},
      {"live_orders", live_orders_enabled()},
      {"instruments", ws_ ? static_cast<int>(ws_->cache().instruments().size()) : 0},
      {"uptime_s", uptime},
      {"impl", "cpp"},
      {"use_prod", use_prod()},
  };
  if (ws_) {
    out["url"] = ws_->url();
  } else {
    out["url"] = nullptr;
  }
  if (ws_) {
    if (auto err = ws_->last_error()) {
      out["last_error"] = *err;
    } else {
      out["last_error"] = nullptr;
    }
  } else {
    out["last_error"] = nullptr;
  }
  if (ws_) {
    out["channels"] = ws_->cache().subscribed_channels();
    nlohmann::json lim = nlohmann::json::object();
    for (const auto& [name, snap] : ws_->limiter().status()) {
      lim[name] = {
          {"tokens", snap.tokens},
          {"burst", snap.burst},
          {"rate", snap.rate},
          {"hits", snap.hits},
          {"cooldown_remaining", snap.cooldown_remaining},
      };
    }
    out["rate_limit"] = lim;
  }
  out["metrics"] = MetricsRegistry::instance().snapshot_json();
  out["rpc_handler_error"] = MetricsRegistry::instance().counter("rpc_handler_error");
  if (hot_) {
    out["hot_requote"] = hot_->status_json();
  } else {
    out["hot_requote"] = nlohmann::json{{"enabled", false}};
  }
  return out;
}

nlohmann::json GatewayHandlers::handle_metrics(const nlohmann::json&) {
  return MetricsRegistry::instance().snapshot_json();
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
  if (!params.contains("instrument_name") || !params["instrument_name"].is_string()) {
    throw RpcError(-32602, "instrument_name required");
  }
  const std::string name = params["instrument_name"].get<std::string>();
  auto bbo = ws_->cache().get_bbo(name);
  if (!bbo) {
    return nlohmann::json{{"instrument_name", name}, {"bid", nullptr}, {"ask", nullptr}};
  }
  nlohmann::json out = {{"instrument_name", bbo->instrument_name}};
  out["bid"] = bbo->bid ? nlohmann::json(*bbo->bid) : nlohmann::json(nullptr);
  out["ask"] = bbo->ask ? nlohmann::json(*bbo->ask) : nlohmann::json(nullptr);
  out["bid_amount"] = bbo->bid_amount ? nlohmann::json(*bbo->bid_amount) : nlohmann::json(nullptr);
  out["ask_amount"] = bbo->ask_amount ? nlohmann::json(*bbo->ask_amount) : nlohmann::json(nullptr);
  out["timestamp"] = bbo->ts_ms ? nlohmann::json(*bbo->ts_ms) : nlohmann::json(nullptr);
  return out;
}

nlohmann::json GatewayHandlers::handle_book(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  if (!params.contains("instrument_name") || !params["instrument_name"].is_string()) {
    throw RpcError(-32602, "instrument_name required");
  }
  const std::string name = params["instrument_name"].get<std::string>();
  if (auto book = ws_->cache().get_book(name)) {
    return *book;
  }
  auto bbo = ws_->cache().get_bbo(name);
  nlohmann::json bids = nlohmann::json::array();
  nlohmann::json asks = nlohmann::json::array();
  if (bbo && bbo->bid) {
    bids.push_back(nlohmann::json::array({*bbo->bid, bbo->bid_amount ? *bbo->bid_amount : 0.0}));
  }
  if (bbo && bbo->ask) {
    asks.push_back(nlohmann::json::array({*bbo->ask, bbo->ask_amount ? *bbo->ask_amount : 0.0}));
  }
  return nlohmann::json{{"instrument_name", name}, {"bids", bids}, {"asks", asks}};
}

nlohmann::json GatewayHandlers::handle_positions(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  // Default: serve user.changes / bootstrap cache. Opt-in refresh=true hits
  // private/get_positions (rate-limited). Hot MM loops must not refresh every call.
  const bool refresh = params.is_object() && params.value("refresh", false);
  if (refresh && ws_->authed()) {
    try {
      auto raw = ws_->request("private/get_positions",
                              nlohmann::json{{"currency", "BTC"}, {"kind", "future"}});
      std::vector<Position> parsed;
      if (raw.is_array()) {
        for (const auto& p : raw) {
          if (auto x = parse_position(p)) {
            parsed.push_back(*x);
          }
        }
      }
      ws_->cache().replace_positions(parsed);
    } catch (...) {
      // fall through to cache
    }
  }
  nlohmann::json out = nlohmann::json::array();
  for (const auto& p : ws_->cache().positions()) {
    out.push_back(p.raw.is_null() ? nlohmann::json{{"instrument_name", p.instrument_name},
                                                   {"size", p.size}}
                                  : p.raw);
  }
  return out;
}

nlohmann::json GatewayHandlers::handle_account_summary(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  if (!ws_->authed()) {
    throw RpcError(-32003, "not authenticated");
  }
  std::string currency = "BTC";
  if (params.contains("currency") && params["currency"].is_string()) {
    currency = params["currency"].get<std::string>();
  }
  return ws_->request("private/get_account_summary",
                      nlohmann::json{{"currency", currency}, {"extended", true}});
}

nlohmann::json GatewayHandlers::handle_open_orders(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  std::optional<std::string> name;
  if (params.contains("instrument_name") && params["instrument_name"].is_string()) {
    name = params["instrument_name"].get<std::string>();
  }
  // Default: user.orders cache. Opt-in refresh=true hits private get_open_orders_*.
  const bool refresh = params.value("refresh", false);
  if (refresh && ws_->authed()) {
    try {
      nlohmann::json raw;
      if (name) {
        raw = ws_->request("private/get_open_orders_by_instrument",
                           nlohmann::json{{"instrument_name", *name}});
      } else {
        raw = ws_->request("private/get_open_orders_by_currency",
                           nlohmann::json{{"currency", "BTC"}, {"kind", "future"}});
      }
      std::vector<OpenOrder> parsed;
      if (raw.is_array()) {
        for (const auto& o : raw) {
          if (auto p = parse_open_order(o)) {
            parsed.push_back(*p);
          }
        }
      }
      if (!name) {
        ws_->cache().replace_orders(parsed);
      } else {
        auto existing = ws_->cache().open_orders();
        std::vector<OpenOrder> merged;
        for (const auto& o : existing) {
          if (o.instrument_name != *name) {
            merged.push_back(o);
          }
        }
        merged.insert(merged.end(), parsed.begin(), parsed.end());
        ws_->cache().replace_orders(merged);
      }
    } catch (...) {
    }
  }
  nlohmann::json out = nlohmann::json::array();
  for (const auto& o : ws_->cache().open_orders(name)) {
    out.push_back(o.raw.is_null()
                      ? nlohmann::json{{"order_id", o.order_id},
                                       {"instrument_name", o.instrument_name},
                                       {"direction", o.direction},
                                       {"price", o.price},
                                       {"amount", o.amount},
                                       {"order_state", o.order_state}}
                      : o.raw);
  }
  return out;
}


nlohmann::json trade_to_json(const PublicTrade& t) {
  nlohmann::json j = {
      {"instrument_name", t.instrument_name},
      {"trade_id", t.trade_id},
      {"direction", t.direction},
      {"price", t.price},
      {"amount", t.amount},
  };
  j["timestamp"] = t.ts_ms ? nlohmann::json(*t.ts_ms) : nlohmann::json(nullptr);
  j["liquidation"] = t.liquidation ? nlohmann::json(*t.liquidation) : nlohmann::json(nullptr);
  if (!t.raw.is_null()) {
    j["raw"] = t.raw;
  }
  return j;
}

nlohmann::json GatewayHandlers::handle_trades(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  std::size_t max_n = 32;
  if (params.contains("limit") && params["limit"].is_number_integer()) {
    max_n = static_cast<std::size_t>(std::max(0, params["limit"].get<int>()));
  }
  if (params.contains("instrument_name") && params["instrument_name"].is_string()) {
    const std::string name = params["instrument_name"].get<std::string>();
    if (auto t = ws_->cache().last_trade(name)) {
      return nlohmann::json::array({trade_to_json(*t)});
    }
    return nlohmann::json::array();
  }
  nlohmann::json out = nlohmann::json::array();
  for (const auto& t : ws_->cache().recent_trades(max_n)) {
    out.push_back(trade_to_json(t));
  }
  return out;
}

nlohmann::json GatewayHandlers::handle_liquidations(const nlohmann::json& params) {
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  std::size_t max_n = 32;
  if (params.contains("limit") && params["limit"].is_number_integer()) {
    max_n = static_cast<std::size_t>(std::max(0, params["limit"].get<int>()));
  }
  if (params.contains("instrument_name") && params["instrument_name"].is_string()) {
    const std::string name = params["instrument_name"].get<std::string>();
    if (auto t = ws_->cache().last_liquidation(name)) {
      return nlohmann::json::array({trade_to_json(*t)});
    }
    return nlohmann::json::array();
  }
  nlohmann::json out = nlohmann::json::array();
  for (const auto& t : ws_->cache().recent_liquidations(max_n)) {
    out.push_back(trade_to_json(t));
  }
  return out;
}

nlohmann::json GatewayHandlers::order_mut(const std::string& method, const nlohmann::json& params) {
  const std::string timer_op = "oe." + method;
  ScopedTimer t(timer_op);
  if (!live_orders_enabled()) {
    std::fprintf(stderr, "[deribit-gateway-cpp] dry-run %s params=%s\n", method.c_str(),
                 params.dump().c_str());
    return nlohmann::json{
        {"dry_run", true},
        {"method", method},
        {"params", params},
        {"live_orders", false},
    };
  }
  if (!ws_) {
    throw RpcError(-32000, "ws_client not attached");
  }
  try {
    if (method == "buy") {
      return ws_->buy(params);
    }
    if (method == "sell") {
      return ws_->sell(params);
    }
    if (method == "edit") {
      return ws_->edit(params);
    }
    if (method == "cancel") {
      return ws_->cancel(params);
    }
    if (method == "cancel_all") {
      return ws_->cancel_all(params);
    }
  } catch (...) {
    MetricsRegistry::instance().inc_counter("rpc_handler_error");
    throw;
  }
  throw RpcError(-32601, "Method not found: " + method);
}

}  // namespace deribit::gateway
