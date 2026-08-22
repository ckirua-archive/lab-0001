#include "deribit_gateway/market_cache.hpp"

#include <stdexcept>

namespace deribit::gateway {

nlohmann::json build_auth_params(const std::string& client_id, const std::string& client_secret) {
  // Field order matches mercat encode_auth / Deribit WS examples.
  return nlohmann::json{{"client_id", client_id},
                        {"client_secret", client_secret},
                        {"grant_type", "client_credentials"}};
}

nlohmann::json build_refresh_params(const std::string& refresh_token) {
  return nlohmann::json{{"grant_type", "refresh_token"}, {"refresh_token", refresh_token}};
}

nlohmann::json build_rpc(const std::string& method, const nlohmann::json& params, int req_id) {
  nlohmann::json msg = {{"jsonrpc", "2.0"}, {"id", req_id}, {"method", method}};
  if (!params.is_null()) {
    msg["params"] = params;
  }
  return msg;
}

AuthTokens parse_auth_result(const nlohmann::json& result) {
  if (!result.is_object()) {
    throw std::invalid_argument("auth result must be an object");
  }
  if (!result.contains("access_token") || !result.contains("refresh_token")) {
    throw std::invalid_argument("auth result missing access_token or refresh_token");
  }
  AuthTokens t;
  t.access_token = result.at("access_token").get<std::string>();
  t.refresh_token = result.at("refresh_token").get<std::string>();
  t.expires_in = result.value("expires_in", 0);
  t.scope = result.value("scope", "");
  if (t.access_token.empty() || t.refresh_token.empty()) {
    throw std::invalid_argument("auth result empty tokens");
  }
  return t;
}

std::vector<std::string> parse_subscribe_result(const nlohmann::json& result) {
  std::vector<std::string> out;
  if (result.is_null()) {
    return out;
  }
  if (result.is_array()) {
    for (const auto& c : result) {
      out.push_back(c.get<std::string>());
    }
    return out;
  }
  if (result.is_object() && result.contains("channels") && result["channels"].is_array()) {
    for (const auto& c : result["channels"]) {
      out.push_back(c.get<std::string>());
    }
    return out;
  }
  throw std::invalid_argument("unexpected subscribe result");
}

namespace {

std::pair<std::optional<double>, std::optional<double>> level_price_amount(const nlohmann::json& level) {
  if (level.is_object()) {
    std::optional<double> price;
    std::optional<double> amount;
    if (level.contains("price") && !level["price"].is_null()) {
      price = level["price"].get<double>();
    }
    if (level.contains("amount") && !level["amount"].is_null()) {
      amount = level["amount"].get<double>();
    }
    return {price, amount};
  }
  if (level.is_array()) {
    if (level.size() >= 3 && level[0].is_string()) {
      try {
        return {level[1].get<double>(), level[2].get<double>()};
      } catch (...) {
        return {std::nullopt, std::nullopt};
      }
    }
    if (level.size() >= 2) {
      try {
        return {level[0].get<double>(), level[1].get<double>()};
      } catch (...) {
        return {std::nullopt, std::nullopt};
      }
    }
  }
  return {std::nullopt, std::nullopt};
}

}  // namespace

std::optional<Bbo> bbo_from_book_data(const nlohmann::json& data) {
  if (!data.is_object() || !data.contains("instrument_name")) {
    return std::nullopt;
  }
  if (data.value("type", "") == "change") {
    return std::nullopt;
  }
  Bbo bbo;
  bbo.instrument_name = data.at("instrument_name").get<std::string>();
  bbo.source = "book";
  const auto& bids = data.contains("bids") ? data["bids"] : nlohmann::json::array();
  const auto& asks = data.contains("asks") ? data["asks"] : nlohmann::json::array();
  if (bids.is_array() && !bids.empty()) {
    auto [p, a] = level_price_amount(bids[0]);
    bbo.bid = p;
    bbo.bid_amount = a;
  }
  if (asks.is_array() && !asks.empty()) {
    auto [p, a] = level_price_amount(asks[0]);
    bbo.ask = p;
    bbo.ask_amount = a;
  }
  if (!bbo.bid && !bbo.ask) {
    return std::nullopt;
  }
  if (data.contains("timestamp") && !data["timestamp"].is_null()) {
    bbo.ts_ms = data["timestamp"].get<std::int64_t>();
  }
  return bbo;
}

std::optional<Bbo> bbo_from_ticker_data(const nlohmann::json& data) {
  if (!data.is_object() || !data.contains("instrument_name")) {
    return std::nullopt;
  }
  if (!data.contains("best_bid_price") && !data.contains("best_ask_price")) {
    return std::nullopt;
  }
  Bbo bbo;
  bbo.instrument_name = data.at("instrument_name").get<std::string>();
  bbo.source = "ticker";
  if (data.contains("best_bid_price") && !data["best_bid_price"].is_null()) {
    bbo.bid = data["best_bid_price"].get<double>();
  }
  if (data.contains("best_ask_price") && !data["best_ask_price"].is_null()) {
    bbo.ask = data["best_ask_price"].get<double>();
  }
  if (data.contains("best_bid_amount") && !data["best_bid_amount"].is_null()) {
    bbo.bid_amount = data["best_bid_amount"].get<double>();
  }
  if (data.contains("best_ask_amount") && !data["best_ask_amount"].is_null()) {
    bbo.ask_amount = data["best_ask_amount"].get<double>();
  }
  if (!bbo.bid && !bbo.ask) {
    return std::nullopt;
  }
  if (data.contains("timestamp") && !data["timestamp"].is_null()) {
    bbo.ts_ms = data["timestamp"].get<std::int64_t>();
  }
  return bbo;
}

std::optional<OpenOrder> parse_open_order(const nlohmann::json& obj) {
  if (!obj.is_object() || !obj.contains("order_id") || !obj.contains("instrument_name")) {
    return std::nullopt;
  }
  if (!obj.contains("price") || !obj.contains("amount")) {
    return std::nullopt;
  }
  OpenOrder o;
  o.order_id = obj.at("order_id").get<std::string>();
  o.instrument_name = obj.at("instrument_name").get<std::string>();
  o.direction = obj.value("direction", "");
  o.price = obj.at("price").get<double>();
  o.amount = obj.at("amount").get<double>();
  o.filled_amount = obj.value("filled_amount", 0.0);
  o.order_state = obj.value("order_state", "open");
  o.raw = obj;
  return o;
}

std::optional<Position> parse_position(const nlohmann::json& obj) {
  if (!obj.is_object() || !obj.contains("instrument_name")) {
    return std::nullopt;
  }
  double size = 0;
  if (obj.contains("size") && !obj["size"].is_null()) {
    size = obj["size"].get<double>();
  } else if (obj.contains("size_currency") && !obj["size_currency"].is_null()) {
    size = obj["size_currency"].get<double>();
  } else {
    return std::nullopt;
  }
  Position p;
  p.instrument_name = obj.at("instrument_name").get<std::string>();
  p.size = size;
  if (obj.contains("direction") && obj["direction"].is_string()) {
    p.direction = obj["direction"].get<std::string>();
  }
  if (obj.contains("average_price") && !obj["average_price"].is_null()) {
    p.average_price = obj["average_price"].get<double>();
  }
  if (obj.contains("mark_price") && !obj["mark_price"].is_null()) {
    p.mark_price = obj["mark_price"].get<double>();
  }
  p.raw = obj;
  return p;
}

std::vector<std::string> filter_btc_futures(const nlohmann::json& instruments) {
  std::vector<std::string> out;
  if (!instruments.is_array()) {
    return out;
  }
  for (const auto& inst : instruments) {
    if (!inst.is_object()) {
      continue;
    }
    if (inst.value("kind", "") != "future") {
      continue;
    }
    std::string base = inst.value("base_currency", "");
    for (auto& c : base) {
      if (c >= 'a' && c <= 'z') {
        c = static_cast<char>(c - 'a' + 'A');
      }
    }
    const std::string name = inst.value("instrument_name", "");
    if (base != "BTC") {
      std::string upper = name;
      for (auto& c : upper) {
        if (c >= 'a' && c <= 'z') {
          c = static_cast<char>(c - 'a' + 'A');
        }
      }
      if (upper.rfind("BTC", 0) != 0) {
        continue;
      }
    }
    if (inst.contains("is_active") && inst["is_active"].is_boolean() && !inst["is_active"].get<bool>()) {
      continue;
    }
    if (!name.empty()) {
      out.push_back(name);
    }
  }
  return out;
}

void MarketCache::set_authed(bool v) {
  std::lock_guard lock(mu_);
  authed_ = v;
}

bool MarketCache::authed() const {
  std::lock_guard lock(mu_);
  return authed_;
}

void MarketCache::upsert_bbo(const Bbo& bbo) {
  std::lock_guard lock(mu_);
  auto it = bbo_.find(bbo.instrument_name);
  if (it != bbo_.end() && bbo.source == "ticker" && it->second.source == "book") {
    Bbo merged = it->second;
    if (bbo.bid) {
      merged.bid = bbo.bid;
    }
    if (bbo.ask) {
      merged.ask = bbo.ask;
    }
    if (bbo.bid_amount) {
      merged.bid_amount = bbo.bid_amount;
    }
    if (bbo.ask_amount) {
      merged.ask_amount = bbo.ask_amount;
    }
    if (bbo.ts_ms) {
      merged.ts_ms = bbo.ts_ms;
    }
    merged.source = "book";
    it->second = merged;
    return;
  }
  if (it != bbo_.end() && bbo.source == "book" && (!bbo.bid || !bbo.ask)) {
    Bbo merged = it->second;
    if (bbo.bid) {
      merged.bid = bbo.bid;
    }
    if (bbo.ask) {
      merged.ask = bbo.ask;
    }
    if (bbo.bid_amount) {
      merged.bid_amount = bbo.bid_amount;
    }
    if (bbo.ask_amount) {
      merged.ask_amount = bbo.ask_amount;
    }
    if (bbo.ts_ms) {
      merged.ts_ms = bbo.ts_ms;
    }
    merged.source = "book";
    it->second = merged;
    return;
  }
  bbo_[bbo.instrument_name] = bbo;
}

std::optional<Bbo> MarketCache::get_bbo(const std::string& instrument) const {
  std::lock_guard lock(mu_);
  auto it = bbo_.find(instrument);
  if (it == bbo_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::upsert_book(const std::string& instrument, nlohmann::json book) {
  std::lock_guard lock(mu_);
  books_[instrument] = std::move(book);
}

std::optional<nlohmann::json> MarketCache::get_book(const std::string& instrument) const {
  std::lock_guard lock(mu_);
  auto it = books_.find(instrument);
  if (it == books_.end()) {
    return std::nullopt;
  }
  std::optional<nlohmann::json> out;
  out.emplace(it->second);
  return out;
}

void MarketCache::upsert_order(const OpenOrder& order) {
  std::lock_guard lock(mu_);
  if (order.is_open()) {
    orders_[order.order_id] = order;
  } else {
    orders_.erase(order.order_id);
  }
}

void MarketCache::replace_orders(const std::vector<OpenOrder>& orders) {
  std::lock_guard lock(mu_);
  orders_.clear();
  for (const auto& o : orders) {
    if (o.is_open()) {
      orders_[o.order_id] = o;
    }
  }
}

std::vector<OpenOrder> MarketCache::open_orders(
    const std::optional<std::string>& instrument) const {
  std::lock_guard lock(mu_);
  std::vector<OpenOrder> out;
  for (const auto& [_, o] : orders_) {
    if (!instrument || o.instrument_name == *instrument) {
      out.push_back(o);
    }
  }
  return out;
}

void MarketCache::upsert_position(const Position& pos) {
  std::lock_guard lock(mu_);
  if (pos.size == 0) {
    positions_.erase(pos.instrument_name);
  } else {
    positions_[pos.instrument_name] = pos;
  }
}

void MarketCache::replace_positions(const std::vector<Position>& positions) {
  std::lock_guard lock(mu_);
  positions_.clear();
  for (const auto& p : positions) {
    if (p.size != 0) {
      positions_[p.instrument_name] = p;
    }
  }
}

std::vector<Position> MarketCache::positions() const {
  std::lock_guard lock(mu_);
  std::vector<Position> out;
  out.reserve(positions_.size());
  for (const auto& [_, p] : positions_) {
    out.push_back(p);
  }
  return out;
}

void MarketCache::set_instruments(std::vector<nlohmann::json> instruments) {
  std::lock_guard lock(mu_);
  instruments_ = std::move(instruments);
}

std::vector<nlohmann::json> MarketCache::instruments() const {
  std::lock_guard lock(mu_);
  return instruments_;
}

namespace {

void push_ring(std::vector<PublicTrade>& ring, const PublicTrade& trade, std::size_t max_n) {
  ring.push_back(trade);
  if (ring.size() > max_n) {
    ring.erase(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(ring.size() - max_n));
  }
}

}  // namespace

std::vector<PublicTrade> parse_public_trades(const nlohmann::json& data) {
  std::vector<PublicTrade> out;
  auto parse_one = [&](const nlohmann::json& obj) {
    if (!obj.is_object() || !obj.contains("instrument_name")) {
      return;
    }
    PublicTrade t;
    t.instrument_name = obj.at("instrument_name").get<std::string>();
    if (obj.contains("trade_id")) {
      t.trade_id = obj["trade_id"].is_string() ? obj["trade_id"].get<std::string>()
                                               : obj["trade_id"].dump();
    }
    t.direction = obj.value("direction", "");
    if (obj.contains("price") && !obj["price"].is_null()) {
      t.price = obj["price"].get<double>();
    }
    if (obj.contains("amount") && !obj["amount"].is_null()) {
      t.amount = obj["amount"].get<double>();
    }
    if (obj.contains("timestamp") && !obj["timestamp"].is_null()) {
      t.ts_ms = obj["timestamp"].get<std::int64_t>();
    }
    if (obj.contains("liquidation") && obj["liquidation"].is_string()) {
      t.liquidation = obj["liquidation"].get<std::string>();
    }
    t.raw = obj;
    out.push_back(std::move(t));
  };
  if (data.is_array()) {
    for (const auto& item : data) {
      parse_one(item);
    }
  } else if (data.is_object()) {
    parse_one(data);
  }
  return out;
}

void MarketCache::push_trade(const PublicTrade& trade) {
  std::lock_guard lock(mu_);
  last_trade_[trade.instrument_name] = trade;
  push_ring(recent_trades_, trade, kMaxRecent);
}

std::optional<PublicTrade> MarketCache::last_trade(const std::string& instrument) const {
  std::lock_guard lock(mu_);
  auto it = last_trade_.find(instrument);
  if (it == last_trade_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::vector<PublicTrade> MarketCache::recent_trades(std::size_t max_n) const {
  std::lock_guard lock(mu_);
  if (recent_trades_.size() <= max_n) {
    return recent_trades_;
  }
  return std::vector<PublicTrade>(recent_trades_.end() - static_cast<std::ptrdiff_t>(max_n),
                                  recent_trades_.end());
}

void MarketCache::push_liquidation(const PublicTrade& trade) {
  std::lock_guard lock(mu_);
  last_liquidation_[trade.instrument_name] = trade;
  push_ring(recent_liquidations_, trade, kMaxRecent);
}

std::optional<PublicTrade> MarketCache::last_liquidation(const std::string& instrument) const {
  std::lock_guard lock(mu_);
  auto it = last_liquidation_.find(instrument);
  if (it == last_liquidation_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::vector<PublicTrade> MarketCache::recent_liquidations(std::size_t max_n) const {
  std::lock_guard lock(mu_);
  if (recent_liquidations_.size() <= max_n) {
    return recent_liquidations_;
  }
  return std::vector<PublicTrade>(recent_liquidations_.end() - static_cast<std::ptrdiff_t>(max_n),
                                  recent_liquidations_.end());
}

void MarketCache::set_subscribed_channels(std::vector<std::string> channels) {
  std::lock_guard lock(mu_);
  subscribed_channels_ = std::move(channels);
}

std::vector<std::string> MarketCache::subscribed_channels() const {
  std::lock_guard lock(mu_);
  return subscribed_channels_;
}

void MarketCache::mark_message() {}

}  // namespace deribit::gateway
