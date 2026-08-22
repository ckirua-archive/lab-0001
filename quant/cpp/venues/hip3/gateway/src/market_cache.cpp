#include "hip3_gateway/market_cache.hpp"

#include "hip3_gateway/core.hpp"

#include <chrono>
#include <stdexcept>

namespace hip3::gateway {
namespace {

std::uint64_t wall_now_ns() {
  using namespace std::chrono;
  return static_cast<std::uint64_t>(
      duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count());
}

void publish_bbo_md(const Bbo& bbo) {
  MdTick tick;
  tick.instrument = !bbo.instrument_name.empty() ? bbo.instrument_name : bbo.coin;
  tick.bid = bbo.bid.value_or(0.0);
  tick.ask = bbo.ask.value_or(0.0);
  if (bbo.bid && bbo.ask) {
    tick.mid = (*bbo.bid + *bbo.ask) * 0.5;
  } else if (bbo.bid) {
    tick.mid = *bbo.bid;
  } else if (bbo.ask) {
    tick.mid = *bbo.ask;
  }
  if (bbo.ts_ms) {
    tick.ts_ns = static_cast<std::uint64_t>(*bbo.ts_ms) * 1'000'000ULL;
  } else {
    tick.ts_ns = wall_now_ns();
  }
  try_publish_md(tick);
  try_publish_notify(NotifyKind::Book, tick.instrument);
}

double require_number(const nlohmann::json& v, const char* field) {
  if (auto n = parse_wire_number(v)) {
    return *n;
  }
  throw std::invalid_argument(std::string("expected number for ") + field);
}

BookLevel level_from_json(const nlohmann::json& level) {
  BookLevel out;
  if (!level.is_object()) {
    throw std::invalid_argument("book level must be object");
  }
  out.px = require_number(level.at("px"), "px");
  out.sz = require_number(level.at("sz"), "sz");
  if (level.contains("n") && !level["n"].is_null()) {
    out.n = level["n"].get<int>();
  }
  return out;
}

const nlohmann::json* meta_object_from_body(const nlohmann::json& body) {
  if (body.is_object() && body.contains("universe")) {
    return &body;
  }
  // metaAndAssetCtxs → [meta, assetCtxs]
  if (body.is_array() && !body.empty() && body[0].is_object() &&
      body[0].contains("universe")) {
    return &body[0];
  }
  return nullptr;
}

void normalize_bbo_aliases(Bbo& bbo) {
  if (bbo.instrument_name.empty()) {
    bbo.instrument_name = bbo.coin;
  }
  if (bbo.coin.empty()) {
    bbo.coin = bbo.instrument_name;
  }
  if (!bbo.bid_amount && bbo.bid_sz) {
    bbo.bid_amount = bbo.bid_sz;
  }
  if (!bbo.ask_amount && bbo.ask_sz) {
    bbo.ask_amount = bbo.ask_sz;
  }
  if (!bbo.bid_sz && bbo.bid_amount) {
    bbo.bid_sz = bbo.bid_amount;
  }
  if (!bbo.ask_sz && bbo.ask_amount) {
    bbo.ask_sz = bbo.ask_amount;
  }
}

}  // namespace

nlohmann::json build_l2_book_sub(std::string_view coin, bool fast) {
  nlohmann::json sub = {{"type", "l2Book"}, {"coin", std::string(coin)}};
  if (fast) {
    sub["fast"] = true;
  }
  return sub;
}

nlohmann::json build_trades_sub(std::string_view coin) {
  return nlohmann::json{{"type", "trades"}, {"coin", std::string(coin)}};
}

nlohmann::json build_subscribe(const nlohmann::json& subscription) {
  return nlohmann::json{{"method", "subscribe"}, {"subscription", subscription}};
}

std::vector<std::string> coins_from_meta_response(const nlohmann::json& body,
                                                  std::string_view dex_prefix) {
  const nlohmann::json* meta = meta_object_from_body(body);
  if (meta == nullptr) {
    throw std::invalid_argument("meta response missing universe");
  }
  const auto& universe = meta->at("universe");
  if (!universe.is_array()) {
    throw std::invalid_argument("universe must be array");
  }
  std::vector<std::string> out;
  out.reserve(universe.size());
  for (const auto& entry : universe) {
    if (!entry.is_object() || !entry.contains("name")) {
      continue;
    }
    std::string name = entry.at("name").get<std::string>();
    if (name.empty()) {
      continue;
    }
    if (!dex_prefix.empty() && name.rfind(dex_prefix, 0) != 0) {
      continue;
    }
    out.push_back(std::move(name));
  }
  return out;
}

std::optional<double> parse_wire_number(const nlohmann::json& v) {
  if (v.is_null()) {
    return std::nullopt;
  }
  if (v.is_number()) {
    return v.get<double>();
  }
  if (v.is_string()) {
    const auto& s = v.get_ref<const std::string&>();
    if (s.empty()) {
      return std::nullopt;
    }
    try {
      return std::stod(s);
    } catch (...) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::optional<L2Book> l2_book_from_data(const nlohmann::json& data) {
  if (!data.is_object() || !data.contains("coin") || !data.contains("levels")) {
    return std::nullopt;
  }
  const auto& levels = data.at("levels");
  if (!levels.is_array() || levels.size() < 2 || !levels[0].is_array() ||
      !levels[1].is_array()) {
    return std::nullopt;
  }
  L2Book book;
  book.coin = data.at("coin").get<std::string>();
  if (book.coin.empty()) {
    return std::nullopt;
  }
  if (data.contains("time") && !data["time"].is_null()) {
    book.ts_ms = data["time"].get<std::int64_t>();
  }
  book.fast = data.value("fast", false);
  book.bids.reserve(levels[0].size());
  book.asks.reserve(levels[1].size());
  for (const auto& level : levels[0]) {
    book.bids.push_back(level_from_json(level));
  }
  for (const auto& level : levels[1]) {
    book.asks.push_back(level_from_json(level));
  }
  return book;
}

std::optional<Bbo> bbo_from_l2_book(const nlohmann::json& data) {
  auto book = l2_book_from_data(data);
  if (!book) {
    return std::nullopt;
  }
  if (book->bids.empty() && book->asks.empty()) {
    return std::nullopt;
  }
  Bbo bbo;
  bbo.coin = book->coin;
  bbo.instrument_name = book->coin;
  bbo.ts_ms = book->ts_ms;
  bbo.fast = book->fast;
  bbo.source = "l2Book";
  if (!book->bids.empty()) {
    bbo.bid = book->bids.front().px;
    bbo.bid_sz = book->bids.front().sz;
    bbo.bid_amount = bbo.bid_sz;
  }
  if (!book->asks.empty()) {
    bbo.ask = book->asks.front().px;
    bbo.ask_sz = book->asks.front().sz;
    bbo.ask_amount = bbo.ask_sz;
  }
  return bbo;
}

std::vector<Trade> trades_from_data(const nlohmann::json& data) {
  std::vector<Trade> out;
  if (!data.is_array()) {
    return out;
  }
  out.reserve(data.size());
  for (const auto& row : data) {
    if (!row.is_object() || !row.contains("coin")) {
      continue;
    }
    Trade t;
    t.coin = row.at("coin").get<std::string>();
    if (t.coin.empty()) {
      continue;
    }
    t.side = row.value("side", "");
    if (auto px = parse_wire_number(row.value("px", nlohmann::json()))) {
      t.px = *px;
    }
    if (auto sz = parse_wire_number(row.value("sz", nlohmann::json()))) {
      t.sz = *sz;
    }
    if (row.contains("time") && !row["time"].is_null()) {
      t.ts_ms = row["time"].get<std::int64_t>();
    }
    if (row.contains("tid") && !row["tid"].is_null()) {
      t.tid = row["tid"].get<std::int64_t>();
    }
    t.hash = row.value("hash", "");
    out.push_back(std::move(t));
  }
  return out;
}

std::string apply_ws_payload(MarketCache& cache, const nlohmann::json& msg) {
  if (!msg.is_object()) {
    return {};
  }
  cache.mark_message();
  const std::string channel = msg.value("channel", "");
  if (channel == "l2Book" && msg.contains("data")) {
    if (auto book = l2_book_from_data(msg["data"])) {
      cache.upsert_book(*book);
    }
    if (auto bbo = bbo_from_l2_book(msg["data"])) {
      cache.upsert_bbo(*bbo);
      publish_bbo_md(*bbo);
    }
    return channel;
  }
  if (channel == "trades" && msg.contains("data")) {
    for (auto& trade : trades_from_data(msg["data"])) {
      cache.upsert_trade(trade);
      try_publish_notify(NotifyKind::Ticker, trade.coin);
    }
    return channel;
  }
  return channel;
}

void MarketCache::upsert_bbo(const Bbo& bbo_in) {
  Bbo bbo = bbo_in;
  normalize_bbo_aliases(bbo);
  std::lock_guard lock(mu_);
  bbo_[bbo.coin] = bbo;
  ++book_updates_;
}

std::optional<Bbo> MarketCache::get_bbo(const std::string& coin) const {
  std::lock_guard lock(mu_);
  auto it = bbo_.find(coin);
  if (it == bbo_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::upsert_book(const L2Book& book) {
  std::lock_guard lock(mu_);
  books_[book.coin] = book;
}

std::optional<L2Book> MarketCache::get_book(const std::string& coin) const {
  std::lock_guard lock(mu_);
  auto it = books_.find(coin);
  if (it == books_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::upsert_trade(const Trade& trade) {
  std::lock_guard lock(mu_);
  last_trade_[trade.coin] = trade;
  ++trade_updates_;
}

std::optional<Trade> MarketCache::last_trade(const std::string& coin) const {
  std::lock_guard lock(mu_);
  auto it = last_trade_.find(coin);
  if (it == last_trade_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::set_instruments(std::vector<std::string> coins) {
  std::lock_guard lock(mu_);
  instruments_ = std::move(coins);
}

std::vector<std::string> MarketCache::instruments() const {
  std::lock_guard lock(mu_);
  return instruments_;
}

void MarketCache::mark_message() {
  std::lock_guard lock(mu_);
  ++messages_;
}

std::uint64_t MarketCache::message_count() const {
  std::lock_guard lock(mu_);
  return messages_;
}

std::uint64_t MarketCache::book_update_count() const {
  std::lock_guard lock(mu_);
  return book_updates_;
}

std::uint64_t MarketCache::trade_update_count() const {
  std::lock_guard lock(mu_);
  return trade_updates_;
}

}  // namespace hip3::gateway
