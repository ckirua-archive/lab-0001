#include "okx_gateway/market_cache.hpp"

#include "okx_gateway/core.hpp"

#include <chrono>
#include <stdexcept>

namespace okx::gateway {
namespace {

std::uint64_t wall_now_ns() {
  using namespace std::chrono;
  return static_cast<std::uint64_t>(
      duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count());
}

void publish_bbo_md(const Bbo& bbo) {
  MdTick tick;
  tick.instrument = !bbo.instrument_name.empty() ? bbo.instrument_name : bbo.inst_id;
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

void normalize_bbo_aliases(Bbo& bbo) {
  if (bbo.instrument_name.empty()) {
    bbo.instrument_name = bbo.inst_id;
  }
  if (bbo.inst_id.empty()) {
    bbo.inst_id = bbo.instrument_name;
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

BookLevel level_from_okx_array(const nlohmann::json& level) {
  BookLevel out;
  if (!level.is_array() || level.size() < 2) {
    throw std::invalid_argument("book level must be [px,sz,...]");
  }
  auto px = parse_wire_number(level[0]);
  auto sz = parse_wire_number(level[1]);
  if (!px || !sz) {
    throw std::invalid_argument("book level px/sz not numeric");
  }
  out.px = *px;
  out.sz = *sz;
  if (level.size() >= 4) {
    if (auto n = parse_wire_i64(level[3])) {
      out.orders = static_cast<int>(*n);
    }
  }
  return out;
}

std::vector<BookLevel> levels_from_array(const nlohmann::json& arr) {
  std::vector<BookLevel> out;
  if (!arr.is_array()) {
    return out;
  }
  out.reserve(arr.size());
  for (const auto& level : arr) {
    out.push_back(level_from_okx_array(level));
  }
  return out;
}

bool is_book_channel(std::string_view channel) {
  return channel == "bbo-tbt" || channel == "books5" || channel == "books" ||
         channel == "books-l2-tbt" || channel == "books50-l2-tbt";
}

}  // namespace

nlohmann::json build_subscribe_arg(std::string_view channel, std::string_view inst_id) {
  return nlohmann::json{{"channel", std::string(channel)}, {"instId", std::string(inst_id)}};
}

nlohmann::json build_subscribe(const std::vector<nlohmann::json>& args) {
  return nlohmann::json{{"op", "subscribe"}, {"args", args}};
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

std::optional<std::int64_t> parse_wire_i64(const nlohmann::json& v) {
  if (v.is_null()) {
    return std::nullopt;
  }
  if (v.is_number_integer()) {
    return v.get<std::int64_t>();
  }
  if (v.is_number()) {
    return static_cast<std::int64_t>(v.get<double>());
  }
  if (v.is_string()) {
    const auto& s = v.get_ref<const std::string&>();
    if (s.empty()) {
      return std::nullopt;
    }
    try {
      return static_cast<std::int64_t>(std::stoll(s));
    } catch (...) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::optional<L2Book> book_from_okx_row(const nlohmann::json& row, std::string_view channel,
                                        std::string_view inst_id_fallback,
                                        std::string_view action) {
  if (!row.is_object()) {
    return std::nullopt;
  }
  L2Book book;
  book.channel = std::string(channel);
  book.action = std::string(action);
  if (row.contains("instId") && row["instId"].is_string()) {
    book.inst_id = row["instId"].get<std::string>();
  } else {
    book.inst_id = std::string(inst_id_fallback);
  }
  if (book.inst_id.empty()) {
    return std::nullopt;
  }
  if (auto ts = parse_wire_i64(row.value("ts", nlohmann::json()))) {
    book.ts_ms = *ts;
  }
  if (row.contains("seqId")) {
    book.seq_id = parse_wire_i64(row["seqId"]);
  }
  if (row.contains("bids")) {
    book.bids = levels_from_array(row["bids"]);
  }
  if (row.contains("asks")) {
    book.asks = levels_from_array(row["asks"]);
  }
  if (book.bids.empty() && book.asks.empty()) {
    return std::nullopt;
  }
  return book;
}

std::optional<Bbo> bbo_from_book(const L2Book& book) {
  if (book.bids.empty() && book.asks.empty()) {
    return std::nullopt;
  }
  Bbo bbo;
  bbo.inst_id = book.inst_id;
  bbo.instrument_name = book.inst_id;
  bbo.ts_ms = book.ts_ms;
  bbo.seq_id = book.seq_id;
  bbo.source = book.channel.empty() ? "bbo-tbt" : book.channel;
  if (!book.bids.empty()) {
    bbo.bid = book.bids.front().px;
    bbo.bid_sz = book.bids.front().sz;
    bbo.bid_amount = bbo.bid_sz;
  }
  if (!book.asks.empty()) {
    bbo.ask = book.asks.front().px;
    bbo.ask_sz = book.asks.front().sz;
    bbo.ask_amount = bbo.ask_sz;
  }
  return bbo;
}

std::vector<Trade> trades_from_okx_data(const nlohmann::json& data) {
  std::vector<Trade> out;
  if (!data.is_array()) {
    return out;
  }
  out.reserve(data.size());
  for (const auto& row : data) {
    if (!row.is_object()) {
      continue;
    }
    Trade t;
    t.inst_id = row.value("instId", "");
    if (t.inst_id.empty()) {
      continue;
    }
    t.side = row.value("side", "");
    if (auto px = parse_wire_number(row.value("px", nlohmann::json()))) {
      t.px = *px;
    }
    if (auto sz = parse_wire_number(row.value("sz", nlohmann::json()))) {
      t.sz = *sz;
    }
    if (auto ts = parse_wire_i64(row.value("ts", nlohmann::json()))) {
      t.ts_ms = *ts;
    }
    if (row.contains("tradeId")) {
      if (row["tradeId"].is_string()) {
        t.trade_id = row["tradeId"].get<std::string>();
      } else if (row["tradeId"].is_number()) {
        t.trade_id = std::to_string(row["tradeId"].get<std::int64_t>());
      }
    }
    if (row.contains("seqId")) {
      t.seq_id = parse_wire_i64(row["seqId"]);
    }
    if (auto c = parse_wire_i64(row.value("count", nlohmann::json()))) {
      t.count = static_cast<int>(*c);
    }
    out.push_back(std::move(t));
  }
  return out;
}

std::string apply_ws_payload(MarketCache& cache, const nlohmann::json& msg) {
  if (!msg.is_object()) {
    return {};
  }

  // OKX keepalive: plain "pong" is handled by caller; JSON events:
  if (msg.contains("event")) {
    cache.mark_message();
    const std::string event = msg.value("event", "");
    return event;
  }

  if (!msg.contains("arg") || !msg["arg"].is_object() || !msg.contains("data")) {
    return {};
  }

  cache.mark_message();
  const auto& arg = msg["arg"];
  const std::string channel = arg.value("channel", "");
  const std::string inst_fallback = arg.value("instId", "");
  const std::string action = msg.value("action", "");

  if (channel == "trades") {
    for (auto& trade : trades_from_okx_data(msg["data"])) {
      cache.upsert_trade(trade);
    }
    return channel;
  }

  if (is_book_channel(channel) && msg["data"].is_array()) {
    for (const auto& row : msg["data"]) {
      if (auto book = book_from_okx_row(row, channel, inst_fallback, action)) {
        // Incremental books*: for Wave-1 we store the latest push as-is
        // (full local book rebuild for deltas is Wave-2). bbo-tbt/books5 are snapshots.
        cache.upsert_book(*book);
        if (auto bbo = bbo_from_book(*book)) {
          cache.upsert_bbo(*bbo);
        }
      }
    }
    return channel;
  }

  return channel;
}

void MarketCache::upsert_bbo(const Bbo& bbo_in) {
  Bbo bbo = bbo_in;
  normalize_bbo_aliases(bbo);
  {
    std::lock_guard lock(mu_);
    bbo_[bbo.inst_id] = bbo;
    ++book_updates_;
  }
  publish_bbo_md(bbo);
}

std::optional<Bbo> MarketCache::get_bbo(const std::string& inst_id) const {
  std::lock_guard lock(mu_);
  auto it = bbo_.find(inst_id);
  if (it == bbo_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::upsert_book(const L2Book& book) {
  std::lock_guard lock(mu_);
  books_[book.inst_id] = book;
}

std::optional<L2Book> MarketCache::get_book(const std::string& inst_id) const {
  std::lock_guard lock(mu_);
  auto it = books_.find(inst_id);
  if (it == books_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::upsert_trade(const Trade& trade) {
  {
    std::lock_guard lock(mu_);
    last_trade_[trade.inst_id] = trade;
    ++trade_updates_;
  }
  try_publish_notify(NotifyKind::Ticker, trade.inst_id);
}

std::optional<Trade> MarketCache::last_trade(const std::string& inst_id) const {
  std::lock_guard lock(mu_);
  auto it = last_trade_.find(inst_id);
  if (it == last_trade_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void MarketCache::set_instruments(std::vector<std::string> inst_ids) {
  std::lock_guard lock(mu_);
  instruments_ = std::move(inst_ids);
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

}  // namespace okx::gateway
