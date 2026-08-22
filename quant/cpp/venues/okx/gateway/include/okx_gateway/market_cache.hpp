#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace okx::gateway {

struct Bbo {
  std::string inst_id;
  /** Alias for handlers / Deribit-shaped RPC (`instrument_name`). */
  std::string instrument_name;
  std::optional<double> bid;
  std::optional<double> ask;
  std::optional<double> bid_sz;
  std::optional<double> ask_sz;
  std::optional<double> bid_amount;  // alias of bid_sz
  std::optional<double> ask_amount;  // alias of ask_sz
  std::optional<std::int64_t> ts_ms;
  std::optional<std::int64_t> seq_id;
  std::string source{"bbo-tbt"};
};

struct Trade {
  std::string inst_id;
  std::string side;  // "buy" / "sell"
  double px{0};
  double sz{0};
  std::int64_t ts_ms{0};
  std::string trade_id;
  std::optional<std::int64_t> seq_id;
  int count{1};
};

struct BookLevel {
  double px{0};
  double sz{0};
  int orders{0};
};

struct L2Book {
  std::string inst_id;
  std::int64_t ts_ms{0};
  std::optional<std::int64_t> seq_id;
  std::string action;  // "" | "snapshot" | "update"
  std::string channel;  // bbo-tbt | books5 | books-l2-tbt | …
  std::vector<BookLevel> bids;
  std::vector<BookLevel> asks;
};

/** Pure parsers / builders (unit-tested). */
nlohmann::json build_subscribe_arg(std::string_view channel, std::string_view inst_id);
nlohmann::json build_subscribe(const std::vector<nlohmann::json>& args);

std::optional<double> parse_wire_number(const nlohmann::json& v);
std::optional<std::int64_t> parse_wire_i64(const nlohmann::json& v);

/** Parse one books/bbo-tbt data row into L2Book (levels are [px,sz,liq,orders]). */
std::optional<L2Book> book_from_okx_row(const nlohmann::json& row, std::string_view channel,
                                        std::string_view inst_id_fallback,
                                        std::string_view action = "");

std::optional<Bbo> bbo_from_book(const L2Book& book);
std::vector<Trade> trades_from_okx_data(const nlohmann::json& data);

/**
 * Apply one WS text payload to the cache.
 * Returns channel name when handled (`bbo-tbt`, `trades`, `books5`, …),
 * or event name (`subscribe` / `error` / `pong`).
 */
std::string apply_ws_payload(class MarketCache& cache, const nlohmann::json& msg);

class MarketCache {
 public:
  void upsert_bbo(const Bbo& bbo);
  std::optional<Bbo> get_bbo(const std::string& inst_id) const;

  void upsert_book(const L2Book& book);
  std::optional<L2Book> get_book(const std::string& inst_id) const;

  void upsert_trade(const Trade& trade);
  std::optional<Trade> last_trade(const std::string& inst_id) const;

  void set_instruments(std::vector<std::string> inst_ids);
  std::vector<std::string> instruments() const;

  void mark_message();
  std::uint64_t message_count() const;
  std::uint64_t book_update_count() const;
  std::uint64_t trade_update_count() const;

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::string, Bbo> bbo_;
  std::unordered_map<std::string, L2Book> books_;
  std::unordered_map<std::string, Trade> last_trade_;
  std::vector<std::string> instruments_;
  std::uint64_t messages_{0};
  std::uint64_t book_updates_{0};
  std::uint64_t trade_updates_{0};
};

}  // namespace okx::gateway
