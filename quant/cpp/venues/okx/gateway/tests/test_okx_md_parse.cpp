#include "okx_gateway/market_cache.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace okx::gateway;

static int g_failures = 0;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n"; \
      ++g_failures;                                                                 \
    }                                                                               \
  } while (0)

static void test_subscribe_builders() {
  auto arg = build_subscribe_arg("bbo-tbt", "BTC-USDT-SWAP");
  CHECK(arg["channel"] == "bbo-tbt");
  CHECK(arg["instId"] == "BTC-USDT-SWAP");
  auto wrap = build_subscribe({arg, build_subscribe_arg("trades", "BTC-USDT-SWAP")});
  CHECK(wrap["op"] == "subscribe");
  CHECK(wrap["args"].is_array());
  CHECK(wrap["args"].size() == 2);
  CHECK(wrap["args"][1]["channel"] == "trades");
}

static void test_bbo_tbt_and_trades_parse() {
  const char* bbo_json = R"({
    "arg": {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
    "data": [{
      "asks": [["72572.1", "12.5", "0", "3"]],
      "bids": [["72572", "8.1", "0", "2"]],
      "ts": "1787254478904",
      "seqId": 334934831958
    }]
  })";
  const char* trade_json = R"({
    "arg": {"channel": "trades", "instId": "BTC-USDT-SWAP"},
    "data": [{
      "instId": "BTC-USDT-SWAP",
      "tradeId": "130639474",
      "px": "72572",
      "sz": "1.5",
      "side": "sell",
      "ts": "1787254478910",
      "count": "2",
      "seqId": 1234
    }]
  })";

  MarketCache cache;
  auto bbo_msg = nlohmann::json::parse(bbo_json);
  CHECK(apply_ws_payload(cache, bbo_msg) == "bbo-tbt");
  auto bbo = cache.get_bbo("BTC-USDT-SWAP");
  CHECK(bbo.has_value());
  CHECK(bbo->bid && *bbo->bid == 72572.0);
  CHECK(bbo->ask && *bbo->ask == 72572.1);
  CHECK(bbo->bid_sz && *bbo->bid_sz == 8.1);
  CHECK(bbo->ask_sz && *bbo->ask_sz == 12.5);
  CHECK(bbo->source == "bbo-tbt");
  CHECK(bbo->instrument_name == "BTC-USDT-SWAP");

  auto book = cache.get_book("BTC-USDT-SWAP");
  CHECK(book.has_value());
  CHECK(book->bids.size() == 1);
  CHECK(book->asks.size() == 1);
  CHECK(book->channel == "bbo-tbt");

  auto trade_msg = nlohmann::json::parse(trade_json);
  CHECK(apply_ws_payload(cache, trade_msg) == "trades");
  auto last = cache.last_trade("BTC-USDT-SWAP");
  CHECK(last.has_value());
  CHECK(last->side == "sell");
  CHECK(last->px == 72572.0);
  CHECK(last->sz == 1.5);
  CHECK(last->trade_id == "130639474");
  CHECK(cache.book_update_count() >= 1);
  CHECK(cache.trade_update_count() >= 1);
}

static void test_books5_and_books_l2_tbt_parse() {
  const char* books5 = R"({
    "arg": {"channel": "books5", "instId": "BTC-USDT-SWAP"},
    "data": [{
      "asks": [["111.06","1","0","1"],["111.07","2","0","1"]],
      "bids": [["111.05","3","0","1"],["111.04","4","0","1"]],
      "instId": "BTC-USDT-SWAP",
      "ts": "1670324386802",
      "seqId": 1
    }]
  })";
  const char* l2 = R"({
    "arg": {"channel": "books-l2-tbt", "instId": "BTC-USDT-SWAP"},
    "action": "snapshot",
    "data": [{
      "asks": [["200.1","5","0","1"]],
      "bids": [["200.0","6","0","1"]],
      "ts": "1670324386802",
      "seqId": 10
    }]
  })";

  MarketCache cache;
  CHECK(apply_ws_payload(cache, nlohmann::json::parse(books5)) == "books5");
  auto b5 = cache.get_book("BTC-USDT-SWAP");
  CHECK(b5 && b5->bids.size() == 2 && b5->asks.size() == 2);
  auto bbo5 = cache.get_bbo("BTC-USDT-SWAP");
  CHECK(bbo5 && bbo5->bid && *bbo5->bid == 111.05);

  CHECK(apply_ws_payload(cache, nlohmann::json::parse(l2)) == "books-l2-tbt");
  auto bl = cache.get_book("BTC-USDT-SWAP");
  CHECK(bl && bl->action == "snapshot" && bl->channel == "books-l2-tbt");
  auto bbol = cache.get_bbo("BTC-USDT-SWAP");
  CHECK(bbol && bbol->bid && *bbol->bid == 200.0);
}

static void test_subscribe_event() {
  MarketCache cache;
  auto msg = nlohmann::json::parse(
      R"({"event":"subscribe","arg":{"channel":"bbo-tbt","instId":"BTC-USDT-SWAP"},"connId":"x"})");
  CHECK(apply_ws_payload(cache, msg) == "subscribe");
  CHECK(cache.message_count() == 1);
}

int main() {
  test_subscribe_builders();
  test_bbo_tbt_and_trades_parse();
  test_books5_and_books_l2_tbt_parse();
  test_subscribe_event();
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_okx_md_parse ok\n";
  return 0;
}
