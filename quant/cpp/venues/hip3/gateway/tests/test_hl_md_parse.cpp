#include "hip3_gateway/market_cache.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace hip3::gateway;

static int g_failures = 0;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n"; \
      ++g_failures;                                                                 \
    }                                                                               \
  } while (0)

static void test_subscribe_builders() {
  auto l2 = build_l2_book_sub("xyz:AAPL", true);
  CHECK(l2["type"] == "l2Book");
  CHECK(l2["coin"] == "xyz:AAPL");
  CHECK(l2["fast"] == true);
  auto tr = build_trades_sub("xyz:TSLA");
  CHECK(tr["type"] == "trades");
  CHECK(tr["coin"] == "xyz:TSLA");
  auto wrap = build_subscribe(l2);
  CHECK(wrap["method"] == "subscribe");
  CHECK(wrap["subscription"]["coin"] == "xyz:AAPL");
}

static void test_meta_universe() {
  nlohmann::json meta = {
      {"universe",
       nlohmann::json::array(
           {{{"name", "xyz:AAPL"}, {"szDecimals", 3}},
            {{"name", "xyz:TSLA"}, {"szDecimals", 3}},
            {{"name", "BTC"}, {"szDecimals", 5}}})}};
  auto coins = coins_from_meta_response(meta, "xyz:");
  CHECK(coins.size() == 2);
  CHECK(coins[0] == "xyz:AAPL");
  CHECK(coins[1] == "xyz:TSLA");

  nlohmann::json bundled = nlohmann::json::array({meta, nlohmann::json::array()});
  auto coins2 = coins_from_meta_response(bundled, "xyz:");
  CHECK(coins2.size() == 2);
}

static void test_l2_and_trades_parse() {
  const char* book_json =
      R"({"channel":"l2Book","data":{"coin":"xyz:AAPL","time":1787251995620,"levels":[[{"px":"315.29","sz":"13.346","n":2},{"px":"315.28","sz":"46.879","n":3}],[{"px":"315.33","sz":"15.7","n":1},{"px":"315.34","sz":"31.548","n":1}]],"fast":true}})";
  const char* trade_json =
      R"({"channel":"trades","data":[{"coin":"xyz:AAPL","side":"B","px":"315.3","sz":"0.634","time":1787251792550,"hash":"0xabc","tid":1}]})";

  MarketCache cache;
  auto book_msg = nlohmann::json::parse(book_json);
  CHECK(apply_ws_payload(cache, book_msg) == "l2Book");
  auto bbo = cache.get_bbo("xyz:AAPL");
  CHECK(bbo.has_value());
  CHECK(bbo->bid && *bbo->bid == 315.29);
  CHECK(bbo->ask && *bbo->ask == 315.33);
  CHECK(bbo->bid_sz && *bbo->bid_sz == 13.346);
  CHECK(bbo->fast);

  auto book = cache.get_book("xyz:AAPL");
  CHECK(book.has_value());
  CHECK(book->bids.size() == 2);
  CHECK(book->asks.size() == 2);
  CHECK(book->fast);

  auto trade_msg = nlohmann::json::parse(trade_json);
  CHECK(apply_ws_payload(cache, trade_msg) == "trades");
  auto last = cache.last_trade("xyz:AAPL");
  CHECK(last.has_value());
  CHECK(last->side == "B");
  CHECK(last->px == 315.3);
  CHECK(last->sz == 0.634);
  CHECK(cache.book_update_count() >= 1);
  CHECK(cache.trade_update_count() >= 1);
}

int main() {
  test_subscribe_builders();
  test_meta_universe();
  test_l2_and_trades_parse();
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_hl_md_parse ok\n";
  return 0;
}
