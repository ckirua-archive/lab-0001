#include "deribit_gateway/market_cache.hpp"

#include <iostream>

using namespace deribit::gateway;

static int failures = 0;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n"; \
      ++failures;                                                                  \
    }                                                                              \
  } while (0)

int main() {
  {
    nlohmann::json book = {{"instrument_name", "BTC-PERPETUAL"},
                           {"type", "snapshot"},
                           {"bids", nlohmann::json::array({nlohmann::json::array({100.0, 1.5})})},
                           {"asks", nlohmann::json::array({nlohmann::json::array({101.0, 2.0})})},
                           {"timestamp", 123}};
    auto bbo = bbo_from_book_data(book);
    CHECK(bbo.has_value());
    CHECK(bbo->bid && *bbo->bid == 100.0);
    CHECK(bbo->ask && *bbo->ask == 101.0);
  }

  {
    nlohmann::json change = {{"instrument_name", "BTC-PERPETUAL"},
                             {"type", "change"},
                             {"bids", nlohmann::json::array(
                                          {nlohmann::json::array({"new", 99.0, 1.0})})}};
    CHECK(!bbo_from_book_data(change).has_value());
  }

  {
    nlohmann::json ticker = {{"instrument_name", "BTC-PERPETUAL"},
                             {"best_bid_price", 10.0},
                             {"best_ask_price", 11.0},
                             {"best_bid_amount", 3.0},
                             {"best_ask_amount", 4.0}};
    auto bbo = bbo_from_ticker_data(ticker);
    CHECK(bbo && bbo->source == "ticker");
    CHECK(bbo->bid && *bbo->bid == 10.0);
  }

  {
    nlohmann::json instruments = nlohmann::json::array(
        {nlohmann::json{{"instrument_name", "BTC-PERPETUAL"},
                        {"kind", "future"},
                        {"base_currency", "BTC"},
                        {"is_active", true}},
         nlohmann::json{{"instrument_name", "ETH-PERPETUAL"},
                        {"kind", "future"},
                        {"base_currency", "ETH"},
                        {"is_active", true}}});
    auto names = filter_btc_futures(instruments);
    CHECK(names.size() == 1);
    CHECK(names[0] == "BTC-PERPETUAL");
  }

  {
    auto sub = parse_subscribe_result(nlohmann::json::array({"a", "b"}));
    CHECK(sub.size() == 2);
  }

  {
    nlohmann::json trades = nlohmann::json::array({
        {{"trade_id", "1"},
         {"instrument_name", "BTC-PERPETUAL"},
         {"direction", "buy"},
         {"price", 100.0},
         {"amount", 1.0},
         {"timestamp", 1},
         {"liquidation", "T"}}});
    auto parsed = parse_public_trades(trades);
    CHECK(parsed.size() == 1);
    CHECK(parsed[0].liquidation && *parsed[0].liquidation == "T");
  }

  if (failures) {
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
