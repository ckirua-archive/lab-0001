#include "binance_md/force_order.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  using namespace binance::md;
  const char* sample =
      R"({"e":"forceOrder","E":1700000000500,"o":{"s":"BTCUSDT","S":"SELL","o":"LIMIT",)"
      R"("f":"IOC","q":"0.014","p":"9910","ap":"9910","X":"FILLED","l":"0.014","z":"0.014",)"
      R"("T":1700000000400}})";
  auto events = parse_force_order_text(sample);
  assert(events.size() == 1);
  assert(events[0].symbol == "BTCUSDT");
  assert(events[0].side == ForceSide::Sell);
  assert(std::fabs(events[0].price - 9910.0) < 1e-9);
  assert(std::fabs(events[0].qty - 0.014) < 1e-9);
  assert(std::fabs(events[0].notional - 9910.0 * 0.014) < 1e-6);
  assert(liquidation_all() == "!forceOrder@arr");

  const char* arr =
      R"([{"e":"forceOrder","o":{"s":"ETHUSDT","S":"BUY","ap":"3500","l":"2","T":1700000001000}}])";
  auto many = parse_force_order_text(arr);
  assert(many.size() == 1);
  assert(many[0].side == ForceSide::Buy);
  assert(many[0].symbol == "ETHUSDT");

  const auto allow = default_force_order_symbols();
  const char* other =
      R"({"e":"forceOrder","o":{"s":"SOLUSDT","S":"SELL","ap":"100","z":"1","T":1700000002000}})";
  assert(parse_force_order_text(other, ForceSource::Um, 0, &allow).empty());
  assert(parse_force_order_text(sample, ForceSource::Um, 0, &allow).size() == 1);

  std::cout << "test_force_order_parse ok\n";
  return 0;
}
