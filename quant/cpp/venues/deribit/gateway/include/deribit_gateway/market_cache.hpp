#pragma once

#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace deribit::gateway {

struct Bbo {
  std::string instrument_name;
  std::optional<double> bid;
  std::optional<double> ask;
  std::optional<double> bid_amount;
  std::optional<double> ask_amount;
  std::optional<std::int64_t> ts_ms;
  std::string source{"book"};
};

struct OpenOrder {
  std::string order_id;
  std::string instrument_name;
  std::string direction;
  double price{0};
  double amount{0};
  double filled_amount{0};
  std::string order_state{"open"};
  nlohmann::json raw;
  bool is_open() const {
    return order_state == "open" || order_state == "untriggered";
  }
};

struct Position {
  std::string instrument_name;
  double size{0};
  std::optional<std::string> direction;
  std::optional<double> average_price;
  std::optional<double> mark_price;
  nlohmann::json raw;
};

struct PublicTrade {
  std::string instrument_name;
  std::string trade_id;
  std::string direction;
  double price{0};
  double amount{0};
  std::optional<std::int64_t> ts_ms;
  std::optional<std::string> liquidation;  // "M" / "T" / "MT" when present
  nlohmann::json raw;
};

/** Pure parsers (unit-tested). */
nlohmann::json build_auth_params(const std::string& client_id, const std::string& client_secret);
nlohmann::json build_refresh_params(const std::string& refresh_token);
nlohmann::json build_rpc(const std::string& method, const nlohmann::json& params, int req_id);

struct AuthTokens {
  std::string access_token;
  std::string refresh_token;
  int expires_in{0};
  std::string scope;
};

AuthTokens parse_auth_result(const nlohmann::json& result);
std::vector<std::string> parse_subscribe_result(const nlohmann::json& result);
std::optional<Bbo> bbo_from_book_data(const nlohmann::json& data);
std::optional<Bbo> bbo_from_ticker_data(const nlohmann::json& data);
std::optional<OpenOrder> parse_open_order(const nlohmann::json& obj);
std::optional<Position> parse_position(const nlohmann::json& obj);
std::vector<PublicTrade> parse_public_trades(const nlohmann::json& data);
std::vector<std::string> filter_btc_futures(const nlohmann::json& instruments);

class MarketCache {
 public:
  void set_authed(bool v);
  bool authed() const;

  void upsert_bbo(const Bbo& bbo);
  std::optional<Bbo> get_bbo(const std::string& instrument) const;

  void upsert_book(const std::string& instrument, nlohmann::json book);
  std::optional<nlohmann::json> get_book(const std::string& instrument) const;

  void upsert_order(const OpenOrder& order);
  void replace_orders(const std::vector<OpenOrder>& orders);
  std::vector<OpenOrder> open_orders(const std::optional<std::string>& instrument = std::nullopt) const;

  void upsert_position(const Position& pos);
  void replace_positions(const std::vector<Position>& positions);
  std::vector<Position> positions() const;

  void set_instruments(std::vector<nlohmann::json> instruments);
  std::vector<nlohmann::json> instruments() const;

  void push_trade(const PublicTrade& trade);
  std::optional<PublicTrade> last_trade(const std::string& instrument) const;
  std::vector<PublicTrade> recent_trades(std::size_t max_n = 32) const;

  void push_liquidation(const PublicTrade& trade);
  std::optional<PublicTrade> last_liquidation(const std::string& instrument) const;
  std::vector<PublicTrade> recent_liquidations(std::size_t max_n = 32) const;

  void set_subscribed_channels(std::vector<std::string> channels);
  std::vector<std::string> subscribed_channels() const;

  void mark_message();

 private:
  mutable std::mutex mu_;
  bool authed_{false};
  std::unordered_map<std::string, Bbo> bbo_;
  std::unordered_map<std::string, nlohmann::json> books_;
  std::unordered_map<std::string, OpenOrder> orders_;
  std::unordered_map<std::string, Position> positions_;
  std::vector<nlohmann::json> instruments_;
  std::unordered_map<std::string, PublicTrade> last_trade_;
  std::unordered_map<std::string, PublicTrade> last_liquidation_;
  std::vector<PublicTrade> recent_trades_;
  std::vector<PublicTrade> recent_liquidations_;
  std::vector<std::string> subscribed_channels_;
  static constexpr std::size_t kMaxRecent = 256;
};

}  // namespace deribit::gateway
