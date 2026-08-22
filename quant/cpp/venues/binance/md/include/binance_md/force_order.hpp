#pragma once
#include "binance_md/core.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace binance::md {

enum class ForceSide : std::uint8_t { Buy = 0, Sell = 1 };
enum class ForceSource : std::uint8_t { Um = 0, Cm = 1 };

struct ForceOrderEvent {
  std::uint64_t seq{0};
  std::uint64_t ts_ns{0};
  std::uint64_t recv_ns{0};
  std::string symbol;
  ForceSide side{ForceSide::Buy};
  ForceSource source{ForceSource::Um};
  double qty{0.0};
  double price{0.0};
  double notional{0.0};
};

inline std::string_view liquidation_all() { return "!forceOrder@arr"; }

/** Default allowlist for Kraken MM liq shadow (BTC/ETH linear). Empty set = all. */
std::unordered_set<std::string> default_force_order_symbols();
/** Parse ``BINANCE_MD_SYMBOLS`` (comma list). ``*`` / ``ALL`` / empty-after-explicit = all. */
std::unordered_set<std::string> force_order_symbols_from_env();
bool symbol_allowed(const std::string& symbol, const std::unordered_set<std::string>& allow);

std::vector<ForceOrderEvent> parse_force_order_payload(
    const json& payload, ForceSource source = ForceSource::Um, std::uint64_t recv_ns = 0,
    const std::unordered_set<std::string>* allow = nullptr);
std::vector<ForceOrderEvent> parse_force_order_text(
    std::string_view text, ForceSource source = ForceSource::Um, std::uint64_t recv_ns = 0,
    const std::unordered_set<std::string>* allow = nullptr);

const char* force_side_name(ForceSide side);
const char* force_source_name(ForceSource source);

}  // namespace binance::md
