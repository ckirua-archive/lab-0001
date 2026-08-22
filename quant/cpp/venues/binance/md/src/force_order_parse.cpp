#include "binance_md/force_order.hpp"
#include "ull/env.hpp"
#include <cctype>
#include <cmath>
#include <optional>
#include <sstream>

namespace binance::md {
namespace {

double as_f64(const json& v) {
  if (v.is_number()) return v.get<double>();
  if (v.is_string()) {
    try { return std::stod(v.get<std::string>()); } catch (...) { return 0.0; }
  }
  return 0.0;
}

std::uint64_t as_u64(const json& v) {
  if (v.is_number_unsigned()) return v.get<std::uint64_t>();
  if (v.is_number_integer()) {
    const auto n = v.get<std::int64_t>();
    return n > 0 ? static_cast<std::uint64_t>(n) : 0;
  }
  if (v.is_string()) {
    try { return static_cast<std::uint64_t>(std::stoull(v.get<std::string>())); }
    catch (...) { return 0; }
  }
  return 0;
}

std::uint64_t ms_to_ns(std::uint64_t ms) {
  if (ms == 0) return 0;
  if (ms >= 1'000'000'000'000'000ULL) return ms;
  return ms * 1'000'000ULL;
}

ForceSide parse_side(const json& v) {
  std::string s = v.is_string() ? v.get<std::string>() : "";
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (s == "BUY" || s == "B" || s == "BID") return ForceSide::Buy;
  return ForceSide::Sell;
}

std::optional<ForceOrderEvent> parse_row(const json& row, ForceSource source,
                                         std::uint64_t recv_ns) {
  if (!row.is_object()) return std::nullopt;
  const json* body = &row;
  if (row.contains("o") && row["o"].is_object()) body = &row["o"];
  else if (row.contains("order") && row["order"].is_object()) body = &row["order"];

  std::string symbol;
  if (body->contains("s") && (*body)["s"].is_string()) symbol = (*body)["s"].get<std::string>();
  else if (body->contains("symbol") && (*body)["symbol"].is_string())
    symbol = (*body)["symbol"].get<std::string>();
  for (char& c : symbol) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (symbol.empty()) return std::nullopt;

  ForceSide side = ForceSide::Sell;
  if (body->contains("S")) side = parse_side((*body)["S"]);
  else if (body->contains("side")) side = parse_side((*body)["side"]);

  double price = 0.0;
  if (body->contains("ap")) price = as_f64((*body)["ap"]);
  if (price <= 0.0 && body->contains("p")) price = as_f64((*body)["p"]);
  if (price <= 0.0 && body->contains("price")) price = as_f64((*body)["price"]);

  double qty = 0.0;
  if (body->contains("z")) qty = as_f64((*body)["z"]);
  if (qty <= 0.0 && body->contains("l")) qty = as_f64((*body)["l"]);
  if (qty <= 0.0 && body->contains("q")) qty = as_f64((*body)["q"]);
  if (qty <= 0.0 && body->contains("quantity")) qty = as_f64((*body)["quantity"]);

  std::uint64_t ts_ms = 0;
  if (body->contains("T")) ts_ms = as_u64((*body)["T"]);
  if (ts_ms == 0 && row.contains("E")) ts_ms = as_u64(row["E"]);
  if (ts_ms == 0 && row.contains("T")) ts_ms = as_u64(row["T"]);

  if (!(price > 0.0) || !(qty > 0.0) || !std::isfinite(price) || !std::isfinite(qty)) {
    return std::nullopt;
  }
  const double notional = price * qty;
  if (!(notional > 0.0) || !std::isfinite(notional)) return std::nullopt;

  ForceOrderEvent ev;
  ev.ts_ns = ms_to_ns(ts_ms);
  ev.recv_ns = recv_ns;
  ev.symbol = std::move(symbol);
  ev.side = side;
  ev.source = source;
  ev.qty = qty;
  ev.price = price;
  ev.notional = notional;
  return ev;
}

void collect(const json& node, ForceSource source, std::uint64_t recv_ns,
             std::vector<ForceOrderEvent>& out, const std::unordered_set<std::string>* allow) {
  if (node.is_array()) {
    for (const auto& item : node) collect(item, source, recv_ns, out, allow);
    return;
  }
  if (!node.is_object()) return;
  if (node.contains("data")) {
    const auto& data = node["data"];
    if (data.is_array() || data.is_object()) {
      collect(data, source, recv_ns, out, allow);
      return;
    }
  }
  const bool looks =
      (node.contains("e") && node["e"].is_string() &&
       (node["e"].get<std::string>() == "forceOrder" ||
        node["e"].get<std::string>() == "forceorder")) ||
      node.contains("o") || node.contains("order");
  if (!looks && !node.contains("s") && !node.contains("symbol")) return;
  if (auto ev = parse_row(node, source, recv_ns)) {
    if (symbol_allowed(ev->symbol, allow ? *allow : std::unordered_set<std::string>{})) {
      out.push_back(std::move(*ev));
    }
  }
}

}  // namespace

const char* force_side_name(ForceSide side) {
  return side == ForceSide::Buy ? "buy" : "sell";
}
const char* force_source_name(ForceSource source) {
  return source == ForceSource::Cm ? "cm" : "um";
}

std::unordered_set<std::string> default_force_order_symbols() {
  return {"BTCUSDT", "ETHUSDT"};
}

bool symbol_allowed(const std::string& symbol, const std::unordered_set<std::string>& allow) {
  if (allow.empty()) return true;
  return allow.count(symbol) > 0;
}

std::unordered_set<std::string> force_order_symbols_from_env() {
  // Unset → default BTC/ETH. Explicit "*" / "ALL" / "" → all symbols.
  const auto raw_opt = ull::getenv_string(ull::env_name("SYMBOLS"));
  if (!raw_opt) return default_force_order_symbols();
  std::string raw = *raw_opt;
  for (char& c : raw) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (raw.empty() || raw == "*" || raw == "ALL" || raw == "ANY") {
    return {};
  }
  std::unordered_set<std::string> out;
  std::stringstream ss(raw);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
    if (!tok.empty()) out.insert(tok);
  }
  return out;
}

std::vector<ForceOrderEvent> parse_force_order_payload(const json& payload, ForceSource source,
                                                       std::uint64_t recv_ns,
                                                       const std::unordered_set<std::string>* allow) {
  std::vector<ForceOrderEvent> out;
  collect(payload, source, recv_ns, out, allow);
  return out;
}

std::vector<ForceOrderEvent> parse_force_order_text(std::string_view text, ForceSource source,
                                                    std::uint64_t recv_ns,
                                                    const std::unordered_set<std::string>* allow) {
  try {
    return parse_force_order_payload(json::parse(text), source, recv_ns, allow);
  } catch (...) {
    return {};
  }
}

}  // namespace binance::md
