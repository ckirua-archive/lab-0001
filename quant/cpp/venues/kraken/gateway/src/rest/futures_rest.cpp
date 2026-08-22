#include "stink_gateway/futures_rest.hpp"

#include "stink_gateway/detail/crypto.hpp"
#include "stink_gateway/http_client.hpp"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

std::string env_or(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
}

std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

void load_dotenv_defaults() {
    const char* home = std::getenv("HOME");
    if (!home) return;
    std::ifstream in(std::filesystem::path(home) / ".env");
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
        auto s = trim(line);
        if (s.empty() || s[0] == '#' || s.find('=') == std::string::npos) continue;
        const auto eq = s.find('=');
        std::string key = trim(s.substr(0, eq));
        std::string val = trim(s.substr(eq + 1));
        if (!val.empty() && (val.front() == '"' || val.front() == '\'')) val = val.substr(1);
        if (!val.empty() && (val.back() == '"' || val.back() == '\'')) val.pop_back();
        if (std::getenv(key.c_str()) == nullptr) setenv(key.c_str(), val.c_str(), 0);
    }
}

std::string strip_derivatives_prefix(const std::string& url_path) {
    constexpr const char* prefix = "/derivatives";
    if (url_path.size() >= std::strlen(prefix) &&
        url_path.compare(0, std::strlen(prefix), prefix) == 0) {
        return url_path.substr(std::strlen(prefix));
    }
    return url_path;
}

}  // namespace

std::pair<std::string, std::string> load_futures_credentials() {
    load_dotenv_defaults();

    static const std::pair<const char*, const char*> pairs[] = {
        {"KRAKEN_KEY", "KRAKEN_SECRET"},
        {"KRAKEN_FUTURES_API_KEY", "KRAKEN_FUTURES_API_SECRET"},
        {"KRAKEN_FUTURES_KEY", "KRAKEN_FUTURES_SECRET"},
        {"KRAKEN_API_KEY", "KRAKEN_API_SECRET"},
    };
    for (const auto& [kn, sn] : pairs) {
        const std::string key = trim(env_or(kn));
        const std::string secret = trim(env_or(sn));
        if (!key.empty() && !secret.empty()) return {key, secret};
    }
    throw std::runtime_error(
        "Missing Kraken Futures credentials: set KRAKEN_KEY/SECRET or KRAKEN_FUTURES_API_KEY/SECRET");
}

KrakenFuturesRest::KrakenFuturesRest(std::optional<std::string> api_key,
                                     std::optional<std::string> api_secret,
                                     double timeout_s,
                                     AcquireFn acquire_fn,
                                     RateLimitHook on_rate_limit)
    : timeout_s_(timeout_s),
      acquire_fn_(std::move(acquire_fn)),
      on_rate_limit_(std::move(on_rate_limit)) {
    if (!api_key || !api_secret) {
        auto creds = load_futures_credentials();
        api_key_ = creds.first;
        api_secret_ = creds.second;
    } else {
        api_key_ = *api_key;
        api_secret_ = *api_secret;
    }
}

nlohmann::json KrakenFuturesRest::json_params(const nlohmann::json& params) {
    nlohmann::json out = nlohmann::json::object();
    if (!params.is_object()) return out;
    for (auto it = params.begin(); it != params.end(); ++it) {
        if (!it.value().is_null()) out[it.key()] = it.value();
    }
    return out;
}

std::string KrakenFuturesRest::next_nonce() {
    auto ms = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    if (ms <= last_nonce_) ms = last_nonce_ + 1;
    last_nonce_ = ms;
    return std::to_string(ms);
}

std::string KrakenFuturesRest::sign(const std::string& postdata,
                                    const std::string& nonce,
                                    const std::string& url_path) const {
    const std::string sign_path = strip_derivatives_prefix(url_path);
    const std::string preimage = postdata + nonce + sign_path;
    const auto digest = detail::sha256(preimage);
    const auto secret = detail::base64_decode(api_secret_);
    const auto mac = detail::hmac_sha512(secret.data(), secret.size(), digest.data(), digest.size());
    return detail::base64_encode(mac.data(), mac.size());
}

nlohmann::json KrakenFuturesRest::request(const std::string& method,
                                          const std::string& url_path,
                                          const nlohmann::json& params,
                                          bool priv) {
    if (acquire_fn_) acquire_fn_();

    auto filtered = json_params(params);
    std::map<std::string, std::string> fields;
    for (auto it = filtered.begin(); it != filtered.end(); ++it) {
        if (it.value().is_string()) {
            fields[it.key()] = it.value().get<std::string>();
        } else if (it.value().is_number_integer()) {
            fields[it.key()] = std::to_string(it.value().get<std::int64_t>());
        } else if (it.value().is_number_float()) {
            fields[it.key()] = std::to_string(it.value().get<double>());
        } else if (it.value().is_boolean()) {
            fields[it.key()] = it.value().get<bool>() ? "true" : "false";
        } else {
            fields[it.key()] = it.value().dump();
        }
    }

    std::string postdata;
    std::string url = std::string(kHost) + url_path;
    HttpClient client(timeout_s_);
    std::map<std::string, std::string> headers{{"User-Agent", kUserAgent}};

    if (method == "GET") {
        if (!fields.empty()) {
            url += '?';
            bool first = true;
            for (const auto& [k, v] : fields) {
                if (!first) url += '&';
                first = false;
                url += detail::url_encode(k) + '=' + detail::url_encode(v);
            }
        }
    } else {
        std::ostringstream oss;
        bool first = true;
        for (const auto& [k, v] : fields) {
            if (!first) oss << '&';
            first = false;
            oss << detail::url_encode(k) << '=' << detail::url_encode(v);
        }
        postdata = oss.str();
        headers["Content-Type"] = "application/x-www-form-urlencoded";
    }

    if (priv) {
        const std::string nonce = next_nonce();
        headers["APIKey"] = api_key_;
        headers["Nonce"] = nonce;
        headers["Authent"] = sign(postdata, nonce, url_path);
    }

    HttpResponse resp;
    if (method == "GET") {
        resp = client.get(url, headers);
    } else {
        resp = client.post(url, postdata, headers);
    }

    nlohmann::json payload;
    try {
        payload = nlohmann::json::parse(resp.body);
    } catch (...) {
        throw std::runtime_error("Futures invalid JSON (HTTP " + std::to_string(resp.status) + ")");
    }

    if (!resp.ok()) {
        std::string msg = resp.body.substr(0, 300);
        if (payload.contains("error")) msg = payload["error"].dump();
        if (resp.status == 429 || msg.find("rate") != std::string::npos ||
            msg.find("too many") != std::string::npos) {
            if (on_rate_limit_) on_rate_limit_(msg, 5.0);
        }
        throw std::runtime_error("Futures HTTP " + std::to_string(resp.status) + ": " + msg);
    }

    if (payload.contains("result") && payload["result"].is_string() &&
        payload["result"].get<std::string>() == "error") {
        const std::string err = payload.contains("error") ? payload["error"].dump() : "unknown";
        if (err.find("rate") != std::string::npos || err.find("too many") != std::string::npos) {
            if (on_rate_limit_) on_rate_limit_(err, 5.0);
        }
        throw std::runtime_error("Futures API error: " + err);
    }

    return payload;
}

nlohmann::json KrakenFuturesRest::flex_margin() {
    auto acc = request("GET", "/derivatives/api/v3/accounts", {}, true);
    const auto& flex = acc["accounts"]["flex"];
    return nlohmann::json{
        {"available_margin", flex.value("availableMargin", 0.0)},
        {"portfolio_value", flex.value("portfolioValue", 0.0)},
        {"balance_value", flex.value("balanceValue", 0.0)},
        {"collateral_value", flex.value("collateralValue", 0.0)},
        {"pnl", flex.value("pnl", 0.0)},
    };
}

nlohmann::json KrakenFuturesRest::open_positions() {
    return request("GET", "/derivatives/api/v3/openpositions", {}, true)["openPositions"];
}

nlohmann::json KrakenFuturesRest::open_orders() {
    return request("GET", "/derivatives/api/v3/openorders", {}, true)["openOrders"];
}

nlohmann::json KrakenFuturesRest::fills(const std::string& last_fill_time) {
    nlohmann::json params = nlohmann::json::object();
    if (!last_fill_time.empty()) params["lastFillTime"] = last_fill_time;
    return request("GET", "/derivatives/api/v3/fills", params, true)["fills"];
}

nlohmann::json KrakenFuturesRest::send_order(const nlohmann::json& params) {
    return request("POST", "/derivatives/api/v3/sendorder", params, true);
}

nlohmann::json build_edit_order_params(const nlohmann::json& params) {
    nlohmann::json out = nlohmann::json::object();
    if (!params.is_object()) {
        throw std::invalid_argument("edit_order requires object params");
    }

    auto first_string = [&](std::initializer_list<const char*> keys) -> std::string {
        for (const char* k : keys) {
            if (!params.contains(k) || params[k].is_null()) continue;
            const auto& v = params[k];
            if (v.is_string()) {
                auto s = v.get<std::string>();
                if (!s.empty()) return s;
            } else if (v.is_number_integer()) {
                return std::to_string(v.get<std::int64_t>());
            }
        }
        return {};
    };

    const std::string oid = first_string({"orderId", "order_id"});
    const std::string cli = first_string({"cliOrdId", "cli_ord_id"});
    if (oid.empty() && cli.empty()) {
        throw std::invalid_argument("edit_order requires orderId or cliOrdId");
    }
    if (!oid.empty()) out["orderId"] = oid;
    if (!cli.empty()) out["cliOrdId"] = cli;

    auto copy_if = [&](const char* out_key, std::initializer_list<const char*> keys) {
        for (const char* k : keys) {
            if (!params.contains(k) || params[k].is_null()) continue;
            out[out_key] = params[k];
            return;
        }
    };
    copy_if("size", {"size"});
    copy_if("limitPrice", {"limitPrice", "limit_price"});

    std::string qty = first_string({"qtyMode", "qty_mode"});
    if (qty.empty()) qty = "RELATIVE";
    for (char& c : qty) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (qty != "ABSOLUTE" && qty != "RELATIVE") qty = "RELATIVE";
    out["qtyMode"] = qty;
    return out;
}

nlohmann::json KrakenFuturesRest::edit_order(const nlohmann::json& params) {
    return request("POST", "/derivatives/api/v3/editorder", build_edit_order_params(params), true);
}

nlohmann::json KrakenFuturesRest::cancel_order(const std::string& order_id,
                                               const std::string& cli_ord_id) {
    nlohmann::json p = nlohmann::json::object();
    if (!order_id.empty()) p["order_id"] = order_id;
    if (!cli_ord_id.empty()) p["cliOrdId"] = cli_ord_id;
    return request("POST", "/derivatives/api/v3/cancelorder", p, true);
}

nlohmann::json KrakenFuturesRest::cancel_all_orders(const std::string& symbol) {
    nlohmann::json p = nlohmann::json::object();
    if (!symbol.empty()) p["symbol"] = symbol;
    return request("POST", "/derivatives/api/v3/cancelallorders", p, true);
}

nlohmann::json KrakenFuturesRest::cancel_all_orders_after(int timeout_s) {
    return request("POST", "/derivatives/api/v3/cancelallordersafter", {{"timeout", timeout_s}}, true);
}

nlohmann::json KrakenFuturesRest::instruments() {
    return request("GET", "/derivatives/api/v3/instruments")["instruments"];
}

nlohmann::json KrakenFuturesRest::tickers() {
    return request("GET", "/derivatives/api/v3/tickers")["tickers"];
}

nlohmann::json KrakenFuturesRest::history(const std::string& symbol) {
    return request("GET", "/derivatives/api/v3/history", {{"symbol", symbol}})["history"];
}

nlohmann::json normalize_charts_ohlc(const nlohmann::json& payload) {
    nlohmann::json out = nlohmann::json::array();
    const auto& candles = payload.contains("candles") ? payload["candles"] : nlohmann::json::array();
    if (!candles.is_array()) return out;
    for (const auto& c : candles) {
        if (!c.is_object()) continue;
        std::int64_t t_ms = 0;
        if (c.contains("time")) {
            if (c["time"].is_number_integer()) t_ms = c["time"].get<std::int64_t>();
            else if (c["time"].is_number()) t_ms = static_cast<std::int64_t>(c["time"].get<double>());
            else if (c["time"].is_string()) {
                try {
                    t_ms = std::stoll(c["time"].get<std::string>());
                } catch (...) {
                    t_ms = 0;
                }
            }
        }
        auto num = [](const nlohmann::json& row, const char* key) -> double {
            if (!row.contains(key) || row[key].is_null()) return 0.0;
            if (row[key].is_number()) return row[key].get<double>();
            if (row[key].is_string()) {
                try {
                    return std::stod(row[key].get<std::string>());
                } catch (...) {
                    return 0.0;
                }
            }
            return 0.0;
        };
        int n_trades = 0;
        if (c.contains("trades") && !c["trades"].is_null()) {
            if (c["trades"].is_number_integer()) n_trades = c["trades"].get<int>();
            else if (c["trades"].is_number()) n_trades = static_cast<int>(c["trades"].get<double>());
            else if (c["trades"].is_string()) {
                try {
                    n_trades = std::stoi(c["trades"].get<std::string>());
                } catch (...) {
                    n_trades = 0;
                }
            }
        }
        out.push_back({{"ts", t_ms / 1000},
                       {"open", num(c, "open")},
                       {"high", num(c, "high")},
                       {"low", num(c, "low")},
                       {"close", num(c, "close")},
                       {"volume", num(c, "volume")},
                       {"n_trades", n_trades}});
    }
    std::sort(out.begin(), out.end(), [](const nlohmann::json& a, const nlohmann::json& b) {
        return a.value("ts", 0) < b.value("ts", 0);
    });
    return out;
}

nlohmann::json KrakenFuturesRest::ohlc(const std::string& symbol,
                                       int lookback_m,
                                       const std::string& resolution) {
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    const int lb = std::max(1, lookback_m);
    const std::int64_t end = static_cast<std::int64_t>(now);
    const std::int64_t start = end - static_cast<std::int64_t>(lb) * 60 - 60;
    const std::string res = resolution.empty() ? "1m" : resolution;
    const std::string path = "/api/charts/v1/trade/" + symbol + "/" + res;
    auto payload = request("GET", path, {{"from", start}, {"to", end}}, false);
    return normalize_charts_ohlc(payload);
}

std::map<std::string, FutInstrumentMeta> KrakenFuturesRest::instrument_meta(
    const std::vector<std::string>& symbols) {
    std::map<std::string, FutInstrumentMeta> out;
    std::map<std::string, bool> want;
    for (const auto& s : symbols) want[s] = true;

    for (const auto& raw : instruments()) {
        const std::string sym = raw.value("symbol", "");
        if (!want.empty() && !want.count(sym)) continue;

        double im = 0.01;
        const auto levels = raw.contains("retailMarginLevels") ? raw["retailMarginLevels"]
                         : raw.contains("marginLevels")       ? raw["marginLevels"]
                                                               : nlohmann::json::array();
        if (levels.is_array() && !levels.empty() && levels[0].contains("initialMargin")) {
            im = levels[0]["initialMargin"].get<double>();
        }

        int size_decimals = 4;
        if (raw.contains("contractValueTradePrecision")) {
            size_decimals = raw["contractValueTradePrecision"].get<int>();
        }

        FutInstrumentMeta meta{
            sym,
            raw.value("tickSize", 0.01),
            size_decimals,
            raw.value("contractSize", 1.0),
            im,
            raw.value("tradeable", false),
        };
        out[sym] = meta;
    }
    return out;
}

}  // namespace stink::gateway
