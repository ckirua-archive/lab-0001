#include "stink_gateway/spot_rest.hpp"

#include "stink_gateway/detail/crypto.hpp"
#include "stink_gateway/http_client.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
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

std::string default_nonce_path(const std::string& api_key) {
    const std::string override_path = env_or("STINK_NONCE_PATH");
    if (!override_path.empty()) return override_path;

    std::filesystem::path base;
    const std::string env_dir = env_or("STINK_NONCE_DIR");
    if (!env_dir.empty()) {
        base = std::filesystem::path(env_dir);
    } else {
        const char* home = std::getenv("HOME");
        base = std::filesystem::path(home ? home : "/tmp") / ".cache" / "stink-quoter";
    }

    auto digest = detail::sha256(api_key);
    std::ostringstream oss;
    for (int i = 0; i < 8 && i < static_cast<int>(digest.size()); ++i) {
        oss << std::hex << (digest[static_cast<std::size_t>(i)] & 0xFF);
    }
    return (base / ("kraken_nonce_" + oss.str())).string();
}

std::map<std::string, std::string> json_to_form(const nlohmann::json& j) {
    std::map<std::string, std::string> out;
    if (!j.is_object()) return out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.value().is_null()) continue;
        if (it.value().is_string()) {
            out[it.key()] = it.value().get<std::string>();
        } else if (it.value().is_number_integer()) {
            out[it.key()] = std::to_string(it.value().get<std::int64_t>());
        } else if (it.value().is_number_float()) {
            out[it.key()] = std::to_string(it.value().get<double>());
        } else if (it.value().is_boolean()) {
            out[it.key()] = it.value().get<bool>() ? "true" : "false";
        } else {
            out[it.key()] = it.value().dump();
        }
    }
    return out;
}

}  // namespace

std::pair<std::string, std::string> load_spot_credentials() {
    const std::string spot_k = trim(env_or("KRAKEN_SPOT_KEY"));
    const std::string spot_s = trim(env_or("KRAKEN_SPOT_SECRET"));
    if (!spot_k.empty() && !spot_s.empty()) return {spot_k, spot_s};

    const std::string k = trim(env_or("KRAKEN_KEY"));
    const std::string s = trim(env_or("KRAKEN_SECRET"));
    if (!k.empty() && !s.empty()) return {k, s};

    throw std::runtime_error(
        "Missing Kraken spot credentials: set KRAKEN_SPOT_KEY/SECRET or KRAKEN_KEY/SECRET");
}

KrakenSpotRest::KrakenSpotRest(std::optional<std::string> api_key,
                               std::optional<std::string> api_secret,
                               double timeout_s,
                               AcquireFn acquire_fn,
                               RateLimitHook on_rate_limit)
    : timeout_s_(timeout_s),
      acquire_fn_(std::move(acquire_fn)),
      on_rate_limit_(std::move(on_rate_limit)) {
    std::string secret_b64;
    if (!api_key || !api_secret) {
        auto creds = load_spot_credentials();
        api_key_ = creds.first;
        secret_b64 = creds.second;
    } else {
        api_key_ = *api_key;
        secret_b64 = *api_secret;
    }
    secret_ = detail::base64_decode(secret_b64);
    nonce_path_ = default_nonce_path(api_key_);

    try {
        std::ifstream in(nonce_path_);
        if (in) {
            std::int64_t v = 0;
            in >> v;
            if (v > 0) nonce_last_ = v;
        }
    } catch (...) {
    }
}

std::string KrakenSpotRest::next_nonce() {
    std::lock_guard lock(nonce_mutex_);
    const auto now = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    std::int64_t nxt = now > nonce_last_ ? now : nonce_last_ + 1;
    nonce_last_ = nxt;

    try {
        std::filesystem::create_directories(std::filesystem::path(nonce_path_).parent_path());
        const auto tmp = nonce_path_ + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            out << nxt;
        }
        std::filesystem::rename(tmp, nonce_path_);
    } catch (...) {
    }
    return std::to_string(nxt);
}

void KrakenSpotRest::bump_nonce(std::int64_t jump) {
    std::lock_guard lock(nonce_mutex_);
    const auto now = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    std::int64_t nxt = std::max({nonce_last_ + std::max<std::int64_t>(1, jump), now + jump});
    nonce_last_ = nxt;
    try {
        std::filesystem::create_directories(std::filesystem::path(nonce_path_).parent_path());
        const auto tmp = nonce_path_ + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            out << nxt;
        }
        std::filesystem::rename(tmp, nonce_path_);
    } catch (...) {
    }
}

std::string KrakenSpotRest::sign(const std::string& path,
                                 const std::string& postdata,
                                 const std::string& nonce) const {
    const auto hash = detail::sha256(nonce + postdata);
    std::vector<unsigned char> message;
    message.reserve(path.size() + hash.size());
    message.insert(message.end(), path.begin(), path.end());
    message.insert(message.end(), hash.begin(), hash.end());
    const auto mac = detail::hmac_sha512(secret_.data(), secret_.size(), message.data(), message.size());
    return detail::base64_encode(mac.data(), mac.size());
}

bool KrakenSpotRest::is_rate_limit_error(const std::string& msg) {
    std::string m = msg;
    for (auto& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return m.find("rate limit") != std::string::npos || m.find("eapi:rate") != std::string::npos ||
           (m.find("exceeded") != std::string::npos && m.find("rate") != std::string::npos) ||
           m.find("temporary lockout") != std::string::npos ||
           m.find("too many requests") != std::string::npos;
}

bool KrakenSpotRest::is_invalid_nonce_error(const std::string& msg) {
    std::string m = msg;
    for (auto& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return m.find("invalid nonce") != std::string::npos || m.find("eapi:invalid nonce") != std::string::npos;
}

bool KrakenSpotRest::is_transient_error(const std::string& msg) {
    if (is_rate_limit_error(msg) || is_invalid_nonce_error(msg)) return true;
    std::string m = msg;
    for (auto& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static const char* tokens[] = {"internal error", "timeout", "temporar", "unavailable",
                                   "service", "busy", "egeneral:temporary"};
    for (const char* tok : tokens) {
        if (m.find(tok) != std::string::npos) return true;
    }
    return false;
}

nlohmann::json KrakenSpotRest::query_private(const std::string& path, const nlohmann::json& data) {
    std::string p = path;
    if (!p.empty() && p[0] != '/') p = "/0/private/" + p;

    constexpr int max_retries = 5;
    std::exception_ptr last_err;

    for (int attempt = 0; attempt < max_retries; ++attempt) {
        if (acquire_fn_) acquire_fn_();

        auto fields = json_to_form(data);
        const std::string nonce = next_nonce();
        fields["nonce"] = nonce;

        std::ostringstream post;
        bool first = true;
        for (const auto& [k, v] : fields) {
            if (!first) post << '&';
            first = false;
            post << detail::url_encode(k) << '=' << detail::url_encode(v);
        }
        const std::string postdata = post.str();

        HttpClient client(timeout_s_);
        std::map<std::string, std::string> headers{
            {"API-Key", api_key_},
            {"API-Sign", sign(p, postdata, nonce)},
            {"User-Agent", kUserAgent},
            {"Content-Type", "application/x-www-form-urlencoded"},
        };

        try {
            const auto resp = client.post(kApiHost + p, postdata, headers);
            nlohmann::json body;
            try {
                body = nlohmann::json::parse(resp.body);
            } catch (...) {
                throw std::runtime_error("invalid JSON from Kraken spot (status=" + std::to_string(resp.status) + ")");
            }

            if (body.contains("error") && body["error"].is_array() && !body["error"].empty()) {
                std::ostringstream joined;
                for (const auto& e : body["error"]) {
                    if (!joined.str().empty()) joined << ';';
                    joined << e.get<std::string>();
                }
                const std::string err_str = joined.str();
                if (is_invalid_nonce_error(err_str)) {
                    bump_nonce();
                    last_err = std::make_exception_ptr(std::runtime_error(err_str));
                    continue;
                }
                if (is_rate_limit_error(err_str)) {
                    if (on_rate_limit_) on_rate_limit_(err_str, 5.0);
                    last_err = std::make_exception_ptr(std::runtime_error(err_str));
                    continue;
                }
                if (is_transient_error(err_str)) {
                    last_err = std::make_exception_ptr(std::runtime_error(err_str));
                    continue;
                }
                throw std::runtime_error("Kraken private error: " + err_str);
            }

            if (body.contains("result")) return body["result"];
            return nlohmann::json::object();
        } catch (const std::runtime_error& e) {
            last_err = std::current_exception();
            if (attempt + 1 >= max_retries) break;
        }
    }

    if (last_err) std::rethrow_exception(last_err);
    throw std::runtime_error("Kraken private request failed");
}

nlohmann::json KrakenSpotRest::public_get(const std::string& path,
                                        const std::map<std::string, std::string>& params) {
    if (acquire_fn_) acquire_fn_();

    std::string url = std::string(kApiHost) + path;
    if (!params.empty()) {
        url += '?';
        bool first = true;
        for (const auto& [k, v] : params) {
            if (!first) url += '&';
            first = false;
            url += detail::url_encode(k) + '=' + detail::url_encode(v);
        }
    }

    HttpClient client(timeout_s_);
    const auto resp = client.get(url, {{"User-Agent", kUserAgent}});
    auto body = nlohmann::json::parse(resp.body);
    if (body.contains("error") && body["error"].is_array() && !body["error"].empty()) {
        throw std::runtime_error("Kraken public error: " + body["error"].dump());
    }
    return body.contains("result") ? body["result"] : body;
}

nlohmann::json KrakenSpotRest::balance() { return query_private("/0/private/Balance"); }

nlohmann::json KrakenSpotRest::open_orders() {
    auto raw = query_private("/0/private/OpenOrders");
    return raw.contains("open") ? raw["open"] : nlohmann::json::object();
}

nlohmann::json KrakenSpotRest::query_orders(const std::vector<std::string>& txids) {
    if (txids.empty()) return nlohmann::json::object();
    std::ostringstream oss;
    for (std::size_t i = 0; i < txids.size(); ++i) {
        if (i) oss << ',';
        oss << txids[i];
    }
    return query_private("/0/private/QueryOrders", {{"txid", oss.str()}});
}

nlohmann::json KrakenSpotRest::add_order(const nlohmann::json& params) {
    return query_private("/0/private/AddOrder", params);
}

nlohmann::json KrakenSpotRest::add_market_order(const nlohmann::json& params) {
    auto p = params;
    if (!p.contains("ordertype")) p["ordertype"] = "market";
    return query_private("/0/private/AddOrder", p);
}

nlohmann::json KrakenSpotRest::cancel_order(const std::string& txid, const std::string& cl_ord_id) {
    nlohmann::json data = nlohmann::json::object();
    if (!txid.empty()) data["txid"] = txid;
    if (!cl_ord_id.empty()) data["cl_ord_id"] = cl_ord_id;
    return query_private("/0/private/CancelOrder", data);
}

nlohmann::json KrakenSpotRest::cancel_all() { return query_private("/0/private/CancelAll"); }

nlohmann::json KrakenSpotRest::cancel_all_orders_after(int timeout_s) {
    return query_private("/0/private/CancelAllOrdersAfter", {{"timeout", timeout_s}});
}

nlohmann::json KrakenSpotRest::get_websockets_token() {
    return query_private("/0/private/GetWebSocketsToken");
}

nlohmann::json KrakenSpotRest::asset_pairs(const std::vector<std::string>& pairs) {
    std::map<std::string, std::string> params;
    if (!pairs.empty()) {
        std::ostringstream oss;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            if (i) oss << ',';
            oss << pairs[i];
        }
        params["pair"] = oss.str();
    }
    return public_get("/0/public/AssetPairs", params);
}

nlohmann::json KrakenSpotRest::ticker(const std::string& pair) {
    return public_get("/0/public/Ticker", {{"pair", pair}});
}

nlohmann::json KrakenSpotRest::ohlc(const std::string& pair, int interval, std::optional<int> since) {
    std::map<std::string, std::string> params{{"pair", pair}, {"interval", std::to_string(interval)}};
    if (since) params["since"] = std::to_string(*since);
    return public_get("/0/public/OHLC", params);
}

nlohmann::json KrakenSpotRest::trades(const std::string& pair, const std::string& since) {
    std::map<std::string, std::string> params{{"pair", pair}};
    if (!since.empty()) params["since"] = since;
    return public_get("/0/public/Trades", params);
}

}  // namespace stink::gateway
