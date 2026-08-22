#include "stink_gateway/spot_ws_trading.hpp"
#include "stink_gateway/env.hpp"

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>

namespace stink::gateway {
namespace {


std::string upper_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const std::unordered_map<std::string, std::string>& ws_v2_base_map() {
    static const std::unordered_map<std::string, std::string> m = {
        {"XBT", "BTC"}, {"XXBT", "BTC"}, {"XETH", "ETH"}, {"XXDG", "DOGE"},
        {"XDG", "DOGE"}, {"XXRP", "XRP"}, {"XXLM", "XLM"}, {"ZUSD", "USD"},
    };
    return m;
}

std::string map_base(const std::string& b) {
    const auto& m = ws_v2_base_map();
    auto it = m.find(b);
    return it == m.end() ? b : it->second;
}

double as_number(const nlohmann::json& v, double fallback = 0.0) {
    if (v.is_null()) return fallback;
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) {
        try {
            return std::stod(v.get<std::string>());
        } catch (...) {
            return fallback;
        }
    }
    return fallback;
}

std::string as_string(const nlohmann::json& v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<std::int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<std::uint64_t>());
    if (v.is_number_float()) return std::to_string(v.get<double>());
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return v.dump();
}

}  // namespace

bool spot_ws_trading_enabled() { return getenv_feat_bool("SPOT_WS_TRADING", false); }

std::string rest_altname_to_ws_symbol(const std::string& altname) {
    std::string raw = altname;
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.erase(raw.begin());
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.pop_back();
    if (raw.empty()) return raw;

    if (raw.find('/') != std::string::npos) {
        const auto slash = raw.find('/');
        std::string base = upper_copy(raw.substr(0, slash));
        std::string quote = upper_copy(raw.substr(slash + 1));
        return map_base(base) + "/" + map_base(quote);
    }

    const std::string u = upper_copy(raw);
    static const char* quotes[] = {"USDC", "USDT", "ZUSD", "USD", "EUR", "GBP", "ETH", "BTC", "XBT"};
    for (const char* quote : quotes) {
        const std::string q(quote);
        if (u.size() > q.size() && u.compare(u.size() - q.size(), q.size(), q) == 0) {
            std::string base = u.substr(0, u.size() - q.size());
            std::string q_out = (q == "ZUSD") ? "USD" : ((q == "XBT") ? "BTC" : q);
            return map_base(base) + "/" + q_out;
        }
    }
    return raw;
}

nlohmann::json build_ws_add_order_params(const nlohmann::json& rest_like, const std::string& token) {
    nlohmann::json params = nlohmann::json::object();
    params["token"] = token;

    std::string pair;
    if (rest_like.contains("symbol") && !rest_like["symbol"].is_null())
        pair = as_string(rest_like["symbol"]);
    else if (rest_like.contains("pair") && !rest_like["pair"].is_null())
        pair = as_string(rest_like["pair"]);
    if (pair.empty()) throw std::invalid_argument("add_order requires pair/symbol");
    params["symbol"] = rest_altname_to_ws_symbol(pair);

    std::string side;
    if (rest_like.contains("side") && !rest_like["side"].is_null())
        side = as_string(rest_like["side"]);
    else if (rest_like.contains("type") && !rest_like["type"].is_null())
        side = as_string(rest_like["type"]);
    if (side.empty()) throw std::invalid_argument("add_order requires side/type");
    params["side"] = lower_copy(side);

    std::string otype = "limit";
    if (rest_like.contains("order_type") && !rest_like["order_type"].is_null())
        otype = as_string(rest_like["order_type"]);
    else if (rest_like.contains("ordertype") && !rest_like["ordertype"].is_null())
        otype = as_string(rest_like["ordertype"]);
    params["order_type"] = lower_copy(otype);

    if (rest_like.contains("order_qty") && !rest_like["order_qty"].is_null())
        params["order_qty"] = as_number(rest_like["order_qty"]);
    else if (rest_like.contains("volume") && !rest_like["volume"].is_null())
        params["order_qty"] = as_number(rest_like["volume"]);
    else
        throw std::invalid_argument("add_order requires volume/order_qty");

    if (rest_like.contains("limit_price") && !rest_like["limit_price"].is_null())
        params["limit_price"] = as_number(rest_like["limit_price"]);
    else if (rest_like.contains("price") && !rest_like["price"].is_null()) {
        const double px = as_number(rest_like["price"]);
        if (px != 0.0 || params["order_type"].get<std::string>() != "market")
            params["limit_price"] = px;
    }

    if (rest_like.contains("cl_ord_id") && !rest_like["cl_ord_id"].is_null()) {
        const std::string cl = as_string(rest_like["cl_ord_id"]);
        if (!cl.empty()) params["cl_ord_id"] = cl;
    }

    if (rest_like.contains("order_userref") && !rest_like["order_userref"].is_null())
        params["order_userref"] = rest_like["order_userref"];
    else if (rest_like.contains("userref") && !rest_like["userref"].is_null())
        params["order_userref"] = rest_like["userref"];

    if (rest_like.contains("validate") && rest_like["validate"].is_boolean() && rest_like["validate"].get<bool>())
        params["validate"] = true;
    else if (rest_like.contains("validate") && rest_like["validate"].is_string()) {
        const std::string v = lower_copy(as_string(rest_like["validate"]));
        if (v == "true" || v == "1") params["validate"] = true;
    }

    if (rest_like.contains("post_only") && rest_like["post_only"].is_boolean())
        params["post_only"] = rest_like["post_only"].get<bool>();
    else if (rest_like.contains("oflags") && rest_like["oflags"].is_string()) {
        const std::string flags = lower_copy(as_string(rest_like["oflags"]));
        if (flags.find("post") != std::string::npos) params["post_only"] = true;
        if (flags.find("reduce") != std::string::npos) params["reduce_only"] = true;
    }

    if (rest_like.contains("reduce_only") && rest_like["reduce_only"].is_boolean())
        params["reduce_only"] = rest_like["reduce_only"].get<bool>();

    if (rest_like.contains("time_in_force") && !rest_like["time_in_force"].is_null())
        params["time_in_force"] = lower_copy(as_string(rest_like["time_in_force"]));
    else if (rest_like.contains("timeinforce") && !rest_like["timeinforce"].is_null())
        params["time_in_force"] = lower_copy(as_string(rest_like["timeinforce"]));

    if (rest_like.contains("cash_order_qty") && !rest_like["cash_order_qty"].is_null())
        params["cash_order_qty"] = as_number(rest_like["cash_order_qty"]);

    if (rest_like.contains("triggers") && rest_like["triggers"].is_object())
        params["triggers"] = rest_like["triggers"];
    if (rest_like.contains("conditional") && rest_like["conditional"].is_object())
        params["conditional"] = rest_like["conditional"];

    return params;
}

nlohmann::json normalize_rest_add_order_params(const nlohmann::json& gateway_like,
                                               const std::string& default_ordertype) {
    nlohmann::json out =
        gateway_like.is_object() ? gateway_like : nlohmann::json::object();

    if (!out.contains("type") || out["type"].is_null()) {
        if (out.contains("side") && !out["side"].is_null()) out["type"] = out["side"];
    }
    out.erase("side");

    if ((!out.contains("ordertype") || out["ordertype"].is_null()) &&
        (!out.contains("order_type") || out["order_type"].is_null())) {
        out["ordertype"] = default_ordertype;
    } else if (out.contains("order_type") && !out["order_type"].is_null() &&
               (!out.contains("ordertype") || out["ordertype"].is_null())) {
        out["ordertype"] = out["order_type"];
    }
    out.erase("order_type");

    if (out.contains("validate")) {
        bool keep = false;
        if (out["validate"].is_boolean()) {
            keep = out["validate"].get<bool>();
        } else if (out["validate"].is_string()) {
            const std::string v = lower_copy(as_string(out["validate"]));
            keep = (v == "true" || v == "1");
        }
        if (!keep) out.erase("validate");
    }

    static const char* strip[] = {"idempotent",
                                  "prefix",
                                  "order_qty",
                                  "limit_price",
                                  "order_userref",
                                  "post_only",
                                  "reduce_only",
                                  "time_in_force",
                                  "timeinforce",
                                  "cash_order_qty",
                                  "triggers",
                                  "conditional"};
    for (const char* key : strip) out.erase(key);

    return out;
}

nlohmann::json build_ws_cancel_order_params(const std::string& txid,
                                            const std::string& cl_ord_id,
                                            const std::string& token) {
    if (txid.empty() && cl_ord_id.empty())
        throw std::invalid_argument("cancel_order requires txid/order_id or cl_ord_id");
    nlohmann::json params = nlohmann::json::object();
    params["token"] = token;
    if (!txid.empty()) {
        params["order_id"] = nlohmann::json::array({txid});
    } else {
        params["cl_ord_id"] = nlohmann::json::array({cl_ord_id});
    }
    return params;
}

nlohmann::json build_ws_cancel_all_params(const std::string& token) {
    return nlohmann::json{{"token", token}};
}

nlohmann::json build_ws_cancel_after_params(int timeout_s, const std::string& token) {
    if (timeout_s < 0) throw std::invalid_argument("cancel_after timeout must be >= 0");
    if (timeout_s >= 86400) throw std::invalid_argument("cancel_after timeout must be < 86400");
    return nlohmann::json{{"timeout", timeout_s}, {"token", token}};
}

nlohmann::json normalize_ws_trading_response(const nlohmann::json& ws_msg) {
    const bool success = ws_msg.value("success", false);
    if (!success) {
        std::string err = "ws trading failed";
        if (ws_msg.contains("error")) {
            err = ws_msg["error"].is_string() ? ws_msg["error"].get<std::string>() : ws_msg["error"].dump();
        }
        throw std::runtime_error(err);
    }

    const std::string method = ws_msg.value("method", "");
    nlohmann::json result = ws_msg.contains("result") ? ws_msg["result"] : nlohmann::json::object();
    if (!result.is_object()) result = nlohmann::json::object();

    nlohmann::json out = result;
    out["via"] = "ws";
    out["success"] = true;
    if (ws_msg.contains("req_id")) out["req_id"] = ws_msg["req_id"];

    if (method == "add_order") {
        std::string oid;
        if (result.contains("order_id")) oid = as_string(result["order_id"]);
        if (!oid.empty()) out["txid"] = nlohmann::json::array({oid});
        if (!out.contains("descr")) out["descr"] = nlohmann::json::object();
    } else if (method == "cancel_order") {
        // REST CancelOrder returns {count: N}; WS returns order_id (string or list).
        if (!out.contains("count")) {
            int n = 0;
            if (result.contains("order_id")) {
                if (result["order_id"].is_array()) n = static_cast<int>(result["order_id"].size());
                else if (!result["order_id"].is_null()) n = 1;
            }
            out["count"] = n > 0 ? n : 1;
        }
    } else if (method == "cancel_all") {
        if (!out.contains("count")) out["count"] = 0;
    } else if (method == "cancel_all_orders_after") {
        // Keep currentTime / triggerTime; also expose timeout-friendly aliases.
        if (result.contains("currentTime") && !out.contains("current_time"))
            out["current_time"] = result["currentTime"];
        if (result.contains("triggerTime") && !out.contains("trigger_time"))
            out["trigger_time"] = result["triggerTime"];
    }

    return out;
}

}  // namespace stink::gateway
