#include "stink_gateway/futures_private_ws.hpp"
#include "stink_gateway/env.hpp"

#include "stink_gateway/detail/crypto.hpp"
#include "stink_gateway/futures_rest.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/shm_notify.hpp"
#include "stink_gateway/tls_socket.hpp"
#include "stink_gateway/ws_frame.hpp"
#include "stink_gateway/ws_multiplexer.hpp"

#include "stink_gateway/io_uring_reactor.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <initializer_list>
#include <sstream>
#include <thread>

namespace stink::gateway {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double ms_to_s(const nlohmann::json& v) {
    if (!v.is_number()) return 0.0;
    const double x = v.get<double>();
    return x > 1e12 ? x / 1000.0 : x;
}

double iso_to_s(const std::string& raw) {
    if (raw.empty()) return 0.0;
    std::tm tm{};
    std::istringstream ss(raw);
    ss >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%S");
    if (ss.fail()) return 0.0;
    return static_cast<double>(timegm(&tm));
}


double json_field_number(const nlohmann::json& obj, const char* key, double fallback = 0.0) {
    if (!obj.contains(key) || obj[key].is_null()) return fallback;
    const auto& v = obj[key];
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

double json_first_number(const nlohmann::json& obj, std::initializer_list<const char*> keys,
                         double fallback = 0.0) {
    for (const char* k : keys) {
        if (!obj.contains(k) || obj[k].is_null()) continue;
        return json_field_number(obj, k, fallback);
    }
    return fallback;
}

bool json_field_bool(const nlohmann::json& obj, const char* key, bool fallback = false) {
    if (!obj.contains(key) || obj[key].is_null()) return fallback;
    const auto& v = obj[key];
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "1" || s == "true" || s == "yes") return true;
        if (s == "0" || s == "false" || s == "no" || s.empty()) return false;
    }
    return fallback;
}

}  // namespace

bool futures_private_ws_enabled() { return getenv_feat_bool("FUTURES_PRIVATE_WS", true); }

std::string json_string_or_empty(const nlohmann::json& v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<std::int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<std::uint64_t>());
    if (v.is_number_float()) return std::to_string(v.get<double>());
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return {};
}

std::string json_field_string(const nlohmann::json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key)) return {};
    return json_string_or_empty(obj[key]);
}

std::string json_first_string(const nlohmann::json& obj, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        std::string s = json_field_string(obj, k);
        if (!s.empty()) return s;
    }
    return {};
}

std::string sign_futures_ws_challenge(const std::string& api_secret_b64, const std::string& challenge) {
    const auto digest = detail::sha256(challenge);
    const auto secret = detail::base64_decode(api_secret_b64);
    const auto mac = detail::hmac_sha512(secret.data(), secret.size(), digest.data(), digest.size());
    return detail::base64_encode(mac.data(), mac.size());
}

nlohmann::json rest_fill_to_ws_row(const nlohmann::json& row) {
    std::string side = json_first_string(row, {"side"});
    for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    nlohmann::json out = row.is_object() ? row : nlohmann::json::object();
    out["fill_id"] = json_first_string(row, {"fill_id", "fillId"});
    out["order_id"] = json_first_string(row, {"order_id", "orderId"});
    out["instrument"] = json_first_string(row, {"instrument", "symbol"});
    out["symbol"] = json_first_string(row, {"symbol", "instrument"});
    out["side"] = side;
    if (!row.contains("qty") && row.contains("size")) out["qty"] = row["size"];
    if (!row.contains("size") && row.contains("qty")) out["size"] = row["qty"];
    if (row.contains("buy") && !row["buy"].is_null()) out["buy"] = json_field_bool(row, "buy");
    else if (!side.empty()) out["buy"] = side.rfind("b", 0) == 0;
    out["fill_type"] = json_first_string(row, {"fill_type", "fillType"});
    if (row.contains("fee_paid") && !row["fee_paid"].is_null()) out["fee_paid"] = row["fee_paid"];
    else if (row.contains("fee") && !row["fee"].is_null()) out["fee_paid"] = row["fee"];
    out["fee_currency"] = json_first_string(row, {"fee_currency", "feeCurrency"});
    if (row.contains("time") && !row["time"].is_null()) out["time"] = row["time"];
    else if (row.contains("fillTime") && !row["fillTime"].is_null()) out["time"] = row["fillTime"];
    out["cliOrdId"] = json_first_string(row, {"cliOrdId", "cli_ord_id"});
    out["cli_ord_id"] = json_first_string(row, {"cli_ord_id", "cliOrdId"});
    out["order_type"] = json_first_string(row, {"order_type", "orderType"});
    return out;
}

nlohmann::json normalize_futures_order(const nlohmann::json& row) {
    const std::string oid = json_first_string(row, {"order_id", "orderId"});
    if (oid.empty()) return nlohmann::json();

    std::string side;
    if (row.contains("direction") && !row["direction"].is_null() && row["direction"].is_number()) {
        side = row["direction"].get<int>() == 0 ? "buy" : "sell";
    } else {
        side = json_first_string(row, {"side"});
        for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    const std::string instrument = json_first_string(row, {"instrument", "symbol"});
    const std::string cli = json_first_string(row, {"cliOrdId", "cli_ord_id", "clientOrderId"});
    const double qty = json_first_number(row, {"qty", "size"});
    const double filled = json_first_number(row, {"filled", "filledSize"});
    const double limit = json_first_number(row, {"limit_price", "limitPrice", "price"});

    nlohmann::json time = nlohmann::json();
    if (row.contains("time") && !row["time"].is_null()) time = row["time"];
    else if (row.contains("last_update_time") && !row["last_update_time"].is_null())
        time = row["last_update_time"];

    return nlohmann::json{
        {"order_id", oid},
        {"orderId", oid},
        {"symbol", instrument},
        {"side", side},
        {"size", qty},
        {"qty", qty},
        {"filledSize", filled},
        {"filled", filled},
        {"limitPrice", limit},
        {"price", limit},
        {"cliOrdId", cli},
        {"cli_ord_id", cli},
        {"reduceOnly", json_field_bool(row, "reduce_only", json_field_bool(row, "reduceOnly"))},
        {"type", json_first_string(row, {"type", "orderType"})},
        {"time", time},
    };
}

nlohmann::json normalize_futures_position(const nlohmann::json& row) {
    const std::string instrument = json_first_string(row, {"instrument", "symbol"});
    if (instrument.empty()) return nlohmann::json();

    const double bal = json_first_number(row, {"balance", "size"});
    std::string side_raw = json_first_string(row, {"side"});
    for (auto& c : side_raw) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    std::string side;
    double size = 0.0;
    const double abs_size = std::abs(json_field_number(row, "size"));
    if (side_raw.rfind("l", 0) == 0) {
        side = "long";
        size = bal ? std::abs(bal) : abs_size;
    } else if (side_raw.rfind("s", 0) == 0) {
        side = "short";
        size = bal ? std::abs(bal) : abs_size;
    } else {
        side = bal >= 0 ? "long" : "short";
        size = std::abs(bal);
    }

    const double entry = json_first_number(row, {"entry_price", "entryPrice", "price"});
    return nlohmann::json{
        {"symbol", instrument},
        {"side", side},
        {"size", size},
        {"balance", bal},
        {"price", entry},
        {"entryPrice", entry},
        {"pnl", json_field_number(row, "pnl")},
        {"mark_price", json_first_number(row, {"mark_price", "markPrice"})},
        {"unrealized_funding", json_field_number(row, "unrealized_funding")},
    };
}

nlohmann::json normalize_futures_fill(const nlohmann::json& row, int seq) {
    std::string fill_id = json_first_string(row, {"fill_id", "fillId"});
    const std::string order_id = json_first_string(row, {"order_id", "orderId"});
    if (fill_id.empty() && order_id.empty()) return nlohmann::json();

    std::string side;
    if (row.contains("buy") && !row["buy"].is_null()) {
        side = json_field_bool(row, "buy") ? "buy" : "sell";
    } else {
        side = json_first_string(row, {"side"});
        for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (side.rfind("b", 0) == 0) side = "buy";
        else if (side.rfind("s", 0) == 0) side = "sell";
    }

    const std::string instrument = json_first_string(row, {"instrument", "symbol", "product_id"});
    const std::string cli = json_first_string(row, {"cliOrdId", "cli_ord_id"});

    int time_ms = 0;
    if (row.contains("time") && row["time"].is_number()) {
        const double t = row["time"].get<double>();
        time_ms = static_cast<int>(t > 1e12 ? t : t * 1000.0);
    }

    nlohmann::json fee_paid = nlohmann::json();
    if (row.contains("fee_paid") && !row["fee_paid"].is_null()) fee_paid = row["fee_paid"];

    return nlohmann::json{
        {"seq", seq},
        {"fill_id", fill_id.empty() ? ("seq-" + std::to_string(seq)) : fill_id},
        {"order_id", order_id},
        {"cliOrdId", cli},
        {"cli_ord_id", cli},
        {"symbol", instrument},
        {"price", json_field_number(row, "price")},
        {"qty", json_first_number(row, {"qty", "size"})},
        {"side", side},
        {"fill_type", json_first_string(row, {"fill_type", "fillType"})},
        {"fee_paid", fee_paid},
        {"fee_currency", json_first_string(row, {"fee_currency", "feeCurrency"})},
        {"time", ms_to_s(row.contains("time") && row["time"].is_number() ? row["time"] : nlohmann::json(0))},
        {"time_ms", time_ms},
        {"order_type", json_first_string(row, {"order_type", "orderType"})},
        {"fillTime", json_first_string(row, {"fillTime", "fill_time"})},
    };
}

nlohmann::json normalize_account_log(const nlohmann::json& row, int seq) {
    if (!row.contains("id") && json_first_string(row, {"booking_uid", "bookingUid"}).empty()) {
        return nlohmann::json();
    }
    const std::string date_raw = json_field_string(row, "date");
    const std::string asset = json_field_string(row, "asset");
    const std::string contract = json_first_string(row, {"contract", "symbol", "instrument"});
    return nlohmann::json{
        {"seq", seq},
        {"id", row.contains("id") && !row["id"].is_null() ? row["id"] : nlohmann::json()},
        {"booking_uid", json_first_string(row, {"booking_uid", "bookingUid"})},
        {"date", date_raw},
        {"ts", iso_to_s(date_raw)},
        {"asset", asset},
        {"symbol", contract.empty() ? asset : contract},
        {"info", json_field_string(row, "info")},
        {"margin_account", json_first_string(row, {"margin_account", "marginAccount"})},
        {"realized_pnl", json_field_number(row, "realized_pnl")},
        {"fee", json_field_number(row, "fee")},
        {"funding_rate", json_field_number(row, "funding_rate")},
        {"realized_funding", json_field_number(row, "realized_funding")},
        {"collateral", json_field_string(row, "collateral")},
        {"execution", json_field_string(row, "execution")},
    };
}

FuturesPrivateWs::FuturesPrivateWs(std::optional<std::string> api_key,
                                   std::optional<std::string> api_secret,
                                   std::string url,
                                   std::vector<std::string> feeds,
                                   double stale_after_s,
                                   int fill_ring,
                                   int acct_log_ring,
                                   RestFillsFn rest_fills_fn)
    : url_(std::move(url)),
      feeds_(std::move(feeds)),
      stale_after_s_(stale_after_s),
      fill_ring_(std::max(100, fill_ring)),
      acct_log_ring_(std::max(100, acct_log_ring)),
      rest_fills_fn_(std::move(rest_fills_fn)) {
    if (!api_key || !api_secret) {
        auto creds = load_futures_credentials();
        api_key_ = creds.first;
        api_secret_ = creds.second;
    } else {
        api_key_ = *api_key;
        api_secret_ = *api_secret;
    }
}

FuturesPrivateWs::~FuturesPrivateWs() { stop(); }

void FuturesPrivateWs::start() {
    if (mux_handle_ || thread_.joinable()) return;
    stop_ = false;
    if (ws_multiplexer_unified()) {
        mux_handle_ = WsMultiplexer::instance().add_session(build_session_loop());
        return;
    }
    thread_ = std::thread([this] { thread_main(); });
}

void FuturesPrivateWs::stop(double timeout_s) {
    stop_ = true;
    if (mux_handle_) {
        WsMultiplexer::instance().remove_session(mux_handle_);
        mux_handle_ = nullptr;
    }
    if (thread_.joinable()) thread_.join();
    std::lock_guard lock(mutex_);
    connected_ = false;
    subscribed_.clear();
    authenticated_ = false;
}

bool FuturesPrivateWs::connected() const {
    std::lock_guard lock(mutex_);
    return connected_ && !subscribed_.empty();
}

bool FuturesPrivateWs::is_healthy(std::optional<double> max_age_s) const {
    const double age_lim = max_age_s ? *max_age_s : stale_after_s_;
    std::lock_guard lock(mutex_);
    if (!connected_ || subscribed_.empty()) return false;

    std::set<std::string> need = {"open_orders", "open_positions"};
    for (const auto& f : feeds_) {
        if (need.count(f) && !subscribed_.count(f)) return false;
    }
    // Snapshot flags must not keep the feed "healthy" with a stale last_msg
    // (hours-old cache would skip REST fallback for open_orders).
    if (last_msg_ts_ <= 0) return false;
    return (now_s() - last_msg_ts_) <= age_lim;
}

double FuturesPrivateWs::last_msg_age_s() const {
    std::lock_guard lock(mutex_);
    if (last_msg_ts_ <= 0) return 1e9;
    return std::max(0.0, now_s() - last_msg_ts_);
}

nlohmann::json FuturesPrivateWs::open_orders() const {
    std::lock_guard lock(mutex_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto& [_, v] : orders_) out.push_back(v);
    return out;
}

nlohmann::json FuturesPrivateWs::open_positions() const {
    std::lock_guard lock(mutex_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto& [_, v] : positions_) out.push_back(v);
    return out;
}

nlohmann::json FuturesPrivateWs::fills_since(std::optional<int> cursor) const {
    const int cur = cursor.value_or(0);
    std::lock_guard lock(mutex_);
    nlohmann::json fills = nlohmann::json::array();
    int new_cur = cur;
    for (const auto& f : fills_) {
        if (f.value("seq", 0) > cur) {
            fills.push_back(f);
            new_cur = std::max(new_cur, f.value("seq", 0));
        }
    }
    if (fills.empty() && !fills_.empty()) {
        new_cur = std::max(new_cur, fills_.back().value("seq", cur));
    }
    return nlohmann::json{{"cursor", new_cur}, {"fills", fills}};
}

nlohmann::json FuturesPrivateWs::account_log_since(std::optional<int> cursor) const {
    const int cur = cursor.value_or(0);
    std::lock_guard lock(mutex_);
    nlohmann::json logs = nlohmann::json::array();
    int new_cur = cur;
    for (const auto& e : account_log_) {
        if (e.value("seq", 0) > cur) {
            logs.push_back(e);
            new_cur = std::max(new_cur, e.value("seq", 0));
        }
    }
    if (logs.empty() && !account_log_.empty()) {
        new_cur = std::max(new_cur, account_log_.back().value("seq", cur));
    }
    return nlohmann::json{{"cursor", new_cur}, {"logs", logs}};
}

void FuturesPrivateWs::set_rest_fills_fn(RestFillsFn fn) { rest_fills_fn_ = std::move(fn); }

int FuturesPrivateWs::forget_order(const std::string& order_id, const std::string& cli_ord_id) {
    int removed = 0;
    std::lock_guard lock(mutex_);
    if (!order_id.empty()) {
        removed += static_cast<int>(orders_.erase(order_id));
    }
    if (!cli_ord_id.empty()) {
        for (auto it = orders_.begin(); it != orders_.end();) {
            const auto& row = it->second;
            const std::string cli = json_first_string(row, {"cliOrdId", "cli_ord_id"});
            if (cli == cli_ord_id) {
                it = orders_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
    }
    return removed;
}

int FuturesPrivateWs::replace_orders_from_rest(const nlohmann::json& rows) {
    std::map<std::string, nlohmann::json> orders;
    if (rows.is_array()) {
        for (const auto& row : rows) {
            auto norm = normalize_futures_order(row);
            if (!norm.is_null()) orders[norm["order_id"].get<std::string>()] = norm;
        }
    }
    std::lock_guard lock(mutex_);
    const int n = static_cast<int>(orders.size());
    orders_ = std::move(orders);
    orders_snapshot_ok_ = true;
    return n;
}

int FuturesPrivateWs::backfill_rest_fills(const nlohmann::json& rows) {
    nlohmann::json data = rows;
    if (data.is_null()) {
        if (!rest_fills_fn_) return 0;
        try {
            data = rest_fills_fn_("");
        } catch (...) {
            return 0;
        }
    }
    int added = 0;
    if (data.is_array()) {
        for (const auto& row : data) {
            if (ingest_fill(rest_fill_to_ws_row(row))) ++added;
        }
    }
    std::lock_guard lock(mutex_);
    last_rest_reconcile_ts_ = now_s();
    last_rest_reconcile_n_ = added;
    ++rest_reconcile_count_;
    return added;
}

nlohmann::json FuturesPrivateWs::status() const {
    std::lock_guard lock(mutex_);
    const int fill_cursor = fills_.empty() ? 0 : fills_.back().value("seq", 0);
    const int acct_cursor = account_log_.empty() ? 0 : account_log_.back().value("seq", 0);
    nlohmann::json subs = nlohmann::json::array();
    for (const auto& s : subscribed_) subs.push_back(s);

    bool healthy = false;
    if (connected_ && !subscribed_.empty()) {
        const bool need_orders = std::find(feeds_.begin(), feeds_.end(), "open_orders") != feeds_.end();
        const bool need_positions =
            std::find(feeds_.begin(), feeds_.end(), "open_positions") != feeds_.end();
        const bool subs_ok = (!need_orders || subscribed_.count("open_orders")) &&
                             (!need_positions || subscribed_.count("open_positions"));
        if (subs_ok && last_msg_ts_ > 0) {
            healthy = (now_s() - last_msg_ts_) <= stale_after_s_;
        }
    }

    nlohmann::json reconcile_age = nullptr;
    if (last_rest_reconcile_ts_ > 0) reconcile_age = now_s() - last_rest_reconcile_ts_;

    const double msg_age = last_msg_ts_ > 0 ? std::max(0.0, now_s() - last_msg_ts_) : 1e9;
    nlohmann::json feeds_json = nlohmann::json::array();
    for (const auto& f : feeds_) feeds_json.push_back(f);

    return nlohmann::json{
        {"connected", connected_},
        {"authenticated", authenticated_},
        {"subscribed", subs},
        {"healthy", healthy},
        {"last_msg_age_s", msg_age},
        {"n_orders", orders_.size()},
        {"n_positions", positions_.size()},
        {"n_fills_buffered", fills_.size()},
        {"fill_cursor", fill_cursor},
        {"n_account_log_buffered", account_log_.size()},
        {"account_log_cursor", acct_cursor},
        {"connect_count", connect_count_},
        {"orders_snapshot_ok", orders_snapshot_ok_},
        {"positions_snapshot_ok", positions_snapshot_ok_},
        {"rest_reconcile_count", rest_reconcile_count_},
        {"last_rest_reconcile_n", last_rest_reconcile_n_},
        {"last_rest_reconcile_age_s", reconcile_age},
        {"last_error", last_error_},
        {"feeds", feeds_json},
        {"tls_io_backend", tls_io_backend_},
        {"backend", tls_io_backend_},
        {"ws_iouring", IoUringReactor::prefer_uring()},
        {"ws_unified", ws_multiplexer_unified()},
    };
}

void FuturesPrivateWs::thread_main() {
    auto loop = build_session_loop();
    loop->run_until_stopped();
}

void FuturesPrivateWs::maybe_send_subscriptions() {
    if (ws_subscriptions_sent_ || !active_loop_) return;
    std::string challenge, signed_c;
    {
        std::lock_guard lock(mutex_);
        if (!authenticated_ || challenge_.empty()) return;
        challenge = challenge_;
        signed_c = signed_challenge_;
    }
    ws_subscriptions_sent_ = true;
    for (const auto& feed : feeds_) {
        nlohmann::json payload{{"event", "subscribe"},
                               {"feed", feed},
                               {"api_key", api_key_},
                               {"original_challenge", challenge},
                               {"signed_challenge", signed_c}};
        active_loop_->write_text(payload.dump());
    }
    reconcile_rest_fills();
}

std::unique_ptr<WsSessionLoop> FuturesPrivateWs::build_session_loop() {
    WsSessionLoop::Config cfg;
    cfg.url = url_;
    cfg.ping_interval = std::chrono::seconds(20);
    cfg.read_timeout_s = ws_multiplexer_unified() ? 0.05 : 1.0;
    cfg.health_check_interval_s = 25.0;
    cfg.should_stop = [this] { return stop_.load(); };
    cfg.is_healthy = [this] { return is_healthy(std::max(stale_after_s_ * 2.0, 120.0)); };
    cfg.on_activity = [this] {
        std::lock_guard lock(mutex_);
        last_msg_ts_ = now_s();
    };
    cfg.before_read = [this](WsSessionLoop&) {
        if (!ws_subscriptions_sent_ && challenge_start_ts_ > 0.0 &&
            (now_s() - challenge_start_ts_) > 15.0) {
            throw std::runtime_error("private WS challenge timeout");
        }
    };
    cfg.on_connected = [this](WsSessionLoop& loop) {
        active_loop_ = &loop;
        ws_subscriptions_sent_ = false;
        challenge_start_ts_ = now_s();
        {
            std::lock_guard lock(mutex_);
            tls_io_backend_ = ws_backend_name();
            connected_ = true;
            ++connect_count_;
            subscribed_.clear();
            authenticated_ = false;
            orders_snapshot_ok_ = false;
            positions_snapshot_ok_ = false;
            last_error_.clear();
        }
        nlohmann::json challenge_msg{{"event", "challenge"}, {"api_key", api_key_}};
        loop.write_text(challenge_msg.dump());
    };
    cfg.on_text = [this](const std::string& text) {
        nlohmann::json msg = nlohmann::json::parse(text);
        handle_message(msg);
        maybe_send_subscriptions();
    };
    cfg.on_session_end = [this](const std::exception* e) {
        active_loop_ = nullptr;
        ws_subscriptions_sent_ = false;
        challenge_start_ts_ = 0.0;
        std::lock_guard lock(mutex_);
        if (e) last_error_ = e->what();
        connected_ = false;
        subscribed_.clear();
        authenticated_ = false;
    };
    return std::make_unique<WsSessionLoop>(std::move(cfg));
}

bool FuturesPrivateWs::ingest_fill(const nlohmann::json& row) {
    std::string hint;
    {
        std::lock_guard lock(mutex_);
        const std::string fid = json_first_string(row, {"fill_id", "fillId"});
        if (!fid.empty() && seen_fill_ids_.count(fid)) return false;
        ++fill_seq_;
        auto norm = normalize_futures_fill(row, fill_seq_);
        if (norm.is_null()) {
            --fill_seq_;
            return false;
        }
        if (!fid.empty()) seen_fill_ids_.insert(fid);
        fills_.push_back(norm);
        while (static_cast<int>(fills_.size()) > fill_ring_) fills_.pop_front();
        hint = fid.empty() ? json_first_string(norm, {"order_id", "orderId"}) : fid;
    }
    try_publish_notify(NotifyKind::FuturesFill, hint);
    return true;
}

bool FuturesPrivateWs::ingest_account_log(const nlohmann::json& row) {
    std::lock_guard lock(mutex_);
    const std::string key = row.contains("id")
                                ? ("id:" + row["id"].dump())
                                : ("uid:" + json_first_string(row, {"booking_uid", "bookingUid"}));
    if (seen_acct_log_keys_.count(key)) return false;
    ++acct_log_seq_;
    auto norm = normalize_account_log(row, acct_log_seq_);
    if (norm.is_null()) {
        --acct_log_seq_;
        return false;
    }
    seen_acct_log_keys_.insert(key);
    account_log_.push_back(norm);
    while (static_cast<int>(account_log_.size()) > acct_log_ring_) account_log_.pop_front();
    return true;
}

void FuturesPrivateWs::reconcile_rest_fills() { backfill_rest_fills(nlohmann::json()); }

void FuturesPrivateWs::handle_message(const nlohmann::json& msg) {
    const double now = now_s();
    if (msg.contains("event")) {
        const std::string event = json_field_string(msg, "event");
        if (event.empty()) return;
        if (event == "challenge") {
            const std::string ch = json_first_string(msg, {"message", "challenge"});
            if (ch.empty()) return;
            const std::string signed_c = sign_futures_ws_challenge(api_secret_, ch);
            std::lock_guard lock(mutex_);
            challenge_ = ch;
            signed_challenge_ = signed_c;
            authenticated_ = true;
            last_msg_ts_ = now;
            return;
        }
        if (event == "subscribed") {
            std::lock_guard lock(mutex_);
            const std::string feed = json_field_string(msg, "feed");
            if (!feed.empty()) subscribed_.insert(feed);
            last_msg_ts_ = now;
            last_error_.clear();
            return;
        }
        if (event == "pong") {
            std::lock_guard lock(mutex_);
            last_msg_ts_ = now;
            return;
        }
        if (event == "subscribed_failed" || event == "error" || event == "alert") {
            std::lock_guard lock(mutex_);
            last_error_ = msg.dump();
            return;
        }
        return;
    }

    const std::string feed = json_field_string(msg, "feed");
    {
        std::lock_guard lock(mutex_);
        last_msg_ts_ = now;
        last_error_.clear();
    }

    if (feed == "fills_snapshot") {
        if (msg.contains("fills") && msg["fills"].is_array()) {
            for (const auto& row : msg["fills"]) ingest_fill(row);
        }
    } else if (feed == "fills") {
        if (msg.contains("fills") && msg["fills"].is_array()) {
            for (const auto& row : msg["fills"]) ingest_fill(row);
        } else if (msg.contains("order_id") || msg.contains("fill_id") || msg.contains("instrument")) {
            ingest_fill(msg);
        }
    } else if (feed == "open_orders_snapshot") {
        std::map<std::string, nlohmann::json> orders;
        if (msg.contains("orders") && msg["orders"].is_array()) {
            for (const auto& row : msg["orders"]) {
                auto norm = normalize_futures_order(row);
                if (!norm.is_null()) orders[norm["order_id"].get<std::string>()] = norm;
            }
        }
        {
            std::lock_guard lock(mutex_);
            orders_ = std::move(orders);
            orders_snapshot_ok_ = true;
        }
        try_publish_notify(NotifyKind::FuturesOpenOrders, "snapshot");
    } else if (feed == "open_orders") {
        std::string hint;
        bool mutated = false;
        const bool is_cancel = json_field_bool(msg, "is_cancel") ||
                             json_field_bool(msg, "isCancelled") ||
                             json_field_bool(msg, "is_cancelled");
        if (is_cancel) {
            const std::string oid = json_first_string(msg, {"order_id", "orderId"});
            if (!oid.empty()) {
                std::lock_guard lock(mutex_);
                orders_.erase(oid);
                hint = oid;
                mutated = true;
            }
        } else if (msg.contains("order") && msg["order"].is_object()) {
            auto norm = normalize_futures_order(msg["order"]);
            if (!norm.is_null()) {
                hint = norm["order_id"].get<std::string>();
                std::lock_guard lock(mutex_);
                if (json_field_bool(msg, "is_cancel") || json_field_bool(msg, "isCancelled") ||
                    json_field_bool(msg, "is_cancelled")) {
                    orders_.erase(hint);
                } else {
                    orders_[hint] = norm;
                }
                mutated = true;
            }
        }
        if (mutated) try_publish_notify(NotifyKind::FuturesOpenOrders, hint);
    } else if (feed == "open_positions" || feed == "open_positions_snapshot") {
        if (msg.contains("positions") && msg["positions"].is_array()) {
            std::map<std::string, nlohmann::json> positions;
            for (const auto& row : msg["positions"]) {
                auto norm = normalize_futures_position(row);
                if (!norm.is_null() && std::abs(norm.value("size", 0.0)) > 0.0) {
                    positions[norm["symbol"].get<std::string>()] = norm;
                }
            }
            std::lock_guard lock(mutex_);
            positions_ = std::move(positions);
            positions_snapshot_ok_ = true;
        }
    } else if (feed == "account_log_snapshot") {
        if (msg.contains("logs") && msg["logs"].is_array()) {
            for (const auto& row : msg["logs"]) ingest_account_log(row);
        }
    } else if (feed == "account_log") {
        if (msg.contains("new_entry")) ingest_account_log(msg["new_entry"]);
        else if (msg.contains("entry")) ingest_account_log(msg["entry"]);
        else if (msg.contains("logs") && msg["logs"].is_array()) {
            for (const auto& row : msg["logs"]) ingest_account_log(row);
        }
    }
}

}  // namespace stink::gateway
