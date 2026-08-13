#include "stink_gateway/futures_private_ws.hpp"

#include "stink_gateway/detail/crypto.hpp"
#include "stink_gateway/futures_rest.hpp"
#include "stink_gateway/tls_socket.hpp"
#include "stink_gateway/ws_frame.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <iomanip>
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

bool env_truthy(const char* name, bool default_on) {
    const char* raw = std::getenv(name);
    if (!raw) return default_on;
    std::string s(raw);
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return !(s == "0" || s == "false" || s == "no" || s == "off");
}

void parse_wss_url(const std::string& url, std::string& host, std::string& path, int& port) {
    host.clear();
    path = "/";
    port = 443;
    std::string u = url;
    if (u.rfind("wss://", 0) == 0) u = u.substr(6);
    else if (u.rfind("ws://", 0) == 0) {
        u = u.substr(5);
        port = 80;
    }
    const auto slash = u.find('/');
    const std::string hostport = slash == std::string::npos ? u : u.substr(0, slash);
    if (slash != std::string::npos) path = u.substr(slash);
    const auto colon = hostport.find(':');
    if (colon == std::string::npos) {
        host = hostport;
    } else {
        host = hostport.substr(0, colon);
        port = std::stoi(hostport.substr(colon + 1));
    }
}

}  // namespace

bool futures_private_ws_enabled() { return env_truthy("STINK_FUTURES_PRIVATE_WS", true); }

std::string sign_futures_ws_challenge(const std::string& api_secret_b64, const std::string& challenge) {
    const auto digest = detail::sha256(challenge);
    const auto secret = detail::base64_decode(api_secret_b64);
    const auto mac = detail::hmac_sha512(secret.data(), secret.size(), digest.data(), digest.size());
    return detail::base64_encode(mac.data(), mac.size());
}

nlohmann::json rest_fill_to_ws_row(const nlohmann::json& row) {
    std::string side = row.value("side", "");
    for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    nlohmann::json out = row;
    out["fill_id"] = row.contains("fill_id") ? row["fill_id"] : nlohmann::json(row.value("fillId", ""));
    out["order_id"] = row.contains("order_id") ? row["order_id"] : nlohmann::json(row.value("orderId", ""));
    out["instrument"] = row.value("instrument", row.value("symbol", ""));
    out["symbol"] = row.value("symbol", row.value("instrument", ""));
    out["side"] = side;
    if (!row.contains("qty") && row.contains("size")) out["qty"] = row["size"];
    if (!row.contains("size") && row.contains("qty")) out["size"] = row["qty"];
    if (row.contains("buy")) out["buy"] = row["buy"];
    else if (!side.empty()) out["buy"] = side.rfind("b", 0) == 0;
    out["fill_type"] = row.value("fill_type", row.value("fillType", ""));
    if (row.contains("fee_paid")) out["fee_paid"] = row["fee_paid"];
    else if (row.contains("fee")) out["fee_paid"] = row["fee"];
    out["fee_currency"] = row.value("fee_currency", row.value("feeCurrency", ""));
    if (row.contains("time")) out["time"] = row["time"];
    else if (row.contains("fillTime")) out["time"] = row["fillTime"];
    out["cliOrdId"] = row.value("cliOrdId", row.value("cli_ord_id", ""));
    out["order_type"] = row.value("order_type", row.value("orderType", ""));
    return out;
}

nlohmann::json normalize_futures_order(const nlohmann::json& row) {
    const std::string oid = row.contains("order_id") ? row["order_id"].get<std::string>()
                          : row.value("orderId", "");
    if (oid.empty()) return nlohmann::json();

    std::string side;
    if (row.contains("direction")) {
        side = row["direction"].get<int>() == 0 ? "buy" : "sell";
    } else {
        side = row.value("side", "");
        for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    const std::string instrument = row.value("instrument", row.value("symbol", ""));
    const std::string cli = row.value("cliOrdId", row.value("cli_ord_id", row.value("clientOrderId", "")));
    const double qty = row.value("qty", row.value("size", 0.0));
    const double filled = row.value("filled", row.value("filledSize", 0.0));
    const double limit = row.value("limit_price", row.value("limitPrice", row.value("price", 0.0)));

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
        {"reduceOnly", row.value("reduce_only", row.value("reduceOnly", false))},
        {"type", row.value("type", row.value("orderType", ""))},
        {"time", row.contains("time") ? row["time"] : row.value("last_update_time", nlohmann::json())},
    };
}

nlohmann::json normalize_futures_position(const nlohmann::json& row) {
    const std::string instrument = row.value("instrument", row.value("symbol", ""));
    if (instrument.empty()) return nlohmann::json();

    const double bal = row.value("balance", row.value("size", 0.0));
    std::string side_raw = row.value("side", "");
    for (auto& c : side_raw) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    std::string side;
    double size = 0.0;
    if (side_raw.rfind("l", 0) == 0) {
        side = "long";
        size = bal ? std::abs(bal) : std::abs(row.value("size", 0.0));
    } else if (side_raw.rfind("s", 0) == 0) {
        side = "short";
        size = bal ? std::abs(bal) : std::abs(row.value("size", 0.0));
    } else {
        side = bal >= 0 ? "long" : "short";
        size = std::abs(bal);
    }

    const double entry = row.value("entry_price", row.value("entryPrice", row.value("price", 0.0)));
    return nlohmann::json{
        {"symbol", instrument},
        {"side", side},
        {"size", size},
        {"balance", bal},
        {"price", entry},
        {"entryPrice", entry},
        {"pnl", row.value("pnl", 0.0)},
        {"mark_price", row.value("mark_price", row.value("markPrice", 0.0))},
        {"unrealized_funding", row.value("unrealized_funding", 0.0)},
    };
}

nlohmann::json normalize_futures_fill(const nlohmann::json& row, int seq) {
    std::string fill_id = row.value("fill_id", row.value("fillId", ""));
    if (fill_id.empty() && !row.contains("order_id")) return nlohmann::json();

    std::string side;
    if (row.contains("buy")) {
        side = row["buy"].get<bool>() ? "buy" : "sell";
    } else {
        side = row.value("side", "");
        for (auto& c : side) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (side.rfind("b", 0) == 0) side = "buy";
        else if (side.rfind("s", 0) == 0) side = "sell";
    }

    const std::string instrument = row.value("instrument", row.value("symbol", row.value("product_id", "")));
    const std::string cli = row.value("cliOrdId", row.value("cli_ord_id", ""));

    int time_ms = 0;
    if (row.contains("time") && row["time"].is_number()) {
        const double t = row["time"].get<double>();
        time_ms = static_cast<int>(t > 1e12 ? t : t * 1000.0);
    }

    return nlohmann::json{
        {"seq", seq},
        {"fill_id", fill_id.empty() ? ("seq-" + std::to_string(seq)) : fill_id},
        {"order_id", row.value("order_id", row.value("orderId", ""))},
        {"cliOrdId", cli},
        {"cli_ord_id", cli},
        {"symbol", instrument},
        {"price", row.value("price", 0.0)},
        {"qty", row.value("qty", row.value("size", 0.0))},
        {"side", side},
        {"fill_type", row.value("fill_type", row.value("fillType", ""))},
        {"fee_paid", row.contains("fee_paid") ? row["fee_paid"] : nlohmann::json()},
        {"fee_currency", row.value("fee_currency", row.value("feeCurrency", ""))},
        {"time", ms_to_s(row.contains("time") ? row["time"] : nlohmann::json(0))},
        {"time_ms", time_ms},
        {"order_type", row.value("order_type", row.value("orderType", ""))},
        {"fillTime", row.value("fillTime", row.value("fill_time", ""))},
    };
}

nlohmann::json normalize_account_log(const nlohmann::json& row, int seq) {
    if (!row.contains("id") && row.value("booking_uid", row.value("bookingUid", "")).empty()) {
        return nlohmann::json();
    }
    const std::string date_raw = row.value("date", "");
    const std::string asset = row.value("asset", "");
    const std::string contract = row.value("contract", row.value("symbol", row.value("instrument", "")));
    return nlohmann::json{
        {"seq", seq},
        {"id", row.contains("id") ? row["id"] : nlohmann::json()},
        {"booking_uid", row.value("booking_uid", row.value("bookingUid", ""))},
        {"date", date_raw},
        {"ts", iso_to_s(date_raw)},
        {"asset", asset},
        {"symbol", contract.empty() ? asset : contract},
        {"info", row.value("info", "")},
        {"margin_account", row.value("margin_account", row.value("marginAccount", ""))},
        {"realized_pnl", row.value("realized_pnl", 0.0)},
        {"fee", row.value("fee", 0.0)},
        {"funding_rate", row.value("funding_rate", 0.0)},
        {"realized_funding", row.value("realized_funding", 0.0)},
        {"collateral", row.value("collateral", "")},
        {"execution", row.value("execution", "")},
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
    if (thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] { thread_main(); });
}

void FuturesPrivateWs::stop(double timeout_s) {
    stop_ = true;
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
    if (orders_snapshot_ok_ && positions_snapshot_ok_) return true;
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
        if (subs_ok) {
            if (orders_snapshot_ok_ && positions_snapshot_ok_) healthy = true;
            else if (last_msg_ts_ > 0) healthy = (now_s() - last_msg_ts_) <= stale_after_s_;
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
    };
}

void FuturesPrivateWs::thread_main() {
    double backoff = 1.0;
    while (!stop_) {
        try {
            run_session();
            backoff = 1.0;
        } catch (const std::exception& e) {
            {
                std::lock_guard lock(mutex_);
                last_error_ = e.what();
                connected_ = false;
                subscribed_.clear();
                authenticated_ = false;
            }
        }
        if (stop_) break;
        std::this_thread::sleep_for(std::chrono::duration<double>(backoff));
        backoff = std::min(30.0, backoff * 1.7);
    }
}

bool FuturesPrivateWs::ingest_fill(const nlohmann::json& row) {
    std::lock_guard lock(mutex_);
    const std::string fid = row.value("fill_id", row.value("fillId", ""));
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
    return true;
}

bool FuturesPrivateWs::ingest_account_log(const nlohmann::json& row) {
    std::lock_guard lock(mutex_);
    const std::string key = row.contains("id")
                                ? ("id:" + row["id"].dump())
                                : ("uid:" + row.value("booking_uid", row.value("bookingUid", "")));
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
        const std::string event = msg["event"].get<std::string>();
        if (event == "challenge") {
            const std::string ch = msg.value("message", msg.value("challenge", ""));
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
            const std::string feed = msg.value("feed", "");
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

    const std::string feed = msg.value("feed", "");
    {
        std::lock_guard lock(mutex_);
        last_msg_ts_ = now;
        last_error_.clear();
    }

    if (feed == "fills_snapshot") {
        for (const auto& row : msg.value("fills", nlohmann::json::array())) ingest_fill(row);
    } else if (feed == "fills") {
        if (msg.contains("fills") && msg["fills"].is_array()) {
            for (const auto& row : msg["fills"]) ingest_fill(row);
        } else if (msg.contains("order_id") || msg.contains("fill_id") || msg.contains("instrument")) {
            ingest_fill(msg);
        }
    } else if (feed == "open_orders_snapshot") {
        std::map<std::string, nlohmann::json> orders;
        for (const auto& row : msg.value("orders", nlohmann::json::array())) {
            auto norm = normalize_futures_order(row);
            if (!norm.is_null()) orders[norm["order_id"].get<std::string>()] = norm;
        }
        std::lock_guard lock(mutex_);
        orders_ = std::move(orders);
        orders_snapshot_ok_ = true;
    } else if (feed == "open_orders") {
        if (msg.value("is_cancel", false)) {
            const std::string oid = msg.value("order_id", "");
            if (!oid.empty()) {
                std::lock_guard lock(mutex_);
                orders_.erase(oid);
            }
        } else if (msg.contains("order")) {
            auto norm = normalize_futures_order(msg["order"]);
            if (!norm.is_null()) {
                std::lock_guard lock(mutex_);
                if (msg.value("is_cancel", false)) orders_.erase(norm["order_id"].get<std::string>());
                else orders_[norm["order_id"].get<std::string>()] = norm;
            }
        }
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
        for (const auto& row : msg.value("logs", nlohmann::json::array())) ingest_account_log(row);
    } else if (feed == "account_log") {
        if (msg.contains("new_entry")) ingest_account_log(msg["new_entry"]);
        else if (msg.contains("entry")) ingest_account_log(msg["entry"]);
        else if (msg.contains("logs") && msg["logs"].is_array()) {
            for (const auto& row : msg["logs"]) ingest_account_log(row);
        }
    }
}

void FuturesPrivateWs::run_session() {
    std::string host, path;
    int port = 443;
    parse_wss_url(url_, host, path, port);

    TlsSocket sock;
    sock.connect(host, port, 20.0);

    auto [req, ws_key] = ws_client_handshake(host, path);
    sock.write_all(req);
    const std::string resp = sock.read_until_headers(20.0);
    ws_validate_handshake_response(resp, ws_key);

    {
        std::lock_guard lock(mutex_);
        connected_ = true;
        ++connect_count_;
        subscribed_.clear();
        authenticated_ = false;
        orders_snapshot_ok_ = false;
        positions_snapshot_ok_ = false;
        last_error_.clear();
    }

    nlohmann::json challenge_msg{{"event", "challenge"}, {"api_key", api_key_}};
    const auto frame = ws_build_text(challenge_msg.dump());
    sock.write_all(frame.data(), frame.size());

    bool challenge_ready = false;
    std::vector<std::uint8_t> rx_buf;
    const auto session_start = std::chrono::steady_clock::now();

    while (!stop_ && !challenge_ready) {
        if (std::chrono::steady_clock::now() - session_start > std::chrono::seconds(15)) {
            throw std::runtime_error("private WS challenge timeout");
        }
        auto chunk = sock.read_some(8192, 1.0);
        if (chunk.empty()) continue;
        rx_buf.insert(rx_buf.end(), chunk.begin(), chunk.end());

        std::vector<WsFrame> frames;
        std::string err;
        const std::size_t consumed = ws_parse_frames(rx_buf.data(), rx_buf.size(), frames, err);
        if (consumed > 0) rx_buf.erase(rx_buf.begin(), rx_buf.begin() + static_cast<std::ptrdiff_t>(consumed));

        for (const auto& fr : frames) {
            if (fr.opcode == WsOpcode::Ping) {
                const auto pong = ws_build_pong(fr.payload.data(), fr.payload.size());
                sock.write_all(pong.data(), pong.size());
                continue;
            }
            if (fr.opcode != WsOpcode::Text) continue;
            nlohmann::json msg = nlohmann::json::parse(
                std::string(reinterpret_cast<const char*>(fr.payload.data()), fr.payload.size()));
            handle_message(msg);
            {
                std::lock_guard lock(mutex_);
                if (authenticated_ && !challenge_.empty()) challenge_ready = true;
            }
        }
    }

    {
        std::string challenge, signed_c;
        {
            std::lock_guard lock(mutex_);
            challenge = challenge_;
            signed_c = signed_challenge_;
        }
        for (const auto& feed : feeds_) {
            nlohmann::json payload{{"event", "subscribe"},
                                   {"feed", feed},
                                   {"api_key", api_key_},
                                   {"original_challenge", challenge},
                                   {"signed_challenge", signed_c}};
            const auto sub = ws_build_text(payload.dump());
            sock.write_all(sub.data(), sub.size());
        }
    }

    reconcile_rest_fills();

    auto last_ping = std::chrono::steady_clock::now();
    auto last_health = std::chrono::steady_clock::now();

    while (!stop_) {
        auto chunk = sock.read_some(8192, 1.0);
        if (!chunk.empty()) {
            rx_buf.insert(rx_buf.end(), chunk.begin(), chunk.end());
            std::vector<WsFrame> frames;
            std::string err;
            const std::size_t consumed = ws_parse_frames(rx_buf.data(), rx_buf.size(), frames, err);
            if (consumed > 0) {
                rx_buf.erase(rx_buf.begin(), rx_buf.begin() + static_cast<std::ptrdiff_t>(consumed));
            }
            for (const auto& fr : frames) {
                if (fr.opcode == WsOpcode::Ping) {
                    const auto pong = ws_build_pong(fr.payload.data(), fr.payload.size());
                    sock.write_all(pong.data(), pong.size());
                    continue;
                }
                if (fr.opcode == WsOpcode::Close) throw std::runtime_error("WS closed by server");
                if (fr.opcode != WsOpcode::Text) continue;
                nlohmann::json msg = nlohmann::json::parse(
                    std::string(reinterpret_cast<const char*>(fr.payload.data()), fr.payload.size()));
                handle_message(msg);
            }
        }

        const auto now_tp = std::chrono::steady_clock::now();
        if (now_tp - last_ping > std::chrono::seconds(20)) {
            const auto ping = ws_build_ping();
            sock.write_all(ping.data(), ping.size());
            last_ping = now_tp;
        }
        if (now_tp - last_health > std::chrono::seconds(25)) {
            if (!is_healthy(std::max(stale_after_s_ * 2.0, 120.0))) {
                throw std::runtime_error("futures private WS stale; forcing reconnect");
            }
            last_health = now_tp;
        }
    }

    sock.close();
    std::lock_guard lock(mutex_);
    connected_ = false;
    subscribed_.clear();
    authenticated_ = false;
}

}  // namespace stink::gateway
