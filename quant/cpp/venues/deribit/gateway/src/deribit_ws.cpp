#include "deribit_gateway/deribit_ws.hpp"
#include "deribit_gateway/hot_requote.hpp"
#include "deribit_gateway/metrics.hpp"

#include "deribit_gateway/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace deribit::gateway {
namespace {

double mono_now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void log_info(const std::string& msg) {
  std::fprintf(stderr, "[deribit-gateway-cpp] %s\n", msg.c_str());
}

std::uint64_t wall_now_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

void publish_bbo_md(const Bbo& bbo) {
  MdTick tick;
  tick.instrument = bbo.instrument_name;
  tick.bid = bbo.bid.value_or(0.0);
  tick.ask = bbo.ask.value_or(0.0);
  if (bbo.bid && bbo.ask) {
    tick.mid = (*bbo.bid + *bbo.ask) * 0.5;
  } else if (bbo.bid) {
    tick.mid = *bbo.bid;
  } else if (bbo.ask) {
    tick.mid = *bbo.ask;
  }
  if (bbo.ts_ms) {
    tick.ts_ns = static_cast<std::uint64_t>(*bbo.ts_ms) * 1'000'000ULL;
  } else {
    tick.ts_ns = wall_now_ns();
  }
  try_publish_md(tick);
}

}  // namespace

DeribitWsConfig config_from_env() {
  DeribitWsConfig cfg;
  const bool prod = use_prod();
  cfg.ws_url = getenv_string("DERIBIT_WS_URL", prod ? kWsProd : kWsTestnet);
  auto [id, secret] = credentials_from_env();
  cfg.client_id = std::move(id);
  cfg.client_secret = std::move(secret);
  cfg.currency = getenv_string("DERIBIT_CURRENCY", "BTC");
  cfg.book_interval = getenv_string("DERIBIT_GATEWAY_BOOK_INTERVAL", "100ms");
  cfg.ticker_interval = getenv_string("DERIBIT_GATEWAY_TICKER_INTERVAL", "100ms");
  // Empty → auto: raw when authenticated, else 100ms.
  cfg.trades_interval = getenv_string("DERIBIT_GATEWAY_TRADES_INTERVAL", "");
  cfg.subscribe_trades = getenv_bool("DERIBIT_GATEWAY_SUBSCRIBE_TRADES", true);
  cfg.enable_cancel_on_disconnect = getenv_bool("DERIBIT_CANCEL_ON_DISCONNECT", true);
  return cfg;
}

std::string DeribitWsClient::resolve_trades_interval() const {
  if (!cfg_.trades_interval.empty()) {
    return cfg_.trades_interval;
  }
  // raw is richer but requires an authenticated session.
  return cache_.authed() ? "raw" : "100ms";
}

DeribitWsClient::DeribitWsClient(DeribitWsConfig cfg) : cfg_(std::move(cfg)) {
  if (cfg_.ws_url.find("www.deribit.com") != std::string::npos) {
    log_info("DERIBIT_USE_PROD — connecting to production WSS");
  }
}

DeribitWsClient::~DeribitWsClient() { stop(); }

void DeribitWsClient::start() {
  if (thread_.joinable()) {
    return;
  }
  stop_ = false;
  ready_ = false;
  {
    std::lock_guard lock(err_mu_);
    last_error_.reset();
  }
  thread_ = std::thread([this] { thread_main(); });
}

void DeribitWsClient::begin_shutdown() {
  shutting_down_.store(true, std::memory_order_release);
}

void DeribitWsClient::stop() {
  stop_ = true;
  if (thread_.joinable()) {
    thread_.join();
  }
  ready_ = false;
}

bool DeribitWsClient::wait_ready(double timeout_s) {
  std::unique_lock lock(ready_mu_);
  ready_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                     [this] { return ready_.load() || stop_.load(); });
  if (auto err = last_error()) {
    throw std::runtime_error("WS client failed: " + *err);
  }
  return ready_.load();
}

std::optional<std::string> DeribitWsClient::last_error() const {
  std::lock_guard lock(err_mu_);
  return last_error_;
}

void DeribitWsClient::thread_main() {
  double backoff = 1.0;
  while (!stop_) {
    try {
      run_session();
      backoff = 1.0;
    } catch (const std::exception& ex) {
      ready_ = false;
      cache_.set_authed(false);
      access_token_.clear();
      refresh_in_flight_ = false;
      refresh_req_id_ = 0;
      {
        std::lock_guard lock(err_mu_);
        last_error_ = ex.what();
      }
      {
        std::lock_guard lock(pending_mu_);
        for (auto& [_, p] : pending_) {
          try {
            p.set_exception(std::make_exception_ptr(std::runtime_error("WS disconnected")));
          } catch (...) {
          }
        }
        pending_.clear();
      }
      if (stop_) {
        break;
      }
      log_info(std::string("WS disconnected (") + ex.what() + "); reconnect in " +
               std::to_string(backoff) + "s");
      const auto until = mono_now() + backoff;
      while (!stop_ && mono_now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      backoff = std::min(backoff * 2.0, 30.0);
    }
  }
}

void DeribitWsClient::resolve_host_path(std::string& host, std::string& path, int& port) const {
  std::string url = cfg_.ws_url;
  port = 443;
  if (url.rfind("wss://", 0) == 0) {
    url = url.substr(6);
  } else if (url.rfind("ws://", 0) == 0) {
    url = url.substr(5);
    port = 80;
  }
  auto slash = url.find('/');
  std::string hostport = slash == std::string::npos ? url : url.substr(0, slash);
  path = slash == std::string::npos ? "/" : url.substr(slash);
  auto colon = hostport.find(':');
  if (colon != std::string::npos) {
    host = hostport.substr(0, colon);
    port = std::stoi(hostport.substr(colon + 1));
  } else {
    host = hostport;
  }
}

void DeribitWsClient::run_session() {
  std::string host;
  std::string path;
  int port = 443;
  resolve_host_path(host, path, port);

  TlsSocket sock;
  log_info(std::string("TLS wait backend=") + TlsSocket::io_backend() +
           " (DERIBIT_GATEWAY_IO_URING default on; =0 → poll)");
  sock.connect(host, port, 20.0);
  auto [req, key] = ws_client_handshake(host, path);
  sock.write_all(req);
  const std::string headers = sock.read_until_headers(20.0);
  ws_validate_handshake_response(headers, key);

  {
    std::lock_guard lock(send_mu_);
    sock_ = &sock;
  }

  try {
    on_connected();
    ready_ = true;
    ready_cv_.notify_all();
    last_ping_mono_ = mono_now();
    rx_buf_.clear();

    while (!stop_) {
      send_ping_if_due();
      refresh_token_if_due();
      std::vector<std::uint8_t> chunk;
      {
        std::lock_guard lock(send_mu_);
        if (!sock_) {
          break;
        }
        chunk = sock_->read_some(65536, 0.25);
      }
      if (chunk.empty()) {
        continue;
      }
      rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
      std::vector<WsFrame> frames;
      std::string err;
      const std::size_t consumed =
          ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
      if (!err.empty()) {
        throw std::runtime_error(err);
      }
      if (consumed > 0) {
        rx_buf_.erase(rx_buf_.begin(),
                      rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
      }
      for (const auto& frame : frames) {
        if (frame.opcode == WsOpcode::Ping) {
          auto pong = ws_build_pong(frame.payload.data(), frame.payload.size());
          std::lock_guard lock(send_mu_);
          if (sock_) {
            sock_->write_all(pong.data(), pong.size());
          }
        } else if (frame.opcode == WsOpcode::Close) {
          throw std::runtime_error("WS close frame");
        } else if (frame.opcode == WsOpcode::Text || frame.opcode == WsOpcode::Binary) {
          handle_text(std::string(frame.payload.begin(), frame.payload.end()));
        }
      }
    }
  } catch (...) {
    {
      std::lock_guard lock(send_mu_);
      sock_ = nullptr;
    }
    ready_ = false;
    throw;
  }
  {
    std::lock_guard lock(send_mu_);
    sock_ = nullptr;
  }
  ready_ = false;
}

void DeribitWsClient::send_raw(const std::string& text) {
  std::lock_guard lock(send_mu_);
  if (!sock_) {
    throw std::runtime_error("WS not connected");
  }
  auto frame = ws_build_text(text);
  sock_->write_all(frame.data(), frame.size());
}

void DeribitWsClient::send_ping_if_due() {
  if (mono_now() - last_ping_mono_ < 20.0) {
    return;
  }
  last_ping_mono_ = mono_now();
  auto frame = ws_build_frame(WsOpcode::Ping, nullptr, 0);
  std::lock_guard lock(send_mu_);
  if (sock_) {
    sock_->write_all(frame.data(), frame.size());
  }
}

void DeribitWsClient::apply_auth_tokens(const AuthTokens& tokens, const char* via) {
  access_token_ = tokens.access_token;
  refresh_token_ = tokens.refresh_token;
  const int ttl = tokens.expires_in > 0 ? tokens.expires_in : 900;
  token_expires_at_ = mono_now() + static_cast<double>(ttl);
  cache_.set_authed(true);
  log_info(std::string("Authenticated Deribit WS (") + via + " scope=" + tokens.scope +
           " expires_in=" + std::to_string(tokens.expires_in) + ")");
}

void DeribitWsClient::refresh_token_if_due() {
  if (refresh_token_.empty() || token_expires_at_ <= 0.0) {
    return;
  }
  if (refresh_in_flight_) {
    return;
  }
  // Renew 60s before expiry — Deribit access tokens are typically 900s.
  if (mono_now() + 60.0 < token_expires_at_) {
    return;
  }
  refresh_in_flight_ = true;
  refresh_req_id_ = next_id();
  auto msg = build_rpc("public/auth", build_refresh_params(refresh_token_), refresh_req_id_);
  try {
    send_raw(msg.dump());
  } catch (const std::exception& ex) {
    refresh_in_flight_ = false;
    refresh_req_id_ = 0;
    log_info(std::string("token refresh send failed: ") + ex.what());
  }
}

void DeribitWsClient::handle_heartbeat(const nlohmann::json& msg) {
  std::string type;
  if (msg.contains("params") && msg["params"].is_object()) {
    type = msg["params"].value("type", "");
  }
  if (type != "test_request") {
    return;
  }
  try {
    send_raw(build_rpc("public/test", nlohmann::json::object(), next_id()).dump());
  } catch (const std::exception& ex) {
    log_info(std::string("heartbeat public/test failed: ") + ex.what());
  }
}

int DeribitWsClient::next_id() { return ++req_id_; }

nlohmann::json DeribitWsClient::request(const std::string& method, const nlohmann::json& params,
                                        double timeout_s) {
  if (!ready_) {
    throw std::runtime_error("WebSocket not connected");
  }
  if (!shutting_down_.load(std::memory_order_acquire)) {
    if (const auto bucket = VenueRateLimiter::bucket_for_method(method); !bucket.empty()) {
      try {
        limiter_.acquire(bucket);
      } catch (const std::exception& ex) {
        throw std::runtime_error(std::string("rate limited: ") + ex.what());
      }
    }
  }
  const int id = next_id();
  nlohmann::json p = params.is_null() ? nlohmann::json::object() : params;
  if (method.rfind("private/", 0) == 0 && !access_token_.empty()) {
    if (!p.contains("access_token")) {
      p["access_token"] = access_token_;
    }
  }
  auto msg = build_rpc(method, p, id);
  std::promise<nlohmann::json> prom;
  auto fut = prom.get_future();
  {
    std::lock_guard lock(pending_mu_);
    pending_.emplace(id, std::move(prom));
  }
  send_raw(msg.dump());
  if (fut.wait_for(std::chrono::duration<double>(timeout_s)) != std::future_status::ready) {
    std::lock_guard lock(pending_mu_);
    pending_.erase(id);
    throw std::runtime_error("RPC timeout method=" + method);
  }
  try {
    return fut.get();
  } catch (const std::exception& ex) {
    const std::string err = ex.what();
    if (err.find("too_many_requests") != std::string::npos ||
        err.find("10028") != std::string::npos || err.find("rate") != std::string::npos) {
      if (const auto bucket = VenueRateLimiter::bucket_for_method(method); !bucket.empty()) {
        limiter_.bucket(bucket).note_remote_limit(err, 5.0);
      }
    }
    throw;
  }
}

void DeribitWsClient::on_connected() {
  // Auth (non-fatal on failure — public MD still works).
  if (!cfg_.client_id.empty() && !cfg_.client_secret.empty()) {
    try {
      auto result = [&] {
        // Bootstrap: send auth and drain until response (no concurrent reader yet).
        const int id = next_id();
        auto params = build_auth_params(cfg_.client_id, cfg_.client_secret);
        auto msg = build_rpc("public/auth", params, id);
        std::promise<nlohmann::json> prom;
        auto fut = prom.get_future();
        {
          std::lock_guard lock(pending_mu_);
          pending_.emplace(id, std::move(prom));
        }
        send_raw(msg.dump());
        const double deadline = mono_now() + 15.0;
        while (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
          if (mono_now() > deadline) {
            std::lock_guard lock(pending_mu_);
            pending_.erase(id);
            throw std::runtime_error("auth timeout");
          }
          auto chunk = sock_->read_some(65536, 0.25);
          if (chunk.empty()) {
            continue;
          }
          rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
          std::vector<WsFrame> frames;
          std::string err;
          const std::size_t consumed =
              ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
          if (!err.empty()) {
            throw std::runtime_error(err);
          }
          if (consumed > 0) {
            rx_buf_.erase(rx_buf_.begin(),
                          rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
          }
          for (const auto& frame : frames) {
            if (frame.opcode == WsOpcode::Text || frame.opcode == WsOpcode::Binary) {
              handle_text(std::string(frame.payload.begin(), frame.payload.end()));
            } else if (frame.opcode == WsOpcode::Ping) {
              auto pong = ws_build_pong(frame.payload.data(), frame.payload.size());
              sock_->write_all(pong.data(), pong.size());
            }
          }
        }
        return fut.get();
      }();
      apply_auth_tokens(parse_auth_result(result), "client_credentials");
    } catch (const std::exception& ex) {
      log_info(std::string("auth failed (") + ex.what() +
               ") — continuing with public channels only");
      access_token_.clear();
      cache_.set_authed(false);
    }
  }

  if (cache_.authed() && cfg_.enable_cancel_on_disconnect) {
    try {
      // Use bootstrap-style request via request() only after ready; here drain inline.
      const int id = next_id();
      nlohmann::json params = {{"scope", "connection"}, {"access_token", access_token_}};
      auto msg = build_rpc("private/enable_cancel_on_disconnect", params, id);
      std::promise<nlohmann::json> prom;
      auto fut = prom.get_future();
      {
        std::lock_guard lock(pending_mu_);
        pending_.emplace(id, std::move(prom));
      }
      send_raw(msg.dump());
      const double deadline = mono_now() + 10.0;
      while (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
        if (mono_now() > deadline) {
          std::lock_guard lock(pending_mu_);
          pending_.erase(id);
          throw std::runtime_error("COD timeout");
        }
        auto chunk = sock_->read_some(65536, 0.25);
        if (chunk.empty()) {
          continue;
        }
        rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
        std::vector<WsFrame> frames;
        std::string err;
        const std::size_t consumed =
            ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
        if (consumed > 0) {
          rx_buf_.erase(rx_buf_.begin(),
                        rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
        }
        for (const auto& frame : frames) {
          if (frame.opcode == WsOpcode::Text || frame.opcode == WsOpcode::Binary) {
            handle_text(std::string(frame.payload.begin(), frame.payload.end()));
          }
        }
      }
      (void)fut.get();
      log_info("cancel-on-disconnect enabled");
    } catch (const std::exception& ex) {
      log_info(std::string("COD enable failed: ") + ex.what());
    }
  }

  // Discover instruments + subscribe (bootstrap drain via request after ready is set
  // only works in loop — so do subscribe with inline drain too).
  auto bootstrap_rpc = [this](const std::string& method, nlohmann::json params) {
    const int id = next_id();
    if (method.rfind("private/", 0) == 0 && !access_token_.empty()) {
      params["access_token"] = access_token_;
    }
    auto msg = build_rpc(method, params, id);
    std::promise<nlohmann::json> prom;
    auto fut = prom.get_future();
    {
      std::lock_guard lock(pending_mu_);
      pending_.emplace(id, std::move(prom));
    }
    send_raw(msg.dump());
    const double deadline = mono_now() + 20.0;
    while (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
      if (mono_now() > deadline) {
        std::lock_guard lock(pending_mu_);
        pending_.erase(id);
        throw std::runtime_error("bootstrap RPC timeout method=" + method);
      }
      auto chunk = sock_->read_some(65536, 0.25);
      if (chunk.empty()) {
        continue;
      }
      rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
      std::vector<WsFrame> frames;
      std::string err;
      const std::size_t consumed =
          ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
      if (consumed > 0) {
        rx_buf_.erase(rx_buf_.begin(),
                      rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
      }
      for (const auto& frame : frames) {
        if (frame.opcode == WsOpcode::Text || frame.opcode == WsOpcode::Binary) {
          handle_text(std::string(frame.payload.begin(), frame.payload.end()));
        }
      }
    }
    return fut.get();
  };

  if (cache_.authed()) {
    try {
      (void)bootstrap_rpc("public/set_heartbeat", nlohmann::json{{"interval", 30}});
      log_info("set_heartbeat interval=30s");
    } catch (const std::exception& ex) {
      log_info(std::string("set_heartbeat failed: ") + ex.what());
    }
  }

  auto instruments_raw = bootstrap_rpc(
      "public/get_instruments",
      nlohmann::json{{"currency", cfg_.currency}, {"kind", "future"}, {"expired", false}});
  std::vector<nlohmann::json> meta;
  if (instruments_raw.is_array()) {
    for (const auto& i : instruments_raw) {
      if (i.is_object() && i.contains("instrument_name")) {
        meta.push_back(i);
      }
    }
  }
  cache_.set_instruments(meta);
  auto names = filter_btc_futures(instruments_raw);
  log_info("Discovered " + std::to_string(names.size()) + " BTC futures");

  const std::string trades_iv = cfg_.subscribe_trades ? resolve_trades_interval() : "";
  nlohmann::json channels = nlohmann::json::array();
  for (const auto& name : names) {
    channels.push_back("book." + name + "." + cfg_.book_interval);
    channels.push_back("ticker." + name + "." + cfg_.ticker_interval);
    if (!trades_iv.empty()) {
      channels.push_back("trades." + name + "." + trades_iv);
    }
  }
  std::vector<std::string> all_subscribed;
  if (!channels.empty()) {
    auto sub = bootstrap_rpc("public/subscribe", nlohmann::json{{"channels", channels}});
    auto subscribed = parse_subscribe_result(sub);
    all_subscribed.insert(all_subscribed.end(), subscribed.begin(), subscribed.end());
    log_info("Subscribed market channels (" + std::to_string(subscribed.size()) +
             ") book+ticker" + (trades_iv.empty() ? "" : "+trades." + trades_iv));
  }

  if (cache_.authed()) {
    try {
      nlohmann::json user_ch = nlohmann::json::array(
          {"user.orders.future.BTC.raw", "user.trades.future.BTC.raw",
           "user.changes.future.BTC.raw"});
      auto sub = bootstrap_rpc("private/subscribe", nlohmann::json{{"channels", user_ch}});
      auto subscribed = parse_subscribe_result(sub);
      all_subscribed.insert(all_subscribed.end(), subscribed.begin(), subscribed.end());
      log_info("Subscribed user channels (" + std::to_string(subscribed.size()) + ")");
    } catch (const std::exception& ex) {
      log_info(std::string("user subscribe failed: ") + ex.what());
    }
    try {
      auto orders = bootstrap_rpc(
          "private/get_open_orders_by_currency",
          nlohmann::json{{"currency", cfg_.currency}, {"kind", "future"}});
      std::vector<OpenOrder> parsed;
      if (orders.is_array()) {
        for (const auto& o : orders) {
          if (auto p = parse_open_order(o)) {
            parsed.push_back(*p);
          }
        }
      }
      cache_.replace_orders(parsed);
      auto positions = bootstrap_rpc(
          "private/get_positions",
          nlohmann::json{{"currency", cfg_.currency}, {"kind", "future"}});
      std::vector<Position> pparsed;
      if (positions.is_array()) {
        for (const auto& p : positions) {
          if (auto x = parse_position(p)) {
            pparsed.push_back(*x);
          }
        }
      }
      cache_.replace_positions(pparsed);
    } catch (const std::exception& ex) {
      log_info(std::string("private snapshot failed: ") + ex.what());
    }
  }
  cache_.set_subscribed_channels(std::move(all_subscribed));

}

void DeribitWsClient::handle_text(const std::string& text) {
  nlohmann::json msg;
  try {
    msg = nlohmann::json::parse(text);
  } catch (...) {
    return;
  }
  cache_.mark_message();

  if (msg.value("method", "") == "heartbeat") {
    handle_heartbeat(msg);
    return;
  }

  if (msg.contains("id") && !msg["id"].is_null()) {
    const int id = msg["id"].get<int>();
    if (refresh_req_id_ != 0 && id == refresh_req_id_) {
      refresh_req_id_ = 0;
      refresh_in_flight_ = false;
      if (msg.contains("error") && !msg["error"].is_null()) {
        log_info(std::string("token refresh failed: ") + msg["error"].dump());
      } else {
        try {
          apply_auth_tokens(parse_auth_result(msg.value("result", nlohmann::json())),
                            "refresh_token");
        } catch (const std::exception& ex) {
          log_info(std::string("token refresh parse failed: ") + ex.what());
        }
      }
      return;
    }
    std::lock_guard lock(pending_mu_);
    auto it = pending_.find(id);
    if (it != pending_.end()) {
      if (msg.contains("error") && !msg["error"].is_null()) {
        std::string err = msg["error"].dump();
        it->second.set_exception(
            std::make_exception_ptr(std::runtime_error("RPC error: " + err)));
      } else {
        it->second.set_value(msg.value("result", nlohmann::json()));
      }
      pending_.erase(it);
    }
    return;
  }

  if (msg.value("method", "") == "subscription") {
    handle_subscription(msg);
  }
}

void DeribitWsClient::handle_subscription(const nlohmann::json& msg) {
  if (!msg.contains("params") || !msg["params"].is_object()) {
    return;
  }
  const auto& params = msg["params"];
  const std::string channel = params.value("channel", "");
  const auto& data = params.contains("data") ? params["data"] : nlohmann::json();

  if (channel.rfind("book.", 0) == 0 && data.is_object()) {
    std::string hint;
    if (auto bbo = bbo_from_book_data(data)) {
      cache_.upsert_bbo(*bbo);
      publish_bbo_md(*bbo);
      hint = bbo->instrument_name;
    }
    if (data.contains("instrument_name")) {
      hint = data["instrument_name"].get<std::string>();
      cache_.upsert_book(hint, data);
    }
    try_publish_notify(NotifyKind::Book, hint);
    if (hot_ && !hint.empty()) {
      hot_->wake(hint, tsc_now_ns());
    }
  } else if (channel.rfind("ticker.", 0) == 0 && data.is_object()) {
    std::string hint;
    if (auto bbo = bbo_from_ticker_data(data)) {
      cache_.upsert_bbo(*bbo);
      publish_bbo_md(*bbo);
      hint = bbo->instrument_name;
    }
    try_publish_notify(NotifyKind::Ticker, hint);
    if (hot_ && !hint.empty()) {
      hot_->wake(hint, tsc_now_ns());
    }
    } else if (channel.rfind("trades.", 0) == 0) {
    const auto trades = parse_public_trades(data);
    for (const auto& t : trades) {
      cache_.push_trade(t);
      try_publish_notify(NotifyKind::Trade, t.instrument_name);
      if (t.liquidation && !t.liquidation->empty()) {
        cache_.push_liquidation(t);
        try_publish_notify(NotifyKind::Liquidation, t.instrument_name);
      }
    }
  } else if (channel.rfind("user.orders.", 0) == 0) {
    std::string hint;
    auto apply_order = [this, &hint](const nlohmann::json& o) {
      if (auto p = parse_open_order(o)) {
        cache_.upsert_order(*p);
        if (hint.empty()) hint = p->order_id;
      }
    };
    if (data.is_array()) {
      for (const auto& o : data) {
        apply_order(o);
      }
    } else if (data.is_object()) {
      apply_order(data);
    }
    try_publish_notify(NotifyKind::Order, hint);
  } else if (channel.rfind("user.changes.", 0) == 0 && data.is_object()) {
    std::string hint;
    if (data.contains("orders") && data["orders"].is_array()) {
      for (const auto& o : data["orders"]) {
        if (auto p = parse_open_order(o)) {
          cache_.upsert_order(*p);
          if (hint.empty()) hint = p->order_id;
        }
      }
    }
    if (data.contains("positions") && data["positions"].is_array()) {
      for (const auto& p : data["positions"]) {
        if (auto x = parse_position(p)) {
          cache_.upsert_position(*x);
          if (hint.empty()) hint = x->instrument_name;
        }
      }
    }
    if (data.contains("trades") && data["trades"].is_array() && !data["trades"].empty()) {
      const auto& t0 = data["trades"][0];
      if (t0.is_object() && t0.contains("trade_id")) {
        hint = t0["trade_id"].is_string() ? t0["trade_id"].get<std::string>()
                                          : t0["trade_id"].dump();
      }
    }
    try_publish_notify(NotifyKind::Fill, hint);
  }
}

nlohmann::json DeribitWsClient::buy(const nlohmann::json& params) {
  return request("private/buy", params);
}
nlohmann::json DeribitWsClient::sell(const nlohmann::json& params) {
  return request("private/sell", params);
}
nlohmann::json DeribitWsClient::edit(const nlohmann::json& params) {
  return request("private/edit", params);
}
nlohmann::json DeribitWsClient::cancel(const nlohmann::json& params) {
  return request("private/cancel", params);
}
nlohmann::json DeribitWsClient::cancel_all(const nlohmann::json& params) {
  return request("private/cancel_all", params.is_null() ? nlohmann::json::object() : params);
}

}  // namespace deribit::gateway
