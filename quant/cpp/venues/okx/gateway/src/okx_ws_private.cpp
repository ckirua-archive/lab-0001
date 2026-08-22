#include "okx_gateway/okx_ws_private.hpp"

#include "okx_gateway/env.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace okx::gateway {
namespace {

double mono_now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void log_info(const std::string& msg) {
  std::fprintf(stderr, "[okx-gateway-cpp] %s\n", msg.c_str());
}

std::string opt_string(const nlohmann::json& params, const char* key, std::string def) {
  if (!params.contains(key) || !params.at(key).is_string()) return def;
  return params.at(key).get<std::string>();
}

std::string json_to_string_field(const nlohmann::json& v) {
  if (v.is_string()) return v.get<std::string>();
  if (v.is_number_integer()) return std::to_string(v.get<std::int64_t>());
  if (v.is_number_unsigned()) return std::to_string(v.get<std::uint64_t>());
  if (v.is_number_float()) {
    // Keep a stable decimal string without scientific notation for typical sizes.
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.12g", v.get<double>());
    return std::string(buf);
  }
  return v.dump();
}

std::string pick_string(const nlohmann::json& params, std::initializer_list<const char*> keys) {
  for (const char* k : keys) {
    if (params.contains(k)) return json_to_string_field(params.at(k));
  }
  throw std::invalid_argument("missing required field");
}

}  // namespace

OkxWsPrivateConfig okx_ws_private_config_from_env() {
  OkxWsPrivateConfig cfg;
  cfg.url = getenv_string("OKX_WS_PRIVATE_URL", cfg.url);
  // Offline unit tests / dry-only: OKX_WS_PRIVATE_CONNECT=0 skips socket.
  cfg.connect = getenv_bool("OKX_WS_PRIVATE_CONNECT", /*default=*/true);
  return cfg;
}

OkxWsPrivate::OkxWsPrivate(OkxWsPrivateConfig cfg) : cfg_(std::move(cfg)) {
  try_load_auth();
}

OkxWsPrivate::~OkxWsPrivate() { stop(); }

void OkxWsPrivate::try_load_auth() {
  if (auth_) return;
  try {
    auto creds = load_credentials_from_env();
    if (creds.complete()) {
      auth_ = std::make_shared<OkxAuth>(std::move(creds));
    }
  } catch (const std::exception& ex) {
    std::lock_guard lock(err_mu_);
    last_error_ = ex.what();
  }
}

void OkxWsPrivate::start() {
  if (thread_.joinable()) return;
  stop_ = false;
  connected_ = false;
  logged_in_ = false;
  {
    std::lock_guard lock(err_mu_);
    last_error_.reset();
  }
  try_load_auth();
  if (!cfg_.connect) {
    log_info("private WS connect disabled (OKX_WS_PRIVATE_CONNECT=0) — dry OE only");
    return;
  }
  if (!auth_) {
    std::lock_guard lock(err_mu_);
    last_error_ = "missing OKX credentials for private WS login";
    log_info(*last_error_);
    return;
  }
  thread_ = std::thread([this] { thread_main(); });
}

void OkxWsPrivate::stop() {
  stop_ = true;
  if (thread_.joinable()) {
    thread_.join();
  }
  connected_ = false;
  logged_in_ = false;
  ready_cv_.notify_all();
}

bool OkxWsPrivate::wait_logged_in(double timeout_s) {
  std::unique_lock lock(ready_mu_);
  ready_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                     [this] { return logged_in_.load() || stop_.load(); });
  return logged_in_.load();
}

std::optional<std::string> OkxWsPrivate::last_error() const {
  std::lock_guard lock(err_mu_);
  return last_error_;
}

void OkxWsPrivate::thread_main() {
  double backoff = 1.0;
  while (!stop_) {
    try {
      run_session();
      backoff = 1.0;
    } catch (const std::exception& ex) {
      connected_ = false;
      logged_in_ = false;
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
      if (stop_) break;
      log_info(std::string("private WS disconnected (") + ex.what() + "); reconnect in " +
               std::to_string(backoff) + "s");
      const auto until = mono_now() + backoff;
      while (!stop_ && mono_now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      backoff = std::min(backoff * 2.0, 30.0);
    }
  }
}

void OkxWsPrivate::resolve_host_path(std::string& host, std::string& path, int& port) const {
  std::string url = cfg_.url;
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

void OkxWsPrivate::run_session() {
  std::string host;
  std::string path;
  int port = 443;
  resolve_host_path(host, path, port);

  TlsSocket sock;
  log_info(std::string("private WSS TLS backend=") + TlsSocket::io_backend());
  sock.connect(host, port, 20.0);
  auto [req, key] = ws_client_handshake(host, path);
  sock.write_all(req);
  const std::string headers = sock.read_until_headers(20.0);
  ws_validate_handshake_response(headers, key);

  {
    std::lock_guard lock(send_mu_);
    sock_ = &sock;
  }
  connected_ = true;

  try {
    on_connected();
    last_ping_mono_ = mono_now();
    rx_buf_.clear();

    while (!stop_) {
      send_ping_if_due();
      std::vector<std::uint8_t> chunk;
      {
        std::lock_guard lock(send_mu_);
        if (!sock_) break;
        chunk = sock_->read_some(65536, 0.25);
      }
      if (chunk.empty()) continue;
      rx_buf_.insert(rx_buf_.end(), chunk.begin(), chunk.end());
      std::vector<WsFrame> frames;
      std::string err;
      const std::size_t consumed = ws_parse_frames(rx_buf_.data(), rx_buf_.size(), frames, err);
      if (!err.empty()) throw std::runtime_error(err);
      if (consumed > 0) {
        rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<std::ptrdiff_t>(consumed));
      }
      for (const auto& frame : frames) {
        if (frame.opcode == WsOpcode::Ping) {
          auto pong = ws_build_pong(frame.payload.data(), frame.payload.size());
          std::lock_guard lock(send_mu_);
          if (sock_) sock_->write_all(pong.data(), pong.size());
        } else if (frame.opcode == WsOpcode::Close) {
          throw std::runtime_error("private WS close frame");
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
    connected_ = false;
    logged_in_ = false;
    throw;
  }
  {
    std::lock_guard lock(send_mu_);
    sock_ = nullptr;
  }
  connected_ = false;
  logged_in_ = false;
}

void OkxWsPrivate::on_connected() {
  if (!auth_) {
    throw std::runtime_error("private WS: no OkxAuth");
  }
  // Never log sign / passphrase / secret.
  const auto login = auth_->ws_login_message();
  log_info("private WS sending login (apiKey present; secrets not logged)");
  send_raw(login.dump());
}

void OkxWsPrivate::handle_text(const std::string& text) {
  if (text == "pong") return;
  nlohmann::json msg;
  try {
    msg = nlohmann::json::parse(text);
  } catch (...) {
    return;
  }

  if (msg.is_string() && msg.get<std::string>() == "pong") return;

  if (msg.contains("event") && msg["event"].is_string()) {
    const std::string event = msg["event"].get<std::string>();
    if (event == "login") {
      const std::string code = msg.value("code", msg.contains("code") ? msg["code"].dump() : "");
      if (code == "0" || code == "\"0\"") {
        logged_in_ = true;
        ready_cv_.notify_all();
        log_info("private WS login ok");
      } else {
        const std::string detail = msg.value("msg", "login failed");
        {
          std::lock_guard lock(err_mu_);
          last_error_ = detail;
        }
        throw std::runtime_error("private WS login failed");
      }
      return;
    }
    if (event == "error") {
      std::lock_guard lock(err_mu_);
      last_error_ = msg.value("msg", "ws error");
      return;
    }
  }

  if (msg.contains("id") && msg["id"].is_string()) {
    const std::string id = msg["id"].get<std::string>();
    std::lock_guard lock(pending_mu_);
    auto it = pending_.find(id);
    if (it != pending_.end()) {
      try {
        it->second.set_value(msg);
      } catch (...) {
      }
      pending_.erase(it);
    }
  }
}

void OkxWsPrivate::send_raw(const std::string& text) {
  auto frame = ws_build_text(text);
  std::lock_guard lock(send_mu_);
  if (!sock_) throw std::runtime_error("private WS not connected");
  sock_->write_all(frame.data(), frame.size());
}

void OkxWsPrivate::send_ping_if_due() {
  const double now = mono_now();
  if (now - last_ping_mono_ < 15.0) return;
  last_ping_mono_ = now;
  try {
    send_raw("ping");
  } catch (...) {
  }
}

std::string OkxWsPrivate::next_req_id() {
  const auto n = req_seq_.fetch_add(1, std::memory_order_relaxed);
  return "okx-" + std::to_string(n);
}

nlohmann::json OkxWsPrivate::build_place_op(const nlohmann::json& params, std::string id) {
  nlohmann::json arg = {
      {"instId", pick_string(params, {"instId", "instrument_name", "instrument"})},
      {"tdMode", opt_string(params, "tdMode", "cross")},
      {"side", pick_string(params, {"side"})},
      {"ordType", opt_string(params, "ordType", "limit")},
      {"sz", pick_string(params, {"sz", "size"})},
  };
  if (params.contains("px") || params.contains("price") || params.contains("limit_px")) {
    arg["px"] = pick_string(params, {"px", "price", "limit_px"});
  }
  if (params.contains("clOrdId") && params["clOrdId"].is_string()) {
    arg["clOrdId"] = params["clOrdId"].get<std::string>();
  }
  if (params.contains("reduceOnly")) {
    arg["reduceOnly"] = params["reduceOnly"];
  }
  if (params.contains("posSide") && params["posSide"].is_string()) {
    arg["posSide"] = params["posSide"].get<std::string>();
  }
  return nlohmann::json{{"id", std::move(id)}, {"op", "order"}, {"args", nlohmann::json::array({arg})}};
}

nlohmann::json OkxWsPrivate::build_cancel_op(const nlohmann::json& params, std::string id) {
  nlohmann::json arg = {
      {"instId", pick_string(params, {"instId", "instrument_name", "instrument"})},
  };
  if (params.contains("ordId") || params.contains("order_id") || params.contains("oid")) {
    arg["ordId"] = pick_string(params, {"ordId", "order_id", "oid", "id"});
  } else if (params.contains("clOrdId")) {
    arg["clOrdId"] = pick_string(params, {"clOrdId"});
  } else {
    throw std::invalid_argument("ordId or clOrdId required");
  }
  return nlohmann::json{
      {"id", std::move(id)}, {"op", "cancel-order"}, {"args", nlohmann::json::array({arg})}};
}

nlohmann::json OkxWsPrivate::build_amend_op(const nlohmann::json& params, std::string id) {
  nlohmann::json arg = {
      {"instId", pick_string(params, {"instId", "instrument_name", "instrument"})},
  };
  if (params.contains("ordId") || params.contains("order_id") || params.contains("oid")) {
    arg["ordId"] = pick_string(params, {"ordId", "order_id", "oid"});
  } else if (params.contains("clOrdId")) {
    arg["clOrdId"] = pick_string(params, {"clOrdId"});
  } else {
    throw std::invalid_argument("ordId or clOrdId required");
  }
  if (params.contains("newPx") || params.contains("px") || params.contains("price")) {
    arg["newPx"] = pick_string(params, {"newPx", "px", "price"});
  }
  if (params.contains("newSz") || params.contains("sz") || params.contains("size")) {
    arg["newSz"] = pick_string(params, {"newSz", "sz", "size"});
  }
  if (params.contains("cxlOnFail")) {
    arg["cxlOnFail"] = params["cxlOnFail"];
  }
  return nlohmann::json{
      {"id", std::move(id)}, {"op", "amend-order"}, {"args", nlohmann::json::array({arg})}};
}

nlohmann::json OkxWsPrivate::submit_or_dry(const std::string& method, nlohmann::json wire,
                                           const nlohmann::json& params) {
  const bool live = live_orders_enabled();
  if (!live) {
    std::fprintf(stderr, "[okx-gateway-cpp] dry-run %s (OKX_LIVE_ORDERS=0)\n", method.c_str());
    return nlohmann::json{
        {"dry_run", true},
        {"method", method},
        {"params", params},
        {"live_orders", false},
        {"ws_op", wire},
        {"posted", false},
        {"logged_in", logged_in()},
        {"authed", static_cast<bool>(auth_)},
    };
  }

  if (!logged_in() || !connected()) {
    throw std::runtime_error("private WS not logged in (LIVE=1 requires login)");
  }
  const std::string id = wire.at("id").get<std::string>();
  std::promise<nlohmann::json> prom;
  auto fut = prom.get_future();
  {
    std::lock_guard lock(pending_mu_);
    pending_.emplace(id, std::move(prom));
  }
  send_raw(wire.dump());
  if (fut.wait_for(std::chrono::seconds(15)) != std::future_status::ready) {
    std::lock_guard lock(pending_mu_);
    pending_.erase(id);
    throw std::runtime_error("private WS op timeout");
  }
  const auto resp = fut.get();
  return nlohmann::json{
      {"dry_run", false},
      {"method", method},
      {"live_orders", true},
      {"posted", true},
      {"ws_op", wire},
      {"body", resp},
      {"logged_in", true},
  };
}

nlohmann::json OkxWsPrivate::place_dry(const nlohmann::json& params) {
  try_load_auth();
  if (!auth_) {
    throw std::runtime_error("not authenticated: set OKX_API_KEY / SECRET / PASSPHRASE");
  }
  return submit_or_dry("place", build_place_op(params, next_req_id()), params);
}

nlohmann::json OkxWsPrivate::cancel_dry(const nlohmann::json& params) {
  try_load_auth();
  if (!auth_) {
    throw std::runtime_error("not authenticated: set OKX_API_KEY / SECRET / PASSPHRASE");
  }
  return submit_or_dry("cancel", build_cancel_op(params, next_req_id()), params);
}

nlohmann::json OkxWsPrivate::amend_dry(const nlohmann::json& params) {
  try_load_auth();
  if (!auth_) {
    throw std::runtime_error("not authenticated: set OKX_API_KEY / SECRET / PASSPHRASE");
  }
  return submit_or_dry("amend", build_amend_op(params, next_req_id()), params);
}

}  // namespace okx::gateway
