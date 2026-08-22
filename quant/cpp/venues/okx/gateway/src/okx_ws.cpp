#include "okx_gateway/okx_ws.hpp"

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

std::vector<std::string> split_csv(const std::string& raw) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : raw) {
    if (c == ',' || c == ' ' || c == '\t' || c == '\n') {
      if (!cur.empty()) {
        out.push_back(cur);
        cur.clear();
      }
      continue;
    }
    cur.push_back(c);
  }
  if (!cur.empty()) {
    out.push_back(cur);
  }
  return out;
}

void parse_url_host_path(const std::string& url_in, std::string& host, std::string& path,
                         int& port) {
  std::string url = url_in;
  port = 443;
  if (url.rfind("wss://", 0) == 0) {
    url = url.substr(6);
  } else if (url.rfind("https://", 0) == 0) {
    url = url.substr(8);
  } else if (url.rfind("ws://", 0) == 0) {
    url = url.substr(5);
    port = 80;
  } else if (url.rfind("http://", 0) == 0) {
    url = url.substr(7);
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

}  // namespace

OkxWsConfig okx_ws_config_from_env() {
  OkxWsConfig cfg;
  cfg.ws_url = getenv_string("OKX_WS_URL", kOkxWsPublicProd);
  if (getenv_bool("OKX_DEMO", false)) {
    cfg.ws_url = getenv_string("OKX_WS_URL", kOkxWsPublicDemo);
  }
  cfg.bbo_channel = getenv_string("OKX_MD_BBO_CHANNEL", "bbo-tbt");
  if (auto book = getenv_string("OKX_MD_BOOK_CHANNEL")) {
    cfg.book_channel = *book;
    cfg.subscribe_book = !cfg.book_channel.empty();
  }
  cfg.subscribe_bbo = getenv_bool("OKX_MD_SUBSCRIBE_BBO", true);
  cfg.subscribe_trades = getenv_bool("OKX_MD_SUBSCRIBE_TRADES", true);
  if (auto ids = getenv_string("OKX_INST_IDS")) {
    cfg.inst_ids = split_csv(*ids);
  }
  return cfg;
}

OkxWsPublicClient::OkxWsPublicClient(OkxWsConfig cfg) : cfg_(std::move(cfg)) {}

OkxWsPublicClient::~OkxWsPublicClient() { stop(); }

void OkxWsPublicClient::start() {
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

void OkxWsPublicClient::stop() {
  stop_ = true;
  if (thread_.joinable()) {
    thread_.join();
  }
  ready_ = false;
}

bool OkxWsPublicClient::wait_ready(double timeout_s) {
  std::unique_lock lock(ready_mu_);
  ready_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                     [this] { return ready_.load() || stop_.load(); });
  if (auto err = last_error()) {
    throw std::runtime_error("OKX WS failed: " + *err);
  }
  return ready_.load();
}

bool OkxWsPublicClient::wait_book(double timeout_s) {
  const double deadline = mono_now() + timeout_s;
  while (mono_now() < deadline && !stop_.load()) {
    if (cache_.book_update_count() > 0) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return cache_.book_update_count() > 0;
}

std::optional<std::string> OkxWsPublicClient::last_error() const {
  std::lock_guard lock(err_mu_);
  return last_error_;
}

void OkxWsPublicClient::thread_main() {
  double backoff = 1.0;
  while (!stop_) {
    try {
      resolve_instruments();
      run_session();
      backoff = 1.0;
    } catch (const std::exception& ex) {
      ready_ = false;
      {
        std::lock_guard lock(err_mu_);
        last_error_ = ex.what();
      }
      if (stop_) {
        break;
      }
      log_info(std::string("OKX public WS disconnected (") + ex.what() + "); reconnect in " +
               std::to_string(backoff) + "s");
      const auto until = mono_now() + backoff;
      while (!stop_ && mono_now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      backoff = std::min(backoff * 2.0, 30.0);
    }
  }
}

void OkxWsPublicClient::resolve_instruments() {
  if (cfg_.inst_ids.empty()) {
    cfg_.inst_ids = {"BTC-USDT-SWAP"};
  }
  cache_.set_instruments(cfg_.inst_ids);
}

void OkxWsPublicClient::resolve_host_path(std::string& host, std::string& path, int& port) const {
  parse_url_host_path(cfg_.ws_url, host, path, port);
}

void OkxWsPublicClient::run_session() {
  std::string host;
  std::string path;
  int port = 443;
  resolve_host_path(host, path, port);

  TlsSocket sock;
  log_info(std::string("OKX public WSS TLS backend=") + TlsSocket::io_backend() +
           " (OKX_GATEWAY_IO_URING default on; =0 → poll)");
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

void OkxWsPublicClient::on_connected() {
  if (cfg_.inst_ids.empty()) {
    throw std::runtime_error("OKX WS: empty inst list");
  }
  std::vector<nlohmann::json> args;
  args.reserve(cfg_.inst_ids.size() * 3);
  for (const auto& inst : cfg_.inst_ids) {
    if (cfg_.subscribe_bbo && !cfg_.bbo_channel.empty()) {
      args.push_back(build_subscribe_arg(cfg_.bbo_channel, inst));
    }
    if (cfg_.subscribe_trades) {
      args.push_back(build_subscribe_arg("trades", inst));
    }
    if (cfg_.subscribe_book && !cfg_.book_channel.empty()) {
      args.push_back(build_subscribe_arg(cfg_.book_channel, inst));
    }
  }
  if (args.empty()) {
    throw std::runtime_error("OKX WS: no channels to subscribe");
  }
  // Batch in chunks to stay under OKX arg size limits.
  constexpr std::size_t kBatch = 20;
  for (std::size_t i = 0; i < args.size(); i += kBatch) {
    const auto end = std::min(i + kBatch, args.size());
    std::vector<nlohmann::json> batch(args.begin() + static_cast<std::ptrdiff_t>(i),
                                      args.begin() + static_cast<std::ptrdiff_t>(end));
    send_raw(build_subscribe(batch).dump());
  }
  log_info("OKX MD subscribed insts=" + std::to_string(cfg_.inst_ids.size()) + " bbo=" +
           (cfg_.subscribe_bbo ? cfg_.bbo_channel : std::string("off")) + " trades=" +
           (cfg_.subscribe_trades ? "on" : "off") + " book=" +
           (cfg_.subscribe_book ? cfg_.book_channel : std::string("off")));
}

void OkxWsPublicClient::handle_text(const std::string& text) {
  if (text == "pong") {
    return;
  }
  if (text == "ping") {
    // OKX application ping — reply with text "pong".
    send_raw("pong");
    return;
  }
  nlohmann::json msg = nlohmann::json::parse(text);
  if (msg.is_object() && msg.value("event", "") == "error") {
    const std::string code = msg.value("code", "");
    const std::string m = msg.value("msg", "okx ws error");
    throw std::runtime_error("OKX WS event error code=" + code + " msg=" + m);
  }
  apply_ws_payload(cache_, msg);
  if (cache_.book_update_count() > 0) {
    ready_cv_.notify_all();
  }
}

void OkxWsPublicClient::send_raw(const std::string& text) {
  std::lock_guard lock(send_mu_);
  if (!sock_) {
    throw std::runtime_error("OKX WS not connected");
  }
  auto frame = ws_build_text(text);
  sock_->write_all(frame.data(), frame.size());
}

void OkxWsPublicClient::send_ping_if_due() {
  // OKX requires application-level "ping" at least every 30s.
  if (mono_now() - last_ping_mono_ < 15.0) {
    return;
  }
  last_ping_mono_ = mono_now();
  auto frame = ws_build_text("ping");
  std::lock_guard lock(send_mu_);
  if (sock_) {
    sock_->write_all(frame.data(), frame.size());
  }
}

}  // namespace okx::gateway
