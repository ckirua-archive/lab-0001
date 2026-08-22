#include "hip3_gateway/hl_ws.hpp"

#include "hip3_gateway/env.hpp"

#include <chrono>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace hip3::gateway {
namespace {

double mono_now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void log_info(const std::string& msg) {
  std::fprintf(stderr, "[hip3-gateway-cpp] %s\n", msg.c_str());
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

/** Split TLS header buffer at CRLFCRLF; leftover is already-read body prefix. */
std::pair<std::string, std::string> split_http_headers(const std::string& raw) {
  const auto pos = raw.find("\r\n\r\n");
  if (pos == std::string::npos) {
    throw std::runtime_error("info HTTP missing header terminator");
  }
  return {raw.substr(0, pos + 4), raw.substr(pos + 4)};
}

std::string http_read_body(TlsSocket& sock, const std::string& header_block,
                           std::string body_prefix, double timeout_s) {
  std::size_t content_length = 0;
  bool have_cl = false;
  {
    std::istringstream iss(header_block);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      auto lower = line;
      for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') {
          c = static_cast<char>(c - 'A' + 'a');
        }
      }
      if (lower.rfind("content-length:", 0) == 0) {
        content_length = static_cast<std::size_t>(std::stoul(line.substr(15)));
        have_cl = true;
      }
    }
  }
  std::string body = std::move(body_prefix);
  if (have_cl) {
    if (body.size() > content_length) {
      body.resize(content_length);
      return body;
    }
    body.reserve(content_length);
    const double deadline = mono_now() + timeout_s;
    while (body.size() < content_length) {
      const double left = deadline - mono_now();
      if (left <= 0) {
        throw std::runtime_error("info HTTP body timeout");
      }
      auto chunk = sock.read_some(content_length - body.size(), left);
      if (chunk.empty()) {
        continue;
      }
      body.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
    }
    return body;
  }
  // Fallback: drain until idle (chunked / no Content-Length).
  const double deadline = mono_now() + timeout_s;
  while (mono_now() < deadline) {
    auto chunk = sock.read_some(65536, 0.25);
    if (chunk.empty()) {
      if (!body.empty()) {
        break;
      }
      continue;
    }
    body.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
  }
  return body;
}

}  // namespace

/** Map HL_DEX env → wire dex. "native"/"main"/"hl"/"-" → main books (no dex).
 *  Unset defaults to "xyz" so the legacy HIP-3 unit stays bit-compatible.
 *  Empty string is treated as unset (ull::getenv_string). */
std::string resolve_hl_dex_from_env() {
  auto raw = getenv_string("HL_DEX");
  if (!raw) {
    return "xyz";
  }
  if (*raw == "native" || *raw == "main" || *raw == "hl" || *raw == "-" ||
      *raw == "none") {
    return {};
  }
  return *raw;
}

HlWsConfig hl_ws_config_from_env() {
  HlWsConfig cfg;
  cfg.ws_url = getenv_string("HL_WS_URL", kHlWsProd);
  cfg.dex = resolve_hl_dex_from_env();
  cfg.l2_fast = getenv_bool("HL_L2_FAST", true);
  if (auto info = getenv_string("HL_INFO_URL")) {
    parse_url_host_path(*info, cfg.info_host, cfg.info_path, cfg.info_port);
  }
  if (auto coins = getenv_string("HL_COINS")) {
    cfg.coins = split_csv(*coins);
  }
  return cfg;
}

nlohmann::json post_info_json(const HlWsConfig& cfg, const nlohmann::json& body,
                              double timeout_s) {
  const std::string payload = body.dump();
  TlsSocket sock;
  sock.connect(cfg.info_host, cfg.info_port, timeout_s);
  std::ostringstream req;
  req << "POST " << cfg.info_path << " HTTP/1.1\r\n"
      << "Host: " << cfg.info_host << "\r\n"
      << "User-Agent: hip3-gateway-cpp\r\n"
      << "Accept: application/json\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n"
      << "\r\n"
      << payload;
  sock.write_all(req.str());
  const std::string raw_headers = sock.read_until_headers(timeout_s);
  auto [headers, body_prefix] = split_http_headers(raw_headers);
  if (headers.rfind("HTTP/1.1 200", 0) != 0 && headers.rfind("HTTP/1.0 200", 0) != 0) {
    throw std::runtime_error("info HTTP non-200: " + headers.substr(0, 64));
  }
  const std::string resp_body = http_read_body(sock, headers, std::move(body_prefix), timeout_s);
  return nlohmann::json::parse(resp_body);
}

std::vector<std::string> fetch_dex_coins(const HlWsConfig& cfg, double timeout_s) {
  nlohmann::json body = {{"type", "meta"}};
  if (!cfg.dex.empty()) {
    body["dex"] = cfg.dex;
  }
  auto meta = post_info_json(cfg, body, timeout_s);
  const std::string prefix = cfg.dex.empty() ? std::string() : (cfg.dex + ":");
  return coins_from_meta_response(meta, prefix);
}

HlWsClient::HlWsClient(HlWsConfig cfg) : cfg_(std::move(cfg)) {}

HlWsClient::~HlWsClient() { stop(); }

void HlWsClient::start() {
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

void HlWsClient::stop() {
  stop_ = true;
  if (thread_.joinable()) {
    thread_.join();
  }
  ready_ = false;
}

bool HlWsClient::wait_ready(double timeout_s) {
  std::unique_lock lock(ready_mu_);
  ready_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                     [this] { return ready_.load() || stop_.load(); });
  if (auto err = last_error()) {
    throw std::runtime_error("HL WS failed: " + *err);
  }
  return ready_.load();
}

bool HlWsClient::wait_book(double timeout_s) {
  const double deadline = mono_now() + timeout_s;
  while (mono_now() < deadline && !stop_.load()) {
    if (cache_.book_update_count() > 0) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return cache_.book_update_count() > 0;
}

std::optional<std::string> HlWsClient::last_error() const {
  std::lock_guard lock(err_mu_);
  return last_error_;
}

void HlWsClient::thread_main() {
  double backoff = 1.0;
  while (!stop_) {
    try {
      resolve_coins();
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
      log_info(std::string("HL WS disconnected (") + ex.what() + "); reconnect in " +
               std::to_string(backoff) + "s");
      const auto until = mono_now() + backoff;
      while (!stop_ && mono_now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      backoff = std::min(backoff * 2.0, 30.0);
    }
  }
}

void HlWsClient::resolve_coins() {
  if (!cfg_.coins.empty()) {
    cache_.set_instruments(cfg_.coins);
    log_info(std::string("HL MD coins from env dex=") +
             (cfg_.dex.empty() ? std::string("native") : cfg_.dex) +
             " n=" + std::to_string(cfg_.coins.size()));
    return;
  }
  log_info(std::string("fetching /info meta dex=") +
           (cfg_.dex.empty() ? std::string("native") : cfg_.dex));
  cfg_.coins = fetch_dex_coins(cfg_);
  if (cfg_.coins.empty()) {
    throw std::runtime_error("no coins from /info meta dex=" +
                             (cfg_.dex.empty() ? std::string("native") : cfg_.dex));
  }
  cache_.set_instruments(cfg_.coins);
  log_info("subscribed universe size=" + std::to_string(cfg_.coins.size()));
}

void HlWsClient::resolve_host_path(std::string& host, std::string& path, int& port) const {
  parse_url_host_path(cfg_.ws_url, host, path, port);
}

void HlWsClient::run_session() {
  std::string host;
  std::string path;
  int port = 443;
  resolve_host_path(host, path, port);

  TlsSocket sock;
  log_info(std::string("HL WSS TLS backend=") + TlsSocket::io_backend() +
           " (HL_GATEWAY_IO_URING default on; =0 → poll)");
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

void HlWsClient::on_connected() {
  if (cfg_.coins.empty()) {
    throw std::runtime_error("HL WS: empty coin list");
  }
  for (const auto& coin : cfg_.coins) {
    if (cfg_.subscribe_l2) {
      send_raw(build_subscribe(build_l2_book_sub(coin, cfg_.l2_fast)).dump());
    }
    if (cfg_.subscribe_trades) {
      send_raw(build_subscribe(build_trades_sub(coin)).dump());
    }
  }
  log_info("HL MD subscribed coins=" + std::to_string(cfg_.coins.size()) +
           " l2Book(fast=" + std::string(cfg_.l2_fast ? "1" : "0") + ")+trades");
}

void HlWsClient::handle_text(const std::string& text) {
  nlohmann::json msg = nlohmann::json::parse(text);
  apply_ws_payload(cache_, msg);
  if (cache_.book_update_count() > 0) {
    ready_cv_.notify_all();
  }
}

void HlWsClient::send_raw(const std::string& text) {
  std::lock_guard lock(send_mu_);
  if (!sock_) {
    throw std::runtime_error("HL WS not connected");
  }
  auto frame = ws_build_text(text);
  sock_->write_all(frame.data(), frame.size());
}

void HlWsClient::send_ping_if_due() {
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

}  // namespace hip3::gateway
