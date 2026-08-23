#include "binance_md/ws_force_order.hpp"
#include "binance_md/force_order_jsonl.hpp"
#include "binance_md/force_order_shm.hpp"
#include <chrono>
#include <cstdio>
#include <sstream>
#include <stdexcept>

#include "ull/mercat_ws.hpp"

namespace binance::md {
namespace {

double mono_now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

std::uint64_t wall_ns() {
  using clock = std::chrono::system_clock;
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
          .count());
}

void log_info(const std::string& msg) {
  std::fprintf(stderr, "[binance-md-cpp] %s\n", msg.c_str());
}

}  // namespace

ForceOrderWsConfig force_order_ws_config_from_env() {
  ForceOrderWsConfig cfg;
  cfg.host = getenv_string(env_name("WS_HOST"), kUmForceOrderHost);
  cfg.path = getenv_string(env_name("WS_PATH"), kUmForceOrderPath);
  cfg.port = getenv_int(env_name("WS_PORT"), 443);
  cfg.log_every = static_cast<std::uint64_t>(getenv_int(env_name("LOG_EVERY"), 50));
  cfg.symbols = force_order_symbols_from_env();
  const auto src = getenv_string(env_name("SOURCE"), "um");
  cfg.source = (src == "cm" || src == "CM") ? ForceSource::Cm : ForceSource::Um;
  // Optional CM stream via BINANCE_MD_SOURCE=cm (dstream host/path defaults).
  if (cfg.source == ForceSource::Cm && !getenv_string(env_name("WS_URL")) &&
      !getenv_string(env_name("WS_HOST"))) {
    cfg.host = "dstream.binance.com";
  }
  if (auto url = getenv_string(env_name("WS_URL"))) {
    std::string u = *url;
    if (u.rfind("wss://", 0) == 0) u = u.substr(6);
    else if (u.rfind("ws://", 0) == 0) u = u.substr(5);
    const auto slash = u.find('/');
    std::string hostport = slash == std::string::npos ? u : u.substr(0, slash);
    cfg.path = slash == std::string::npos ? "/" : u.substr(slash);
    const auto colon = hostport.find(':');
    if (colon != std::string::npos) {
      cfg.host = hostport.substr(0, colon);
      cfg.port = std::stoi(hostport.substr(colon + 1));
    } else {
      cfg.host = hostport;
    }
  }
  return cfg;
}

ForceOrderWsClient::ForceOrderWsClient(ForceOrderWsConfig cfg) : cfg_(std::move(cfg)) {}
ForceOrderWsClient::~ForceOrderWsClient() { stop(); }

void ForceOrderWsClient::start() {
  if (thread_.joinable()) return;
  stop_ = false;
  ready_ = false;
  { std::lock_guard lock(err_mu_); last_error_.reset(); }
  thread_ = std::thread([this] { thread_main(); });
}

void ForceOrderWsClient::stop() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  ready_ = false;
}

bool ForceOrderWsClient::wait_ready(double timeout_s) {
  std::unique_lock lock(ready_mu_);
  ready_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                     [this] { return ready_.load() || stop_.load(); });
  if (auto err = last_error()) {
    throw std::runtime_error("forceOrder WS failed: " + *err);
  }
  return ready_.load();
}

std::optional<std::string> ForceOrderWsClient::last_error() const {
  std::lock_guard lock(err_mu_);
  return last_error_;
}

void ForceOrderWsClient::thread_main() {
  double backoff = 1.0;
  while (!stop_) {
    try {
      run_session();
      backoff = 1.0;
    } catch (const std::exception& ex) {
      ready_ = false;
      { std::lock_guard lock(err_mu_); last_error_ = ex.what(); }
      if (stop_) break;
      log_info(std::string("WS disconnected (") + ex.what() + "); reconnect in " +
               std::to_string(backoff) + "s");
      const double until = mono_now() + backoff;
      while (!stop_ && mono_now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      backoff = std::min(backoff * 2.0, 30.0);
    }
  }
}

void ForceOrderWsClient::run_session() {
  const std::string url = ull::mercat_ws_url(cfg_.host, cfg_.path, cfg_.port);
  ull::MercatWsSession sess;
  sess.set_on_text([this](std::string_view text) { handle_text(std::string(text)); });
  log_info(std::string("connecting ") + url + " backend=" + ull::mercat_ws_backend_name());
  sess.connect(url);
  { std::lock_guard lock(send_mu_); ws_io_ = &sess; }
  try {
    ready_ = true;
    ready_cv_.notify_all();
    last_ping_mono_ = mono_now();
    log_info(std::string("subscribed ") + std::string(liquidation_all()) +
             " source=" + force_source_name(cfg_.source));
    while (!stop_) {
      send_ping_if_due();
      sess.pump(std::chrono::milliseconds(1));
      if (!sess.is_connected()) {
        throw std::runtime_error("WS disconnected");
      }
    }
  } catch (...) {
    { std::lock_guard lock(send_mu_); ws_io_ = nullptr; }
    ready_ = false;
    throw;
  }
  { std::lock_guard lock(send_mu_); ws_io_ = nullptr; }
  ready_ = false;
}

void ForceOrderWsClient::handle_text(const std::string& text) {
  const auto events =
      parse_force_order_text(text, cfg_.source, wall_ns(), &cfg_.symbols);
  if (events.empty()) return;
  parsed_.fetch_add(events.size(), std::memory_order_relaxed);
  for (auto ev : events) {
    try_append_force_order_jsonl(ev);
    if (!try_publish_force_order(ev)) continue;
    const auto n = published_.fetch_add(1, std::memory_order_relaxed) + 1;
    try_publish_notify(NotifyKind::Liquidation, ev.symbol);
    if (cfg_.log_every > 0 && (n == 1 || n % cfg_.log_every == 0)) {
      log_info("forceOrder #" + std::to_string(n) + " " + ev.symbol + " " +
               force_side_name(ev.side) + " qty=" + std::to_string(ev.qty) +
               " px=" + std::to_string(ev.price) +
               " notional=" + std::to_string(ev.notional));
    }
  }
}

void ForceOrderWsClient::send_ping_if_due() {
  if (mono_now() - last_ping_mono_ < 20.0) return;
  last_ping_mono_ = mono_now();
  std::lock_guard lock(send_mu_);
  if (auto* sess = static_cast<ull::MercatWsSession*>(ws_io_)) {
    sess->send_ping();
  }
}

}  // namespace binance::md
