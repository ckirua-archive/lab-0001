#include "ull/mercat_ws.hpp"

#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <mercat/adapters/ws/client.hpp>

namespace ull {
namespace {

namespace ws = mercat::adapters::ws;
using mercat::adapters::WsFrameView;
using mercat::adapters::WsOpcode;

}  // namespace

struct MercatWsSession::Impl {
  struct Listener {
    Impl* impl{nullptr};

    void on_ws_connected(ws::WsTransport&) {}

    void on_ws_frame(ws::WsTransport&, const WsFrameView& frame) {
      if (impl == nullptr) {
        return;
      }
      if (frame.opcode == WsOpcode::close) {
        impl->close_seen = true;
        if (impl->client) {
          impl->client->stop();
        }
        return;
      }
      if (frame.opcode != WsOpcode::text && frame.opcode != WsOpcode::binary) {
        return;
      }
      if (!impl->on_text) {
        return;
      }
      try {
        impl->on_text(std::string_view(
            reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size()));
      } catch (...) {
        impl->callback_ex = std::current_exception();
        if (impl->client) {
          impl->client->stop();
        }
      }
    }

    void on_ws_disconnected(ws::WsTransport&) {}
  };

  Options options{};
  OnText on_text{};
  Listener listener{};
  std::optional<ws::WsClient<Listener>> client;
  std::thread::id io_thread{};

  std::mutex mu;
  std::vector<std::string> pending_text;
  int pending_pings{0};

  std::exception_ptr callback_ex;
  bool close_seen{false};

  [[nodiscard]] bool on_io_thread() const noexcept {
    return std::this_thread::get_id() == io_thread;
  }

  void rethrow_callback() {
    if (callback_ex) {
      auto ex = std::move(callback_ex);
      callback_ex = nullptr;
      std::rethrow_exception(ex);
    }
  }

  void flush_outgoing() {
    std::vector<std::string> texts;
    int pings = 0;
    {
      std::lock_guard lock(mu);
      texts.swap(pending_text);
      pings = pending_pings;
      pending_pings = 0;
    }
    if (!client || !client->is_connected()) {
      if (!texts.empty() || pings > 0) {
        throw std::runtime_error("WS not connected");
      }
      return;
    }
    auto& transport = client->transport();
    for (const auto& text : texts) {
      if (!transport.send_text(text)) {
        throw std::runtime_error("WS send_text failed");
      }
    }
    for (int i = 0; i < pings; ++i) {
      if (!transport.send_ping()) {
        throw std::runtime_error("WS send_ping failed");
      }
    }
  }
};

MercatWsSession::MercatWsSession() : MercatWsSession(Options{}) {}

MercatWsSession::MercatWsSession(Options opt) : impl_(std::make_unique<Impl>()) {
  impl_->options = std::move(opt);
  impl_->listener.impl = impl_.get();
}

MercatWsSession::~MercatWsSession() {
  if (impl_ && impl_->client) {
    impl_->listener.impl = nullptr;
    impl_->client.reset();
  }
}

void MercatWsSession::set_on_text(OnText cb) { impl_->on_text = std::move(cb); }

void MercatWsSession::connect(std::string_view url) {
  // Reconnect must be allowed after close/disconnect. Leaving a dead client
  // here made the next connect() throw immediately in a tight venue loop
  // (Kraken auth spin / 100% CPU).
  if (impl_->client) {
    if (impl_->client->is_connected()) {
      throw std::runtime_error("MercatWsSession::connect: already used");
    }
    impl_->client.reset();
  }
  impl_->io_thread = std::this_thread::get_id();
  impl_->close_seen = false;
  impl_->callback_ex = nullptr;

  ws::WsClientOptions mopt;
  mopt.connect_timeout = impl_->options.connect_timeout;
  mopt.verify_tls = impl_->options.verify_tls;
  impl_->client.emplace(mopt);

  auto result = impl_->client->connect(url, impl_->listener);
  if (!result) {
    impl_->client.reset();
    throw std::runtime_error("mercat WS connect: " + result.error());
  }
}

void MercatWsSession::pump(std::chrono::milliseconds duration) {
  if (!impl_->client) {
    throw std::runtime_error("WS not connected");
  }
  impl_->io_thread = std::this_thread::get_id();
  impl_->flush_outgoing();
  // Floor short slices so run_for always reaches epoll_wait. Level-triggered
  // EPOLLIN with leftover SSL bytes used to return in ~0ms and pin a core
  // (Kraken MdPublisher tight-looped at 100% CPU). Mercat still waits; venues
  // that busy-tick must not assume pump() yields the CPU by itself.
  const auto wait =
      duration < std::chrono::milliseconds(2) ? std::chrono::milliseconds(2) : duration;
  impl_->client->run_for(wait);
  impl_->rethrow_callback();
  if (impl_->close_seen) {
    throw std::runtime_error("WS close frame");
  }
}

bool MercatWsSession::is_connected() const noexcept {
  return impl_->client && impl_->client->is_connected();
}

void MercatWsSession::send_text(std::string_view text) {
  if (impl_->on_io_thread() && impl_->client && impl_->client->is_connected()) {
    if (!impl_->client->transport().send_text(text)) {
      throw std::runtime_error("WS send_text failed");
    }
    return;
  }
  std::lock_guard lock(impl_->mu);
  if (!impl_->client) {
    throw std::runtime_error("WS not connected");
  }
  impl_->pending_text.emplace_back(text);
}

void MercatWsSession::send_ping() {
  if (impl_->on_io_thread() && impl_->client && impl_->client->is_connected()) {
    if (!impl_->client->transport().send_ping()) {
      throw std::runtime_error("WS send_ping failed");
    }
    return;
  }
  std::lock_guard lock(impl_->mu);
  if (!impl_->client) {
    throw std::runtime_error("WS not connected");
  }
  ++impl_->pending_pings;
}

void MercatWsSession::disconnect() {
  if (impl_->client) {
    impl_->client->transport().disconnect();
    impl_->client.reset();
  }
}

const char* mercat_ws_backend_name() noexcept { return "mercat"; }

std::string mercat_ws_url(std::string_view host, std::string_view path, int port, bool secure) {
  std::string url = secure ? "wss://" : "ws://";
  url.append(host);
  const int def = secure ? 443 : 80;
  if (port > 0 && port != def) {
    url.push_back(':');
    url += std::to_string(port);
  }
  if (path.empty() || path.front() != '/') {
    url.push_back('/');
  }
  url.append(path);
  return url;
}

}  // namespace ull
