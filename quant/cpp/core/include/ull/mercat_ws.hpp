#pragma once

/**
 * Thin adapter over mercat::adapters::ws::WsClient.
 *
 * Mercat's client is a single-threaded epoll loop. Do not construct or pump
 * this on a thread that also calls io_uring_enter (ull HTTP / TlsSocket).
 * Venue gateways already own a dedicated WS thread — run the session there
 * and keep HTTP on libull.
 *
 * Off-thread send_text/send_ping are queued and flushed at the start of the
 * next pump() (same latency class as the old TlsSocket send_mu_ + read_some
 * timeout). On-thread sends (including from on_text) go out immediately.
 */

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace ull {

class MercatWsSession {
 public:
  using OnText = std::function<void(std::string_view)>;

  struct Options {
    std::chrono::milliseconds connect_timeout{std::chrono::seconds(20)};
    bool verify_tls{true};
  };

  MercatWsSession();
  explicit MercatWsSession(Options opt);
  ~MercatWsSession();

  MercatWsSession(const MercatWsSession&) = delete;
  MercatWsSession& operator=(const MercatWsSession&) = delete;

  void set_on_text(OnText cb);

  /** TCP + TLS + RFC6455 upgrade. Session thread only. */
  void connect(std::string_view url);

  /**
   * Flush queued sends, then epoll_wait up to `duration`.
   * Session thread only. Throws on close-frame or a callback exception.
   */
  void pump(std::chrono::milliseconds duration);

  [[nodiscard]] bool is_connected() const noexcept;

  /** Text frame. Any thread; see class comment. */
  void send_text(std::string_view text);

  /** RFC6455 ping. Mercat auto-replies to inbound pings. Any thread. */
  void send_ping();

  /** Teardown. Session thread only. */
  void disconnect();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** "mercat" — for logs. Present only when QUANT_WS_BACKEND=mercat. */
[[nodiscard]] const char* mercat_ws_backend_name() noexcept;

/** Build ws:// or wss:// from the host/path/port split some venues still store. */
[[nodiscard]] std::string mercat_ws_url(std::string_view host, std::string_view path, int port,
                                        bool secure = true);

}  // namespace ull
