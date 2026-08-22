#include "ull/tls_socket.hpp"

#include "ull/io_uring_reactor.hpp"

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ull {

TlsSocket::TlsSocket() {
  SSL_library_init();
  SSL_load_error_strings();
  OpenSSL_add_all_algorithms();
}

TlsSocket::~TlsSocket() { close(); }

std::string TlsSocket::io_backend() { return tls_io_backend(); }

void TlsSocket::close() {
  if (ssl_) {
    SSL_shutdown(static_cast<SSL*>(ssl_));
    SSL_free(static_cast<SSL*>(ssl_));
    ssl_ = nullptr;
  }
  if (ssl_ctx_) {
    SSL_CTX_free(static_cast<SSL_CTX*>(ssl_ctx_));
    ssl_ctx_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  connected_ = false;
}

bool TlsSocket::wait_fd(bool write, double timeout_s) const {
  if (IoUringReactor::prefer_uring()) {
    auto& reactor = tls_io_reactor();
    if (reactor.ok()) {
      return reactor.wait_fd(fd_, write, timeout_s);
    }
  }
  pollfd pfd{};
  pfd.fd = fd_;
  pfd.events = write ? POLLOUT : POLLIN;
  const int ms = static_cast<int>(timeout_s * 1000.0);
  return ::poll(&pfd, 1, ms) > 0;
}

void TlsSocket::connect(const std::string& host, int port, double timeout_s) {
  close();

  addrinfo hints{};
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_family = AF_UNSPEC;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || res == nullptr) {
    throw std::runtime_error("getaddrinfo failed for " + host);
  }

  int sock = -1;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    sock = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (sock < 0) {
      continue;
    }
    const int flags = fcntl(sock, F_GETFL, 0);
    fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    const int rc = ::connect(sock, ai->ai_addr, ai->ai_addrlen);
    if (rc == 0 || errno == EINPROGRESS) {
      fd_ = sock;
      if (!wait_fd(true, timeout_s)) {
        ::close(sock);
        fd_ = -1;
        sock = -1;
        continue;
      }
      int so_err = 0;
      socklen_t sl = sizeof(so_err);
      getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &sl);
      if (so_err != 0) {
        ::close(sock);
        fd_ = -1;
        sock = -1;
        continue;
      }
      break;
    }
    ::close(sock);
    sock = -1;
  }
  freeaddrinfo(res);
  if (sock < 0) {
    throw std::runtime_error("TCP connect failed to " + host);
  }
  fd_ = sock;

  SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
  if (!ctx) {
    throw std::runtime_error("SSL_CTX_new failed");
  }
  SSL_CTX_set_default_verify_paths(ctx);
  SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, nullptr);
  SSL* ssl = SSL_new(ctx);
  SSL_set_tlsext_host_name(ssl, host.c_str());
  SSL_set1_host(ssl, host.c_str());
  SSL_set_fd(ssl, fd_);
  SSL_set_mode(ssl, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER | SSL_MODE_ENABLE_PARTIAL_WRITE);
  ssl_ctx_ = ctx;
  ssl_ = ssl;

  while (true) {
    const int rc = SSL_connect(ssl);
    if (rc == 1) {
      break;
    }
    const int err = SSL_get_error(ssl, rc);
    if (err == SSL_ERROR_WANT_READ) {
      if (!wait_fd(false, timeout_s)) {
        throw std::runtime_error("TLS handshake read timeout");
      }
    } else if (err == SSL_ERROR_WANT_WRITE) {
      if (!wait_fd(true, timeout_s)) {
        throw std::runtime_error("TLS handshake write timeout");
      }
    } else {
      throw std::runtime_error("TLS handshake failed");
    }
  }
  connected_ = true;
}

void TlsSocket::write_all(const std::uint8_t* data, std::size_t len) {
  if (!connected_ || !ssl_) {
    throw std::runtime_error("TLS write on closed socket");
  }
  SSL* ssl = static_cast<SSL*>(ssl_);
  std::size_t off = 0;
  while (off < len) {
    const int n = SSL_write(ssl, data + off, static_cast<int>(len - off));
    if (n > 0) {
      off += static_cast<std::size_t>(n);
      continue;
    }
    const int err = SSL_get_error(ssl, n);
    if (err == SSL_ERROR_WANT_READ) {
      if (!wait_fd(false, 30.0)) {
        throw std::runtime_error("TLS write WANT_READ timeout");
      }
    } else if (err == SSL_ERROR_WANT_WRITE) {
      if (!wait_fd(true, 30.0)) {
        throw std::runtime_error("TLS write timeout");
      }
    } else {
      throw std::runtime_error("TLS write failed");
    }
  }
}

void TlsSocket::write_all(const std::string& data) {
  write_all(reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
}

std::vector<std::uint8_t> TlsSocket::read_some(std::size_t max_len, double timeout_s) {
  if (!connected_ || !ssl_) {
    return {};
  }
  SSL* ssl = static_cast<SSL*>(ssl_);
  std::vector<std::uint8_t> buf(max_len);
  while (true) {
    const int n = SSL_read(ssl, buf.data(), static_cast<int>(max_len));
    if (n > 0) {
      buf.resize(static_cast<std::size_t>(n));
      return buf;
    }
    if (n == 0) {
      return {};
    }
    const int err = SSL_get_error(ssl, n);
    if (err == SSL_ERROR_WANT_READ) {
      if (!wait_fd(false, timeout_s)) {
        return {};
      }
    } else if (err == SSL_ERROR_WANT_WRITE) {
      if (!wait_fd(true, timeout_s)) {
        return {};
      }
    } else {
      return {};
    }
  }
}

std::string TlsSocket::read_until_headers(double timeout_s) {
  std::string acc;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
  while (acc.find("\r\n\r\n") == std::string::npos) {
    const double left =
        std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
    if (left <= 0) {
      throw std::runtime_error("TLS header read timeout");
    }
    auto chunk = read_some(4096, left);
    if (chunk.empty()) {
      throw std::runtime_error("TLS closed during handshake headers");
    }
    acc.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
    if (acc.size() > 65536) {
      throw std::runtime_error("TLS handshake headers too large");
    }
  }
  return acc;
}

}  // namespace ull
