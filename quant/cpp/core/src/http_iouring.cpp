#include "ull/http_iouring.hpp"

#include "ull/config.hpp"
#include "ull/env.hpp"
#include "ull/tls_socket.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ull {
namespace {

struct ParsedHttpsUrl {
  std::string host;
  int port{443};
  std::string path;
};

ParsedHttpsUrl parse_https_url(const std::string& url) {
  constexpr const char* kPrefix = "https://";
  if (url.size() < 8 || url.compare(0, 8, kPrefix) != 0) {
    throw std::runtime_error("http_iouring: only https:// URLs are supported");
  }
  ParsedHttpsUrl out;
  const std::string rest = url.substr(8);
  const auto slash = rest.find('/');
  const std::string hostport = slash == std::string::npos ? rest : rest.substr(0, slash);
  out.path = slash == std::string::npos ? "/" : rest.substr(slash);
  if (out.path.empty()) out.path = "/";

  const auto colon = hostport.rfind(':');
  if (colon != std::string::npos && hostport.find(']') == std::string::npos) {
    out.host = hostport.substr(0, colon);
    out.port = std::stoi(hostport.substr(colon + 1));
  } else {
    out.host = hostport;
    out.port = 443;
  }
  if (out.host.empty()) throw std::runtime_error("http_iouring: empty host");
  return out;
}

std::string pool_key(const std::string& host, int port) {
  return host + ':' + std::to_string(port);
}

int pool_size_limit() {
  int n = getenv_int(env_name("HTTP_POOL_SIZE"), 4);
  return std::clamp(n, 1, 16);
}

class ConnectionPool {
 public:
  static ConnectionPool& instance() {
    static ConnectionPool pool;
    return pool;
  }

  std::unique_ptr<TlsSocket> acquire(const std::string& host, int port, double timeout_s,
                                     bool* reused = nullptr) {
    if (reused) *reused = false;
    const std::string key = pool_key(host, port);
    {
      std::lock_guard lock(mu_);
      auto& idle = idle_[key];
      while (!idle.empty()) {
        auto sock = std::move(idle.back());
        idle.pop_back();
        if (sock && sock->connected()) {
          if (reused) *reused = true;
          return sock;
        }
      }
    }
    return connect_fresh(host, port, timeout_s);
  }

  std::unique_ptr<TlsSocket> connect_fresh(const std::string& host, int port, double timeout_s) {
    auto sock = std::make_unique<TlsSocket>();
    sock->connect(host, port, timeout_s);
    return sock;
  }

  void release(const std::string& host, int port, std::unique_ptr<TlsSocket> sock, bool keep) {
    if (!sock) return;
    if (!keep || !sock->connected()) {
      sock->close();
      return;
    }
    const std::string key = pool_key(host, port);
    std::lock_guard lock(mu_);
    auto& idle = idle_[key];
    if (static_cast<int>(idle.size()) >= pool_size_limit()) {
      sock->close();
      return;
    }
    idle.push_back(std::move(sock));
  }

 private:
  ConnectionPool() = default;
  std::mutex mu_;
  std::map<std::string, std::vector<std::unique_ptr<TlsSocket>>> idle_;
};

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool header_is_close(const std::map<std::string, std::string>& hdrs) {
  auto it = hdrs.find("connection");
  if (it == hdrs.end()) return false;
  return lower_ascii(it->second).find("close") != std::string::npos;
}

std::string build_request(const std::string& method, const ParsedHttpsUrl& url,
                          const std::string& body,
                          const std::map<std::string, std::string>& headers) {
  std::ostringstream oss;
  oss << method << ' ' << url.path << " HTTP/1.1\r\n";
  oss << "Host: " << url.host;
  if (url.port != 443) oss << ':' << url.port;
  oss << "\r\n";
  oss << "Connection: keep-alive\r\n";
  oss << "Accept: */*\r\n";

  bool has_content_length = false;
  bool has_user_agent = false;
  for (const auto& [k, v] : headers) {
    const std::string lk = lower_ascii(k);
    if (lk == "host" || lk == "connection") continue;
    if (lk == "content-length") has_content_length = true;
    if (lk == "user-agent") has_user_agent = true;
    oss << k << ": " << v << "\r\n";
  }
  if (!has_user_agent) {
    oss << "User-Agent: " << core_config().user_agent << "\r\n";
  }
  if (method == "POST" || !body.empty()) {
    if (!has_content_length) {
      oss << "Content-Length: " << body.size() << "\r\n";
    }
  }
  oss << "\r\n";
  oss << body;
  return oss.str();
}

std::string read_exact(TlsSocket& sock, std::size_t n, double timeout_s, std::string& leftover) {
  std::string out;
  out.reserve(n);
  if (leftover.size() >= n) {
    out.assign(leftover, 0, n);
    leftover.erase(0, n);
    return out;
  }
  out = std::move(leftover);
  leftover.clear();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
  while (out.size() < n) {
    const double rem =
        std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
    if (rem <= 0) throw std::runtime_error("http_iouring: body read timeout");
    auto chunk = sock.read_some(std::min<std::size_t>(65536, n - out.size()), rem);
    if (chunk.empty()) continue;
    out.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
  }
  if (out.size() > n) {
    leftover.assign(out, n, std::string::npos);
    out.resize(n);
  }
  return out;
}

struct ParsedResponse {
  int status{0};
  std::map<std::string, std::string> headers;
  std::string body;
  bool keep_alive{true};
};

ParsedResponse read_response(TlsSocket& sock, double timeout_s) {
  std::string acc;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
  std::size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    const double rem =
        std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
    if (rem <= 0) throw std::runtime_error("http_iouring: header read timeout");
    auto chunk = sock.read_some(8192, rem);
    if (chunk.empty()) continue;
    acc.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
    header_end = acc.find("\r\n\r\n");
    if (acc.size() > 256 * 1024) throw std::runtime_error("http_iouring: headers too large");
  }

  const std::string header_block = acc.substr(0, header_end);
  std::string leftover = acc.substr(header_end + 4);

  ParsedResponse resp;
  std::istringstream hs(header_block);
  std::string status_line;
  if (!std::getline(hs, status_line)) throw std::runtime_error("http_iouring: empty status line");
  if (!status_line.empty() && status_line.back() == '\r') status_line.pop_back();
  {
    std::istringstream ss(status_line);
    std::string ver;
    ss >> ver >> resp.status;
    if (resp.status <= 0) throw std::runtime_error("http_iouring: bad status line");
  }

  std::string line;
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = lower_ascii(line.substr(0, colon));
    std::string val = line.substr(colon + 1);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
    resp.headers[key] = val;
  }

  resp.keep_alive = !header_is_close(resp.headers);
  if (header_block.size() >= 8 && header_block.compare(0, 8, "HTTP/1.0") == 0) {
    auto it = resp.headers.find("connection");
    if (it == resp.headers.end() ||
        lower_ascii(it->second).find("keep-alive") == std::string::npos) {
      resp.keep_alive = false;
    }
  }

  auto te = resp.headers.find("transfer-encoding");
  if (te != resp.headers.end() && lower_ascii(te->second).find("chunked") != std::string::npos) {
    std::ostringstream body;
    while (true) {
      while (leftover.find("\r\n") == std::string::npos) {
        const double r =
            std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        if (r <= 0) throw std::runtime_error("http_iouring: chunk size timeout");
        auto chunk = sock.read_some(4096, r);
        if (chunk.empty()) continue;
        leftover.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
      }
      const auto nl = leftover.find("\r\n");
      std::string size_line = leftover.substr(0, nl);
      leftover.erase(0, nl + 2);
      const auto sc = size_line.find(';');
      if (sc != std::string::npos) size_line.resize(sc);
      std::size_t chunk_sz = 0;
      try {
        chunk_sz = static_cast<std::size_t>(std::stoul(size_line, nullptr, 16));
      } catch (...) {
        throw std::runtime_error("http_iouring: bad chunk size");
      }
      if (chunk_sz == 0) {
        while (leftover.find("\r\n\r\n") == std::string::npos && leftover != "\r\n") {
          if (leftover.size() >= 2 && leftover.substr(0, 2) == "\r\n") break;
          const double r =
              std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
          if (r <= 0) break;
          auto chunk = sock.read_some(1024, r);
          if (chunk.empty()) break;
          leftover.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
        }
        break;
      }
      const double r =
          std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
      std::string data = read_exact(sock, chunk_sz, std::max(0.01, r), leftover);
      body << data;
      read_exact(sock, 2,
                 std::max(0.01, std::chrono::duration<double>(deadline -
                                                              std::chrono::steady_clock::now())
                                    .count()),
                 leftover);
    }
    resp.body = body.str();
    return resp;
  }

  auto cl = resp.headers.find("content-length");
  if (cl != resp.headers.end()) {
    std::size_t len = 0;
    try {
      len = static_cast<std::size_t>(std::stoull(cl->second));
    } catch (...) {
      throw std::runtime_error("http_iouring: bad Content-Length");
    }
    const double r =
        std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
    resp.body = read_exact(sock, len, std::max(0.01, r), leftover);
    return resp;
  }

  if (resp.status == 204 || resp.status == 304 || (resp.status >= 100 && resp.status < 200)) {
    resp.body.clear();
    return resp;
  }
  resp.keep_alive = false;
  while (true) {
    const double r =
        std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
    if (r <= 0) break;
    auto chunk = sock.read_some(65536, r);
    if (chunk.empty()) break;
    leftover.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
  }
  resp.body = std::move(leftover);
  return resp;
}

std::string backend_raw() {
  std::string raw = getenv_string(env_name("HTTP_BACKEND"), "iouring");
  std::string v;
  v.reserve(raw.size());
  for (unsigned char c : raw) {
    v.push_back(static_cast<char>(std::tolower(c)));
  }
  return v;
}

}  // namespace

HttpResponse http_iouring_request(const std::string& method, const std::string& url,
                                  const std::string& body,
                                  const std::map<std::string, std::string>& headers,
                                  double timeout_s) {
  const ParsedHttpsUrl parsed = parse_https_url(url);
  auto& pool = ConnectionPool::instance();
  const std::string req = build_request(method, parsed, body, headers);

  auto do_request = [&](std::unique_ptr<TlsSocket> s) -> HttpResponse {
    try {
      s->write_all(req);
      auto resp = read_response(*s, timeout_s);
      HttpResponse out{resp.status, std::move(resp.body)};
      pool.release(parsed.host, parsed.port, std::move(s), resp.keep_alive);
      return out;
    } catch (...) {
      if (s) s->close();
      throw;
    }
  };

  bool reused = false;
  try {
    return do_request(pool.acquire(parsed.host, parsed.port, timeout_s, &reused));
  } catch (const std::exception&) {
    if (!reused) throw;
    return do_request(pool.connect_fresh(parsed.host, parsed.port, timeout_s));
  }
}

HttpResponse http_curl_request(const std::string& method, const std::string& url,
                               const std::string& body,
                               const std::map<std::string, std::string>& headers,
                               double timeout_s) {
  const std::string body_tmpl = "/tmp/" + core_config().http_tmp_prefix + "-body-XXXXXX";
  const std::string out_tmpl = "/tmp/" + core_config().http_tmp_prefix + "-out-XXXXXX";
  std::vector<char> body_path(body_tmpl.begin(), body_tmpl.end());
  body_path.push_back('\0');
  std::vector<char> out_path(out_tmpl.begin(), out_tmpl.end());
  out_path.push_back('\0');
  const int body_fd = ::mkstemp(body_path.data());
  const int out_fd = ::mkstemp(out_path.data());
  if (body_fd < 0 || out_fd < 0) {
    if (body_fd >= 0) {
      ::close(body_fd);
      ::unlink(body_path.data());
    }
    if (out_fd >= 0) {
      ::close(out_fd);
      ::unlink(out_path.data());
    }
    throw std::runtime_error("http_curl: mkstemp failed");
  }
  if (!body.empty()) {
    const ssize_t n = ::write(body_fd, body.data(), body.size());
    if (n < 0 || static_cast<std::size_t>(n) != body.size()) {
      ::close(body_fd);
      ::close(out_fd);
      ::unlink(body_path.data());
      ::unlink(out_path.data());
      throw std::runtime_error("http_curl: body write failed");
    }
  }
  ::close(body_fd);
  ::close(out_fd);

  std::ostringstream cmd;
  cmd << "curl -sS -o " << out_path.data() << " -w '%{http_code}' ";
  cmd << "--max-time " << std::max(1, static_cast<int>(timeout_s + 0.5)) << ' ';
  cmd << "-X " << method << ' ';
  for (const auto& [k, v] : headers) {
    // Escape single quotes in header values.
    std::string esc;
    for (char c : v) {
      if (c == '\'')
        esc += "'\\''";
      else
        esc.push_back(c);
    }
    cmd << "-H '" << k << ": " << esc << "' ";
  }
  if (method == "POST" || !body.empty()) {
    cmd << "--data-binary @" << body_path.data() << ' ';
  }
  cmd << '\'' << url << '\'';

  HttpResponse resp;
  FILE* pipe = ::popen(cmd.str().c_str(), "r");
  if (!pipe) {
    ::unlink(body_path.data());
    ::unlink(out_path.data());
    throw std::runtime_error("http_curl: popen failed");
  }
  char code_buf[16]{};
  if (std::fgets(code_buf, sizeof(code_buf), pipe) != nullptr) {
    try {
      resp.status = std::stoi(code_buf);
    } catch (...) {
      resp.status = 0;
    }
  }
  const int rc = ::pclose(pipe);

  std::FILE* in = std::fopen(out_path.data(), "rb");
  if (in) {
    std::fseek(in, 0, SEEK_END);
    const long sz = std::ftell(in);
    std::fseek(in, 0, SEEK_SET);
    if (sz > 0) {
      resp.body.resize(static_cast<std::size_t>(sz));
      if (std::fread(resp.body.data(), 1, resp.body.size(), in) != resp.body.size()) {
        resp.body.clear();
      }
    }
    std::fclose(in);
  }
  ::unlink(body_path.data());
  ::unlink(out_path.data());
  if (rc != 0 && resp.status == 0) {
    throw std::runtime_error("http_curl: curl failed");
  }
  return resp;
}

HttpResponse http_request(const std::string& method, const std::string& url,
                          const std::string& body,
                          const std::map<std::string, std::string>& headers, double timeout_s) {
  const std::string v = backend_raw();
  if (v == "curl") {
    return http_curl_request(method, url, body, headers, timeout_s);
  }
  if (v == "iouring" || v == "io_uring" || v == "uring" || v.empty()) {
    return http_iouring_request(method, url, body, headers, timeout_s);
  }
  throw std::runtime_error("unsupported " + env_name("HTTP_BACKEND") + " (use iouring or curl)");
}

HttpClient::HttpClient(double timeout_s) : timeout_s_(timeout_s) {}

std::string HttpClient::backend_name() {
  const std::string v = backend_raw();
  if (v == "curl") return "curl";
  return "iouring";
}

HttpResponse HttpClient::request(const std::string& method, const std::string& url,
                                 const std::string& body,
                                 const std::map<std::string, std::string>& headers) const {
  return http_request(method, url, body, headers, timeout_s_);
}

HttpResponse HttpClient::get(const std::string& url,
                             const std::map<std::string, std::string>& headers) const {
  return request("GET", url, {}, headers);
}

HttpResponse HttpClient::post(const std::string& url, const std::string& body,
                              const std::map<std::string, std::string>& headers) const {
  return request("POST", url, body, headers);
}

}  // namespace ull
