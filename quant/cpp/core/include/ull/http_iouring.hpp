#pragma once

#include <map>
#include <string>

namespace ull {

struct HttpResponse {
  int status{0};
  std::string body;
  bool ok() const { return status >= 200 && status < 300; }
};

/** HTTPS GET/POST over TlsSocket + io_uring readiness with per-host keep-alive. */
HttpResponse http_iouring_request(const std::string& method, const std::string& url,
                                  const std::string& body,
                                  const std::map<std::string, std::string>& headers,
                                  double timeout_s);

/** curl(1) CLI fallback (no libcurl link). */
HttpResponse http_curl_request(const std::string& method, const std::string& url,
                               const std::string& body,
                               const std::map<std::string, std::string>& headers,
                               double timeout_s);

/** Dispatch by <prefix>_HTTP_BACKEND (iouring default, curl fallback). */
HttpResponse http_request(const std::string& method, const std::string& url,
                          const std::string& body,
                          const std::map<std::string, std::string>& headers, double timeout_s);

/**
 * HTTPS POST/GET with keep-alive io_uring TLS pool, or curl CLI fallback.
 * Backend: <prefix>_HTTP_BACKEND = iouring (default) | curl
 */
class HttpClient {
 public:
  explicit HttpClient(double timeout_s = 20.0);

  HttpResponse get(const std::string& url,
                   const std::map<std::string, std::string>& headers = {}) const;

  HttpResponse post(const std::string& url, const std::string& body,
                    const std::map<std::string, std::string>& headers = {}) const;

  void set_timeout(double timeout_s) { timeout_s_ = timeout_s; }
  double timeout() const { return timeout_s_; }

  /** Active backend label: "iouring" or "curl". */
  static std::string backend_name();

 private:
  HttpResponse request(const std::string& method, const std::string& url, const std::string& body,
                       const std::map<std::string, std::string>& headers) const;

  double timeout_s_;
};

/** Alias used by health / Agent S stubs. */
using HttpIouringClient = HttpClient;

}  // namespace ull
