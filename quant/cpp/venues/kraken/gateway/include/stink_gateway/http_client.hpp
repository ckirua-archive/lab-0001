#pragma once

#include <map>
#include <string>
#include <vector>

namespace stink::gateway {

struct HttpResponse {
    int status{0};
    std::string body;
    bool ok() const { return status >= 200 && status < 300; }
};

/**
 * HTTPS client (io_uring + OpenSSL only).
 *
 * STINK_GATEWAY_HTTP_BACKEND must be iouring (default). ``curl`` is rejected at runtime.
 * Per-host keep-alive pool: STINK_GATEWAY_HTTP_POOL_SIZE (default 4).
 */
class HttpClient {
public:
    explicit HttpClient(double timeout_s = 20.0);

    HttpResponse get(const std::string& url,
                     const std::map<std::string, std::string>& headers = {}) const;

    HttpResponse post(const std::string& url,
                      const std::string& body,
                      const std::map<std::string, std::string>& headers = {}) const;

    /** application/x-www-form-urlencoded POST from key/value pairs. */
    HttpResponse post_form(const std::string& url,
                           const std::map<std::string, std::string>& fields,
                           const std::map<std::string, std::string>& headers = {}) const;

    void set_timeout(double timeout_s) { timeout_s_ = timeout_s; }
    double timeout() const { return timeout_s_; }

    /** Active backend label (always "iouring"). */
    static std::string backend_name();

private:
    HttpResponse request(const std::string& method,
                         const std::string& url,
                         const std::string& body,
                         const std::map<std::string, std::string>& headers) const;

    double timeout_s_;
};

}  // namespace stink::gateway
