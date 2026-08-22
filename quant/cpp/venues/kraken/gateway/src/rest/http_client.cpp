#include "stink_gateway/http_client.hpp"

#include "stink_gateway/detail/crypto.hpp"
#include "stink_gateway/env.hpp"
#include "stink_gateway/http_iouring.hpp"

#include <cctype>
#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

bool use_iouring_backend() {
    const std::string raw = getenv_gw("HTTP_BACKEND", "iouring");
    std::string v;
    v.reserve(raw.size());
    for (unsigned char c : raw) {
        v.push_back(static_cast<char>(std::tolower(c)));
    }
    if (v == "curl") {
        throw std::runtime_error(
            "STINK_GATEWAY_HTTP_BACKEND=curl is no longer supported (iouring-only build)");
    }
    return v == "iouring" || v == "io_uring" || v == "uring";
}

}  // namespace

HttpClient::HttpClient(double timeout_s) : timeout_s_(timeout_s) {}

std::string HttpClient::backend_name() {
    if (!use_iouring_backend()) {
        throw std::runtime_error("unsupported STINK_GATEWAY_HTTP_BACKEND (iouring-only build)");
    }
    return "iouring";
}

HttpResponse HttpClient::request(const std::string& method,
                                 const std::string& url,
                                 const std::string& body,
                                 const std::map<std::string, std::string>& headers) const {
    if (!use_iouring_backend()) {
        throw std::runtime_error("unsupported STINK_GATEWAY_HTTP_BACKEND (iouring-only build)");
    }
    return http_iouring_request(method, url, body, headers, timeout_s_);
}

HttpResponse HttpClient::get(const std::string& url,
                             const std::map<std::string, std::string>& headers) const {
    return request("GET", url, {}, headers);
}

HttpResponse HttpClient::post(const std::string& url,
                              const std::string& body,
                              const std::map<std::string, std::string>& headers) const {
    return request("POST", url, body, headers);
}

HttpResponse HttpClient::post_form(const std::string& url,
                                   const std::map<std::string, std::string>& fields,
                                   const std::map<std::string, std::string>& headers) const {
    std::ostringstream oss;
    bool first = true;
    for (const auto& [k, v] : fields) {
        if (!first) oss << '&';
        first = false;
        oss << detail::url_encode(k) << '=' << detail::url_encode(v);
    }
    auto hdrs = headers;
    if (!hdrs.count("Content-Type")) {
        hdrs["Content-Type"] = "application/x-www-form-urlencoded";
    }
    return post(url, oss.str(), hdrs);
}

}  // namespace stink::gateway
