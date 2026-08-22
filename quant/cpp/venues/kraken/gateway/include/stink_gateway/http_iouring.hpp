#pragma once

#include "stink_gateway/http_client.hpp"

#include <map>
#include <string>

namespace stink::gateway {

/** HTTPS GET/POST over TlsSocket + io_uring readiness with per-host keep-alive. */
HttpResponse http_iouring_request(const std::string& method,
                                  const std::string& url,
                                  const std::string& body,
                                  const std::map<std::string, std::string>& headers,
                                  double timeout_s);

/** Non-expired DNS cache entries (Phase 5c-B). */
std::size_t http_iouring_dns_cache_entries();

}  // namespace stink::gateway
