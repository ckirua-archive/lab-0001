#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <sys/socket.h>

namespace stink::gateway {

/** Flattened getaddrinfo result for caching and TCP connect. */
struct ResolvedAddrs {
    struct Entry {
        sockaddr_storage addr{};
        socklen_t addrlen{0};
        int family{0};
        int socktype{0};
        int protocol{0};
    };
    std::vector<Entry> entries;
};

using DnsResolverFn = std::function<ResolvedAddrs(const std::string& host, int port)>;

/** Thread-safe host:port → address cache (default TTL 5 min). */
class DnsCache {
public:
    static DnsCache& instance();

    /** Resolve host:port; uses cache when entry is fresh. Throws on failure. */
    ResolvedAddrs resolve(const std::string& host, int port);

    /** Non-expired entries currently held in the cache. */
    std::size_t entry_count() const;

    std::uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
    std::uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }

    void clear();

    /** Test hook: override resolver (nullptr restores default getaddrinfo). */
    void set_resolver_for_tests(DnsResolverFn fn);

private:
    DnsCache();

    struct CacheEntry {
        ResolvedAddrs addrs;
        std::chrono::steady_clock::time_point expires_at;
    };

    ResolvedAddrs resolve_uncached(const std::string& host, int port);

    mutable std::mutex mu_;
    std::map<std::string, CacheEntry> entries_;
    DnsResolverFn test_resolver_;
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
};

ResolvedAddrs dns_resolve_getaddrinfo(const std::string& host, int port);

}  // namespace stink::gateway
