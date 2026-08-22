#include "stink_gateway/dns_cache.hpp"

#include "stink_gateway/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <netdb.h>
#include <stdexcept>

namespace stink::gateway {

namespace {

std::string cache_key(const std::string& host, int port) {
    return host + ':' + std::to_string(port);
}

int cache_ttl_s() {
    int ttl = getenv_gw_int("DNS_CACHE_TTL_S", 300);
    return std::max(ttl, 1);
}

ResolvedAddrs addrs_from_addrinfo(addrinfo* res) {
    ResolvedAddrs out;
    for (addrinfo* rp = res; rp; rp = rp->ai_next) {
        if (!rp->ai_addr || rp->ai_addrlen <= 0) continue;
        ResolvedAddrs::Entry e{};
        e.family = rp->ai_family;
        e.socktype = rp->ai_socktype;
        e.protocol = rp->ai_protocol;
        e.addrlen = rp->ai_addrlen;
        if (static_cast<std::size_t>(e.addrlen) > sizeof(e.addr)) continue;
        std::memcpy(&e.addr, rp->ai_addr, static_cast<std::size_t>(e.addrlen));
        out.entries.push_back(e);
    }
    return out;
}

}  // namespace

ResolvedAddrs dns_resolve_getaddrinfo(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        throw std::runtime_error("getaddrinfo failed for " + host);
    }
    ResolvedAddrs out = addrs_from_addrinfo(res);
    freeaddrinfo(res);
    if (out.entries.empty()) {
        throw std::runtime_error("getaddrinfo returned no addresses for " + host);
    }
    return out;
}

DnsCache& DnsCache::instance() {
    static DnsCache cache;
    return cache;
}

DnsCache::DnsCache() = default;

ResolvedAddrs DnsCache::resolve_uncached(const std::string& host, int port) {
    if (test_resolver_) {
        return test_resolver_(host, port);
    }
    return dns_resolve_getaddrinfo(host, port);
}

ResolvedAddrs DnsCache::resolve(const std::string& host, int port) {
    const std::string key = cache_key(host, port);
    const auto now = std::chrono::steady_clock::now();

    {
        std::lock_guard lock(mu_);
        auto it = entries_.find(key);
        if (it != entries_.end() && it->second.expires_at > now) {
            hits_.fetch_add(1, std::memory_order_relaxed);
            return it->second.addrs;
        }
    }

    ResolvedAddrs fresh = resolve_uncached(host, port);

    {
        std::lock_guard lock(mu_);
        auto it = entries_.find(key);
        if (it != entries_.end() && it->second.expires_at > now) {
            hits_.fetch_add(1, std::memory_order_relaxed);
            return it->second.addrs;
        }
        entries_[key] = CacheEntry{
            .addrs = fresh,
            .expires_at = now + std::chrono::seconds(cache_ttl_s()),
        };
        misses_.fetch_add(1, std::memory_order_relaxed);
    }
    return fresh;
}

std::size_t DnsCache::entry_count() const {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard lock(mu_);
    std::size_t n = 0;
    for (const auto& [_, entry] : entries_) {
        if (entry.expires_at > now) ++n;
    }
    return n;
}

void DnsCache::clear() {
    std::lock_guard lock(mu_);
    entries_.clear();
}

void DnsCache::set_resolver_for_tests(DnsResolverFn fn) {
    std::lock_guard lock(mu_);
    test_resolver_ = std::move(fn);
    entries_.clear();
}

}  // namespace stink::gateway
