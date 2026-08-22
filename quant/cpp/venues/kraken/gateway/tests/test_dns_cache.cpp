#include "stink_gateway/dns_cache.hpp"

#include <cassert>
#include <iostream>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

namespace {

void test_hit_miss() {
    auto& cache = stink::gateway::DnsCache::instance();
    cache.clear();
    cache.set_resolver_for_tests([](const std::string& host, int port) {
        stink::gateway::ResolvedAddrs out;
        stink::gateway::ResolvedAddrs::Entry e{};
        e.family = AF_INET;
        e.socktype = SOCK_STREAM;
        e.protocol = IPPROTO_TCP;
        sockaddr_in* sin = reinterpret_cast<sockaddr_in*>(&e.addr);
        sin->sin_family = AF_INET;
        sin->sin_port = htons(static_cast<uint16_t>(port));
        sin->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        e.addrlen = sizeof(sockaddr_in);
        out.entries.push_back(e);
        (void)host;
        return out;
    });

    const auto a = cache.resolve("localhost", 443);
    assert(!a.entries.empty());
    assert(cache.hits() == 0);
    assert(cache.misses() == 1);
    assert(cache.entry_count() == 1);

    const auto b = cache.resolve("localhost", 443);
    assert(b.entries.size() == a.entries.size());
    assert(cache.hits() == 1);
    assert(cache.misses() == 1);

    cache.clear();
    cache.set_resolver_for_tests(nullptr);
}

}  // namespace

int main() {
    test_hit_miss();
    std::cout << "test_dns_cache ok\n";
    return 0;
}
