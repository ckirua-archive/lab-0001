#include "stink_gateway/handlers.hpp"
#include "stink_gateway/rpc.hpp"
#include "stink_gateway/server.hpp"

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

using nlohmann::json;
using stink::gateway::encode_request;
using stink::gateway::GatewayHandlers;
using stink::gateway::GatewayServer;

std::string make_sock_path() {
    return "/tmp/stink-gw-rpc-iouring-" + std::to_string(::getpid()) + ".sock";
}

int connect_unix(const std::string& path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        ::close(fd);
        return -1;
    }
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    timeval tv{.tv_sec = 3, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

int connect_unix_retry(const std::string& path) {
    for (int i = 0; i < 50; ++i) {
        const int fd = connect_unix(path);
        if (fd >= 0) return fd;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
}

json rpc_roundtrip(int fd, const std::string& req_line) {
    const ssize_t sent = ::send(fd, req_line.data(), req_line.size(), MSG_NOSIGNAL);
    assert(sent == static_cast<ssize_t>(req_line.size()));
    std::string resp;
    resp.reserve(4096);
    char buf[512];
    while (resp.find('\n') == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    assert(!resp.empty());
    return json::parse(resp);
}

void start_server(GatewayServer& server, std::thread& th) {
    th = std::thread([&] {
        try {
            server.bind();
            server.serve_forever();
        } catch (const std::exception& e) {
            std::cerr << "server error: " << e.what() << "\n";
        } catch (...) {
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
}

void test_ping() {
    ::setenv("STINK_GATEWAY_RPC_IOURING", "1", 1);
    ::setenv("STINK_GATEWAY_RPC_MAX_CLIENTS", "4", 1);
    ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
    ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
    ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);

    const std::string sock = make_sock_path();
    GatewayServer server("unix://" + sock, std::make_unique<GatewayHandlers>(false, 90));
    std::thread th;
    start_server(server, th);

    const int fd = connect_unix_retry(sock);
    assert(fd >= 0);

    const auto req = encode_request("ping", json::object(), 1);
    const auto resp = rpc_roundtrip(fd, req);
    assert(resp.value("jsonrpc", "") == "2.0");
    assert(resp.value("id", -1) == 1);
    assert(resp.at("result").value("ok", false) == true);
    assert(resp.at("result").contains("ts"));

    ::close(fd);
    server.stop();
    th.join();
    ::unlink(sock.c_str());
}

void test_concurrent_clients() {
    ::setenv("STINK_GATEWAY_RPC_IOURING", "1", 1);
    ::setenv("STINK_GATEWAY_RPC_MAX_CLIENTS", "4", 1);
    ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
    ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
    ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);

    const std::string sock = make_sock_path();
    GatewayServer server("unix://" + sock, std::make_unique<GatewayHandlers>(false, 90));
    std::thread th;
    start_server(server, th);

    std::vector<int> fds;
    fds.reserve(4);
    for (int i = 0; i < 4; ++i) {
        const int fd = connect_unix_retry(sock);
        assert(fd >= 0);
        fds.push_back(fd);
    }

    for (int i = 0; i < 4; ++i) {
        const auto req = encode_request("ping", json::object(), i + 10);
        const auto resp = rpc_roundtrip(fds[static_cast<size_t>(i)], req);
        assert(resp.value("id", -1) == i + 10);
        assert(resp.at("result").value("ok", false) == true);
    }

    for (int fd : fds) ::close(fd);
    server.stop();
    th.join();
    ::unlink(sock.c_str());
}

void test_client_cap_rejects() {
    ::setenv("STINK_GATEWAY_RPC_IOURING", "1", 1);
    ::setenv("STINK_GATEWAY_RPC_MAX_CLIENTS", "2", 1);
    ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
    ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
    ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);

    const std::string sock = make_sock_path();
    GatewayServer server("unix://" + sock, std::make_unique<GatewayHandlers>(false, 90));
    std::thread th;
    start_server(server, th);

    const int fd1 = connect_unix_retry(sock);
    const int fd2 = connect_unix_retry(sock);
    assert(fd1 >= 0);
    assert(fd2 >= 0);

    const int fd3 = connect_unix_retry(sock);
    assert(fd3 >= 0);
    char probe = 0;
    const ssize_t n = ::recv(fd3, &probe, 1, 0);
    assert(n == 0);

    ::close(fd1);
    ::close(fd2);
    ::close(fd3);
    server.stop();
    th.join();
    ::unlink(sock.c_str());
}

void test_legacy_thread_fallback() {
    ::setenv("STINK_GATEWAY_RPC_IOURING", "0", 1);
    ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
    ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
    ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);

    const std::string sock = make_sock_path();
    GatewayServer server("unix://" + sock, std::make_unique<GatewayHandlers>(false, 90));
    std::thread th;
    start_server(server, th);

    const int fd = connect_unix_retry(sock);
    assert(fd >= 0);
    const auto req = encode_request("ping", json::object(), 99);
    const auto resp = rpc_roundtrip(fd, req);
    assert(resp.at("result").value("ok", false) == true);

    ::close(fd);
    server.stop();
    th.join();
    ::unlink(sock.c_str());
}

}  // namespace

int main() {
    test_ping();
    test_concurrent_clients();
    test_client_cap_rejects();
    test_legacy_thread_fallback();
    std::cout << "test_rpc_server_iouring ok\n";
    return 0;
}
