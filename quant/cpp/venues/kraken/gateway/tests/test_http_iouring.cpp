#include "stink_gateway/http_client.hpp"

#include <openssl/err.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stink::gateway;

namespace {

// Ephemeral self-signed cert for localhost (CN=localhost), generated for tests.
constexpr const char kCertPem[] = R"(-----BEGIN CERTIFICATE-----
MIIDCTCCAfGgAwIBAgIUIr9GVcJoKC+ue8QpFq4ACjHfpOswDQYJKoZIhvcNAQEL
BQAwFDESMBAGA1UEAwwJbG9jYWxob3N0MB4XDTI2MDgxODIzMjg0OFoXDTM2MDgx
NTIzMjg0OFowFDESMBAGA1UEAwwJbG9jYWxob3N0MIIBIjANBgkqhkiG9w0BAQEF
AAOCAQ8AMIIBCgKCAQEA1d+ybvs8yl3URYgq2xx0Z6SLCRVgO9VpVtl6QdOtlR7y
Cr9PKNauvQUn4lHbCm7lYfBdZj4tOhwD5DMW0OYCL5H5/tClfgrQfE9+uEMypAU1
jodGa9K06FWsgOPQMtsxUPQtzLARdf9k2m32g2+mzbxvX+qmBuiEXhlBZVspbc06
a1n6fl/BkKWRmhynEvE5znVaKffZHGClCAhpIEpzpmRHQrumqEtaVBgRIz80B9HJ
dRh1WnptPmoWcdhD0S8XtC3NGuPtAXg8XUGvZ87vt8lypYI5CDuqI+fpaqz8gIRo
IWuH2yj2Z7aWcG7EZ5d8I8V1vsTvpzXaRh0U+Kq/RwIDAQABo1MwUTAdBgNVHQ4E
FgQUm1SJ+lORrkFKN2UuUCaEulql6rIwHwYDVR0jBBgwFoAUm1SJ+lORrkFKN2Uu
UCaEulql6rIwDwYDVR0TAQH/BAUwAwEB/zANBgkqhkiG9w0BAQsFAAOCAQEAJf5L
kZToEIiWSLVaUORRmM25I6rQwJL8kQaRVglcv91XUkkDiFlIi2djTPbWIT2ctUyu
TGZecPUEsIPq8lLrN4WF63Q1MPJbfnCI6zqcKOcKbkUuageMIsXAHp2e+SPeqrPA
jzym37iDlm7oTcx2nc71Dp38fGxS0LZLHBsBkWb51Q/6OZ1bk7PkIkWs9Xv0WfHr
/Ues1eLiYJJrAfF1L3V1mm3fLmiQoDmhsHNY8LM4e6HG4YLb4TWLwWfQNrIz+hOC
RMv+TDerpavq7dH2/RF9y5BFeKlWkxYK7lqOOFgNURdwPa+nuaPxw2KAP8YZR9iZ
sA/UqfaOuRddYZSZOw==
-----END CERTIFICATE-----
)";

constexpr const char kKeyPem[] = R"(-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQDV37Ju+zzKXdRF
iCrbHHRnpIsJFWA71WlW2XpB062VHvIKv08o1q69BSfiUdsKbuVh8F1mPi06HAPk
MxbQ5gIvkfn+0KV+CtB8T364QzKkBTWOh0Zr0rToVayA49Ay2zFQ9C3MsBF1/2Ta
bfaDb6bNvG9f6qYG6IReGUFlWyltzTprWfp+X8GQpZGaHKcS8TnOdVop99kcYKUI
CGkgSnOmZEdCu6aoS1pUGBEjPzQH0cl1GHVaem0+ahZx2EPRLxe0Lc0a4+0BeDxd
Qa9nzu+3yXKlgjkIO6oj5+lqrPyAhGgha4fbKPZntpZwbsRnl3wjxXW+xO+nNdpG
HRT4qr9HAgMBAAECggEARn7/r7k8Zm/bIjgp+CM+81K3SX00RUSo/imdNMlzM+4J
ViWNECcDXeavKNhWXPAEx+2Uu7jO65KEbdmxMZY/LjLttmJLymoCIpeJa28q6AmX
h61rNuszGknzHGD7JWg+rzJtTkTS3JQcSCtq0BQjZTkxdOpBY5GM3/9vINuVok0j
ETDsYaf80Hr6v93SPo1MFHj2Zw/32Mym5wxEEzMvPYW1sfsEg7dartCdPbGvJ85U
XMOyZjXWCWkNlJGhSGQtv+T/49mPgBusxY3R9OVfeVobagkZ3esGKjbEeMFI1n9o
xSuIobEr6LSOyJ3KaMDZvQbEcLBevve7qUXlUtIREQKBgQDy6dUKKcYRrvFgFDaU
YHGiP+A5LBBMZunsw0e0cQeRwdIS09aLIE0Txvr4Bg4XylHFCV7PzkUnWzVJpk7G
cAEEXaAtxeXu28+FsFHCrdC/YY3VIT7wgAHnhPS3qVbg3tUmqfbZJhXHq7CjbS76
3Ppkz7XIXCDtyBamhGERMirHtQKBgQDhZVyszEng5A2ChlegKsn7yxqU6mTNJOb/
VEl/YuFMTeOtGeql2DNizSnZTlBo8cGS2pmixpUGL9IAFvDgpCq1UDdN1g2qyvaQ
BwsXqklpu7pKcPCjJ5WB/vQocjk+i+Zk5L1mqfYU8tztkjW5xgS1UvcItrNHHIzu
xgGGMkEQiwKBgGGCxGZkBoKqu3JaKt69KGB9S8EnkxNYbKcCbRJeHS/Bola0evc2
bDp4Md7Gb3nVWaXC8TByGQiHcIi0HgNCiuX5v4cgXgDYdCGyed+wbo+k1Y6s3dsl
R55snN/tNlbmnKH8sH7S7wNMRIgWGDnT4x/80Xgwo3dQTudhVKXWgZ3RAoGBAM44
CA+NJXbeEEJAmcFQBNcb32kp/yn2PmaTfl9PX6SJiupgUOCFq5YU8doBHe62ag3r
dS+JkuVDMValpqNRcEXNa5wKYRzHb8kcuJhhU6Oqf2oGZRRRbieu1UKAJ0HDi/r5
kRRyIlTOUzYFVKRwuPQRQTW2utYwF/2KKfDW39K7AoGAAwqlx3qtbljBI9sYdSz4
AOQNsZ23tm60YzT7ZZ2QXbGFKhUz/q/ZFOz0udsK65PjCry1F7rmrTTi2osSRTfV
FPgx+uBdghfys5MgD7hAaofNMTHGc/tDZswE4aVXk44DhtM21sTdU8cS6+1e4hBq
F8XIrb+iWtq0V5Jt3G+UTjo=
-----END PRIVATE KEY-----
)";

class HttpsFixture {
public:
    HttpsFixture() {
        SSL_library_init();
        SSL_load_error_strings();
        OpenSSL_add_all_algorithms();

        ctx_ = SSL_CTX_new(TLS_server_method());
        if (!ctx_) throw std::runtime_error("SSL_CTX_new failed");
        BIO* cb = BIO_new_mem_buf(kCertPem, -1);
        BIO* kb = BIO_new_mem_buf(kKeyPem, -1);
        X509* cert = PEM_read_bio_X509(cb, nullptr, nullptr, nullptr);
        EVP_PKEY* key = PEM_read_bio_PrivateKey(kb, nullptr, nullptr, nullptr);
        BIO_free(cb);
        BIO_free(kb);
        if (!cert || !key) throw std::runtime_error("PEM load failed");
        if (SSL_CTX_use_certificate(ctx_, cert) != 1 ||
            SSL_CTX_use_PrivateKey(ctx_, key) != 1) {
            X509_free(cert);
            EVP_PKEY_free(key);
            throw std::runtime_error("SSL_CTX_use_cert/key failed");
        }
        X509_free(cert);
        EVP_PKEY_free(key);

        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) throw std::runtime_error("socket failed");
        int yes = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("bind failed");
        }
        if (::listen(listen_fd_, 8) != 0) throw std::runtime_error("listen failed");
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("getsockname failed");
        }
        port_ = ntohs(addr.sin_port);
        if (port_ == 0) throw std::runtime_error("ephemeral port is 0");

        running_ = true;
        thread_ = std::thread([this] { serve_loop(); });
    }

    ~HttpsFixture() {
        running_ = false;
        if (active_fd_.load() >= 0) {
            ::shutdown(active_fd_.load(), SHUT_RDWR);
        }
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (thread_.joinable()) thread_.join();
        if (ctx_) SSL_CTX_free(ctx_);
    }

    int port() const { return port_; }
    std::string base_url() const {
        return "https://127.0.0.1:" + std::to_string(port_);
    }

    int hits() const { return hits_.load(); }

private:
    void serve_loop() {
        while (running_) {
            sockaddr_in cli{};
            socklen_t cl = sizeof(cli);
            const int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &cl);
            if (fd < 0) continue;
            if (!running_) {
                ::close(fd);
                break;
            }
            handle_client(fd);
        }
    }

    void handle_client(int fd) {
        active_fd_.store(fd);
        timeval tv{};
        tv.tv_sec = 1;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        SSL* ssl = SSL_new(ctx_);
        if (!ssl) {
            ::close(fd);
            active_fd_.store(-1);
            return;
        }
        SSL_set_fd(ssl, fd);
        if (SSL_accept(ssl) != 1) {
            SSL_free(ssl);
            ::close(fd);
            active_fd_.store(-1);
            return;
        }

        // Keep-alive: handle multiple requests on one connection.
        while (running_) {
            std::string req;
            char buf[4096];
            while (req.find("\r\n\r\n") == std::string::npos) {
                const int n = SSL_read(ssl, buf, sizeof(buf));
                if (n <= 0) {
                    SSL_shutdown(ssl);
                    SSL_free(ssl);
                    ::close(fd);
                    active_fd_.store(-1);
                    return;
                }
                req.append(buf, static_cast<std::size_t>(n));
                if (req.size() > 256 * 1024) {
                    SSL_free(ssl);
                    ::close(fd);
                    active_fd_.store(-1);
                    return;
                }
            }
            const auto header_end = req.find("\r\n\r\n");
            std::string headers = req.substr(0, header_end);
            std::size_t content_length = 0;
            {
                const auto pos = headers.find("Content-Length:");
                if (pos == std::string::npos) {
                    const auto pos2 = headers.find("content-length:");
                    if (pos2 != std::string::npos) {
                        content_length = static_cast<std::size_t>(
                            std::stoul(headers.substr(pos2 + 15)));
                    }
                } else {
                    content_length =
                        static_cast<std::size_t>(std::stoul(headers.substr(pos + 15)));
                }
            }
            std::string body = req.substr(header_end + 4);
            while (body.size() < content_length) {
                const int n = SSL_read(ssl, buf, sizeof(buf));
                if (n <= 0) break;
                body.append(buf, static_cast<std::size_t>(n));
            }
            if (body.size() > content_length) body.resize(content_length);

            hits_.fetch_add(1);
            const bool is_post = headers.compare(0, 4, "POST") == 0;
            const bool is_get = headers.compare(0, 3, "GET") == 0;
            std::string resp_body;
            if (is_get && headers.find("GET /ping") != std::string::npos) {
                resp_body = "{\"ok\":true,\"path\":\"ping\"}";
            } else if (is_post && headers.find("POST /echo") != std::string::npos) {
                resp_body = body;
            } else if (is_post && headers.find("POST /form") != std::string::npos) {
                resp_body = std::string("form:") + body;
            } else {
                resp_body = "{\"error\":\"not found\"}";
            }
            const int status = (resp_body.find("not found") != std::string::npos) ? 404 : 200;
            const std::string resp =
                "HTTP/1.1 " + std::to_string(status) +
                " OK\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " +
                std::to_string(resp_body.size()) +
                "\r\n"
                "Connection: keep-alive\r\n"
                "\r\n" +
                resp_body;
            SSL_write(ssl, resp.data(), static_cast<int>(resp.size()));
        }
        SSL_shutdown(ssl);
        SSL_free(ssl);
        ::close(fd);
        active_fd_.store(-1);
    }

    SSL_CTX* ctx_{nullptr};
    int listen_fd_{-1};
    int port_{0};
    std::atomic<bool> running_{false};
    std::atomic<int> hits_{0};
    std::atomic<int> active_fd_{-1};
    std::thread thread_;
};

#define REQUIRE(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond,        \
                         __FILE__, __LINE__);                                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

void set_backend(const char* v) { ::setenv("STINK_GATEWAY_HTTP_BACKEND", v, 1); }

void test_backend_name_default_iouring() {
    set_backend("iouring");
    REQUIRE(HttpClient::backend_name() == "iouring");
    set_backend("io_uring");
    REQUIRE(HttpClient::backend_name() == "iouring");
}

void test_curl_backend_rejected() {
    set_backend("curl");
    bool threw = false;
    try {
        (void)HttpClient::backend_name();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
    set_backend("iouring");
}

void test_iouring_get_post_form() {
    set_backend("iouring");
    REQUIRE(HttpClient::backend_name() == "iouring");

    HttpsFixture fx;
    HttpClient client(5.0);
    const std::string base = fx.base_url();

    auto get = client.get(base + "/ping");
    REQUIRE(get.status == 200);
    REQUIRE(get.body.find("\"ok\":true") != std::string::npos);

    auto post = client.post(base + "/echo", "{\"a\":1}", {{"Content-Type", "application/json"}});
    REQUIRE(post.status == 200);
    REQUIRE(post.body == "{\"a\":1}");

    auto form = client.post_form(base + "/form", {{"nonce", "123"}, {"foo", "bar baz"}});
    REQUIRE(form.status == 200);
    REQUIRE(form.body.find("form:") == 0);
    REQUIRE(form.body.find("nonce=123") != std::string::npos);
    REQUIRE(form.body.find("foo=bar%20baz") != std::string::npos ||
            form.body.find("foo=bar+baz") != std::string::npos);

    // Keep-alive: second GET should reuse (server still sees hits)
    const int before = fx.hits();
    auto get2 = client.get(base + "/ping");
    REQUIRE(get2.status == 200);
    REQUIRE(fx.hits() >= before + 1);
}

}  // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_backend_name_default_iouring();
    test_iouring_get_post_form();
    test_curl_backend_rejected();
    std::puts("test_http_iouring OK");
    return 0;
}
