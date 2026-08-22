#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/md_publisher.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/rpc.hpp"
#include "stink_gateway/server.hpp"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

namespace {

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--url unix:///path.sock|tcp://host:port] [-v] [--log-file PATH]\n",
                 argv0);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace stink::gateway;
    load_dotenv();

    std::string url;
    bool verbose = false;
    std::string log_file;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--url") == 0 && i + 1 < argc) {
            url = argv[++i];
        } else if (std::strcmp(argv[i], "-v") == 0 || std::strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (std::strcmp(argv[i], "--log-file") == 0 && i + 1 < argc) {
            log_file = argv[++i];
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (verbose) log_set_level(LogLevel::Debug);
    if (!log_file.empty()) {
        const std::size_t max_bytes = static_cast<std::size_t>(
            getenv_gw_int("LOG_MAX_BYTES", static_cast<int>(10 * 1024 * 1024)));
        const int max_files = getenv_gw_int("LOG_MAX_FILES", 5);
        log_set_file(log_file, max_bytes, max_files);
    }

    if (url.empty()) url = default_gateway_url();
    ::setenv("KRAKEN_GATEWAY_URL", url.c_str(), 0);
    ::setenv("STINK_GATEWAY_URL", url.c_str(), 0);  // alias for legacy clients

    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "starting gateway url=%s metrics=%d shm=%d log_file=%s", url.c_str(),
                  MetricsRegistry::instance().enabled() ? 1 : 0,
                  getenv_gw_bool("SHM", false) ? 1 : 0,
                  log_file.empty() ? "(stderr only)" : log_file.c_str());
    log_info(buf);

    GatewayServer server(url);
    install_signal_handlers(server);
    std::unique_ptr<MdPublisher> md_pub;
    if (md_via_gateway_enabled()) {
        md_pub = std::make_unique<MdPublisher>();
        md_pub->start();
    }
    try {
        server.bind();
        server.serve_forever();
    } catch (const std::exception& e) {
        std::snprintf(buf, sizeof(buf), "gateway fatal: %s", e.what());
        log_error(buf);
        server.stop();
        log_close_file();
        return 1;
    }
    log_info("gateway exited cleanly");
    md_pub.reset();
    log_close_file();
    return 0;
}
