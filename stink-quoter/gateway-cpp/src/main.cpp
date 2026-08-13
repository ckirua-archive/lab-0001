#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/rpc.hpp"
#include "stink_gateway/server.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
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
        // Simple tee: open file and rely on stderr for now; write a marker.
        std::ofstream ofs(log_file, std::ios::app);
        if (ofs) ofs << "stink-gateway starting\n";
    }

    if (url.empty()) url = default_gateway_url();
    ::setenv("STINK_GATEWAY_URL", url.c_str(), 0);

    char buf[512];
    std::snprintf(buf, sizeof(buf), "starting gateway url=%s metrics=%d", url.c_str(),
                  MetricsRegistry::instance().enabled() ? 1 : 0);
    log_info(buf);

    GatewayServer server(url);
    install_signal_handlers(server);
    try {
        server.bind();
        server.serve_forever();
    } catch (const std::exception& e) {
        std::snprintf(buf, sizeof(buf), "gateway fatal: %s", e.what());
        log_error(buf);
        server.stop();
        return 1;
    }
    return 0;
}
