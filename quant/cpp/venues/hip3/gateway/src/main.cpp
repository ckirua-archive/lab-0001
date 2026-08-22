#include "hip3_gateway/core.hpp"
#include "hip3_gateway/env.hpp"
#include "hip3_gateway/handlers.hpp"
#include "hip3_gateway/hl_http.hpp"
#include "hip3_gateway/hl_ws.hpp"

#include <cstdio>
#include <memory>

int main(int argc, char** argv) {
  using namespace hip3::gateway;

  // Venue config (env prefix / ring names / HLGT magic) before any ull use.
  ull::set_core_config(make_core_config());

  // Soft-load ~/.env without overwriting existing process env (systemd EnvironmentFile wins).
  load_dotenv();

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::fprintf(stderr,
                   "hip3-gateway-cpp — Hyperliquid WSS + Unix JSON-RPC gateway\n"
                   "Env:\n"
                   "  HL_GATEWAY_URL=unix:///tmp/hip3-gateway.sock\n"
                   "  HL_LIVE_ORDERS=0 (default) → dry-run orders; never flip casually\n"
                   "  HL_GATEWAY_IO_URING=1 (default) → io_uring POLL_ADD waits; =0 → poll\n"
                   "  HL_GATEWAY_SHM=1 (default) → MD SPSC ring\n"
                   "  HL_GATEWAY_SHM_NOTIFY=1 (default) → notify SPSC ring\n"
                   "  HL_GATEWAY_MD_RING_NAME / HL_GATEWAY_SHM_NOTIFY_NAME — override rings\n"
                   "  HL_AGENT_KEY — L1 signing key (never logged)\n"
                   "  HL_DEX=xyz (HIP-3) | native|main|hl|- (native books, e.g. HYPE)\n"
                   "  HL_COINS=HYPE  HL_WS_URL=wss://api.hyperliquid.xyz/ws\n"
                   "  HL_GATEWAY_HTTP_BACKEND=iouring|curl (default iouring)\n"
                   "  HL_INFO_URL / HL_EXCHANGE_URL — Hyperliquid REST endpoints\n"
                   "Native HYPE unit: hype-gateway-cpp.service (HL_DEX=native, not xyz).\n");
      return 0;
    }
  }

  // Hard safety: Wave-2 soak / ops default is dry-run.
  if (!getenv_string("HL_LIVE_ORDERS")) {
    ::setenv("HL_LIVE_ORDERS", "0", /*overwrite=*/0);
  }

  const auto url = default_gateway_url();
  const bool live = live_orders_enabled();
  std::fprintf(stderr,
               "[hip3-gateway-cpp] starting url=%s live_orders=%d io_backend=%s "
               "http_backend=%s shm=%d notify=%d\n",
               url.c_str(), live ? 1 : 0, tls_io_backend().c_str(),
               HttpClient::backend_name().c_str(), shm_enabled_from_env() ? 1 : 0,
               notify_enabled_from_env() ? 1 : 0);
  if (live) {
    std::fprintf(stderr,
                 "[hip3-gateway-cpp] WARNING: HL_LIVE_ORDERS=1 — real orders will be sent "
                 "to Hyperliquid\n");
  }

  start_shared_notify_publisher();
  start_shared_md_publisher();

  auto http = std::make_shared<HlHttp>();
  auto ws = std::make_shared<HlWsClient>(hl_ws_config_from_env());
  auto handlers = std::make_shared<GatewayHandlers>(http);
  handlers->set_ws(ws);

  GatewayServer server(url, handlers);
  install_signal_handlers(&server);
  server.bind();
  server.serve_forever();

  stop_shared_md_publisher();
  stop_shared_notify_publisher();
  return 0;
}
