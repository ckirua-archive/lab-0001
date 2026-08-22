#include "okx_gateway/core.hpp"
#include "okx_gateway/env.hpp"
#include "okx_gateway/handlers.hpp"
#include "okx_gateway/okx_rest.hpp"
#include "okx_gateway/okx_ws.hpp"
#include "okx_gateway/okx_ws_private.hpp"

#include <cstdio>
#include <memory>

int main(int argc, char** argv) {
  using namespace okx::gateway;

  // Venue config (env prefix / ring names / OKXG magic) before any ull use.
  ull::set_core_config(make_core_config());

  // Soft-load ~/.env without overwriting existing process env (systemd EnvironmentFile wins).
  load_dotenv();

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::fprintf(stderr,
                   "okx-gateway-cpp — OKX WSS + Unix JSON-RPC gateway (C++26)\n"
                   "Env:\n"
                   "  OKX_GATEWAY_URL=unix:///tmp/okx-gateway.sock\n"
                   "  OKX_LIVE_ORDERS=0 (default) → dry-run orders; never flip casually\n"
                   "  OKX_GATEWAY_IO_URING=1 (default) → io_uring POLL_ADD waits; =0 → poll\n"
                   "  OKX_GATEWAY_SHM=1 (default) → MD SPSC ring\n"
                   "  OKX_GATEWAY_SHM_NOTIFY=1 (default) → notify SPSC ring\n"
                   "  OKX_API_KEY / OKX_API_SECRET / OKX_API_PASSPHRASE — never logged\n"
                   "  OKX_INST_IDS — CSV e.g. BTC-USDT-SWAP\n"
                   "  OKX_WS_URL / OKX_WS_PRIVATE_URL / OKX_REST_URL\n");
      return 0;
    }
  }

  // Hard safety: Wave-1 default is dry-run.
  if (!getenv_string("OKX_LIVE_ORDERS")) {
    ::setenv("OKX_LIVE_ORDERS", "0", /*overwrite=*/0);
  }

  const auto url = default_gateway_url();
  const bool live = live_orders_enabled();
  std::fprintf(stderr,
               "[okx-gateway-cpp] starting url=%s live_orders=%d io_backend=%s shm=%d notify=%d\n",
               url.c_str(), live ? 1 : 0, tls_io_backend().c_str(),
               shm_enabled_from_env() ? 1 : 0, notify_enabled_from_env() ? 1 : 0);
  if (live) {
    std::fprintf(stderr,
                 "[okx-gateway-cpp] WARNING: OKX_LIVE_ORDERS=1 — real orders will be sent "
                 "to OKX\n");
  }

  start_shared_notify_publisher();
  start_shared_md_publisher();

  auto rest = std::make_shared<OkxRest>();
  auto ws_pub = std::make_shared<OkxWsPublicClient>(okx_ws_config_from_env());
  auto ws_priv = std::make_shared<OkxWsPrivate>(okx_ws_private_config_from_env());

  auto handlers = std::make_shared<GatewayHandlers>();
  handlers->set_rest(rest);
  handlers->set_ws_public(ws_pub);
  handlers->set_ws_private(ws_priv);

  GatewayServer server(url, handlers);
  install_signal_handlers(&server);
  server.bind();
  server.serve_forever();

  stop_shared_md_publisher();
  stop_shared_notify_publisher();
  return 0;
}
