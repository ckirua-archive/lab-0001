# Agent H (w1-http-oe) — HTTP /info + /exchange + dry place/cancel.
#
# Sources (already listed in root CMakeLists when Agent S scaffold is present):
#   include/hip3_gateway/http_client.hpp
#   include/hip3_gateway/http_iouring.hpp
#   include/hip3_gateway/hl_http.hpp
#   include/hip3_gateway/handlers.hpp  (place/cancel/info/health wallet)
#   src/http_iouring.cpp
#   src/hl_http.cpp
#   src/handlers.cpp
#   tests/test_hl_http_dry.cpp
#
# Env:
#   HL_LIVE_ORDERS=0          dry-run (default) — never POST /exchange
#   HL_GATEWAY_HTTP_BACKEND   iouring (default) | curl
#   HL_INFO_URL / HL_EXCHANGE_URL
#   HL_AGENT_KEY              required for signed dry payloads / live submit
