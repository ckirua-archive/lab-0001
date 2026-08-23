cmake_minimum_required(VERSION 3.21)
project(hip3-gateway-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Shared gateway infrastructure (io_uring TLS, WS framing, SHM rings, Unix RPC, HTTP).
# WSS uses ull::MercatWsSession (QUANT_WS_BACKEND=mercat). HTTP /info stays on ull.
# Do not restart a running hype-gateway-cpp unit from this tree.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core ull-core)

add_library(hip3_gateway
  src/handlers.cpp
  src/hl_http.cpp
  src/hl_sign.cpp
  src/hl_ws.cpp
  src/market_cache.cpp
)
set_target_properties(hip3_gateway PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(hip3_gateway
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(hip3_gateway PRIVATE
  -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -O2)

target_link_libraries(hip3_gateway PUBLIC ull)
message(STATUS "hip3-gateway-cpp: WSS backend=mercat (ull::MercatWsSession); HTTP /info stays on ull")

# Python/ctypes SHM binder (libhip3_gateway_shm.so) — ABI unchanged.
add_library(hip3_gateway_shm SHARED src/python_binder.cpp)
target_link_libraries(hip3_gateway_shm PRIVATE hip3_gateway)
set_target_properties(hip3_gateway_shm PROPERTIES
  OUTPUT_NAME hip3_gateway_shm
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_executable(hip3-gateway-cpp src/main.cpp)
target_link_libraries(hip3-gateway-cpp PRIVATE hip3_gateway)
target_compile_options(hip3-gateway-cpp PRIVATE -Wall -Wextra)

enable_testing()

function(hip3_add_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE hip3_gateway)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wno-deprecated-declarations)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Venue tests only — generic io_uring / shm_rings / ws_frame / rpc_codec live in cpp/core.
hip3_add_test(test_handlers_ping tests/test_handlers_ping.cpp)
hip3_add_test(test_hl_sign tests/test_hl_sign.cpp)
hip3_add_test(test_hl_http_dry tests/test_hl_http_dry.cpp)
hip3_add_test(test_hl_md_parse tests/test_hl_md_parse.cpp)
# Offline by default (HL_WS_SMOKE unset → skip/pass)
hip3_add_test(test_hl_ws_smoke tests/test_hl_ws_smoke.cpp)

# Local wake bench helper
add_executable(bench_notify_pub bench/bench_notify_pub.cpp)
target_link_libraries(bench_notify_pub PRIVATE hip3_gateway)
target_compile_options(bench_notify_pub PRIVATE -Wall -Wextra)

install(TARGETS hip3-gateway-cpp RUNTIME DESTINATION bin)
install(TARGETS hip3_gateway_shm LIBRARY DESTINATION lib)

message(STATUS "hip3-gateway-cpp: C++26, links libull, HL_GATEWAY_* / HLGT rings")
