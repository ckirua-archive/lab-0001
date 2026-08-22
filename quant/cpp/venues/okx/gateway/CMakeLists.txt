cmake_minimum_required(VERSION 3.21)
project(okx-gateway-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Shared gateway infrastructure (io_uring TLS, WS framing, SHM rings, Unix RPC, HTTP).
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core ull-core)

# Venue auth (HMAC) needs OpenSSL directly; libull keeps OpenSSL private.
find_package(OpenSSL REQUIRED)

add_library(okx_gateway
  src/handlers.cpp
  src/market_cache.cpp
  src/okx_auth.cpp
  src/okx_rest.cpp
  src/okx_ws.cpp
  src/okx_ws_private.cpp
  src/okx_ws_public.cpp
)
set_target_properties(okx_gateway PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(okx_gateway
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(okx_gateway PRIVATE
  -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -O2)

target_link_libraries(okx_gateway
  PUBLIC ull
  PRIVATE OpenSSL::SSL OpenSSL::Crypto
)

# Python/ctypes SHM binder (libokx_gateway_shm.so)
add_library(okx_gateway_shm SHARED src/python_binder.cpp)
target_link_libraries(okx_gateway_shm PRIVATE okx_gateway)
set_target_properties(okx_gateway_shm PROPERTIES
  OUTPUT_NAME okx_gateway_shm
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_executable(okx-gateway-cpp src/main.cpp)
target_link_libraries(okx-gateway-cpp PRIVATE okx_gateway)
target_compile_options(okx-gateway-cpp PRIVATE -Wall -Wextra)

enable_testing()

function(okx_add_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE okx_gateway)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wno-deprecated-declarations)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Venue tests only — generic io_uring / shm_rings / ws_frame / rpc_codec moved to cpp/core.
okx_add_test(test_handlers_ping tests/test_handlers_ping.cpp)
okx_add_test(test_okx_auth tests/test_okx_auth.cpp)
okx_add_test(test_okx_md_parse tests/test_okx_md_parse.cpp)
okx_add_test(test_okx_ws_smoke tests/test_okx_ws_smoke.cpp)
okx_add_test(test_okx_rest_dry tests/test_okx_rest_dry.cpp)

# Local wake bench helper
add_executable(bench_notify_pub bench/bench_notify_pub.cpp)
target_link_libraries(bench_notify_pub PRIVATE okx_gateway)
target_compile_options(bench_notify_pub PRIVATE -Wall -Wextra)

install(TARGETS okx-gateway-cpp RUNTIME DESTINATION bin)
install(TARGETS okx_gateway_shm LIBRARY DESTINATION lib)

message(STATUS "okx-gateway-cpp: C++26, links libull, OKX_LIVE_ORDERS=0 default")
