cmake_minimum_required(VERSION 3.28)
project(kraken-gateway-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Prefer g++-16 when available
if(NOT CMAKE_CXX_COMPILER_ID)
  find_program(GPP16 g++-16)
  if(GPP16)
    set(CMAKE_CXX_COMPILER ${GPP16} CACHE FILEPATH "" FORCE)
  endif()
endif()

find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.2.0 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

# Venue WSS: mercat epoll WsClient (bakeoff winner). HTTP stays on local
# http_iouring — compile only the adapter TU, do not pull the rest of libull.
set(QUANT_WS_BACKEND "mercat" CACHE STRING "WS client backend: mercat|ull")
set_property(CACHE QUANT_WS_BACKEND PROPERTY STRINGS mercat ull)
set(MERCAT_ROOT "" CACHE PATH "Path to mercat repo root (contains cpp/CMakeLists.txt)")
set(_kraken_mercat_ws OFF)
if(QUANT_WS_BACKEND STREQUAL "mercat")
  set(_kraken_mercat_ws ON)
  if(NOT MERCAT_ROOT)
    get_filename_component(_kraken_mercat_default
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../mercat" ABSOLUTE)
    set(MERCAT_ROOT "${_kraken_mercat_default}" CACHE PATH
      "Path to mercat repo root (contains cpp/CMakeLists.txt)" FORCE)
  endif()
  if(NOT EXISTS "${MERCAT_ROOT}/cpp/CMakeLists.txt")
    message(FATAL_ERROR
      "QUANT_WS_BACKEND=mercat but mercat was not found at '${MERCAT_ROOT}'. "
      "Pass -DMERCAT_ROOT=/path/to/mercat or -DQUANT_WS_BACKEND=ull.")
  endif()
  set(MERCAT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(MERCAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  if(NOT TARGET mercat::adapters)
    add_subdirectory("${MERCAT_ROOT}/cpp" "${CMAKE_BINARY_DIR}/mercat")
  endif()
elseif(NOT QUANT_WS_BACKEND STREQUAL "ull")
  message(FATAL_ERROR "QUANT_WS_BACKEND must be mercat or ull (got '${QUANT_WS_BACKEND}')")
endif()

add_library(stink_gateway
  src/util/log.cpp
  src/rpc/rpc.cpp
  src/rpc/server.cpp
  src/rate_limit/token_bucket.cpp
  src/metrics/tsc.cpp
  src/shm/spsc_ring.cpp
  src/shm/shm_rpc.cpp
  src/shm/notify_ring.cpp
  src/rest/dns_cache.cpp
  src/rest/http_client.cpp
  src/rest/http_iouring.cpp
  src/rest/spot_rest.cpp
  src/rest/futures_rest.cpp
  src/ws/rfc6455.cpp
  src/ws/tls_socket.cpp
  src/ws/io_uring_reactor.cpp
  src/ws/ws_multiplexer.cpp
  src/ws/futures_private_ws.cpp
  src/ws/spot_private_ws.cpp
  src/ws/spot_ws_trading.cpp
  src/md/md_publisher.cpp
  src/md/md_shm_ring.cpp
  src/md/md_shm_ring.cpp
  src/handlers/handlers.cpp
)
set_target_properties(stink_gateway PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(stink_gateway
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBURING_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../core/include
)

target_compile_options(stink_gateway PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  -freflection
  -O2
)

target_link_libraries(stink_gateway
  PUBLIC
    nlohmann_json::nlohmann_json
  PRIVATE
    OpenSSL::SSL
    OpenSSL::Crypto
    ${LIBURING_LIBRARIES}
    pthread
    rt
)

if(_kraken_mercat_ws)
  add_library(ull_mercat_ws STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../core/src/mercat_ws.cpp)
  set_target_properties(ull_mercat_ws PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ull_mercat_ws PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../core/include)
  target_link_libraries(ull_mercat_ws PUBLIC mercat::adapters)
  target_compile_definitions(ull_mercat_ws PUBLIC ULL_HAS_MERCAT_WS=1)
  target_compile_options(ull_mercat_ws PRIVATE -Wall -Wextra -O2)
  target_link_libraries(stink_gateway PUBLIC ull_mercat_ws)
  target_compile_definitions(stink_gateway PUBLIC ULL_HAS_MERCAT_WS=1)
  message(STATUS "kraken-gateway-cpp: WSS backend=mercat (MERCAT_ROOT=${MERCAT_ROOT}); HTTP stays on ull")
else()
  message(STATUS "kraken-gateway-cpp: WSS backend=ull TlsSocket (QUANT_WS_BACKEND=ull)")
endif()

add_executable(kraken-gateway-cpp src/main.cpp)
target_link_libraries(kraken-gateway-cpp PRIVATE stink_gateway)
target_compile_options(kraken-gateway-cpp PRIVATE -freflection -Wall -Wextra)

if(_kraken_mercat_ws)
  add_executable(prove_mercat_ws tools/prove_mercat_ws.cpp)
  target_link_libraries(prove_mercat_ws PRIVATE stink_gateway)
  target_compile_options(prove_mercat_ws PRIVATE -Wall -Wextra)
endif()

# --- unit / smoke tests ---
enable_testing()

function(stink_add_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE stink_gateway)
  target_compile_options(${name} PRIVATE -freflection)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

stink_add_test(test_sbe_ping tests/test_sbe_ping.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sbe_hot.cpp")
  stink_add_test(test_sbe_hot tests/test_sbe_hot.cpp)
endif()
stink_add_test(test_rate_limiter tests/test_rate_limiter.cpp)
stink_add_test(test_shm_ring tests/test_shm_ring.cpp)
stink_add_test(test_shm_notify tests/test_shm_notify.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_shm_rpc.cpp")
  stink_add_test(test_shm_rpc tests/test_shm_rpc.cpp)
endif()
stink_add_test(test_rpc_codec tests/test_rpc_codec.cpp)
stink_add_test(test_handlers_ping tests/test_handlers_ping.cpp)
stink_add_test(test_spot_ws_trading tests/test_spot_ws_trading.cpp)
stink_add_test(test_futures_null_json tests/test_futures_null_json.cpp)
stink_add_test(test_io_uring_reactor tests/test_io_uring_reactor.cpp)
stink_add_test(test_ws_multiplexer tests/test_ws_multiplexer.cpp)
stink_add_test(test_http_iouring tests/test_http_iouring.cpp)
stink_add_test(test_rpc_server_iouring tests/test_rpc_server_iouring.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dns_cache.cpp")
  stink_add_test(test_dns_cache tests/test_dns_cache.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_md_publisher.cpp")
  stink_add_test(test_md_publisher tests/test_md_publisher.cpp)
endif()

add_executable(test_golden_rpc tests/test_golden_rpc.cpp)
target_link_libraries(test_golden_rpc PRIVATE stink_gateway)
target_compile_options(test_golden_rpc PRIVATE -freflection)
target_compile_definitions(test_golden_rpc PRIVATE
  STINK_GOLDEN_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/golden")
add_test(NAME test_golden_rpc COMMAND test_golden_rpc)
set_tests_properties(test_golden_rpc PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(bench_local_ping bench/bench_local_ping.cpp)
target_link_libraries(bench_local_ping PRIVATE stink_gateway)
target_compile_options(bench_local_ping PRIVATE -freflection)

# Thin ctypes-compatible shared library for Python strategy clients (Phase 2).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/shm/python_binder.cpp")
  add_library(kraken_gateway_shm SHARED src/shm/python_binder.cpp)
  target_link_libraries(kraken_gateway_shm PRIVATE stink_gateway)
  target_compile_options(kraken_gateway_shm PRIVATE -freflection -Wall -Wextra)
  set_target_properties(kraken_gateway_shm PROPERTIES
    OUTPUT_NAME "kraken_gateway_shm"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  install(TARGETS kraken_gateway_shm LIBRARY DESTINATION lib)
endif()

install(TARGETS kraken-gateway-cpp RUNTIME DESTINATION bin)
