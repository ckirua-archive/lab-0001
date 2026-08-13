cmake_minimum_required(VERSION 3.28)
project(stink-gateway-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Prefer g++-16 when available
if(NOT CMAKE_CXX_COMPILER_ID)
  find_program(GPP16 g++-16)
  if(GPP16)
    set(CMAKE_CXX_COMPILER ${GPP16} CACHE FILEPATH "" FORCE)
  endif()
endif()

find_package(CURL REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.2.0 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

add_library(stink_gateway
  src/util/log.cpp
  src/rpc/rpc.cpp
  src/rpc/server.cpp
  src/rate_limit/token_bucket.cpp
  src/metrics/tsc.cpp
  src/shm/spsc_ring.cpp
  src/rest/http_client.cpp
  src/rest/spot_rest.cpp
  src/rest/futures_rest.cpp
  src/ws/rfc6455.cpp
  src/ws/tls_socket.cpp
  src/ws/futures_private_ws.cpp
  src/ws/spot_private_ws.cpp
  src/handlers/handlers.cpp
)

target_include_directories(stink_gateway
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBURING_INCLUDE_DIRS}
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
    CURL::libcurl
    OpenSSL::SSL
    OpenSSL::Crypto
    ${LIBURING_LIBRARIES}
    pthread
    rt
)

add_executable(stink-gateway src/main.cpp)
target_link_libraries(stink-gateway PRIVATE stink_gateway)
target_compile_options(stink-gateway PRIVATE -freflection -Wall -Wextra)

# --- unit / smoke tests ---
enable_testing()

function(stink_add_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE stink_gateway)
  target_compile_options(${name} PRIVATE -freflection)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

stink_add_test(test_sbe_ping tests/test_sbe_ping.cpp)
stink_add_test(test_rate_limiter tests/test_rate_limiter.cpp)
stink_add_test(test_shm_ring tests/test_shm_ring.cpp)
stink_add_test(test_rpc_codec tests/test_rpc_codec.cpp)
stink_add_test(test_handlers_ping tests/test_handlers_ping.cpp)

add_executable(bench_local_ping bench/bench_local_ping.cpp)
target_link_libraries(bench_local_ping PRIVATE stink_gateway)
target_compile_options(bench_local_ping PRIVATE -freflection)

install(TARGETS stink-gateway RUNTIME DESTINATION bin)
