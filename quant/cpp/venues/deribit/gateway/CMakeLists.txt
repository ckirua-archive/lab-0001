cmake_minimum_required(VERSION 3.21)
project(deribit-gateway-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Shared gateway infrastructure (io_uring TLS, WS framing, SHM rings, Unix RPC).
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core ull-core)

add_library(deribit_gateway
  src/market_cache.cpp
  src/deribit_ws.cpp
  src/handlers.cpp
  src/rate_limiter.cpp
  src/metrics/tsc.cpp
  src/hot_control.cpp
  src/hot_requote.cpp
)
set_target_properties(deribit_gateway PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(deribit_gateway
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(deribit_gateway PRIVATE -Wall -Wextra -Wno-unused-parameter -O2)

target_link_libraries(deribit_gateway PUBLIC ull)

add_library(deribit_gateway_shm SHARED src/python_binder.cpp)
target_link_libraries(deribit_gateway_shm PRIVATE deribit_gateway)
set_target_properties(deribit_gateway_shm PROPERTIES
  OUTPUT_NAME deribit_gateway_shm
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_executable(deribit-gateway-cpp src/main.cpp)
target_link_libraries(deribit-gateway-cpp PRIVATE deribit_gateway)
target_compile_options(deribit-gateway-cpp PRIVATE -Wall -Wextra)

enable_testing()

function(deribit_add_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE deribit_gateway)
  target_compile_options(${name} PRIVATE -Wall -Wextra)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Venue tests only — generic io_uring / shm_rings / ws_frame / rpc_codec moved to cpp/core.
deribit_add_test(test_json_auth tests/test_json_auth.cpp)
deribit_add_test(test_market_parse tests/test_market_parse.cpp)
deribit_add_test(test_rate_limiter tests/test_rate_limiter.cpp)
deribit_add_test(test_hot_control tests/test_hot_control.cpp)

install(TARGETS deribit-gateway-cpp RUNTIME DESTINATION bin)
install(TARGETS deribit_gateway_shm LIBRARY DESTINATION lib)
