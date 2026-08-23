cmake_minimum_required(VERSION 3.21)
project(ull-core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.2.0 REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

# Venue WSS: mercat epoll WsClient (bakeoff winner) vs leftover ull TlsSocket path.
# HTTP stay on ull keep-alive / io_uring POLL_ADD — do not point HttpClient at mercat.
set(QUANT_WS_BACKEND "mercat" CACHE STRING "WS client backend: mercat|ull")
set_property(CACHE QUANT_WS_BACKEND PROPERTY STRINGS mercat ull)
set(MERCAT_ROOT "" CACHE PATH "Path to mercat repo root (contains cpp/CMakeLists.txt)")

set(_ull_mercat_ws OFF)
if(QUANT_WS_BACKEND STREQUAL "mercat")
  set(_ull_mercat_ws ON)
  if(NOT MERCAT_ROOT)
    get_filename_component(_ull_mercat_default
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../../mercat" ABSOLUTE)
    set(MERCAT_ROOT "${_ull_mercat_default}" CACHE PATH
      "Path to mercat repo root (contains cpp/CMakeLists.txt)" FORCE)
  endif()
  if(NOT EXISTS "${MERCAT_ROOT}/cpp/CMakeLists.txt")
    message(FATAL_ERROR
      "QUANT_WS_BACKEND=mercat but mercat was not found at '${MERCAT_ROOT}'. "
      "Pass -DMERCAT_ROOT=/path/to/mercat or -DQUANT_WS_BACKEND=ull.")
  endif()
  set(MERCAT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(MERCAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  if(NOT TARGET mercat::adapters)
    add_subdirectory("${MERCAT_ROOT}/cpp" "${CMAKE_BINARY_DIR}/mercat")
  endif()
elseif(NOT QUANT_WS_BACKEND STREQUAL "ull")
  message(FATAL_ERROR "QUANT_WS_BACKEND must be mercat or ull (got '${QUANT_WS_BACKEND}')")
endif()

set(_ull_sources
  src/http_iouring.cpp
  src/io_uring_reactor.cpp
  src/md_shm_ring.cpp
  src/notify_ring.cpp
  src/rpc.cpp
  src/server.cpp
  src/shm_binder.cpp
  src/spsc_ring.cpp
  src/tls_socket.cpp
  src/ws_frame.cpp
)
if(_ull_mercat_ws)
  list(APPEND _ull_sources src/mercat_ws.cpp)
endif()

add_library(ull STATIC ${_ull_sources})
set_target_properties(ull PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(ull
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBURING_INCLUDE_DIRS}
)

target_compile_options(ull PRIVATE -Wall -Wextra -Wno-unused-parameter -O2)

target_link_libraries(ull
  PUBLIC
    nlohmann_json::nlohmann_json
  PRIVATE
    OpenSSL::SSL
    OpenSSL::Crypto
    ${LIBURING_LIBRARIES}
    Threads::Threads
    rt
)

if(_ull_mercat_ws)
  target_link_libraries(ull PUBLIC mercat::adapters)
  target_compile_definitions(ull PUBLIC ULL_HAS_MERCAT_WS=1)
  message(STATUS "libull WS backend: mercat (MERCAT_ROOT=${MERCAT_ROOT})")
else()
  message(STATUS "libull WS backend: ull TlsSocket (QUANT_WS_BACKEND=ull)")
endif()

option(ULL_BUILD_TESTS "Build libull unit tests" ${PROJECT_IS_TOP_LEVEL})

if(ULL_BUILD_TESTS)
  enable_testing()

  function(ull_add_test name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE ull)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  ull_add_test(test_io_uring_reactor tests/test_io_uring_reactor.cpp)
  ull_add_test(test_shm_rings tests/test_shm_rings.cpp)
  ull_add_test(test_ws_frame tests/test_ws_frame.cpp)
  ull_add_test(test_rpc_codec tests/test_rpc_codec.cpp)
  if(_ull_mercat_ws)
    ull_add_test(test_mercat_ws tests/test_mercat_ws.cpp)
  endif()
endif()
