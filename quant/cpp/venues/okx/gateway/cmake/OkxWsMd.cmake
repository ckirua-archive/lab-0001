# Agent W fragment — OKX public WSS MD (bbo-tbt + trades) + market cache.
#
# From root CMakeLists (Agent S), either:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/OkxWsMd.cmake)
# or list src/okx_ws.cpp + src/market_cache.cpp in okx_gateway and:
#   okx_add_test(test_okx_md_parse tests/test_okx_md_parse.cpp)
#   okx_add_test(test_okx_ws_smoke tests/test_okx_ws_smoke.cpp)
#
# Standalone: cmake -S cmake/ws_md_standalone -B build-ws-md
#
# Env: OKX_INST_IDS, OKX_WS_URL, OKX_MD_BBO_CHANNEL, OKX_MD_BOOK_CHANNEL,
#      OKX_WS_SMOKE=1 (live read-only smoke)

if(TARGET okx_ws_md)
  return()
endif()

find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.2.0 REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

set(_OKX_WS_MD_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

set(_OKX_WS_MD_SRCS
  ${_OKX_WS_MD_ROOT}/src/market_cache.cpp
  ${_OKX_WS_MD_ROOT}/src/okx_ws.cpp
  ${_OKX_WS_MD_ROOT}/src/ws_frame.cpp
  ${_OKX_WS_MD_ROOT}/src/tls_socket.cpp
  ${_OKX_WS_MD_ROOT}/src/io_uring_reactor.cpp
)

add_library(okx_ws_md STATIC ${_OKX_WS_MD_SRCS})
set_target_properties(okx_ws_md PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(okx_ws_md
  PUBLIC
    ${_OKX_WS_MD_ROOT}/include
    ${LIBURING_INCLUDE_DIRS}
)
target_compile_features(okx_ws_md PUBLIC cxx_std_26)
target_compile_options(okx_ws_md PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(okx_ws_md
  PUBLIC
    nlohmann_json::nlohmann_json
  PRIVATE
    OpenSSL::SSL
    OpenSSL::Crypto
    ${LIBURING_LIBRARIES}
    Threads::Threads
)

option(OKX_BUILD_WS_MD_TESTS "Build OKX MD parse + optional WSS smoke tests" ON)
if(OKX_BUILD_WS_MD_TESTS)
  include(CTest)
  if(NOT TARGET test_okx_md_parse)
    add_executable(test_okx_md_parse ${_OKX_WS_MD_ROOT}/tests/test_okx_md_parse.cpp)
    target_link_libraries(test_okx_md_parse PRIVATE okx_ws_md)
    target_compile_options(test_okx_md_parse PRIVATE -Wall -Wextra)
    add_test(NAME test_okx_md_parse COMMAND test_okx_md_parse)
  endif()
  if(NOT TARGET test_okx_ws_smoke)
    add_executable(test_okx_ws_smoke ${_OKX_WS_MD_ROOT}/tests/test_okx_ws_smoke.cpp)
    target_link_libraries(test_okx_ws_smoke PRIVATE okx_ws_md)
    target_compile_options(test_okx_ws_smoke PRIVATE -Wall -Wextra)
    add_test(NAME test_okx_ws_smoke COMMAND test_okx_ws_smoke)
  endif()
endif()

message(STATUS "okx_ws_md ready: public bbo-tbt+trades; OKX_WS_SMOKE=1 for live read-only")
