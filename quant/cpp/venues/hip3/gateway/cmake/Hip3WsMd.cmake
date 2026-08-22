# Agent W fragment — HIP-3 WSS MD (xyz l2Book fast + trades) + market cache.
#
# From root CMakeLists (Agent S), either:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Hip3WsMd.cmake)
# or list src/hl_ws.cpp + src/market_cache.cpp in hip3_gateway and:
#   hip3_add_test(test_hl_md_parse tests/test_hl_md_parse.cpp)
#   hip3_add_test(test_hl_ws_smoke tests/test_hl_ws_smoke.cpp)
#
# Standalone: cmake -S . -B build-ws-md -DHIP3_WS_MD_STANDALONE=ON
#
# Env: HL_DEX=xyz, HL_COINS, HL_L2_FAST=1, HL_WS_SMOKE=1 (live read-only smoke)

if(TARGET hip3_ws_md)
  return()
endif()

find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.2.0 REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

set(_HIP3_WS_MD_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

add_library(hip3_ws_md STATIC
  ${_HIP3_WS_MD_ROOT}/src/market_cache.cpp
  ${_HIP3_WS_MD_ROOT}/src/hl_ws.cpp
  ${_HIP3_WS_MD_ROOT}/src/ws_frame.cpp
  ${_HIP3_WS_MD_ROOT}/src/tls_socket.cpp
  ${_HIP3_WS_MD_ROOT}/src/io_uring_reactor.cpp
)
set_target_properties(hip3_ws_md PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hip3_ws_md
  PUBLIC
    ${_HIP3_WS_MD_ROOT}/include
    ${LIBURING_INCLUDE_DIRS}
)
target_compile_features(hip3_ws_md PUBLIC cxx_std_26)
target_compile_options(hip3_ws_md PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(hip3_ws_md
  PUBLIC
    nlohmann_json::nlohmann_json
  PRIVATE
    OpenSSL::SSL
    OpenSSL::Crypto
    ${LIBURING_LIBRARIES}
    Threads::Threads
)

option(HIP3_BUILD_WS_MD_TESTS "Build HIP-3 MD parse + optional WSS smoke tests" ON)
if(HIP3_BUILD_WS_MD_TESTS)
  include(CTest)
  if(NOT TARGET test_hl_md_parse)
    add_executable(test_hl_md_parse ${_HIP3_WS_MD_ROOT}/tests/test_hl_md_parse.cpp)
    target_link_libraries(test_hl_md_parse PRIVATE hip3_ws_md)
    target_compile_options(test_hl_md_parse PRIVATE -Wall -Wextra)
    add_test(NAME test_hl_md_parse COMMAND test_hl_md_parse)
  endif()
  if(NOT TARGET test_hl_ws_smoke)
    add_executable(test_hl_ws_smoke ${_HIP3_WS_MD_ROOT}/tests/test_hl_ws_smoke.cpp)
    target_link_libraries(test_hl_ws_smoke PRIVATE hip3_ws_md)
    target_compile_options(test_hl_ws_smoke PRIVATE -Wall -Wextra)
    add_test(NAME test_hl_ws_smoke COMMAND test_hl_ws_smoke)
  endif()
endif()

message(STATUS "hip3_ws_md ready: dex=xyz l2Book(fast)+trades; HL_WS_SMOKE=1 for live read-only")
