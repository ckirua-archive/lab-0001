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

add_library(ull STATIC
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
endif()
