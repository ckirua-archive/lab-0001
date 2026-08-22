# Standalone Agent W build (does not require full gateway link).
#   cmake -S cmake/ws_md_standalone -B build-ws-md && cmake --build build-ws-md

cmake_minimum_required(VERSION 3.28)
project(okx-ws-md LANGUAGES CXX)

# Prefer g++-16 when available (C++26)
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  find_program(GPP16 g++-16)
  if(GPP16)
    set(CMAKE_CXX_COMPILER ${GPP16} CACHE FILEPATH "" FORCE)
  endif()
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(${CMAKE_CURRENT_LIST_DIR}/../OkxWsMd.cmake)
