# Standalone Agent W build (does not require full gateway link).
#   cmake -S cmake -B build-ws-md -f is wrong; use:
#   cmake -S . -B build-ws-md -C cmake/Hip3WsMdStandalone.cmake
# Or simply:
#   cmake -S cmake/ws_md_standalone -B build-ws-md && cmake --build build-ws-md

cmake_minimum_required(VERSION 3.28)
project(hip3-ws-md LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(${CMAKE_CURRENT_LIST_DIR}/../Hip3WsMd.cmake)
