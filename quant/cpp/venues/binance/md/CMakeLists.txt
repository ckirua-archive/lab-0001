cmake_minimum_required(VERSION 3.21)
project(binance-md-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core ull-core)

add_library(binance_md
  src/force_order_parse.cpp
  src/force_order_jsonl.cpp
  src/force_order_shm.cpp
  src/ws_force_order.cpp
)
set_target_properties(binance_md PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(binance_md PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(binance_md PRIVATE -Wall -Wextra -Wno-unused-parameter -O2)
target_link_libraries(binance_md PUBLIC ull)

add_library(binance_md_shm SHARED src/python_binder.cpp)
target_link_libraries(binance_md_shm PRIVATE binance_md)
set_target_properties(binance_md_shm PROPERTIES
  OUTPUT_NAME binance_md_shm
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_executable(binance-md-cpp src/main.cpp)
target_link_libraries(binance-md-cpp PRIVATE binance_md)
target_compile_options(binance-md-cpp PRIVATE -Wall -Wextra)

add_executable(binance-md-dump tools/dump_force_orders.cpp)
target_link_libraries(binance-md-dump PRIVATE binance_md)

enable_testing()
add_executable(test_force_order_parse tests/test_force_order_parse.cpp)
target_link_libraries(test_force_order_parse PRIVATE binance_md)
add_test(NAME test_force_order_parse COMMAND test_force_order_parse)
add_executable(test_force_order_shm_roundtrip tests/test_force_order_shm_roundtrip.cpp)
target_link_libraries(test_force_order_shm_roundtrip PRIVATE binance_md)
add_test(NAME test_force_order_shm_roundtrip COMMAND test_force_order_shm_roundtrip)

install(TARGETS binance-md-cpp binance-md-dump RUNTIME DESTINATION bin)
install(TARGETS binance_md_shm LIBRARY DESTINATION lib)

message(STATUS "binance-md-cpp: UM !forceOrder@arr → SHM + JSONL (MD-only)")
