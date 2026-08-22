# Agent A fragment — include from root CMakeLists after find_package(OpenSSL).
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Hip3HlSign.cmake)
#
# Provides target: hip3_hl_sign
# Optional test:  hip3_test_hl_sign (when HIP3_BUILD_HL_SIGN_TESTS=ON or BUILD_TESTING)

if(TARGET hip3_hl_sign)
  return()
endif()

if(NOT TARGET OpenSSL::Crypto)
  find_package(OpenSSL REQUIRED)
endif()

add_library(hip3_hl_sign STATIC
  ${CMAKE_CURRENT_LIST_DIR}/../src/hl_sign.cpp
)
set_target_properties(hip3_hl_sign PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hip3_hl_sign
  PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/../include
)
target_compile_features(hip3_hl_sign PUBLIC cxx_std_26)
target_compile_options(hip3_hl_sign PRIVATE
  -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(hip3_hl_sign PUBLIC OpenSSL::Crypto)

option(HIP3_BUILD_HL_SIGN_TESTS "Build offline hl_sign parity tests" ON)
if(HIP3_BUILD_HL_SIGN_TESTS)
  include(CTest)
  add_executable(hip3_test_hl_sign ${CMAKE_CURRENT_LIST_DIR}/../tests/test_hl_sign.cpp)
  target_link_libraries(hip3_test_hl_sign PRIVATE hip3_hl_sign)
  target_compile_options(hip3_test_hl_sign PRIVATE -Wall -Wextra)
  add_test(NAME hip3_test_hl_sign COMMAND hip3_test_hl_sign)
endif()
