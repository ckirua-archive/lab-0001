# Agent A — okx_auth (HMAC-SHA256 + passphrase). Include from root CMakeLists.
# Peer agents: link okx_gateway (or okx_auth OBJECT) and OpenSSL::Crypto + nlohmann_json.

if(NOT TARGET okx_auth)
  add_library(okx_auth OBJECT
    ${CMAKE_CURRENT_LIST_DIR}/../src/okx_auth.cpp
  )
  target_include_directories(okx_auth PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/../include
  )
  target_compile_features(okx_auth PUBLIC cxx_std_26)
  target_link_libraries(okx_auth PUBLIC
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
  )
  target_compile_options(okx_auth PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(NOT TARGET test_okx_auth)
  add_executable(test_okx_auth
    ${CMAKE_CURRENT_LIST_DIR}/../tests/test_okx_auth.cpp
    $<TARGET_OBJECTS:okx_auth>
  )
  target_include_directories(test_okx_auth PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../include
  )
  target_link_libraries(test_okx_auth PRIVATE
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
  )
  target_compile_options(test_okx_auth PRIVATE -Wall -Wextra)
  add_test(NAME test_okx_auth COMMAND test_okx_auth)
endif()
