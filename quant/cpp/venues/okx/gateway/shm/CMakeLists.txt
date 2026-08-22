# OBSOLETE standalone Agent-M SHM build.
# Rings + binder core are in quant/cpp/core (libull); use ../CMakeLists.txt.

cmake_minimum_required(VERSION 3.20)
message(FATAL_ERROR
  "okx/gateway/shm standalone build removed after ull-core extraction. "
  "Build ../ (Release) for libokx_gateway_shm.so.")
