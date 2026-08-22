# OBSOLETE — SHM rings live in quant/cpp/core (libull).
# Venue CMakeLists builds libokx_gateway_shm.so from src/python_binder.cpp
# linking ull + okx_gateway. Do not include this fragment.

message(FATAL_ERROR
  "cmake/OkxShm.cmake is obsolete after ull-core extraction; "
  "use the root CMakeLists.txt okx_gateway_shm target (links libull).")
