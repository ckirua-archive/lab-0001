# OBSOLETE — SHM rings live in quant/cpp/core (libull).
# Venue CMakeLists builds libhip3_gateway_shm.so from src/python_binder.cpp
# linking ull + hip3_gateway. Do not include this fragment.

message(FATAL_ERROR
  "cmake/Hip3Shm.cmake is obsolete after ull-core extraction; "
  "use the root CMakeLists.txt hip3_gateway_shm target (links libull).")
