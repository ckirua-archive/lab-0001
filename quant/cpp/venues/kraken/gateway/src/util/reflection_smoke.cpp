// Compile smoke for -freflection (g++-16). Linked only if added to CMake.
#if !defined(__cpp_impl_reflection)
#error "expected -freflection (__cpp_impl_reflection)"
#endif

static_assert(__cpp_impl_reflection >= 202506L);

int stink_reflection_smoke_anchor() { return static_cast<int>(__cpp_impl_reflection); }
