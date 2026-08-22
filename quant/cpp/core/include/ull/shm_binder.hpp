#pragma once

/**
 * C ABI surface for the Python ctypes binder (notify + MD ring consumers).
 *
 * Core implements the logic in ull::binder; each venue instantiates the
 * extern "C" symbols with its own prefix via ULL_DEFINE_SHM_BINDER, keeping
 * the venue .so ABI (e.g. deribit_shm_notify_open) unchanged. The venue
 * binder TU must install its ull::CoreConfig (env prefix, ring names, magic)
 * before the entry points run — typically via a namespace-scope initializer.
 */

#include "ull/md_shm_ring.hpp"
#include "ull/notify_ring.hpp"

namespace ull::binder {

const char* last_error();

int notify_open(const char* name);
void notify_close();
int notify_attached();
int notify_wait(int timeout_ms);
int notify_poll_json(char* buf, unsigned buf_len, unsigned max_n);

int md_open(const char* name);
void md_close();
int md_attached();
int md_wait(int timeout_ms);
int md_poll_json(char* buf, unsigned buf_len, unsigned max_n);

}  // namespace ull::binder

/** Expands to the venue extern "C" ABI: <SYM_PREFIX>_notify_open(...) etc. */
#define ULL_DEFINE_SHM_BINDER(SYM_PREFIX)                                            \
  extern "C" {                                                                       \
  const char* SYM_PREFIX##_last_error() { return ::ull::binder::last_error(); }      \
  int SYM_PREFIX##_notify_open(const char* name) {                                   \
    return ::ull::binder::notify_open(name);                                         \
  }                                                                                  \
  void SYM_PREFIX##_notify_close() { ::ull::binder::notify_close(); }                \
  int SYM_PREFIX##_notify_attached() { return ::ull::binder::notify_attached(); }    \
  int SYM_PREFIX##_notify_wait(int timeout_ms) {                                     \
    return ::ull::binder::notify_wait(timeout_ms);                                   \
  }                                                                                  \
  int SYM_PREFIX##_notify_poll_json(char* buf, unsigned buf_len, unsigned max_n) {   \
    return ::ull::binder::notify_poll_json(buf, buf_len, max_n);                     \
  }                                                                                  \
  int SYM_PREFIX##_md_open(const char* name) { return ::ull::binder::md_open(name); } \
  void SYM_PREFIX##_md_close() { ::ull::binder::md_close(); }                        \
  int SYM_PREFIX##_md_attached() { return ::ull::binder::md_attached(); }            \
  int SYM_PREFIX##_md_wait(int timeout_ms) {                                         \
    return ::ull::binder::md_wait(timeout_ms);                                       \
  }                                                                                  \
  int SYM_PREFIX##_md_poll_json(char* buf, unsigned buf_len, unsigned max_n) {       \
    return ::ull::binder::md_poll_json(buf, buf_len, max_n);                         \
  }                                                                                  \
  }
