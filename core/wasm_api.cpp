// WebAssembly entry points around the shared distance core.
// The browser loads a binary sample file, builds the same index the native
// benchmark uses, and runs queries in world coordinates.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define DG_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define DG_EXPORT extern "C"
#endif

#include "distance_core.h"

namespace {

uint32_t* g_ids = nullptr;
double* g_x = nullptr;
double* g_y = nullptr;
double* g_z = nullptr;
uint32_t g_n = 0;

void free_buffers() {
  std::free(g_ids);
  std::free(g_x);
  std::free(g_y);
  std::free(g_z);
  g_ids = nullptr;
  g_x = g_y = g_z = nullptr;
  g_n = 0;
}

bool ensure_buffers(uint32_t n) {
  if (g_n == n && g_ids) return true;
  free_buffers();
  g_ids = (uint32_t*)std::malloc((size_t)n * 4);
  g_x = (double*)std::malloc((size_t)n * 8);
  g_y = (double*)std::malloc((size_t)n * 8);
  g_z = (double*)std::malloc((size_t)n * 8);
  if (!g_ids || !g_x || !g_y || !g_z) {
    free_buffers();
    return false;
  }
  g_n = n;
  return true;
}

const uint8_t* align_up(const uint8_t* p) {
  uintptr_t v = (uintptr_t)p;
  v = (v + 7u) & ~uintptr_t(7u);
  return (const uint8_t*)v;
}

}  // namespace

// Heap helpers so the page can allocate the result id buffer.
DG_EXPORT uint8_t* dg_wasm_alloc(size_t bytes) {
  return (uint8_t*)std::malloc(bytes ? bytes : 1);
}

DG_EXPORT void dg_wasm_free(void* p) { std::free(p); }

// Loads samples from the binary "DGSM" layout produced by the generator:
// 4-byte magic, version, count, then records of id/x/y/z.  Text files are
// converted by the page into the same binary layout before calling this.
DG_EXPORT dg_index* dg_wasm_load(const uint8_t* data, uint32_t len,
                                 uint32_t threads, char* err, uint32_t err_cap) {
  if (!data || len < 12) {
    if (err && err_cap) std::snprintf(err, err_cap, "sample data too short");
    return nullptr;
  }
  if (std::memcmp(data, "DGSM", 4) != 0) {
    if (err && err_cap) std::snprintf(err, err_cap, "unsupported sample format");
    return nullptr;
  }
  uint32_t version, n;
  std::memcpy(&version, data + 4, 4);
  std::memcpy(&n, data + 8, 4);
  if (version != 1) {
    if (err && err_cap) std::snprintf(err, err_cap, "unsupported version");
    return nullptr;
  }
  if ((uint64_t)len < 12 + (uint64_t)n * 28) {
    if (err && err_cap) std::snprintf(err, err_cap, "truncated sample data");
    return nullptr;
  }
  if (!ensure_buffers(n)) {
    if (err && err_cap) std::snprintf(err, err_cap, "out of memory");
    return nullptr;
  }
  const uint8_t* p = align_up(data + 12);
  for (uint32_t i = 0; i < n; ++i) {
    std::memcpy(&g_ids[i], p, 4);
    std::memcpy(&g_x[i], p + 4, 8);
    std::memcpy(&g_y[i], p + 12, 8);
    std::memcpy(&g_z[i], p + 20, 8);
    p += 28;
  }
  return dg_build(g_ids, g_x, g_y, g_z, n, threads, err, err_cap);
}

// Convenience for tests: build directly from arrays copied into the heap.
DG_EXPORT dg_index* dg_wasm_build(const uint32_t* ids, const double* xs,
                                  const double* ys, const double* zs,
                                  uint32_t n, uint32_t threads) {
  return dg_build(ids, xs, ys, zs, n, threads, nullptr, 0);
}

DG_EXPORT uint32_t dg_wasm_query(dg_index* idx, double x, double y, double z,
                                 double* out_dist, uint32_t* out_ids,
                                 uint32_t out_cap) {
  return dg_query(idx, x, y, z, out_dist, out_ids, out_cap);
}

DG_EXPORT uint32_t dg_wasm_count(dg_index* idx) { return dg_entity_count(idx); }

DG_EXPORT double dg_wasm_tie_eps(dg_index* idx) { return dg_tie_eps(idx); }
