// Shared nearest-surface distance core used by the CLI benchmark, the
// reference tools and the browser UI (compiled to WebAssembly).
//
// Semantics: surfaces are represented by sampled points.  The distance gauge
// reports the Euclidean distance, in grid-cell units, from a query position to
// the closest surface sample, plus the ids of every surface sample tied for
// that distance.
#ifndef DISTANCE_CORE_H
#define DISTANCE_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dg_index dg_index;

// Builds an immutable query index.  `ids` may be NULL, in which case entity
// i gets id i.  Coordinates are copied.  `threads` controls optional build
// parallelism (0 or 1 = single threaded).  On error returns NULL and, if
// `err` is non-NULL, writes a message into `err`.
dg_index* dg_build(const uint32_t* ids, const double* xs, const double* ys,
                   const double* zs, uint32_t n, uint32_t threads,
                   char* err, uint32_t err_cap);

void dg_free(dg_index* idx);

// Distance (in cell units) within which two candidates count as tied.
// Fixed by the core so results never depend on render scale.
double dg_tie_eps(const dg_index* idx);

// Nearest-surface query.  Returns the number of tied entities (0 for an
// empty field).  Writes the minimum distance to *out_dist (INFINITY when
// empty) and up to `out_cap` tied entity ids, ascending, to `out_ids`.
// The returned count is complete even when out_cap is smaller.
uint32_t dg_query(const dg_index* idx, double x, double y, double z,
                  double* out_dist, uint32_t* out_ids, uint32_t out_cap);

uint32_t dg_entity_count(const dg_index* idx);
uint64_t dg_cell_count(const dg_index* idx);

#ifdef __cplusplus
}
#endif

#endif
