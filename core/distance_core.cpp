#include "distance_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Fixed tie tolerance in cell units.  Part of the core contract so results can
// never depend on rendering scale or platform.
constexpr double kTieEps = 1e-9;
constexpr uint32_t kMaxPoints = 80000000u;
constexpr uint64_t kMaxCells = 6000000ull;
// Ring radius after which a query with no candidate yet falls back to a full
// scan.  This keeps semantics exact for arbitrarily far query positions.
constexpr int kMaxRing = 8;

struct PointIn {
  double x, y, z;
  uint32_t id;
};

// Deterministic total order (coordinates then id) so a parallel build yields
// bit-identical indexes and answers on every run.
inline bool point_less(const PointIn& a, const PointIn& b) {
  if (a.x != b.x) return a.x < b.x;
  if (a.y != b.y) return a.y < b.y;
  if (a.z != b.z) return a.z < b.z;
  return a.id < b.id;
}

void sort_points_seq(std::vector<PointIn>& a) {
  std::sort(a.begin(), a.end(), point_less);
}

void sort_points_parallel(std::vector<PointIn>& a, int t) {
  const uint32_t n = (uint32_t)a.size();
  if (t <= 1 || n < 65536u) {
    sort_points_seq(a);
    return;
  }
  const uint32_t chunk = (n + (uint32_t)t - 1) / (uint32_t)t;
  int used = (int)((n + chunk - 1) / chunk);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(used)
#endif
  for (int c = 0; c < used; ++c) {
    uint32_t b = (uint32_t)c * chunk;
    uint32_t e = std::min<uint32_t>(b + chunk, n);
    std::sort(a.begin() + b, a.begin() + e, point_less);
  }
  // Bottom-up parallel merge.  Each level merges adjacent runs from `src`
  // into `dst`, then swaps.  Run boundaries are always multiples of `chunk`
  // (clamped at n), so no extra boundary bookkeeping is needed.
  std::vector<PointIn> buf(n);
  PointIn* src = a.data();
  PointIn* dst = buf.data();
  for (uint32_t width = chunk; width < n; width *= 2) {
    // runs = ceil(n / width); merge pairs of runs.
    const int pairs = (int)(((n + width - 1) / width + 1) / 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(used)
#endif
    for (int r = 0; r < pairs; ++r) {
      uint32_t l = (uint32_t)(2 * r) * width;
      uint32_t m = std::min<uint32_t>(l + width, n);
      uint32_t rr = std::min<uint32_t>(l + 2 * width, n);
      std::merge(src + l, src + m, src + m, src + rr, dst + l, point_less);
    }
    // Widths beyond the last full pair are carried over unchanged.
    uint32_t runs = (n + width - 1) / width;
    if (runs & 1u) {
      uint32_t l = (runs - 1) * width;
      std::copy(src + l, src + n, dst + l);
    }
    std::swap(src, dst);
  }
  if (src != a.data()) std::copy(src, src + n, a.data());
}

int build_thread_count(uint32_t threads, uint32_t n) {
  int t = 1;
#ifdef _OPENMP
  t = omp_get_max_threads();
#else
  (void)threads;
#endif
#ifdef _OPENMP
  if (threads != 0) t = std::min<int>(t, (int)threads);
#endif
  if (n < (uint32_t)t * 8192u) t = 1;
  return t < 1 ? 1 : t;
}

}  // namespace

struct dg_index {
  uint32_t n = 0;
  double bmin[3] = {0, 0, 0};
  double cell = 0.5;
  uint32_t nx = 1, ny = 1, nz = 1;
  uint64_t ncells = 1;
  uint32_t* cell_start = nullptr;  // ncells + 1 offsets into point arrays
  uint32_t* ids = nullptr;
  double* px = nullptr;
  double* py = nullptr;
  double* pz = nullptr;
};

namespace {

bool make_error(char* err, uint32_t cap, const char* msg) {
  if (err && cap) std::snprintf(err, cap, "%s", msg);
  return false;
}

// Builds cell-major CSR arrays from the sorted points.  `t` threads are used
// consistently for both histogramming and scatter, so the result is identical
// to the single-threaded build.
bool build_cells(dg_index* idx, const std::vector<PointIn>& pts, int t) {
  const uint32_t n = idx->n;
  const uint64_t q = idx->ncells;
  const uint32_t nx = idx->nx, ny = idx->ny, nz = idx->nz;
  const double inv = 1.0 / idx->cell;
  const double bx = idx->bmin[0], by = idx->bmin[1], bz = idx->bmin[2];

  int bt = t;
#ifdef _OPENMP
  if ((uint64_t)bt * q > 40000000ull) bt = 1;
#else
  bt = 1;
#endif
  if (bt < 1) bt = 1;

  std::vector<uint32_t> hist((size_t)bt * q, 0u);
  const uint32_t chunk = (n + (uint32_t)bt - 1) / (uint32_t)bt;

  auto cell_index = [&](const PointIn& p) -> uint64_t {
    uint32_t ix = (uint32_t)((p.x - bx) * inv);
    uint32_t iy = (uint32_t)((p.y - by) * inv);
    uint32_t iz = (uint32_t)((p.z - bz) * inv);
    if (ix >= nx) ix = nx - 1;
    if (iy >= ny) iy = ny - 1;
    if (iz >= nz) iz = nz - 1;
    return ((uint64_t)iz * ny + iy) * nx + ix;
  };

#ifdef _OPENMP
#pragma omp parallel num_threads(bt)
#endif
  {
    int tid =
#ifdef _OPENMP
        omp_get_thread_num();
#else
        0;
#endif
    uint32_t b = (uint32_t)tid * chunk;
    uint32_t e = std::min<uint32_t>(b + chunk, n);
    uint32_t* h = hist.data() + (size_t)tid * q;
    for (uint32_t i = b; i < e; ++i) ++h[cell_index(pts[i])];
  }

  uint64_t run = 0;
  std::vector<uint32_t> cursor((size_t)bt * q);
  for (uint64_t j = 0; j < q; ++j) {
    idx->cell_start[j] = (uint32_t)run;
    uint32_t prior = 0;
    for (int tt = 0; tt < bt; ++tt) {
      size_t o = (size_t)tt * q + j;
      cursor[o] = (uint32_t)(run + prior);
      prior += hist[o];
    }
    run += prior;
  }
  idx->cell_start[q] = (uint32_t)run;
  if (run != n) return false;

  idx->ids = (uint32_t*)std::malloc((size_t)n * sizeof(uint32_t));
  idx->px = (double*)std::malloc((size_t)n * sizeof(double));
  idx->py = (double*)std::malloc((size_t)n * sizeof(double));
  idx->pz = (double*)std::malloc((size_t)n * sizeof(double));
  if (!idx->ids || !idx->px || !idx->py || !idx->pz) return false;

  // Each thread scatters its input slice into its own CSR slice; no atomics.
#ifdef _OPENMP
#pragma omp parallel num_threads(bt)
#endif
  {
    int tid =
#ifdef _OPENMP
        omp_get_thread_num();
#else
        0;
#endif
    uint32_t b = (uint32_t)tid * chunk;
    uint32_t e = std::min<uint32_t>(b + chunk, n);
    uint32_t* cur = cursor.data() + (size_t)tid * q;
    for (uint32_t i = b; i < e; ++i) {
      uint32_t k = cur[cell_index(pts[i])]++;
      idx->ids[k] = pts[i].id;
      idx->px[k] = pts[i].x;
      idx->py[k] = pts[i].y;
      idx->pz[k] = pts[i].z;
    }
  }
  return true;
}

// Exact squared distance from q to the axis-aligned cubic cell box.
inline double box_dist2(double qx, double qy, double qz, double bx0,
                        double by0, double bz0, double c) {
  double dx = 0, dy = 0, dz = 0;
  if (qx < bx0) dx = bx0 - qx;
  else if (qx >= bx0 + c) dx = qx - (bx0 + c);
  if (qy < by0) dy = by0 - qy;
  else if (qy >= by0 + c) dy = qy - (by0 + c);
  if (qz < bz0) dz = bz0 - qz;
  else if (qz >= bz0 + c) dz = qz - (bz0 + c);
  return dx * dx + dy * dy + dz * dz;
}

}  // namespace

dg_index* dg_build(const uint32_t* ids, const double* xs, const double* ys,
                   const double* zs, uint32_t n, uint32_t threads, char* err,
                   uint32_t err_cap) {
  if (n > kMaxPoints) {
    make_error(err, err_cap, "too many sample points");
    return nullptr;
  }
  dg_index* idx = new (std::nothrow) dg_index();
  if (!idx) {
    make_error(err, err_cap, "out of memory");
    return nullptr;
  }
  idx->n = n;
  if (n == 0) {
    idx->cell_start = (uint32_t*)std::malloc(sizeof(uint32_t));
    if (!idx->cell_start) {
      delete idx;
      make_error(err, err_cap, "out of memory");
      return nullptr;
    }
    idx->cell_start[0] = 0;
    return idx;
  }

  int t = build_thread_count(threads, n);

  std::vector<PointIn> pts(n);
  double lo[3] = {std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity()};
  double hi[3] = {-std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity()};
  for (uint32_t i = 0; i < n; ++i) {
    double x = xs[i], y = ys[i], z = zs[i];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      delete idx;
      make_error(err, err_cap, "non-finite coordinate");
      return nullptr;
    }
    pts[i].x = x;
    pts[i].y = y;
    pts[i].z = z;
    pts[i].id = ids ? ids[i] : i;
    lo[0] = std::min(lo[0], x);
    lo[1] = std::min(lo[1], y);
    lo[2] = std::min(lo[2], z);
    hi[0] = std::max(hi[0], x);
    hi[1] = std::max(hi[1], y);
    hi[2] = std::max(hi[2], z);
  }

  double span[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
  double vol = span[0] * span[1] * span[2];
  if (!(vol > 0)) vol = std::max(span[0], std::max(span[1], span[2]));
  if (!(vol > 0)) vol = std::max(1e-6, std::fabs(lo[0]) * 0.01);

  // Aim for roughly 8 samples per cell; clamp to avoid pathological grids.
  double cell = std::cbrt(8.0 * vol / (double)n);
  if (!(cell > 0)) cell = 0.5;
  if (cell < 0.1) cell = 0.1;
  uint64_t nx, ny, nz;
  for (;;) {
    nx = (uint64_t)(span[0] / cell) + 1;
    ny = (uint64_t)(span[1] / cell) + 1;
    nz = (uint64_t)(span[2] / cell) + 1;
    if (nx * ny * nz <= kMaxCells || cell > 1e9) break;
    cell *= 1.25;
  }
  idx->bmin[0] = lo[0];
  idx->bmin[1] = lo[1];
  idx->bmin[2] = lo[2];
  idx->cell = cell;
  idx->nx = (uint32_t)nx;
  idx->ny = (uint32_t)ny;
  idx->nz = (uint32_t)nz;
  idx->ncells = nx * ny * nz;
  idx->cell_start = (uint32_t*)std::malloc((idx->ncells + 1) * sizeof(uint32_t));
  if (!idx->cell_start) {
    delete idx;
    make_error(err, err_cap, "out of memory");
    return nullptr;
  }

  sort_points_parallel(pts, t);
  if (!build_cells(idx, pts, t)) {
    delete idx;
    make_error(err, err_cap, "index construction failed");
    return nullptr;
  }
  return idx;
}

void dg_free(dg_index* idx) {
  if (!idx) return;
  std::free(idx->cell_start);
  std::free(idx->ids);
  std::free(idx->px);
  std::free(idx->py);
  std::free(idx->pz);
  delete idx;
}

double dg_tie_eps(const dg_index*) { return kTieEps; }
uint32_t dg_entity_count(const dg_index* idx) { return idx ? idx->n : 0; }
uint64_t dg_cell_count(const dg_index* idx) { return idx ? idx->ncells : 0; }

uint32_t dg_query(const dg_index* idx, double x, double y, double z,
                  double* out_dist, uint32_t* out_ids, uint32_t out_cap) {
  if (out_dist) *out_dist = std::numeric_limits<double>::infinity();
  if (!idx || idx->n == 0) return 0;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return 0;

  const uint32_t n = idx->n;
  const double c = idx->cell;
  const double inv = 1.0 / c;
  const double bminx = idx->bmin[0], bminy = idx->bmin[1], bminz = idx->bmin[2];
  const uint32_t nx = idx->nx, ny = idx->ny, nz = idx->nz;

  double rx = (x - bminx) * inv;
  double ry = (y - bminy) * inv;
  double rz = (z - bminz) * inv;
  auto clamp_cell = [](double v, uint32_t dim) -> int {
    if (v < 0) return 0;
    if (v >= (double)dim) return (int)dim - 1;
    return (int)v;
  };
  int cx = clamp_cell(rx, nx);
  int cy = clamp_cell(ry, ny);
  int cz = clamp_cell(rz, nz);

  std::vector<uint32_t> cand;
  cand.reserve(512);

  double best = std::numeric_limits<double>::infinity();
  double best2 = best;

  // Visits cells by Chebyshev ring around the query cell.  A cell in ring k
  // is at least (k-1)*cell units from the query point, so rings beyond the
  // current best can be skipped exactly.  `gather` selects the second pass,
  // which collects every point that can tie the minimum.
  auto scan = [&](int kmax, bool gather) {
    for (int k = 0; k <= kmax; ++k) {
      if (k >= 1) {
        double lb = (double)(k - 1) * c;
        if (lb > best + kTieEps) break;
      }
      int x0 = std::max(0, cx - k), x1 = std::min((int)nx - 1, cx + k);
      int y0 = std::max(0, cy - k), y1 = std::min((int)ny - 1, cy + k);
      int z0 = std::max(0, cz - k), z1 = std::min((int)nz - 1, cz + k);
      for (int gz = z0; gz <= z1; ++gz) {
        for (int gy = y0; gy <= y1; ++gy) {
          for (int gx = x0; gx <= x1; ++gx) {
            int cmax = std::max(std::abs(gx - cx),
                                std::max(std::abs(gy - cy), std::abs(gz - cz)));
            if (cmax != k) continue;
            double bx0 = bminx + (double)gx * c;
            double by0 = bminy + (double)gy * c;
            double bz0 = bminz + (double)gz * c;
            double bd2 = box_dist2(x, y, z, bx0, by0, bz0, c);
            if (!gather) {
              if (std::isfinite(best) &&
                  bd2 > (best + kTieEps) * (best + kTieEps))
                continue;
            } else {
              if (bd2 > (best + kTieEps) * (best + kTieEps)) continue;
            }
            uint64_t key = ((uint64_t)gz * ny + gy) * nx + gx;
            uint32_t b = idx->cell_start[key];
            uint32_t e = idx->cell_start[key + 1];
            const double* px = idx->px;
            const double* py = idx->py;
            const double* pz = idx->pz;
            for (uint32_t i = b; i < e; ++i) {
              double dx = px[i] - x;
              double dy = py[i] - y;
              double dz = pz[i] - z;
              double d2 = dx * dx + dy * dy + dz * dz;
              if (gather) {
                cand.push_back(i);
              } else if (d2 < best2) {
                best2 = d2;
                best = std::sqrt(d2);
              }
            }
          }
        }
      }
    }
  };

  scan(kMaxRing, false);
  if (!std::isfinite(best)) {
    // No sample near the query: exact scan over the whole field.  This keeps
    // the answer exact for arbitrary cursor positions.
    for (uint32_t i = 0; i < n; ++i) {
      double dx = idx->px[i] - x;
      double dy = idx->py[i] - y;
      double dz = idx->pz[i] - z;
      double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) {
        best2 = d2;
        best = std::sqrt(d2);
      }
    }
    if (!std::isfinite(best)) return 0;
    cand.resize(n);
    for (uint32_t i = 0; i < n; ++i) cand[i] = i;
  } else {
    cand.clear();
    scan(kMaxRing, true);
  }

  std::vector<uint32_t> tie_ids;
  for (uint32_t i : cand) {
    double dx = idx->px[i] - x;
    double dy = idx->py[i] - y;
    double dz = idx->pz[i] - z;
    double d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (std::fabs(d - best) <= kTieEps) {
      uint32_t id = idx->ids[i];
      auto it = std::lower_bound(tie_ids.begin(), tie_ids.end(), id);
      if (it == tie_ids.end() || *it != id) tie_ids.insert(it, id);
    }
  }
  uint32_t ties = (uint32_t)tie_ids.size();
  if (out_ids && out_cap) {
    uint32_t m = std::min(ties, out_cap);
    for (uint32_t i = 0; i < m; ++i) out_ids[i] = tie_ids[i];
  }
  if (out_dist) *out_dist = best;
  return ties;
}

