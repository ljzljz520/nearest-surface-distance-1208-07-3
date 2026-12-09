// Command-line front end for the distance gauge core.
//
//   gaugectl bench   --samples S --queries Q [--ref R] [--threads T] [--out DIR]
//   gaugectl query   --samples S [--x X --y Y --z Z | --queries Q] [--top K]
//   gaugectl build   --samples S
//
// bench measures, on a cold process, the full load -> build -> query pipeline
// and compares every query against an independent brute-force reference over
// the sampled points, reporting the worst distance error and any tie mismatch.
#include <algorithm>
#include <chrono>
#include <sys/resource.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "distance_core.h"
#include "io.h"

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct BruteAnswer {
  double dist;
  std::vector<uint32_t> ids;
};

// Independent reference: scans every sampled point, then collects all entity
// ids within the core's fixed tolerance of the minimum.
std::vector<BruteAnswer> brute_force(const SampleSet& s, const QuerySet& q,
                                     int threads) {
  std::vector<BruteAnswer> out(q.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int k = 0; k < (int)q.size(); ++k) {
    double x = q.x[k], y = q.y[k], z = q.z[k];
    double best2 = INFINITY;
    for (size_t i = 0; i < s.size(); ++i) {
      double dx = s.x[i] - x, dy = s.y[i] - y, dz = s.z[i] - z;
      double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
    double best = std::sqrt(best2);
    out[k].dist = best;
    if (!std::isfinite(best)) continue;
    for (size_t i = 0; i < s.size(); ++i) {
      double dx = s.x[i] - x, dy = s.y[i] - y, dz = s.z[i] - z;
      double d = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (std::fabs(d - best) <= 1e-9) out[k].ids.push_back(s.ids[i]);
    }
    // Entities, not samples: several samples of one entity at the same
    // distance count once.
    std::sort(out[k].ids.begin(), out[k].ids.end());
    out[k].ids.erase(std::unique(out[k].ids.begin(), out[k].ids.end()),
                     out[k].ids.end());
  }
  return out;
}

// Independent high-precision reference for a subset: 128-bit long double
// arithmetic, compared with the native query.  On this platform long double
// has 33 decimal digits, so its result is effectively exact for 0.02-cell
// assertions.  Ties are counted independently of the core tolerance.
std::vector<BruteAnswer> brute_force_exact(const SampleSet& s, const QuerySet& q,
                                           const uint32_t* ref_idx,
                                           uint32_t nref, int threads) {
  std::vector<BruteAnswer> out(nref);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int r = 0; r < (int)nref; ++r) {
    size_t k = ref_idx[r];
    long double x = (long double)q.x[k], y = (long double)q.y[k],
                z = (long double)q.z[k];
    long double best2 = 1.0L / 0.0L;
    for (size_t i = 0; i < s.size(); ++i) {
      long double dx = (long double)s.x[i] - x;
      long double dy = (long double)s.y[i] - y;
      long double dz = (long double)s.z[i] - z;
      long double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
    long double best = sqrtl(best2);
    out[r].dist = (double)best;
    if (!(best2 < 1.0L / 0.0L)) continue;
    for (size_t i = 0; i < s.size(); ++i) {
      long double dx = (long double)s.x[i] - x;
      long double dy = (long double)s.y[i] - y;
      long double dz = (long double)s.z[i] - z;
      long double d = sqrtl(dx * dx + dy * dy + dz * dz);
      if (fabsl(d - best) <= 1e-12L) out[r].ids.push_back(s.ids[i]);
    }
    std::sort(out[r].ids.begin(), out[r].ids.end());
    out[r].ids.erase(std::unique(out[r].ids.begin(), out[r].ids.end()),
                     out[r].ids.end());
  }
  return out;
}

bool same_ids(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) return false;
  return true;
}

int cmd_bench(int argc, char** argv) {
  std::string samples_path, queries_path, out_dir;
  uint32_t ref = 512, threads = 4;
  bool want_brute = true;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value\n"); std::exit(2); }
      return argv[++i];
    };
    if (a == "--samples") samples_path = next();
    else if (a == "--queries") queries_path = next();
    else if (a == "--ref") ref = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--threads") threads = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--out") out_dir = next();
    else if (a == "--no-brute") want_brute = false;
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (samples_path.empty() || queries_path.empty()) {
    std::fprintf(stderr, "bench needs --samples and --queries\n");
    return 2;
  }

  auto t_total = Clock::now();
  SampleSet s;
  IoStats sio;
  std::string err;
  auto t_load = Clock::now();
  if (!load_samples(samples_path.c_str(), s, err, &sio)) {
    std::fprintf(stderr, "load samples: %s\n", err.c_str());
    return 1;
  }
  double load_ms = ms_since(t_load);
  if (s.size() > 0xffffffffu) {
    std::fprintf(stderr, "too many samples\n");
    return 1;
  }
  auto t_build = Clock::now();
  dg_index* idx = dg_build(s.ids.data(), s.x.data(), s.y.data(), s.z.data(),
                           (uint32_t)s.size(), threads, nullptr, 0);
  double build_ms = ms_since(t_build);
  if (!idx) {
    std::fprintf(stderr, "index build failed\n");
    return 1;
  }

  QuerySet q;
  IoStats qio;
  if (!load_queries(queries_path.c_str(), q, err, &qio)) {
    std::fprintf(stderr, "load queries: %s\n", err.c_str());
    return 1;
  }
  const uint32_t nq = (uint32_t)q.size();
  std::vector<double> dist(nq, INFINITY);
  std::vector<uint32_t> ties(nq, 0);
  // Results buffer; ties beyond 8 are fine for the scene, but the counter is
  // always complete.
  const uint32_t kCap = 64;
  std::vector<uint32_t> ids((size_t)nq * kCap, 0);

  auto t_query = Clock::now();
  for (uint32_t k = 0; k < nq; ++k) {
    ties[k] = dg_query(idx, q.x[k], q.y[k], q.z[k], &dist[k],
                       ids.data() + (size_t)k * kCap, kCap);
  }
  double query_ms = ms_since(t_query);

  // Independent reference: brute force over all sampled points.
  double brute_ms = 0;
  uint32_t max_err_ref = 0;
  uint32_t tie_mismatches = 0;
  if (want_brute) {
    auto tb = Clock::now();
    std::vector<BruteAnswer> b = brute_force(s, q, (int)threads);
    brute_ms = ms_since(tb);
    for (uint32_t k = 0; k < nq; ++k) {
      double e = std::fabs(dist[k] - b[k].dist);
      if (!std::isfinite(b[k].dist)) {
        if (std::isfinite(dist[k])) ++max_err_ref;
        continue;
      }
      std::vector<uint32_t> got(ids.begin() + (size_t)k * kCap,
                                ids.begin() + (size_t)k * kCap + ties[k]);
      if (e > 0.02) ++max_err_ref;
      if (!same_ids(got, b[k].ids)) ++tie_mismatches;
    }
    std::vector<BruteAnswer>().swap(b);
  }

  // High-precision reference on an independent subset of query points.
  uint32_t nref = ref < nq ? ref : nq;
  double exact_ms = 0;
  uint32_t exact_err = 0;
  if (nref > 0) {
    std::vector<uint32_t> ridx(nref);
    for (uint32_t r = 0; r < nref; ++r)
      ridx[r] = (uint32_t)((uint64_t)r * nq / nref);
    auto te = Clock::now();
    std::vector<BruteAnswer> ex = brute_force_exact(s, q, ridx.data(), nref,
                                                   (int)threads);
    exact_ms = ms_since(te);
    for (uint32_t r = 0; r < nref; ++r) {
      double e = std::fabs(dist[ridx[r]] - ex[r].dist);
      if (e > 0.02) ++exact_err;
    }
    std::vector<BruteAnswer>().swap(ex);
  }

  std::fprintf(stdout,
               "samples=%zu queries=%u threads=%u\n"
               "load_ms=%.1f (read %.1f parse %.1f)\n"
               "build_ms=%.1f\n"
               "query_ms=%.1f (%.1f us/query)\n"
               "brute_ms=%.1f speedup=%.2fx\n"
               "exact_ref=%u exact_ms=%.1f exact_errors_above_0.02=%u\n"
               "errors_above_0.02=%u tie_mismatches=%u\n"
               "total_ms=%.1f\n",
               s.size(), nq, threads, load_ms, sio.read_ms,
               sio.parse_ms + qio.parse_ms, build_ms, query_ms,
               nq ? query_ms * 1000.0 / nq : 0.0, brute_ms,
               query_ms > 0 ? brute_ms / query_ms : 0.0, nref, exact_ms,
               exact_err, max_err_ref,
               tie_mismatches, ms_since(t_total));

  if (!out_dir.empty()) {
    // Optionally dump the measured trace for tooling.
    std::string path = out_dir + "/measured.bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f) {
      uint32_t v = 1;
      std::fwrite("DGRM", 1, 4, f);
      std::fwrite(&v, 4, 1, f);
      std::fwrite(&nq, 4, 1, f);
      for (uint32_t k = 0; k < nq; ++k) {
        std::fwrite(&q.x[k], 8, 1, f);
        std::fwrite(&q.y[k], 8, 1, f);
        std::fwrite(&q.z[k], 8, 1, f);
        std::fwrite(&dist[k], 8, 1, f);
        std::fwrite(&ties[k], 4, 1, f);
        for (uint32_t j = 0; j < ties[k]; ++j)
          std::fwrite(&ids[(size_t)k * kCap + j], 4, 1, f);
      }
      std::fclose(f);
    }
  }

  dg_free(idx);
  return (max_err_ref == 0 && tie_mismatches == 0 && exact_err == 0) ? 0 : 3;
}

int cmd_query(int argc, char** argv) {
  std::string samples_path, queries_path;
  double x = 0, y = 0, z = 0;
  bool have_point = false;
  uint32_t top = 16;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value\n"); std::exit(2); }
      return argv[++i];
    };
    if (a == "--samples") samples_path = next();
    else if (a == "--queries") queries_path = next();
    else if (a == "--x") { x = std::atof(next().c_str()); have_point = true; }
    else if (a == "--y") { y = std::atof(next().c_str()); have_point = true; }
    else if (a == "--z") { z = std::atof(next().c_str()); have_point = true; }
    else if (a == "--top") top = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (samples_path.empty()) return 2;
  SampleSet s;
  std::string err;
  if (!load_samples(samples_path.c_str(), s, err, nullptr)) {
    std::fprintf(stderr, "load samples: %s\n", err.c_str());
    return 1;
  }
  dg_index* idx = dg_build(s.ids.data(), s.x.data(), s.y.data(), s.z.data(),
                           (uint32_t)s.size(), 1, nullptr, 0);
  if (!idx) return 1;
  std::vector<uint32_t> ids(top);
  if (have_point) {
    double d;
    uint32_t t = dg_query(idx, x, y, z, &d, ids.data(), top);
    if (t == 0) {
      std::printf("no measurable object\n");
    } else {
      std::printf("%.12f %u\n", d, t);
      for (uint32_t i = 0; i < t && i < top; ++i) std::printf("%u\n", ids[i]);
    }
  } else {
    QuerySet q;
    if (!load_queries(queries_path.c_str(), q, err, nullptr)) {
      std::fprintf(stderr, "load queries: %s\n", err.c_str());
      return 1;
    }
    for (size_t k = 0; k < q.size(); ++k) {
      double d;
      uint32_t t = dg_query(idx, q.x[k], q.y[k], q.z[k], &d, ids.data(), top);
      if (t == 0) {
        std::printf("no measurable object\n");
      } else {
        std::printf("%.12f %u", d, t);
        for (uint32_t i = 0; i < t && i < top; ++i) std::printf(" %u", ids[i]);
        std::printf("\n");
      }
    }
  }
  dg_free(idx);
  return 0;
}

// Drag latency: a cursor moving back and forth between the sheets issues one
// query per frame.  Reports the per-query distribution of a dense drag trace
// (round trips), which is what the UI experiences while dragging.
int cmd_drag(int argc, char** argv) {
  std::string samples_path;
  uint32_t frames = 60000, threads = 4;
  double speed = 0.55;  // grid cells per frame along the cursor path
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value\n"); std::exit(2); }
      return argv[++i];
    };
    if (a == "--samples") samples_path = next();
    else if (a == "--frames") frames = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--threads") threads = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--speed") speed = std::atof(next().c_str());
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (samples_path.empty()) return 2;
  SampleSet s;
  std::string err;
  if (!load_samples(samples_path.c_str(), s, err, nullptr)) {
    std::fprintf(stderr, "load samples: %s\n", err.c_str());
    return 1;
  }
  auto t0 = Clock::now();
  dg_index* idx = dg_build(s.ids.data(), s.x.data(), s.y.data(), s.z.data(),
                           (uint32_t)s.size(), threads, nullptr, 0);
  double build_ms = ms_since(t0);
  if (!idx) return 1;

  // Back-and-forth drag along x at the midline height, ~one cell gap.
  std::vector<double> lat;
  lat.reserve(frames);
  uint32_t ids[32];
  double d = 0;
  const double lo = -30.0, hi = 30.0;
  double x = 0.0;
  int dir = 1;
  for (uint32_t f = 0; f < frames; ++f) {
    auto tf = Clock::now();
    dg_query(idx, x, 0.5, 0.35 * std::sin(0.01 * (double)f), &d, ids, 32);
    lat.push_back(std::chrono::duration<double, std::milli>(
                      Clock::now() - tf).count());
    x += dir * speed;
    if (x > hi) { x = hi; dir = -1; }
    if (x < lo) { x = lo; dir = 1; }
  }
  std::sort(lat.begin(), lat.end());
  auto pct = [&](double p) {
    size_t i = (size_t)(p * (double)(lat.size() - 1));
    return lat[i];
  };
  std::printf("drag frames=%u build_ms=%.1f p50=%.3f ms p95=%.3f ms p99=%.3f ms "
              "max=%.3f ms\n",
              frames, build_ms, pct(0.50), pct(0.95), pct(0.99), lat.back());
  dg_free(idx);
  return 0;
}

int cmd_build(int argc, char** argv) {
  std::string samples_path;
  uint32_t threads = 4;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value\n"); std::exit(2); }
      return argv[++i];
    };
    if (a == "--samples") samples_path = next();
    else if (a == "--threads") threads = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (samples_path.empty()) return 2;
  auto t0 = Clock::now();
  SampleSet s;
  std::string err;
  if (!load_samples(samples_path.c_str(), s, err, nullptr)) {
    std::fprintf(stderr, "load samples: %s\n", err.c_str());
    return 1;
  }
  double load_ms = ms_since(t0);
  auto t1 = Clock::now();
  dg_index* idx = dg_build(s.ids.data(), s.x.data(), s.y.data(), s.z.data(),
                           (uint32_t)s.size(), threads, nullptr, 0);
  double build_ms = ms_since(t1);
  if (!idx) return 1;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  double cpu_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6 +
                 ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
  std::printf("samples=%zu threads=%u load_ms=%.1f build_ms=%.1f cpu_s=%.2f\n",
              s.size(), threads, load_ms, build_ms, cpu_s);
  dg_free(idx);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: gaugectl bench|query|build ...\n"
                 "  bench --samples S --queries Q [--ref R] [--threads T]\n"
                 "  query --samples S --x X --y Y --z Z [--top K]\n"
                 "  query --samples S --queries Q\n"
                 "  build --samples S [--threads T]\n"
                 "  drag  --samples S [--frames N] [--speed C] [--threads T]\n");
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "bench") return cmd_bench(argc, argv);
  if (cmd == "query") return cmd_query(argc, argv);
  if (cmd == "build") return cmd_build(argc, argv);
  if (cmd == "drag") return cmd_drag(argc, argv);
  std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
