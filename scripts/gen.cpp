// Deterministic synthetic scene generator for the distance gauge benchmark.
//
// Scene: two thin, nearly parallel sampled sheets about one grid cell apart.
// Sheet A carries ids [0, NA), sheet B [NA, N).  Each sheet is a fine lattice
// with a small shared ripple, so the pair stays near-parallel while ties at the
// midline are rare (and separately unit-tested with symmetric fixtures).
// Queries are cursor positions between the sheets, including a smooth drag
// path and a random fill.  The first --ref queries are the reference subset.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "io.h"

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t)
      .count();
}

// xorshift* deterministic RNG, independent of platform libc.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545f4914f6cdd1dull;
  }
  double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double range(double a, double b) { return a + (b - a) * uniform(); }
  double normal() {
    // Box-Muller; only used for small jitter.
    double u1 = uniform(), u2 = uniform();
    if (u1 < 1e-12) u1 = 1e-12;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

double ripple(double x, double z) {
  return 0.020 * std::sin(0.35 * x) + 0.015 * std::cos(0.27 * z);
}
double delta(double x, double z) { return 0.003 * std::sin(0.9 * x + 0.7 * z); }
constexpr double kSheetGap = 1.0;  // one grid cell between the sheets
constexpr double kHalf = 40.0;

struct SceneParams {
  uint32_t points = 2000000;
  uint32_t queries = 100000;
  uint32_t ref = 512;
  uint64_t seed = 20261209ull;
  bool text = false;
};

// Fills the sheet lattice for one sheet.  `base_y` and `phase_shift` globally
// place it.  Returns the number of points actually written.
uint32_t fill_sheet(SampleSet& s, uint32_t n_sheet, double base_y,
                    double shift_x, double shift_z, uint32_t id_base,
                    double ripple_scale) {
  if (n_sheet == 0) return 0;
  const double area = (2.0 * kHalf) * (2.0 * kHalf);
  const double h = std::sqrt(area / (double)n_sheet);
  uint32_t side = (uint32_t)std::lround((2.0 * kHalf) / h);
  if (side < 1) side = 1;
  uint32_t m = 0;
  for (uint32_t j = 0; j < side && m < n_sheet; ++j) {
    for (uint32_t i = 0; i < side && m < n_sheet; ++i, ++m) {
      double x = -kHalf + (i + 0.5 + shift_x) * h;
      double z = -kHalf + (j + 0.5 + shift_z) * h;
      s.ids.push_back(id_base + m);
      s.x.push_back(x);
      s.y.push_back(base_y + ripple_scale * ripple(x, z));
      s.z.push_back(z);
    }
  }
  // Any residual from lattice rounding gets scattered on a smaller lattice.
  while (m < n_sheet) {
    double x = -kHalf + ((double)(m % 1000) + 0.5) * 0.05;
    double z = -kHalf + ((double)(m / 1000) + 0.5) * 0.05;
    s.ids.push_back(id_base + m);
    s.x.push_back(x);
    s.y.push_back(base_y + ripple_scale * ripple(x, z));
    s.z.push_back(z);
    ++m;
  }
  return m;
}

}  // namespace

int main(int argc, char** argv) {
  SceneParams p;
  std::string prefix;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--out") prefix = next();
    else if (a == "--points") p.points = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--queries") p.queries = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--ref") p.ref = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--seed") p.seed = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--text") p.text = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (prefix.empty() || p.points == 0) {
    std::fprintf(stderr, "usage: gen --out PREFIX [--points N] [--queries Q] "
                         "[--ref R] [--seed S] [--text]\n");
    return 2;
  }
  if (p.ref > p.queries) p.ref = p.queries;

  auto t0 = std::chrono::steady_clock::now();
  SampleSet s;
  s.reserve(p.points);
  const uint32_t na = p.points / 2;
  const uint32_t nb = p.points - na;
  const double hA = std::sqrt((2.0 * kHalf) * (2.0 * kHalf) / (double)na);
  const double hB = std::sqrt((2.0 * kHalf) * (2.0 * kHalf) / (double)nb);
  fill_sheet(s, na, 0.0, 0.0, 0.0, 0, 1.0);
  fill_sheet(s, nb, kSheetGap, 0.5, 0.5, na, 1.0);
  // Give B a slight independent ripple so equal-distance ties are not a
  // structural artifact of the midline.
  for (uint32_t i = na; i < p.points; ++i)
    s.y[i] += delta(s.x[i], s.z[i]);
  (void)hA;
  (void)hB;

  std::string spath = prefix + (p.text ? ".samples.txt" : ".samples.bin");
  std::string err;
  if (p.text) {
    FILE* f = std::fopen(spath.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", spath.c_str());
      return 1;
    }
    for (size_t i = 0; i < s.size(); ++i)
      std::fprintf(f, "%u %.17g %.17g %.17g\n", s.ids[i], s.x[i], s.y[i], s.z[i]);
    std::fclose(f);
  } else if (!save_samples_binary(spath.c_str(), s, err)) {
    std::fprintf(stderr, "save failed: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "samples %zu -> %s (%.0f ms)\n", s.size(),
               spath.c_str(), ms_since(t0));

  // Queries.
  QuerySet q;
  q.x.reserve(p.queries);
  q.y.reserve(p.queries);
  q.z.reserve(p.queries);
  Rng rng(p.seed);
  for (uint32_t k = 0; k < p.queries; ++k) {
    double x, z;
    if (k < p.queries * 3 / 5) {
      // Smooth drag around the field, with slight hand jitter.
      double t = rng.range(0.0, 6.283185307179586);
      double r = 24.0 + 6.0 * rng.uniform();
      x = r * std::cos(t) + 0.01 * rng.normal();
      z = r * std::sin(t) + 0.01 * rng.normal();
    } else {
      x = rng.range(-kHalf + 0.5, kHalf - 0.5);
      z = rng.range(-kHalf + 0.5, kHalf - 0.5);
    }
    double ymid = 0.5 * kSheetGap + ripple(x, z) + 0.5 * delta(x, z);
    double y = ymid + rng.range(-0.45, 0.45);
    q.x.push_back(x);
    q.y.push_back(y);
    q.z.push_back(z);
  }

  std::string qpath = prefix + (p.text ? ".queries.txt" : ".queries.bin");
  if (p.text) {
    FILE* f = std::fopen(qpath.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", qpath.c_str());
      return 1;
    }
    for (size_t i = 0; i < q.size(); ++i)
      std::fprintf(f, "%.17g %.17g %.17g\n", q.x[i], q.y[i], q.z[i]);
    std::fclose(f);
  } else if (!save_queries_binary(qpath.c_str(), q, err)) {
    std::fprintf(stderr, "save failed: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "queries %zu -> %s (total %.0f ms)\n", q.size(),
               qpath.c_str(), ms_since(t0));
  return 0;
}
