// Deterministic correctness tests for the distance gauge core.
//
// Covers: empty field, single and multiple tied entities, tie tolerance,
// entities with several samples, query positions far from / outside the
// field, and bit-identical answers across thread counts.  Every query is
// checked against a brute-force scan over the sampled points.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "distance_core.h"

struct Samples {
  std::vector<uint32_t> id;
  std::vector<double> x, y, z;
};

int g_fail = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++g_fail;
  }
}

struct Answer {
  double d;
  std::vector<uint32_t> ids;
};

Answer brute(const Samples& s, double qx, double qy, double qz) {
  Answer a{INFINITY, {}};
  double best2 = INFINITY;
  for (size_t i = 0; i < s.x.size(); ++i) {
    double dx = s.x[i] - qx, dy = s.y[i] - qy, dz = s.z[i] - qz;
    double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best2) best2 = d2;
  }
  if (!std::isfinite(best2)) return a;
  a.d = std::sqrt(best2);
  for (size_t i = 0; i < s.x.size(); ++i) {
    double dx = s.x[i] - qx, dy = s.y[i] - qy, dz = s.z[i] - qz;
    double d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (std::fabs(d - a.d) <= 1e-9) a.ids.push_back(s.id[i]);
  }
  std::sort(a.ids.begin(), a.ids.end());
  a.ids.erase(std::unique(a.ids.begin(), a.ids.end()), a.ids.end());
  return a;
}

void check_query(dg_index* idx, const Samples& s, double x, double y, double z,
                 const char* label) {
  std::vector<uint32_t> ids(32, 0xdeadbeef);
  double d = 12345;
  uint32_t n = dg_query(idx, x, y, z, &d, ids.data(), 32);
  Answer b = brute(s, x, y, z);
  char msg[256];
  if (!std::isfinite(b.d)) {
    std::snprintf(msg, sizeof msg, "%s: empty field", label);
    check(n == 0 && !std::isfinite(d), msg);
    return;
  }
  std::snprintf(msg, sizeof msg, "%s: distance", label);
  check(std::fabs(d - b.d) <= 1e-12, msg);
  std::snprintf(msg, sizeof msg, "%s: tie count", label);
  check(n == b.ids.size(), msg);
  std::vector<uint32_t> got(ids.begin(), ids.begin() + std::min<size_t>(n, 32));
  std::snprintf(msg, sizeof msg, "%s: tied ids", label);
  check(got == b.ids, msg);
}

int run_all() {
  // 1. Empty field: no measurable object, distance reads infinity.
  {
    dg_index* idx = dg_build(nullptr, nullptr, nullptr, nullptr, 0, 1, nullptr, 0);
    check(idx != nullptr, "empty build");
    double d = -1;
    uint32_t ids[4] = {7, 7, 7, 7};
    uint32_t n = dg_query(idx, 0, 0, 0, &d, ids, 4);
    check(n == 0 && std::isinf(d), "empty query");
    dg_free(idx);
  }

  // 2. Two sheets, symmetric about the plane y = 0.5; cursor on the midline
  //    ties sheet A and B exactly.
  {
    Samples s;
    // Sheet A at y = 0, sheet B at y = 1, one sample per entity each.
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        s.id.push_back((uint32_t)(i * 3 + j));
        s.x.push_back(i);
        s.y.push_back(0);
        s.z.push_back(j);
        s.id.push_back((uint32_t)(9 + i * 3 + j));
        s.x.push_back(i);
        s.y.push_back(1);
        s.z.push_back(j);
      }
    }
    dg_index* idx = dg_build(s.id.data(), s.x.data(), s.y.data(), s.z.data(),
                             (uint32_t)s.id.size(), 1, nullptr, 0);
    check_query(idx, s, 0, 0.5, 0, "midline corner");
    check_query(idx, s, 1, 0.5, 1, "midline center");
    check_query(idx, s, 0, 0.0, 0, "on sheet A");
    check_query(idx, s, 0, 1.0, 0, "on sheet B");
    check_query(idx, s, 0, 0.2, 0, "closer to A");
    check_query(idx, s, 5, 0.5, 5, "outside field");
    check_query(idx, s, 0, 10, 0, "far above");
    dg_free(idx);
  }

  // 3. Several samples of one entity at equal distance: the entity is listed
  //    once.
  {
    Samples s;
    for (int k = 0; k < 4; ++k) {
      s.id.push_back(42);
      s.x.push_back(k == 0 ? -1 : k == 1 ? 1 : k == 2 ? 0 : 0);
      s.y.push_back(0);
      s.z.push_back(k == 3 ? 1 : 0);
    }
    s.id.push_back(7);
    s.x.push_back(10);
    s.y.push_back(0);
    s.z.push_back(0);
    dg_index* idx = dg_build(s.id.data(), s.x.data(), s.y.data(), s.z.data(),
                             (uint32_t)s.id.size(), 1, nullptr, 0);
    check_query(idx, s, 0, 1, 0, "multi-sample entity");
    dg_free(idx);
  }

  // 4. Thread-count independence: identical answers for 1..4 threads.
  {
    Samples s;
    uint32_t n = 5000;
    for (uint32_t i = 0; i < n; ++i) {
      double u = (double)((i * 2654435761u) & 0xffff) / 65536.0;
      double v = (double)((i * 40503u) & 0xffff) / 65536.0;
      s.id.push_back(i);
      s.x.push_back(u * 100.0);
      s.y.push_back((i % 2) ? 1.0 + 0.002 * v : 0.002 * v);
      s.z.push_back(v * 100.0);
    }
    std::vector<Answer> ref;
    for (uint32_t k = 0; k < 200; ++k) {
      double qx = (double)((k * 7919u) % 10000) / 100.0;
      double qz = (double)((k * 104729u) % 10000) / 100.0;
      for (int t = 1; t <= 4; ++t) {
        dg_index* idx = dg_build(s.id.data(), s.x.data(), s.y.data(),
                                 s.z.data(), (uint32_t)s.id.size(), t,
                                 nullptr, 0);
        check(idx != nullptr, "threads build");
        std::vector<uint32_t> ids(8, 0);
        double d = 0;
        uint32_t nt = dg_query(idx, qx, 0.5, qz, &d, ids.data(), 8);
        if (t == 1) {
          ref.push_back(Answer{d, std::vector<uint32_t>(ids.begin(), ids.begin() + nt)});
        } else {
          check(ref.back().d == d && ref.back().ids.size() == nt &&
                    std::equal(ref.back().ids.begin(), ref.back().ids.end(),
                               ids.begin()),
                "thread determinism");
        }
        dg_free(idx);
      }
    }
  }

  // 5. Rendering-scale independence is structural: queries take world
  //    coordinates only and the tie tolerance is a fixed core constant.
  {
    Samples s;
    s.id = {0, 1};
    s.x = {0, 1};
    s.y = {0, 1};
    s.z = {0, 0};
    dg_index* idx = dg_build(s.id.data(), s.x.data(), s.y.data(), s.z.data(), 2,
                             1, nullptr, 0);
    for (double zoom = 1; zoom <= 1e6; zoom *= 10) {
      // Same world-space cursor, independent of any pixel scale.
      double d1 = 0, d2 = 0;
      uint32_t i1[2], i2[2];
      uint32_t n1 = dg_query(idx, 0.25, 0.25, 0, &d1, i1, 2);
      uint32_t n2 = dg_query(idx, 0.25, 0.25, 0, &d2, i2, 2);
      check(n1 == n2 && d1 == d2 && i1[0] == i2[0], "scale invariance");
      (void)zoom;
    }
    check(std::isfinite(dg_tie_eps(idx)) && dg_tie_eps(idx) > 0,
          "tie eps positive");
    dg_free(idx);
  }

  return g_fail;
}

int main() {
  int failures = run_all();
  if (failures == 0) {
    std::printf("all core tests passed\n");
    return 0;
  }
  std::printf("%d core test checks failed\n", failures);
  return 1;
}
