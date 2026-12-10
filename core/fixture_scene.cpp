#include "fixture_scene.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// Nearest point on a solid box to (x,y,z).  Inside -> nearest face.
inline double box_nearest(const SceneBox& b, double x, double y, double z,
                          double& nx, double& ny, double& nz) {
  double cx = std::min(std::max(x, b.lo[0]), b.hi[0]);
  double cy = std::min(std::max(y, b.lo[1]), b.hi[1]);
  double cz = std::min(std::max(z, b.lo[2]), b.hi[2]);
  if (x >= b.lo[0] && x <= b.hi[0] && y >= b.lo[1] && y <= b.hi[1] &&
      z >= b.lo[2] && z <= b.hi[2]) {
    // Inside: push to the closest face.
    double dxlo = x - b.lo[0], dxhi = b.hi[0] - x;
    double dylo = y - b.lo[1], dyhi = b.hi[1] - y;
    double dzlo = z - b.lo[2], dzhi = b.hi[2] - z;
    double best = dxlo;
    int face = 0;  // x lo
    if (dxhi < best) { best = dxhi; face = 1; }
    if (dylo < best) { best = dylo; face = 2; }
    if (dyhi < best) { best = dyhi; face = 3; }
    if (dzlo < best) { best = dzlo; face = 4; }
    if (dzhi < best) { best = dzhi; face = 5; }
    nx = x; ny = y; nz = z;
    switch (face) {
      case 0: nx = b.lo[0]; break;
      case 1: nx = b.hi[0]; break;
      case 2: ny = b.lo[1]; break;
      case 3: ny = b.hi[1]; break;
      case 4: nz = b.lo[2]; break;
      case 5: nz = b.hi[2]; break;
    }
    return best;
  }
  nx = cx; ny = cy; nz = cz;
  double dx = x - cx, dy = y - cy, dz = z - cz;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

SceneNearest scene_nearest(const FixtureScene& scene, double x, double y,
                           double z) {
  SceneNearest best;
  best.dist = std::numeric_limits<double>::infinity();
  for (const SceneBox& b : scene.boxes) {
    double nx, ny, nz;
    double d = box_nearest(b, x, y, z, nx, ny, nz);
    if (d < best.dist) {
      best.dist = d;
      best.fixture_id = b.fixture_id;
      best.x = nx; best.y = ny; best.z = nz;
    }
  }
  return best;
}

void scene_sample(const FixtureScene& scene, SampleSet& out,
                  uint32_t& marker_count) {
  out.clear();
  marker_count = 0;
  for (const SceneBox& b : scene.boxes) {
    double step = b.sample_step > 0 ? b.sample_step : 2.0;
    uint32_t local = 0;
    auto emit = [&](double x, double y, double z) {
      out.ids.push_back((b.fixture_id << 24) | (local & 0xffffffu));
      out.x.push_back(x);
      out.y.push_back(y);
      out.z.push_back(z);
      ++local;
    };
    // Six faces, sampled on their own grids.
    for (double x = b.lo[0]; x <= b.hi[0] + 1e-12; x += step)
      for (double y = b.lo[1]; y <= b.hi[1] + 1e-12; y += step) {
        emit(x, y, b.lo[2]);
        emit(x, y, b.hi[2]);
      }
    for (double y = b.lo[1]; y <= b.hi[1] + 1e-12; y += step)
      for (double z = b.lo[2]; z <= b.hi[2] + 1e-12; z += step) {
        emit(b.lo[0], y, z);
        emit(b.hi[0], y, z);
      }
    for (double x = b.lo[0]; x <= b.hi[0] + 1e-12; x += step)
      for (double z = b.lo[2]; z <= b.hi[2] + 1e-12; z += step) {
        emit(x, b.lo[1], z);
        emit(x, b.hi[1], z);
      }
    marker_count += local;
  }
}

FixtureScene standard_scene(double fine_step, double floor_step) {
  FixtureScene s;
  s.boxes.push_back({-45, -2, -45, 45, 0, 45, 0u, floor_step});
  s.boxes.push_back({-6, 0, -30, 6, 5, 30, 1u, fine_step});
  s.boxes.push_back({-10, 39.0, -10, 10, 39.4, 10, 2u, fine_step});
  return s;
}
