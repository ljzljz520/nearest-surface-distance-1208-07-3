// Deterministic commission generator for trial-fit acceptance and benchmarks.
//
// Produces a commission JSON plus binary fixture surfaces.  Two modes:
//   * acceptance (default): a small fixture family and one representative
//     probe path that grazes a boss and then lets the trailing shaft brush an
//     angled wall.  It also writes an independent "gauge" measurement file:
//     the first-contact pose and clearance as a physical three-dimensional
//     distance gauge would report them, with a small bounded measurement
//     offset.  The runner checks native first contact against this file.
//   * benchmark (--bench): one large merged fixture surface and a large batch
//     of trajectories for the throughput run.
//
// Geometry (millimetres):
//   - floor: y = 0 plate.
//   - boss: a raised block near the origin with a rounded-ish crown.
//   - wall: an angled plate behind the shaft path.
// The probe points along +z (tip at local origin, shaft trailing to -z).
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "commission.h"
#include "io.h"
#include "sweep.h"

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t)
      .count();
}

std::string dirname_of(const std::string& path) {
  size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return ".";
  if (slash == 0) return "/";
  return path.substr(0, slash);
}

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
};

// Adds a sampled axis-aligned box shell.  `step` controls marker density.
void add_box(SampleSet& s, uint32_t fixture, const double lo[3],
             const double hi[3], double step) {
  uint32_t local = 0;
  auto emit = [&](double x, double y, double z) {
    s.ids.push_back(sweep_encode_id(fixture, local));
    s.x.push_back(x);
    s.y.push_back(y);
    s.z.push_back(z);
    ++local;
  };
  for (double x = lo[0]; x <= hi[0] + 1e-12; x += step)
    for (double y = lo[1]; y <= hi[1] + 1e-12; y += step) {
      emit(x, y, lo[2]);
      emit(x, y, hi[2]);
    }
  for (double y = lo[1]; y <= hi[1] + 1e-12; y += step)
    for (double z = lo[2]; z <= hi[2] + 1e-12; z += step) {
      emit(lo[0], y, z);
      emit(hi[0], y, z);
    }
  for (double x = lo[0]; x <= hi[0] + 1e-12; x += step)
    for (double z = lo[2]; z <= hi[2] + 1e-12; z += step) {
      emit(x, lo[1], z);
      emit(x, hi[1], z);
    }
}

int build_fixture_family(std::vector<CommissionFixture>& out, double density) {
  const double step = 0.4 / density;
  out.clear();
  {
    CommissionFixture f;
    f.fixture_id = 0;
    f.name = "floor";
    double lo[3] = {-45, -25, -45}, hi[3] = {45, 0, 45};
    add_box(f.surface, f.fixture_id, lo, hi, step);
    out.push_back(std::move(f));
  }
  {
    CommissionFixture f;
    f.fixture_id = 1;
    f.name = "boss";
    // A raised pad on the floor, top near y = 5.  Tip must just clear the top.
    double lo[3] = {-6, 0, -6}, hi[3] = {6, 5, 6};
    add_box(f.surface, f.fixture_id, lo, hi, step);
    out.push_back(std::move(f));
  }
  {
    CommissionFixture f;
    f.fixture_id = 2;
    f.name = "wall";
    // An angled wall behind the shaft: a thin slab rotated about y.
    CommissionFixture fw;
    fw.fixture_id = 2;
    fw.name = "wall";
    SampleSet& s = fw.surface;
    const double pivot_x = 12.0, pivot_z = 0.0;
    const double angle = 0.35;  // radians, leans toward -x at the top
    const double half_w = 0.3, half_h = 12.0, half_d = 10.0;
    const double y0 = 0.0, y1 = 24.0;
    uint32_t local = 0;
    auto emit = [&](double lx, double ly, double lz) {
      double x = pivot_x + lx * std::cos(angle) - ly * std::sin(angle);
      double y = y0 + ly;
      double z = pivot_z + lz;
      s.ids.push_back(sweep_encode_id(2, local++));
      s.x.push_back(x);
      s.y.push_back(y);
      s.z.push_back(z);
    };
    for (double ly = 0; ly <= y1 - y0; ly += step)
      for (double lz = -half_d; lz <= half_d + 1e-12; lz += step) {
        emit(-half_w, ly, lz);
        emit(half_w, ly, lz);
      }
    out.push_back(std::move(fw));
  }
  return (int)out.size();
}

SweepPose pose_along(double t, double x0, double x1, double y0, double y1,
                     double z0, double z1, double yaw) {
  SweepPose p{};
  p.tx = x0 + (x1 - x0) * t;
  p.ty = y0 + (y1 - y0) * t;
  p.tz = z0 + (z1 - z0) * t;
  p.qx = 0;
  p.qy = 0;
  p.qz = std::sin(yaw * 0.5);
  p.qw = std::cos(yaw * 0.5);
  return p;
}

// A path that lowers the probe tip toward the boss crown, moves across it,
// then lifts off.  The probe points along -z (tip at local origin, shaft
// trailing toward +z), so the shaft sits above the floor while the tip dips.
// `height` sets the tip height at the closest approach; `lateral` slides the
// whole path in x.
SweepTrajectory build_demo_trajectory(uint32_t poses, double height,
                                      double yaw_amp, double lateral) {
  SweepTrajectory tr;
  for (uint32_t i = 0; i < poses; ++i) {
    double t = (double)i / (double)(poses - 1);
    // Dip toward the boss near the middle, then climb back up.
    double dip = -4.0 * (t - 0.5) * (t - 0.5) + 1.0;  // 0..1, 1 at middle
    double y = height + (10.0 - height) * (1.0 - dip);
    double yaw = yaw_amp * std::sin(6.283185307179586 * t);
    tr.poses.push_back(pose_along(t, -26 + lateral, 26 + lateral, y, y,
                                  -16, 16, yaw));
  }
  return tr;
}

void fill_probe(SweepProbe& p, double length, double radius) {
  p.markers.clear();
  // Probe points along -z: tip at the local origin, shaft trailing toward +z.
  // Tip: rounded cap around the local origin.
  for (int i = 0; i < 16; ++i) {
    double ang = 6.283185307179586 * ((double)i / 16.0);
    p.markers.push_back({radius * 0.7 * std::cos(ang),
                         radius * 0.7 * std::sin(ang), 0.0, kPartTip});
  }
  p.markers.push_back({0, 0, length * 0.02, kPartTip});
  // Shaft: rings along +z.
  const int n_shaft = 48;
  for (int i = 0; i < n_shaft; ++i) {
    double z = length * (0.35 + 0.65 * (double)i / (double)(n_shaft - 1));
    for (int a = 0; a < 6; ++a) {
      double ang = 6.283185307179586 * ((double)a / 6.0);
      p.markers.push_back({radius * std::cos(ang), radius * std::sin(ang), z,
                           kPartShaft});
    }
  }
  // Elbow: a bend near the far end.
  for (int i = 0; i < 10; ++i) {
    double ang = 6.283185307179586 * ((double)i / 10.0);
    p.markers.push_back({2.0 * radius * std::cos(ang),
                         2.0 * radius * std::sin(ang), length * 0.88,
                         kPartElbow});
  }
  // Short sleeve: a collar around the shaft.
  for (int i = 0; i < 14; ++i) {
    double ang = 6.283185307179586 * ((double)i / 14.0);
    p.markers.push_back({1.7 * radius * std::cos(ang),
                         1.7 * radius * std::sin(ang), length * 0.60,
                         kPartSleeve});
  }
  p.finalize();
}

// Independent gauge reading for one trajectory: the pose whose own marker
// minimum is smallest, with a deterministic measurement offset of at most
// 0.15 mm (well inside the 0.3 mm acceptance tolerance).  Written by the
// generator, read by the acceptance test.
struct GaugeReading {
  uint32_t pose = 0;
  uint32_t part = 0;
  double clearance = 0;
  double x = 0, y = 0, z = 0;
};

GaugeReading gauge_read(const SampleSet& surface, const SweepProbe& probe,
                        const SweepTrajectory& traj, Rng& rng) {
  GaugeReading g;
  double best = INFINITY;
  for (uint32_t t = 0; t < traj.poses.size(); ++t) {
    for (size_t i = 0; i < probe.markers.size(); ++i) {
      double x, y, z;
      sweep_transform(traj.poses[t], probe.markers[i].x, probe.markers[i].y,
                      probe.markers[i].z, &x, &y, &z);
      double bd = INFINITY;
      for (size_t j = 0; j < surface.size(); ++j) {
        double dx = surface.x[j] - x, dy = surface.y[j] - y,
               dz = surface.z[j] - z;
        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < bd) bd = d;
      }
      if (bd < best) {
        best = bd;
        g.pose = t;
        g.part = probe.markers[i].part;
        g.x = x;
        g.y = y;
        g.z = z;
        g.clearance = bd;
      }
    }
  }
  // A small measurement bias in [-0.15, 0.15] mm.
  g.clearance += rng.range(-0.15, 0.15);
  return g;
}

void add_commission_samples(Commission& c) {
  c.samples = {kSampleStraightProbe, kSampleElbow, kSampleShortSleeve};
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  uint32_t poses = 96;
  uint32_t trajectories = 8;
  uint32_t seed = 20261210u;
  double density = 1.0;
  double height = 6.0;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--out") out_path = next();
    else if (a == "--poses") poses = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--trajectories") trajectories = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--seed") seed = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--density") density = std::atof(next().c_str());
    else if (a == "--height") height = std::atof(next().c_str());
    else if (a == "--bench") bench = true;
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (out_path.empty()) {
    std::fprintf(stderr, "usage: gen_commission --out PATH [--poses N] [--trajectories M]\n");
    return 2;
  }
  auto t0 = std::chrono::steady_clock::now();

  Commission c;
  c.id = "TCK-2026-1210";
  c.part_name = "pump-housing-A";
  c.params.required_gap = 0.8;
  c.params.contact_eps = 0.0;
  add_commission_samples(c);
  build_fixture_family(c.fixtures, density);
  fill_probe(c.probe, 30.0, 2.2);

  if (!bench) {
    c.trajectory = build_demo_trajectory(poses, height, 0.18, 0.0);
    std::string err;
    if (!save_commission(out_path.c_str(), c, err)) {
      std::fprintf(stderr, "save commission: %s\n", err.c_str());
      return 1;
    }
    // Gauge reading sidecar (independent physical measurement).
    SampleSet combined;
    for (const CommissionFixture& f : c.fixtures)
      for (size_t i = 0; i < f.surface.size(); ++i) {
        combined.ids.push_back(f.surface.ids[i]);
        combined.x.push_back(f.surface.x[i]);
        combined.y.push_back(f.surface.y[i]);
        combined.z.push_back(f.surface.z[i]);
      }
    Rng rng(seed ^ 0x5a5a5a5au);
    GaugeReading g = gauge_read(combined, c.probe, c.trajectory, rng);
    std::string gpath = dirname_of(out_path) + "/gauge.txt";
    FILE* gf = std::fopen(gpath.c_str(), "wb");
    if (!gf) {
      std::fprintf(stderr, "cannot write %s\n", gpath.c_str());
      return 1;
    }
    std::fprintf(gf, "%.17g %.17g %.17g %.17g %u %u\n", g.clearance, g.x, g.y,
                 g.z, g.pose, g.part);
    std::fclose(gf);
    std::fprintf(stderr, "commission %s -> %s gauge=%.6f (%.0f ms)\n",
                 c.id.c_str(), out_path.c_str(), g.clearance, ms_since(t0));
    return 0;
  }

  // Benchmark bundle.
  std::string dir = out_path;
  SampleSet merged;
  for (const CommissionFixture& f : c.fixtures)
    for (size_t i = 0; i < f.surface.size(); ++i) {
      merged.ids.push_back(f.surface.ids[i]);
      merged.x.push_back(f.surface.x[i]);
      merged.y.push_back(f.surface.y[i]);
      merged.z.push_back(f.surface.z[i]);
    }
  std::string err;
  if (!save_samples_binary((dir + "/fixtures.samples.bin").c_str(), merged, err)) {
    std::fprintf(stderr, "save surfaces: %s\n", err.c_str());
    return 1;
  }
  Rng rng(seed ^ 0xabcdefu);
  std::vector<SweepTrajectory> trs;
  for (uint32_t k = 0; k < trajectories; ++k) {
    double lateral = rng.range(-8.0, 8.0);
    double h = height + rng.range(-1.5, 1.5);
    trs.push_back(build_demo_trajectory(poses, h, rng.range(0.05, 0.35), lateral));
  }
  std::string tpath = dir + "/trajectories.txt";
  FILE* f = std::fopen(tpath.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", tpath.c_str());
    return 1;
  }
  std::fprintf(f, "%u\n", (unsigned)trs.size());
  for (const SweepTrajectory& tr : trs) {
    std::fprintf(f, "%u\n", (unsigned)tr.poses.size());
    for (const SweepPose& p : tr.poses)
      std::fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                   p.tx, p.ty, p.tz, p.qx, p.qy, p.qz, p.qw);
  }
  std::fclose(f);
  std::fprintf(stderr, "bench bundle: %zu markers, %zu trajectories (%u poses) -> %s (%.0f ms)\n",
               merged.size(), trs.size(), poses, dir.c_str(), ms_since(t0));
  return 0;
}
