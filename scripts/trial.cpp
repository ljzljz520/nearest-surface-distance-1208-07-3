// Trial-fit commission runner.  Opens a commission, sweeps the chosen probe
// along the trajectory against the fixture surfaces, reports the release
// verdict, minimum clearance, first contact, and any shaft interference on
// the way.  Also cross-checks the native sweep against the full-surface
// reference and reports speed-up.
//
//   trial --commission C.json [--threads T] [--no-ref] [--json OUT]
//
// Exit codes: 0 = pass and reference agrees; 1 = not releasable (blocked by
// fixture or shaft interference); 3 = release verdict disagrees with reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "commission.h"
#include "kd_surface.h"
#include "sweep.h"

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

const char* part_name(uint32_t p) {
  switch (p) {
    case kPartTip: return "tip";
    case kPartShaft: return "shaft";
    case kPartElbow: return "elbow";
    case kPartSleeve: return "sleeve";
  }
  return "?";
}

// Merges all fixture surfaces into one sample array.  Ids are re-encoded with
// the declared fixture id in the top byte and a per-fixture local index, so
// every contact names the fixture it came from.
void merge_fixtures(const Commission& c, SampleSet& combined) {
  combined.clear();
  for (const CommissionFixture& f : c.fixtures) {
    const uint32_t stride = kFixtureStride;
    for (size_t i = 0; i < f.surface.size(); ++i) {
      uint32_t local = (uint32_t)i;
      combined.ids.push_back((f.fixture_id << 24) | (local & (stride - 1)));
      combined.x.push_back(f.surface.x[i]);
      combined.y.push_back(f.surface.y[i]);
      combined.z.push_back(f.surface.z[i]);
    }
  }
}

std::string fixture_name(const Commission& c, uint32_t fid) {
  for (const CommissionFixture& f : c.fixtures)
    if (f.fixture_id == fid) return f.name;
  return "fixture-" + std::to_string(fid);
}

void print_hit(const char* label, const SweepHit& h, const Commission& c) {
  if (!h.valid) {
    std::printf("%s: none\n", label);
    return;
  }
  std::printf("%s: pose=%u marker=%u part=%s fixture=%s(id=%u) clearance=%.6f "
              "probe=(%.4f, %.4f, %.4f)\n",
              label, h.pose, h.marker, part_name(h.part),
              fixture_name(c, h.fixture_id).c_str(), h.fixture_id,
              h.clearance, h.probe_x, h.probe_y, h.probe_z);
}

// Closest shaft marker over the whole trajectory.  Reported separately so a
// tip that clears still surfaces trailing shaft interference.
SweepHit shaft_closest(const KdSurface& tree, const SweepProbe& probe,
                       const SweepTrajectory& traj) {
  SweepHit best;
  double best_d = INFINITY;
  for (uint32_t t = 0; t < traj.poses.size(); ++t) {
    for (size_t i = 0; i < probe.markers.size(); ++i) {
      const SweepMarker& m = probe.markers[i];
      if (m.part != kPartShaft) continue;
      double x, y, z;
      sweep_transform(traj.poses[t], m.x, m.y, m.z, &x, &y, &z);
      KdHit kh;
      if (!kd_nearest(tree, x, y, z, kh)) continue;
      if (kh.dist < best_d) {
        best_d = kh.dist;
        best.valid = true;
        best.pose = t;
        best.marker = (uint32_t)i;
        best.part = kPartShaft;
        best.fixture_id = sweep_decode_fixture(kh.id);
        best.clearance = kh.dist;
        best.probe_x = x;
        best.probe_y = y;
        best.probe_z = z;
      }
    }
  }
  return best;
}

int run(int argc, char** argv) {
  std::string path, json_out;
  uint32_t threads = 1;
  bool use_ref = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value\n"); std::exit(2); }
      return argv[++i];
    };
    if (a == "--commission") path = next();
    else if (a == "--threads") threads = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--no-ref") use_ref = false;
    else if (a == "--json") json_out = next();
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  if (path.empty()) {
    std::fprintf(stderr, "trial needs --commission\n");
    return 2;
  }

  std::string err;
  Commission c;
  auto t_load = Clock::now();
  if (!load_commission(path.c_str(), c, err)) {
    std::fprintf(stderr, "load commission: %s\n", err.c_str());
    return 1;
  }
  double load_ms = ms_since(t_load);

  SampleSet combined;
  merge_fixtures(c, combined);
  KdSurface tree;
  auto t_build = Clock::now();
  if (!kd_build(tree, combined.ids.data(), combined.x.data(),
                combined.y.data(), combined.z.data(),
                (uint32_t)combined.size(), 8, threads)) {
    std::fprintf(stderr, "fixture tree build failed\n");
    return 1;
  }
  double build_ms = ms_since(t_build);

  auto t_native = Clock::now();
  SweepResult nr = sweep_native(tree, c.probe, c.trajectory, c.params);
  double native_ms = ms_since(t_native);

  bool pass = !nr.empty_surface && !nr.blocked;
  int code = pass ? 0 : 1;

  std::printf("commission=%s part=%s\n", c.id.c_str(), c.part_name.c_str());
  std::printf("fixtures=%zu surface_markers=%zu probe_markers=%zu poses=%zu\n",
              c.fixtures.size(), combined.size(), c.probe.markers.size(),
              c.trajectory.poses.size());
  std::printf("required_gap=%.6f min_clearance=%.6f verdict=%s\n",
              c.params.required_gap, nr.min_clearance,
              nr.empty_surface ? "no-surface" : (pass ? "RELEASE" : "BLOCKED"));
  print_hit("min", nr.min_hit, c);
  print_hit("first_contact", nr.first_contact, c);
  print_hit("first_block", nr.first_block, c);

  SweepHit shaft = shaft_closest(tree, c.probe, c.trajectory);
  std::printf("shaft_min_clearance=%.6f", shaft.valid ? shaft.clearance : INFINITY);
  if (shaft.valid)
    std::printf(" shaft_fixture=%s(id=%u) shaft_pose=%u",
                fixture_name(c, shaft.fixture_id).c_str(), shaft.fixture_id,
                shaft.pose);
  std::printf("\n");
  // Shaft interference blocks release even when the tip alone would pass.
  if (shaft.valid && shaft.clearance < c.params.required_gap && pass) {
    pass = false;
    code = 1;
    std::printf("shaft_interference: verdict BLOCKED\n");
  }

  if (use_ref) {
    auto t_ref = Clock::now();
    SweepResult rr = sweep_reference(combined, c.probe, c.trajectory, c.params);
    double ref_ms = ms_since(t_ref);
    bool agree = (rr.blocked == nr.blocked) &&
                 std::fabs(rr.min_clearance - nr.min_clearance) <= 1e-9;
    std::printf("reference min_clearance=%.6f verdict=%s ref_ms=%.2f "
                "speedup=%.2fx agree=%s\n",
                rr.min_clearance, rr.blocked ? "blocked" : "release", ref_ms,
                native_ms > 0 ? ref_ms / native_ms : 0.0,
                agree ? "yes" : "NO");
    if (rr.min_hit.valid)
      std::printf("reference min: pose=%u part=%s fixture=%u clearance=%.6f "
                  "probe=(%.4f, %.4f, %.4f)\n",
                  rr.min_hit.pose, part_name(rr.min_hit.part),
                  rr.min_hit.fixture_id, rr.min_hit.clearance,
                  rr.min_hit.probe_x, rr.min_hit.probe_y, rr.min_hit.probe_z);
    if (!agree) code = 3;
  }
  std::printf("load_ms=%.1f build_ms=%.1f native_ms=%.2f\n", load_ms, build_ms,
              native_ms);

  if (!json_out.empty()) {
    FILE* f = std::fopen(json_out.c_str(), "wb");
    if (f) {
      std::fprintf(f,
                   "{\"commission\":\"%s\",\"verdict\":\"%s\","
                   "\"min_clearance\":%.17g,\"required_gap\":%.17g,"
                   "\"first_contact\":{\"valid\":%s,\"pose\":%u,\"part\":\"%s\","
                   "\"fixture\":%u,\"clearance\":%.17g,\"x\":%.17g,\"y\":%.17g,\"z\":%.17g},"
                   "\"first_block\":{\"valid\":%s,\"pose\":%u,\"part\":\"%s\","
                   "\"fixture\":%u,\"clearance\":%.17g,\"x\":%.17g,\"y\":%.17g,\"z\":%.17g},"
                   "\"shaft_min\":%.17g,\"shaft_fixture\":%u}\n",
                   c.id.c_str(), pass ? "RELEASE" : "BLOCKED", nr.min_clearance,
                   c.params.required_gap, nr.first_contact.valid ? "true" : "false",
                   nr.first_contact.pose, part_name(nr.first_contact.part),
                   nr.first_contact.fixture_id, nr.first_contact.clearance,
                   nr.first_contact.probe_x, nr.first_contact.probe_y,
                   nr.first_contact.probe_z, nr.first_block.valid ? "true" : "false",
                   nr.first_block.pose, part_name(nr.first_block.part),
                   nr.first_block.fixture_id, nr.first_block.clearance,
                   nr.first_block.probe_x, nr.first_block.probe_y,
                   nr.first_block.probe_z, shaft.valid ? shaft.clearance : INFINITY,
                   shaft.fixture_id);
      std::fclose(f);
    }
  }

  return code;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
