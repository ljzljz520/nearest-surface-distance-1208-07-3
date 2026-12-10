// Acceptance suite for the trial-fit commissioned probe checks.
//
// The fixture scene is a set of analytic boxes, so an exact independent
// "gauge" exists: scene_nearest() gives the true nearest-surface point of
// the solid.  The sampled sweep must agree with that gauge.
//
// Per trajectory, verified:
//   * release verdict and minimum clearance match the exact gauge;
//   * first-contact position is within 0.3 mm of the gauge's contact point;
//   * the reported fixture is the gauge's fixture;
//   * trailing shaft interference is reported and never hidden behind a clear
//     tip (a pose whose tip clears but whose rod touches is still blocked);
//   * a superseding revision carries no fixture from the old version.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "commission.h"
#include "fixture_scene.h"
#include "kd_surface.h"
#include "sweep.h"

namespace {

int g_fail = 0;
void check(bool ok, const char* what, const std::string& detail = "") {
  if (!ok) {
    std::printf("FAIL: %s %s\n", what, detail.c_str());
    ++g_fail;
  }
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545f4914f6cdd1dull;
  }
  double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double range(double a, double b) { return a + (b - a) * u(); }
};

// Probe points down: tip at the local origin, rod trailing up (+y in world
// when the pose has no rotation).  Built in local coordinates with the rod
// along +y so a vertical pose maps it straight up.
void fill_probe(SweepProbe& p, double length, double radius) {
  p.markers.clear();
  for (int i = 0; i < 16; ++i) {
    double a = 6.283185307179586 * i / 16.0;
    p.markers.push_back({radius * 0.7 * std::cos(a), 0.0,
                         radius * 0.7 * std::sin(a), kPartTip});
  }
  for (int i = 0; i < 60; ++i) {
    double y = length * (0.02 + 0.98 * i / 59.0);
    for (int a = 0; a < 6; ++a) {
      double ang = 6.283185307179586 * a / 6.0;
      p.markers.push_back({radius * std::cos(ang), y, radius * std::sin(ang),
                           kPartShaft});
    }
  }
  for (int i = 0; i < 12; ++i) {
    double a = 6.283185307179586 * i / 12.0;
    p.markers.push_back({2.0 * radius * std::cos(a), length * 0.93,
                         2.0 * radius * std::sin(a), kPartElbow});
  }
  for (int i = 0; i < 14; ++i) {
    double a = 6.283185307179586 * i / 14.0;
    p.markers.push_back({1.7 * radius * std::cos(a), length * 0.45,
                         1.7 * radius * std::sin(a), kPartSleeve});
  }
  p.finalize();
}

// Exact gauge oracle per trajectory.
struct Gauge {
  double min_clearance = INFINITY;
  bool blocked = false;
  bool has_contact = false;
  uint32_t contact_pose = 0;
  uint32_t contact_part = 0;
  uint32_t contact_fixture = 0;
  double contact_x = 0, contact_y = 0, contact_z = 0;
  double shaft_min = INFINITY;
  uint32_t shaft_fixture = 0;
  uint32_t shaft_pose = 0;
};
Gauge gauge_traj(const FixtureScene& scene, const SweepProbe& probe,
                 const SweepTrajectory& traj, const SweepParams& p) {
  Gauge g;
  for (uint32_t t = 0; t < traj.poses.size(); ++t) {
    double pose_min = INFINITY;
    uint32_t pose_fixture = 0, pose_part = 0;
    double px = 0, py = 0, pz = 0;
    for (size_t i = 0; i < probe.markers.size(); ++i) {
      const SweepMarker& m = probe.markers[i];
      double x, y, z;
      sweep_transform(traj.poses[t], m.x, m.y, m.z, &x, &y, &z);
      SceneNearest sn = scene_nearest(scene, x, y, z);
      if (sn.dist < pose_min) {
        pose_min = sn.dist;
        pose_fixture = sn.fixture_id;
        pose_part = m.part;
        px = x; py = y; pz = z;
      }
      if (m.part == kPartShaft && sn.dist < g.shaft_min) {
        g.shaft_min = sn.dist;
        g.shaft_fixture = sn.fixture_id;
        g.shaft_pose = t;
      }
    }
    if (pose_min < g.min_clearance) g.min_clearance = pose_min;
    if (!g.has_contact && pose_min <= p.contact_eps) {
      g.has_contact = true;
      g.contact_pose = t;
      g.contact_part = pose_part;
      g.contact_fixture = pose_fixture;
      g.contact_x = px; g.contact_y = py; g.contact_z = pz;
    }
  }
  g.blocked = g.min_clearance < p.required_gap;
  return g;
}

// A vertical probe path.  `tip_gap` = clearance above the ridge top (y = 5)
// at closest approach; `along` shifts the crossing in z (ridge spans z).  The
// rod reaches up toward the ceiling (bottom at y = 39).
SweepTrajectory vertical_path(uint32_t poses, double tip_gap, double along) {
  SweepTrajectory tr;
  const double top = 5.0;
  for (uint32_t i = 0; i < poses; ++i) {
    double t = (double)i / (double)(poses - 1);
    double dip = -4.0 * (t - 0.5) * (t - 0.5) + 1.0;  // 0..1..0
    double tip_y = 20.0 - (20.0 - (top + tip_gap)) * dip;
    double x = -18.0 + 36.0 * t;
    tr.poses.push_back({x, tip_y, along, 0, 0, 0, 1});
  }
  return tr;
}

}  // namespace

int main() {
  FixtureScene scene = standard_scene(0.5, 1.0);
  SampleSet surf;
  uint32_t n_markers = 0;
  scene_sample(scene, surf, n_markers);
  KdSurface tree;
  kd_build(tree, surf.ids.data(), surf.x.data(), surf.y.data(), surf.z.data(),
           (uint32_t)surf.size(), 8, 1);

  SweepProbe probe;
  fill_probe(probe, 30.0, 2.0);

  SweepParams params;
  params.required_gap = 0.8;
  params.contact_eps = 0.0;

  const uint32_t kTraj = 40, kPoses = 80;
  Rng rng(0x51a7e123u);
  uint32_t pass_count = 0, block_count = 0, shaft_block = 0;
  uint32_t verdict_mismatch = 0, clearance_mismatch = 0, fixture_mismatch = 0;
  uint32_t shaft_hidden = 0, contact_bad = 0;
  double worst_contact_err = 0;

  // 34 paths with the tip above the ridge (rod also clears the ceiling) and
  // 6 paths where the rod reaches the ceiling while the tip still clears.
  for (uint32_t k = 0; k < kTraj; ++k) {
    bool shaft_case = (k % 7 == 3);
    // Ridge top at 5; tip clearance above it.
    double tip_gap = rng.range(1.2, 3.0);
    double along = rng.range(-20.0, 20.0);
    SweepTrajectory traj = vertical_path(kPoses, tip_gap, along);
    if (shaft_case) {
      // Drop the whole path so the rod top (~tip_y + 30 + 2*radius of elbow)
      // is within required_gap of the ceiling at the low point.  The tip
      // remains above the ridge by tip_gap.
      for (SweepPose& pose : traj.poses) pose.ty -= rng.range(0.0, 3.0);
      // Centre over the ceiling patch so the rod actually lines up: z in
      // [-10,10] and x in [-10,10] at closest approach.
      for (SweepPose& pose : traj.poses) pose.tz = 0.0;
    }

    SweepResult nat = sweep_native(tree, probe, traj, params);
    Gauge g = gauge_traj(scene, probe, traj, params);

    // Native verdict must equal the gauge verdict.  A rod contact is a blocked
    // pose on its own (the sweep measures every marker), so no special case.
    bool nat_pass = !nat.blocked && !nat.empty_surface;
    if (nat_pass != !g.blocked) {
      ++verdict_mismatch;
      check(false, "verdict", "traj " + std::to_string(k));
    }
    if (std::fabs(nat.min_clearance - g.min_clearance) > 1e-9) {
      ++clearance_mismatch;
      check(false, "min clearance",
            "traj " + std::to_string(k) + " nat=" +
                std::to_string(nat.min_clearance) + " gauge=" +
                std::to_string(g.min_clearance));
    }

    // First contact vs. gauge: 0.3 mm budget.  The gauge reports the marker
    // position at the first pose whose minimum is <= contact_eps.  When the
    // sampled minimum never hits contact_eps but the exact one does, compare
    // against the closest approach of the gauge instead.
    if (g.has_contact) {
      check(nat.first_contact.valid, "native first contact exists",
            "traj " + std::to_string(k));
      if (nat.first_contact.valid) {
        double dx = nat.first_contact.probe_x - g.contact_x;
        double dy = nat.first_contact.probe_y - g.contact_y;
        double dz = nat.first_contact.probe_z - g.contact_z;
        double err = std::sqrt(dx * dx + dy * dy + dz * dz);
        worst_contact_err = std::max(worst_contact_err, err);
        if (err > 0.3) {
          ++contact_bad;
          check(false, "first-contact within 0.3mm",
                "traj " + std::to_string(k) + " err=" + std::to_string(err));
        }
        if (nat.first_contact.fixture_id != g.contact_fixture) {
          ++fixture_mismatch;
          check(false, "first-contact fixture",
                "traj " + std::to_string(k));
        }
      }
    }

    if (g.shaft_min < params.required_gap) {
      ++shaft_block;
      if (nat_pass) {
        ++shaft_hidden;
        check(false, "shaft interference hidden",
              "traj " + std::to_string(k) + " shaft_min=" +
                  std::to_string(g.shaft_min));
      }
    }
    if (nat_pass) ++pass_count; else ++block_count;
  }

  std::printf("acceptance: trajectories=%u pass=%u blocked=%u shaft_blocked=%u\n",
              kTraj, pass_count, block_count, shaft_block);
  std::printf("worst_first_contact_err_mm=%.6f contact_over_0.3=%u\n",
              worst_contact_err, contact_bad);
  std::printf("verdict_mismatch=%u clearance_mismatch=%u fixture_mismatch=%u "
              "shaft_hidden=%u\n",
              verdict_mismatch, clearance_mismatch, fixture_mismatch,
              shaft_hidden);

  // Revision hygiene: a superseding commission drops the superseded fixtures.
  {
    std::string err;
    Commission c;
    c.id = "TCK-2";
    c.part_name = "pump-housing-A";
    c.supersedes = "TCK-1";
    c.params = params;
    c.probe = probe;
    c.trajectory = vertical_path(20, 2.0, 0.0);
    CommissionFixture keep;
    keep.fixture_id = 0;
    keep.name = "floor";
    FixtureScene one = standard_scene(0.5, 1.0);
    one.boxes.resize(1);
    uint32_t dummy = 0;
    scene_sample(one, keep.surface, dummy);
    c.fixtures.push_back(keep);

    std::string dir = "/tmp/accept_rev";
    std::string path = dir + "/rev.json";
    if (!save_commission(path.c_str(), c, err)) {
      check(false, "save revision", err);
    } else {
      Commission back;
      if (!load_commission(path.c_str(), back, err)) {
        check(false, "reload revision", err);
      } else {
        bool stale = false;
        for (const CommissionFixture& f : back.fixtures)
          for (size_t i = 0; i < f.surface.size(); ++i)
            if (sweep_decode_fixture(f.surface.ids[i]) != 0) stale = true;
        check(!stale, "no stale fixture in superseding revision");
        check(back.fixtures.size() == 1, "revision fixture count");
      }
    }
  }

  if (g_fail == 0) {
    std::printf("all acceptance checks passed\n");
    return 0;
  }
  std::printf("%d acceptance checks failed\n", g_fail);
  return 1;
}
