// Swept-clearance core for probe trial-fit ("commission") checks.
//
// A probe is a rigid set of surface markers in its own frame (tip, shaft,
// elbow, sleeve).  A trajectory is a sequence of rigid poses.  For every pose
// the probe markers are transformed into fixture world space and each marker
// is measured against the fixture surface with an exact nearest-sample tree.
//
// Two implementations share one semantic:
//   * sweep_native    uses a kd-tree and a per-part bounding sphere to skip
//                     poses that cannot improve the running minimum.
//   * sweep_reference scans every fixture marker for every transformed probe
//                     marker ("segment vs full surface") and is used as an
//                     independent oracle.
//
// World units are millimetres.  Clearances are therefore millimetres.
#ifndef SWEEP_H
#define SWEEP_H

#include <cmath>
#include <cstdint>
#include <vector>

#include "io.h"
#include "kd_surface.h"

enum SweepPart : uint8_t {
  kPartTip = 0,
  kPartShaft = 1,
  kPartElbow = 2,
  kPartSleeve = 3,
};

struct SweepMarker {
  double x, y, z;
  uint8_t part;
};

// A group of probe markers bounded by a sphere, used for conservative pruning.
struct SweepClusterBound {
  double cx, cy, cz;
  double radius;
};

struct SweepProbe {
  std::vector<SweepMarker> markers;
  std::vector<SweepClusterBound> clusters;
  // Recomputes the cluster bounds.  Must be called after markers are filled.
  void finalize();
};

struct SweepPose {
  double tx, ty, tz;             // translation, mm
  double qx, qy, qz, qw;         // rotation (normalised on use)
};

struct SweepTrajectory {
  std::vector<SweepPose> poses;
};

struct SweepParams {
  double required_gap = 0.8;  // mm; below this the path is not releasable
  double contact_eps = 0.0;   // mm; physical contact threshold
};

// One reproducible contact record.  `probe_*` is the world position of the
// probe marker that produced the reading; `fixture_id` is the entity id of the
// nearest fixture marker (ids are encoded with fixture id in the high byte).
struct SweepHit {
  bool valid = false;
  uint32_t pose = 0;
  uint32_t marker = 0;
  uint32_t part = 0;
  uint32_t fixture_id = 0;
  double clearance = 0;
  double probe_x = 0, probe_y = 0, probe_z = 0;
};

struct SweepResult {
  bool blocked = false;       // min_clearance < required_gap
  bool empty_surface = false; // no fixture markers
  double min_clearance = INFINITY;
  SweepHit min_hit;           // global minimum over the whole trajectory
  SweepHit first_block;       // earliest pose below required_gap
  SweepHit first_contact;     // earliest pose at or below contact_eps
};

// Native kd-tree-accelerated sweep of one trajectory.
SweepResult sweep_native(const KdSurface& fixture, const SweepProbe& probe,
                         const SweepTrajectory& trajectory,
                         const SweepParams& params);

// Independent reference: for every pose and every probe marker, scan the full
// fixture marker array.  No index, no pruning.
SweepResult sweep_reference(const SampleSet& surface, const SweepProbe& probe,
                            const SweepTrajectory& trajectory,
                            const SweepParams& params);

// Applies a pose to a local marker position.
void sweep_transform(const SweepPose& pose, double lx, double ly, double lz,
                     double* wx, double* wy, double* wz);

// Batch forms.  Trajectories are independent; results are appended 1:1 in
// input order and are bit-identical regardless of thread count.
std::vector<SweepResult> sweep_batch_native(
    const KdSurface& fixture, const SweepProbe& probe,
    const std::vector<SweepTrajectory>& trajectories,
    const SweepParams& params, uint32_t threads);

std::vector<SweepResult> sweep_batch_reference(
    const SampleSet& surface, const SweepProbe& probe,
    const std::vector<SweepTrajectory>& trajectories,
    const SweepParams& params, uint32_t threads);

// Fixture entity ids reserve the top byte for the fixture id.
constexpr uint32_t kFixtureStride = 1u << 24;
inline uint32_t sweep_encode_id(uint32_t fixture, uint32_t local) {
  return (fixture << 24) | (local & (kFixtureStride - 1));
}
inline uint32_t sweep_decode_fixture(uint32_t id) { return id >> 24; }

#endif  // SWEEP_H
