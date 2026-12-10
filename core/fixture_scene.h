// Analytic fixture scene: axis-aligned boxes are the ground-truth solid
// surfaces.  Two independent representations come from the same boxes:
//   * sampled shell markers (scene_sample) used only for display and for the
//     independent "逐路径段跟全表面求交" reference program;
//   * exact solid nearest-surface distance (scene_nearest), used by the
//     native sweep kernel so its clearance is the true geometry, not a
//     marker-spacing approximation.
//
// Fixture ids are encoded in the top byte of every sample id, matching the
// sweep's contact reporting.
#ifndef FIXTURE_SCENE_H
#define FIXTURE_SCENE_H

#include <cstdint>
#include <vector>

#include "io.h"

struct SceneBox {
  double lo[3], hi[3];
  uint32_t fixture_id;
  double sample_step;  // mm between surface markers for this box
};

struct FixtureScene {
  std::vector<SceneBox> boxes;
};

struct SceneNearest {
  double dist = 0;            // exact Euclidean distance, mm
  uint32_t fixture_id = 0;
  double x = 0, y = 0, z = 0; // nearest point on the solid surface
};

// Exact nearest point on the union of boxes (solid, not just the sampled
// shell).  A point inside a box reports the distance to its nearest face.
SceneNearest scene_nearest(const FixtureScene& scene, double x, double y,
                           double z);

// Samples the shell of every box at its own step.  Ids carry fixture_id.
// Used for display and by the sampled-surface reference program.
void scene_sample(const FixtureScene& scene, SampleSet& out,
                  uint32_t& marker_count);

// The deterministic scene used by acceptance and the comparison benchmark:
//   floor  : y in [-2, 0]       (top face at y = 0)
//   ridge  : x in [-6, 6], y in [0, 5], z in [-30, 30]
//   ceiling: x in [-10, 10], y in [39, 39.4], z in [-10, 10]
// A vertical probe (tip down) clears the ridge while its rod can reach the
// ceiling, which is the shaft-interference case.
FixtureScene standard_scene(double fine_step, double floor_step);

#endif  // FIXTURE_SCENE_H

