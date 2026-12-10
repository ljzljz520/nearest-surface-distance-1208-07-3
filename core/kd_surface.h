// Exact nearest-surface kd-tree used by the swept-clearance core.
//
// The sweep measures thousands of transformed probe markers per trajectory,
// many far from the fixture.  A uniform grid degrades to a full scan when a
// marker is far away; a balanced kd-tree gives logarithmic nearest-neighbour
// queries regardless of distance, which is what keeps a large batch inside
// its time budget.
//
// Build is deterministic (median split on the widest axis, coordinates then
// id as total order) and answers are independent of the thread count.
#ifndef KD_SURFACE_H
#define KD_SURFACE_H

#include <cstdint>
#include <vector>

struct KdSurface {
  struct Node {
    uint32_t start, count;   // range in the point order
    uint32_t left, right;    // child node indices, 0 = none (root is 1)
    double lo[3], hi[3];     // node bounds (tight to the contained points)
  };

  uint32_t n = 0;
  std::vector<Node> nodes;          // 1-based; nodes[0] unused
  std::vector<uint32_t> order;      // point index in leaf order
  std::vector<uint32_t> ids;
  std::vector<double> xs, ys, zs;
};

struct KdHit {
  double dist = 0;        // Euclidean, mm
  uint32_t id = 0;        // entity id of the nearest sample
  uint32_t sample = 0;    // index of the nearest sample
};

// Builds from owned arrays (copied).  `leaf` is the target leaf size.
bool kd_build(KdSurface& out, const uint32_t* ids, const double* xs,
              const double* ys, const double* zs, uint32_t n, uint32_t leaf,
              uint32_t threads);

// Exact nearest sample.  Returns true and fills `hit` for a non-empty tree;
// returns false for an empty tree.
bool kd_nearest(const KdSurface& s, double x, double y, double z, KdHit& hit);

// Convenience: nearest distance only.
double kd_distance(const KdSurface& s, double x, double y, double z);

#endif  // KD_SURFACE_H
