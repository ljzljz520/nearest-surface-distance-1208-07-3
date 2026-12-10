#include "kd_surface.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// Balanced build: median split on the axis of widest extent.  Recursion depth
// is bounded by log2(n / leaf), so an explicit stack is unnecessary.
uint32_t build_node(KdSurface& s, uint32_t start, uint32_t count,
                    uint32_t leaf) {
  uint32_t node_idx = (uint32_t)s.nodes.size();
  s.nodes.push_back(KdSurface::Node{});
  KdSurface::Node& node = s.nodes.back();
  node.start = start;
  node.count = count;
  node.left = node.right = 0;

  // Bounds of this range.
  double lo[3] = {std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::infinity()};
  double hi[3] = {-std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity(),
                  -std::numeric_limits<double>::infinity()};
  for (uint32_t i = start; i < start + count; ++i) {
    uint32_t p = s.order[i];
    double x = s.xs[p], y = s.ys[p], z = s.zs[p];
    lo[0] = std::min(lo[0], x);
    lo[1] = std::min(lo[1], y);
    lo[2] = std::min(lo[2], z);
    hi[0] = std::max(hi[0], x);
    hi[1] = std::max(hi[1], y);
    hi[2] = std::max(hi[2], z);
  }
  for (int k = 0; k < 3; ++k) {
    node.lo[k] = lo[k];
    node.hi[k] = hi[k];
  }

  if (count <= leaf) return node_idx;

  // Split on the widest axis.
  int axis = 0;
  double span = hi[0] - lo[0];
  for (int k = 1; k < 3; ++k) {
    double sp = hi[k] - lo[k];
    if (sp > span) {
      span = sp;
      axis = k;
    }
  }
  auto coord = [axis](const KdSurface& s, uint32_t p) -> double {
    return axis == 0 ? s.xs[p] : axis == 1 ? s.ys[p] : s.zs[p];
  };
  const uint32_t mid = start + count / 2;
  std::nth_element(
      s.order.begin() + start, s.order.begin() + mid,
      s.order.begin() + start + count,
      [&](uint32_t a, uint32_t b) {
        double ca = coord(s, a), cb = coord(s, b);
        if (ca != cb) return ca < cb;
        // Deterministic tie-break by id then original index.
        if (s.ids[a] != s.ids[b]) return s.ids[a] < s.ids[b];
        return a < b;
      });
  uint32_t left = build_node(s, start, mid - start, leaf);
  uint32_t right = build_node(s, mid, start + count - mid, leaf);
  // `nodes` may reallocate, so re-fetch the node by index.
  s.nodes[node_idx].left = left;
  s.nodes[node_idx].right = right;
  return node_idx;
}

inline double box_dist2(double x, double y, double z, const double lo[3],
                        const double hi[3]) {
  double dx = 0, dy = 0, dz = 0;
  if (x < lo[0]) dx = lo[0] - x;
  else if (x > hi[0]) dx = x - hi[0];
  if (y < lo[1]) dy = lo[1] - y;
  else if (y > hi[1]) dy = y - hi[1];
  if (z < lo[2]) dz = lo[2] - z;
  else if (z > hi[2]) dz = z - hi[2];
  return dx * dx + dy * dy + dz * dz;
}

}  // namespace

bool kd_build(KdSurface& out, const uint32_t* ids, const double* xs,
              const double* ys, const double* zs, uint32_t n, uint32_t leaf,
              uint32_t threads) {
  (void)threads;  // build is deterministic and fast; single-threaded
  out = KdSurface();
  out.n = n;
  if (n == 0) return true;
  if (leaf < 1) leaf = 8;
  out.ids.resize(n);
  out.xs.resize(n);
  out.ys.resize(n);
  out.zs.resize(n);
  out.order.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    out.ids[i] = ids ? ids[i] : i;
    out.xs[i] = xs[i];
    out.ys[i] = ys[i];
    out.zs[i] = zs[i];
    out.order[i] = i;
  }
  out.nodes.reserve((size_t)2 * n / leaf + 2);
  out.nodes.push_back(KdSurface::Node{});  // index 0 unused
  build_node(out, 0, n, leaf);
  return true;
}

bool kd_nearest(const KdSurface& s, double x, double y, double z, KdHit& hit) {
  if (s.n == 0) return false;
  double best2 = std::numeric_limits<double>::infinity();
  uint32_t best_sample = 0;

  // Depth-first traversal with an explicit stack; prune subtrees whose box is
  // farther than the current best.  Exact.
  struct Frame {
    uint32_t node;
    double bd2;  // lower bound of this box at push time
  };
  uint32_t stack[128];
  double stack_lb[128];
  int sp = 0;
  stack[sp] = 1;  // root
  stack_lb[sp] = box_dist2(x, y, z, s.nodes[1].lo, s.nodes[1].hi);
  ++sp;

  while (sp > 0) {
    --sp;
    uint32_t ni = stack[sp];
    if (stack_lb[sp] >= best2) continue;
    const KdSurface::Node& nd = s.nodes[ni];
    if (nd.left == 0 && nd.right == 0) {
      for (uint32_t i = nd.start; i < nd.start + nd.count; ++i) {
        uint32_t p = s.order[i];
        double dx = s.xs[p] - x, dy = s.ys[p] - y, dz = s.zs[p] - z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) {
          best2 = d2;
          best_sample = p;
        }
      }
      continue;
    }
    // Push the far child first so the near child is popped first.
    uint32_t l = nd.left, r = nd.right;
    double dl = l ? box_dist2(x, y, z, s.nodes[l].lo, s.nodes[l].hi)
                  : std::numeric_limits<double>::infinity();
    double dr = r ? box_dist2(x, y, z, s.nodes[r].lo, s.nodes[r].hi)
                  : std::numeric_limits<double>::infinity();
    if (dl < dr) {
      if (r && dr < best2 && sp < 128) { stack[sp] = r; stack_lb[sp] = dr; ++sp; }
      if (l && dl < best2 && sp < 128) { stack[sp] = l; stack_lb[sp] = dl; ++sp; }
    } else {
      if (l && dl < best2 && sp < 128) { stack[sp] = l; stack_lb[sp] = dl; ++sp; }
      if (r && dr < best2 && sp < 128) { stack[sp] = r; stack_lb[sp] = dr; ++sp; }
    }
  }

  if (!std::isfinite(best2)) return false;
  hit.dist = std::sqrt(best2);
  hit.sample = best_sample;
  hit.id = s.ids[best_sample];
  return true;
}

double kd_distance(const KdSurface& s, double x, double y, double z) {
  KdHit h;
  return kd_nearest(s, x, y, z, h) ? h.dist : std::numeric_limits<double>::infinity();
}
