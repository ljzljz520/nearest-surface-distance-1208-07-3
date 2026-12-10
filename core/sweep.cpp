#include "sweep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void quat_normalize(double& x, double& y, double& z, double& w) {
  double n2 = x * x + y * y + z * z + w * w;
  if (!(n2 > 0)) {
    x = y = z = 0;
    w = 1;
    return;
  }
  double inv = 1.0 / std::sqrt(n2);
  x *= inv;
  y *= inv;
  z *= inv;
  w *= inv;
}

// Rotation matrix rows for quaternion q (unit length).  Row-major 3x3.
inline void quat_matrix(double qx, double qy, double qz, double qw,
                        double m[3][3]) {
  double xx = qx * qx, yy = qy * qy, zz = qz * qz;
  double xy = qx * qy, xz = qx * qz, yz = qy * qz;
  double wx = qw * qx, wy = qw * qy, wz = qw * qz;
  m[0][0] = 1 - 2 * (yy + zz);
  m[0][1] = 2 * (xy - wz);
  m[0][2] = 2 * (xz + wy);
  m[1][0] = 2 * (xy + wz);
  m[1][1] = 1 - 2 * (xx + zz);
  m[1][2] = 2 * (yz - wx);
  m[2][0] = 2 * (xz - wy);
  m[2][1] = 2 * (yz + wx);
  m[2][2] = 1 - 2 * (xx + yy);
}

// Applies one pose to the whole probe and records each marker in world space.
// Also returns the world-space centre of each cluster for pruning.
void pose_world(const SweepPose& pose, const SweepProbe& probe,
                std::vector<double>& wx, std::vector<double>& wy,
                std::vector<double>& wz, std::vector<double>& ccx,
                std::vector<double>& ccy, std::vector<double>& ccz) {
  double qx = pose.qx, qy = pose.qy, qz = pose.qz, qw = pose.qw;
  quat_normalize(qx, qy, qz, qw);
  double m[3][3];
  quat_matrix(qx, qy, qz, qw, m);
  const size_t n = probe.markers.size();
  wx.resize(n);
  wy.resize(n);
  wz.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const SweepMarker& p = probe.markers[i];
    wx[i] = m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + pose.tx;
    wy[i] = m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + pose.ty;
    wz[i] = m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + pose.tz;
  }
  const size_t nc = probe.clusters.size();
  ccx.resize(nc);
  ccy.resize(nc);
  ccz.resize(nc);
  for (size_t c = 0; c < nc; ++c) {
    const SweepClusterBound& b = probe.clusters[c];
    ccx[c] = m[0][0] * b.cx + m[0][1] * b.cy + m[0][2] * b.cz + pose.tx;
    ccy[c] = m[1][0] * b.cx + m[1][1] * b.cy + m[1][2] * b.cz + pose.ty;
    ccz[c] = m[2][0] * b.cx + m[2][1] * b.cy + m[2][2] * b.cz + pose.tz;
  }
}

void record_hit(SweepHit& hit, uint32_t pose, uint32_t marker,
                const SweepProbe& probe, const std::vector<double>& wx,
                const std::vector<double>& wy,
                const std::vector<double>& wz, uint32_t fixture_id,
                double clearance) {
  hit.valid = true;
  hit.pose = pose;
  hit.marker = marker;
  hit.part = probe.markers[marker].part;
  hit.fixture_id = fixture_id;
  hit.clearance = clearance;
  hit.probe_x = wx[marker];
  hit.probe_y = wy[marker];
  hit.probe_z = wz[marker];
}

// Distance from a world point to the fixture tree, together with the fixture
// id encoded in the nearest sample's id.
inline double measure(const KdSurface& fixture, double x, double y, double z,
                      uint32_t* out_fixture) {
  KdHit h;
  if (!kd_nearest(fixture, x, y, z, h))
    return std::numeric_limits<double>::infinity();
  if (out_fixture) *out_fixture = sweep_decode_fixture(h.id);
  return h.dist;
}

}  // namespace

void sweep_transform(const SweepPose& pose, double lx, double ly, double lz,
                     double* wx, double* wy, double* wz) {
  double qx = pose.qx, qy = pose.qy, qz = pose.qz, qw = pose.qw;
  quat_normalize(qx, qy, qz, qw);
  double m[3][3];
  quat_matrix(qx, qy, qz, qw, m);
  if (wx) *wx = m[0][0] * lx + m[0][1] * ly + m[0][2] * lz + pose.tx;
  if (wy) *wy = m[1][0] * lx + m[1][1] * ly + m[1][2] * lz + pose.ty;
  if (wz) *wz = m[2][0] * lx + m[2][1] * ly + m[2][2] * lz + pose.tz;
}

void SweepProbe::finalize() {
  // One sphere per part.  Markers of a part move rigidly, so a single bound
  // per part is enough to prune whole poses early.
  const int kParts = 4;
  std::vector<double> cx(kParts, 0.0), cy(kParts, 0.0), cz(kParts, 0.0);
  std::vector<uint32_t> cnt(kParts, 0);
  for (const SweepMarker& m : markers) {
    if (m.part >= kParts) continue;
    cx[m.part] += m.x;
    cy[m.part] += m.y;
    cz[m.part] += m.z;
    ++cnt[m.part];
  }
  clusters.clear();
  for (int p = 0; p < kParts; ++p) {
    if (cnt[p] == 0) continue;
    double inv = 1.0 / (double)cnt[p];
    SweepClusterBound b;
    b.cx = cx[p] * inv;
    b.cy = cy[p] * inv;
    b.cz = cz[p] * inv;
    b.radius = 0;
    for (const SweepMarker& m : markers) {
      if (m.part != p) continue;
      double dx = m.x - b.cx, dy = m.y - b.cy, dz = m.z - b.cz;
      b.radius = std::max(b.radius, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    clusters.push_back(b);
  }
}

SweepResult sweep_native(const KdSurface& fixture, const SweepProbe& probe,
                         const SweepTrajectory& trajectory,
                         const SweepParams& params) {
  SweepResult r;
  const size_t nm = probe.markers.size();
  if (fixture.n == 0 || nm == 0) {
    r.empty_surface = true;
    return r;
  }

  std::vector<double> wx, wy, wz, ccx, ccy, ccz;
  for (uint32_t t = 0; t < trajectory.poses.size(); ++t) {
    pose_world(trajectory.poses[t], probe, wx, wy, wz, ccx, ccy, ccz);
    // Conservative lower bound for the whole pose: distance from the nearest
    // cluster centre minus that cluster's radius.  No marker of this pose can
    // be closer than this.  It is a lower bound on the pose minimum, so it is
    // safe to skip a pose only when nothing it could report matters:
    //   - it cannot beat the running minimum clearance, and
    //   - the earliest blocked / contact record is already known (trajectories
    //     are scanned in order, so a skipped pose cannot be the first).
    double pose_lb = INFINITY;
    for (size_t c = 0; c < probe.clusters.size(); ++c) {
      uint32_t fid = 0;
      double d = measure(fixture, ccx[c], ccy[c], ccz[c], &fid);
      pose_lb = std::min(pose_lb, d - probe.clusters[c].radius);
    }
    const bool can_improve_min =
        !r.min_hit.valid || pose_lb < r.min_clearance;
    const bool can_be_first_block =
        !r.first_block.valid && pose_lb < params.required_gap;
    const bool can_be_first_contact =
        !r.first_contact.valid && pose_lb <= params.contact_eps;
    if (!can_improve_min && !can_be_first_block && !can_be_first_contact)
      continue;

    double pose_min = INFINITY;
    SweepHit pose_hit;
    for (size_t i = 0; i < nm; ++i) {
      uint32_t fid = 0;
      double d = measure(fixture, wx[i], wy[i], wz[i], &fid);
      if (d < pose_min) {
        pose_min = d;
        record_hit(pose_hit, t, (uint32_t)i, probe, wx, wy, wz, fid, d);
      }
    }
    if (!std::isfinite(pose_min)) continue;

    if (pose_min < r.min_clearance) {
      r.min_clearance = pose_min;
      r.min_hit = pose_hit;
    }
    if (!r.first_block.valid && pose_min < params.required_gap)
      r.first_block = pose_hit;
    if (!r.first_contact.valid && pose_min <= params.contact_eps)
      r.first_contact = pose_hit;
  }
  r.blocked = r.min_clearance < params.required_gap;
  return r;
}

SweepResult sweep_reference(const SampleSet& surface, const SweepProbe& probe,
                            const SweepTrajectory& trajectory,
                            const SweepParams& params) {
  SweepResult r;
  const size_t nm = probe.markers.size();
  if (surface.size() == 0 || nm == 0) {
    r.empty_surface = true;
    return r;
  }

  std::vector<double> wx(nm), wy(nm), wz(nm);
  for (uint32_t t = 0; t < trajectory.poses.size(); ++t) {
    double qx = trajectory.poses[t].qx, qy = trajectory.poses[t].qy;
    double qz = trajectory.poses[t].qz, qw = trajectory.poses[t].qw;
    quat_normalize(qx, qy, qz, qw);
    double m[3][3];
    quat_matrix(qx, qy, qz, qw, m);
    const SweepPose& pose = trajectory.poses[t];
    for (size_t i = 0; i < nm; ++i) {
      const SweepMarker& p = probe.markers[i];
      wx[i] = m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + pose.tx;
      wy[i] = m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + pose.ty;
      wz[i] = m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + pose.tz;
    }

    double pose_min = INFINITY;
    SweepHit pose_hit;
    for (size_t i = 0; i < nm; ++i) {
      double best2 = INFINITY;
      uint32_t best_sel = 0;
      for (size_t j = 0; j < surface.size(); ++j) {
        double dx = surface.x[j] - wx[i];
        double dy = surface.y[j] - wy[i];
        double dz = surface.z[j] - wz[i];
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) {
          best2 = d2;
          best_sel = (uint32_t)j;
        }
      }
      double d = std::sqrt(best2);
      if (d < pose_min) {
        pose_min = d;
        record_hit(pose_hit, t, (uint32_t)i, probe, wx, wy, wz,
                   sweep_decode_fixture(surface.ids[best_sel]), d);
      }
    }
    if (!std::isfinite(pose_min)) continue;

    if (pose_min < r.min_clearance) {
      r.min_clearance = pose_min;
      r.min_hit = pose_hit;
    }
    if (!r.first_block.valid && pose_min < params.required_gap)
      r.first_block = pose_hit;
    if (!r.first_contact.valid && pose_min <= params.contact_eps)
      r.first_contact = pose_hit;
  }
  r.blocked = r.min_clearance < params.required_gap;
  return r;
}

std::vector<SweepResult> sweep_batch_native(
    const KdSurface& fixture, const SweepProbe& probe,
    const std::vector<SweepTrajectory>& trajectories,
    const SweepParams& params, uint32_t threads) {
  std::vector<SweepResult> out(trajectories.size());
  int t = (int)threads;
#ifdef _OPENMP
  if (t <= 0) t = omp_get_max_threads();
  if (trajectories.size() < (size_t)t * 4u) t = 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(t)
#else
  (void)threads;
#endif
  for (int k = 0; k < (int)trajectories.size(); ++k)
    out[k] = sweep_native(fixture, probe, trajectories[k], params);
  return out;
}

std::vector<SweepResult> sweep_batch_reference(
    const SampleSet& surface, const SweepProbe& probe,
    const std::vector<SweepTrajectory>& trajectories,
    const SweepParams& params, uint32_t threads) {
  std::vector<SweepResult> out(trajectories.size());
  int t = (int)threads;
#ifdef _OPENMP
  if (t <= 0) t = omp_get_max_threads();
  if (trajectories.size() < (size_t)t * 4u) t = 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(t)
#else
  (void)threads;
#endif
  for (int k = 0; k < (int)trajectories.size(); ++k)
    out[k] = sweep_reference(surface, probe, trajectories[k], params);
  return out;
}
