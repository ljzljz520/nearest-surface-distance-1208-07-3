// Commission (试装委托) data model and JSON/binary I/O.
//
// A commission is the thing a tooling engineer opens in the trial-fit
// window: it names three physical sample types (straight probe, elbow, short
// sleeve), the probe and trajectory chosen for the trial, the fixture surfaces
// to clear, and the release parameters.  The window shows the first-contact
// position and lets the engineer sign off paths whose clearance passes.
//
// Fixtures are sampled surfaces.  Every fixture entity id is encoded so that
// the sweep can report "which fixture" for each contact: fixture id lives in
// the top byte of the sample id.
#ifndef COMMISSION_H
#define COMMISSION_H

#include <cstdint>
#include <string>
#include <vector>

#include "io.h"
#include "sweep.h"

enum CommissionSample : uint8_t {
  kSampleStraightProbe = 0,
  kSampleElbow = 1,
  kSampleShortSleeve = 2,
};

const char* commission_sample_name(CommissionSample s);

struct CommissionFixture {
  uint32_t fixture_id = 0;
  std::string name;
  SampleSet surface;  // ids encode fixture_id in the top byte
};

struct Commission {
  std::string id;
  std::string part_name;
  // Physical samples prepared in the window.  Each carries a description and
  // a render colour, but the probe used for a trial is named separately.
  std::vector<CommissionSample> samples;
  SweepProbe probe;
  SweepTrajectory trajectory;
  std::vector<CommissionFixture> fixtures;
  SweepParams params;
  // The version this commission supersedes, if any.  When superseding, the
  // old version's fixture must not survive into the new one.
  std::string supersedes;
};

// Loads a commission JSON file.  Fixture surfaces reference their sample
// binary file by path (relative to the commission JSON's directory).
// Returns false and fills err on failure.
bool load_commission(const char* path, Commission& out, std::string& err);

// Writes a commission JSON file (fixture surfaces are written next to it).
bool save_commission(const char* path, const Commission& c, std::string& err);

// Deterministically encodes a fixture sample id.
inline uint32_t commission_sample_id(uint32_t fixture, uint32_t local) {
  return sweep_encode_id(fixture, local);
}

#endif  // COMMISSION_H
