#ifndef DG_IO_H
#define DG_IO_H

#include <cstdint>
#include <string>
#include <vector>

struct SampleSet {
  std::vector<uint32_t> ids;
  std::vector<double> x, y, z;
  size_t size() const { return x.size(); }
  void reserve(size_t n);
  void clear();
};

struct QuerySet {
  std::vector<double> x, y, z;
  size_t size() const { return x.size(); }
};

struct QueryResult {
  double dist = 0;  // INFINITY means no measurable object
  std::vector<uint32_t> ids;  // tied entity ids, ascending
};

struct IoStats {
  double read_ms = 0;
  double parse_ms = 0;
};

// Samples: text (id x y z per line, optional count header) or the binary
// layout written by dg_gen (magic "DGSM", version, n, records of
// uint32 id + float64 x + float64 y + float64 z).
bool load_samples(const char* path, SampleSet& out, std::string& err,
                  IoStats* stats);

// Queries: text (x y z per line, optional count header) or binary "DGQM" with
// records of three float64 values.
bool load_queries(const char* path, QuerySet& out, std::string& err,
                  IoStats* stats);

bool save_samples_binary(const char* path, const SampleSet& s, std::string& err);
bool save_queries_binary(const char* path, const QuerySet& q, std::string& err);

#endif
