#include "io.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool read_whole(const char* path, std::vector<char>& buf, std::string& err) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    err = std::string("cannot open ") + path;
    return false;
  }
  size_t cap = 1 << 20, len = 0;
  char* p = (char*)std::malloc(cap);
  if (!p) {
    std::fclose(f);
    err = "out of memory";
    return false;
  }
  for (;;) {
    if (len == cap) {
      size_t ncap = cap * 2;
      char* np = (char*)std::realloc(p, ncap);
      if (!np) {
        std::free(p);
        std::fclose(f);
        err = "out of memory";
        return false;
      }
      p = np;
      cap = ncap;
    }
    size_t got = std::fread(p + len, 1, cap - len, f);
    len += got;
    if (got == 0) break;
  }
  std::fclose(f);
  buf.assign(p, p + len);
  std::free(p);
  return true;
}

bool parse_u32(const char* p, const char* e, uint32_t& v) {
  while (p < e && (*p == '+' || *p == '-')) {
    if (*p == '-') return false;
    ++p;
  }
  return std::from_chars(p, e, v).ec == std::errc();
}

bool parse_f64(const char* p, const char* e, double& v) {
  auto r = std::from_chars(p, e, v);
  return r.ec == std::errc() && std::isfinite(v);
}

// Splits the NUL-terminated copy [s,e) into at most 4 tokens.  Writes each
// token start into tok[k] and stores tok[k+1] as its end.  Returns the token
// count; counts above 4 are clamped to 5 so callers can reject the line.
size_t split_tokens(char* s, char* e, char* tok[5]) {
  size_t k = 0;
  char* p = s;
  while (p < e) {
    while (p < e && (*p == ' ' || *p == '\t')) ++p;
    if (p >= e) break;
    if (k == 4) return 5;
    tok[k++] = p;
    while (p < e && *p != ' ' && *p != '\t') ++p;
    tok[k] = p;  // token end (points at NUL or whitespace)
    if (p < e) *p++ = '\0';
  }
  return k;
}

}  // namespace

void SampleSet::reserve(size_t n) {
  ids.reserve(n);
  x.reserve(n);
  y.reserve(n);
  z.reserve(n);
}

void SampleSet::clear() {
  ids.clear();
  x.clear();
  y.clear();
  z.clear();
}

bool load_samples(const char* path, SampleSet& out, std::string& err,
                  IoStats* stats) {
  out.clear();
  auto t0 = Clock::now();
  std::vector<char> buf;
  if (!read_whole(path, buf, err)) return false;
  auto t1 = Clock::now();
  if (stats) stats->read_ms = ms_since(t0);

  if (buf.size() >= 12 && std::memcmp(buf.data(), "DGSM", 4) == 0) {
    uint32_t version, n;
    std::memcpy(&version, buf.data() + 4, 4);
    std::memcpy(&n, buf.data() + 8, 4);
    if (version != 1) {
      err = "bad sample file version";
      return false;
    }
    size_t need = 12 + (size_t)n * 28;
    if (buf.size() < need) {
      err = "truncated sample file";
      return false;
    }
    out.reserve(n);
    const char* p = buf.data() + 12;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t id;
      double x, y, z;
      std::memcpy(&id, p, 4);
      std::memcpy(&x, p + 4, 8);
      std::memcpy(&y, p + 12, 8);
      std::memcpy(&z, p + 20, 8);
      p += 28;
      out.ids.push_back(id);
      out.x.push_back(x);
      out.y.push_back(y);
      out.z.push_back(z);
    }
    if (stats) stats->parse_ms = ms_since(t1);
    return true;
  }

  // Text format.
  std::vector<uint32_t> ids;
  std::vector<double> xs, ys, zs;
  // Pre-size from the byte count (~40 bytes per line) to avoid reallocation
  // churn while parsing 2M rows.
  xs.reserve(buf.size() / 30);
  ys.reserve(buf.size() / 30);
  zs.reserve(buf.size() / 30);
  ids.reserve(buf.size() / 30);
  uint32_t expect = 0;  // optional "count" header
  bool saw_data = false;
  size_t data_line = 0;
  const char* p = buf.data();
  const char* end = p + buf.size();
  size_t lineno = 0;
  while (p < end) {
    const char* ls = p;
    while (p < end && *p != '\n') ++p;
    const char* le = p;
    if (p < end) ++p;
    ++lineno;
    while (ls < le && (*ls == ' ' || *ls == '\t')) ++ls;
    while (le > ls && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) --le;
    if (ls >= le || *ls == '#') continue;
    // Safe to mutate in place: blanks the parser consumes are whitespace and
    // newlines, and the buffer is owned by this function.
    char* toks[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    char* tbeg = const_cast<char*>(ls);
    char* tend = const_cast<char*>(le);
    *tend = '\0';
    size_t nt = split_tokens(tbeg, tend, toks);
    if (!saw_data && nt == 1) {
      uint32_t v = 0;
      if (parse_u32(toks[0], toks[1], v)) {
        expect = v;
        continue;
      }
    }
    if (nt == 3) {
      // Token ends live one slot past the token: end(k) == toks[k+1].
      double x, y, z;
      if (!parse_f64(toks[0], toks[1], x) || !parse_f64(toks[1], toks[2], y) ||
          !parse_f64(toks[2], toks[3], z)) {
        err = "bad sample line " + std::to_string(lineno);
        return false;
      }
      if (data_line > 0xffffffffu) {
        err = "too many samples";
        return false;
      }
      ids.push_back((uint32_t)data_line);      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(z);
      ++data_line;
      saw_data = true;
    } else if (nt == 4) {
      uint32_t id = 0;
      double x, y, z;
      if (!parse_u32(toks[0], toks[1], id) || !parse_f64(toks[1], toks[2], x) ||
          !parse_f64(toks[2], toks[3], y) || !parse_f64(toks[3], toks[4], z)) {
        err = "bad sample line " + std::to_string(lineno);
        return false;
      }
      ids.push_back(id);
      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(z);
      ++data_line;
      saw_data = true;
    } else {
      err = "bad sample line " + std::to_string(lineno);
      return false;
    }
  }
  if (expect && expect != ids.size()) {
    err = "sample count mismatch: header " + std::to_string(expect) +
          ", parsed " + std::to_string(ids.size());
    return false;
  }
  out.ids.swap(ids);
  out.x.swap(xs);
  out.y.swap(ys);
  out.z.swap(zs);
  if (stats) stats->parse_ms = ms_since(t1);
  return true;
}

bool load_queries(const char* path, QuerySet& out, std::string& err,
                  IoStats* stats) {
  out.x.clear();
  out.y.clear();
  out.z.clear();
  auto t0 = Clock::now();
  std::vector<char> buf;
  if (!read_whole(path, buf, err)) return false;
  auto t1 = Clock::now();
  if (stats) stats->read_ms = ms_since(t0);

  if (buf.size() >= 12 && std::memcmp(buf.data(), "DGQM", 4) == 0) {
    uint32_t version, n;
    std::memcpy(&version, buf.data() + 4, 4);
    std::memcpy(&n, buf.data() + 8, 4);
    if (version != 1) {
      err = "bad query file version";
      return false;
    }
    size_t need = 12 + (size_t)n * 24;
    if (buf.size() < need) {
      err = "truncated query file";
      return false;
    }
    out.x.reserve(n);
    out.y.reserve(n);
    out.z.reserve(n);
    const char* p = buf.data() + 12;
    for (uint32_t i = 0; i < n; ++i) {
      double x, y, z;
      std::memcpy(&x, p, 8);
      std::memcpy(&y, p + 8, 8);
      std::memcpy(&z, p + 16, 8);
      p += 24;
      out.x.push_back(x);
      out.y.push_back(y);
      out.z.push_back(z);
    }
    if (stats) stats->parse_ms = ms_since(t1);
    return true;
  }

  uint32_t expect = 0;
  bool saw_data = false;
  size_t lineno = 0;
  const char* p = buf.data();
  const char* end = p + buf.size();
  while (p < end) {
    const char* ls = p;
    while (p < end && *p != '\n') ++p;
    const char* le = p;
    if (p < end) ++p;
    ++lineno;
    while (ls < le && (*ls == ' ' || *ls == '\t')) ++ls;
    while (le > ls && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) --le;
    if (ls >= le || *ls == '#') continue;
    // Safe to mutate in place: blanks the parser consumes are whitespace and
    // newlines, and the buffer is owned by this function.
    char* toks[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    char* tbeg = const_cast<char*>(ls);
    char* tend = const_cast<char*>(le);
    *tend = '\0';
    size_t nt = split_tokens(tbeg, tend, toks);
    if (!saw_data && nt == 1) {
      uint32_t v = 0;
      if (parse_u32(toks[0], toks[1], v)) {
        expect = v;
        continue;
      }
    }
    double x, y, z;
    if (nt != 3 || !parse_f64(toks[0], toks[1], x) ||
        !parse_f64(toks[1], toks[2], y) || !parse_f64(toks[2], toks[3], z)) {
      err = "bad query line " + std::to_string(lineno);
      return false;
    }
    out.x.push_back(x);
    out.y.push_back(y);
    out.z.push_back(z);
    saw_data = true;
  }
  if (expect && expect != out.size()) {
    err = "query count mismatch: header " + std::to_string(expect) +
          ", parsed " + std::to_string(out.size());
    return false;
  }
  if (stats) stats->parse_ms = ms_since(t1);
  return true;
}

bool save_samples_binary(const char* path, const SampleSet& s, std::string& err) {
  FILE* f = std::fopen(path, "wb");
  if (!f) {
    err = std::string("cannot write ") + path;
    return false;
  }
  uint32_t version = 1, n = (uint32_t)s.size();
  std::fwrite("DGSM", 1, 4, f);
  std::fwrite(&version, 4, 1, f);
  std::fwrite(&n, 4, 1, f);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t id = s.ids[i];
    double x = s.x[i], y = s.y[i], z = s.z[i];
    std::fwrite(&id, 4, 1, f);
    std::fwrite(&x, 8, 1, f);
    std::fwrite(&y, 8, 1, f);
    std::fwrite(&z, 8, 1, f);
  }
  std::fclose(f);
  return true;
}

bool save_queries_binary(const char* path, const QuerySet& q, std::string& err) {
  FILE* f = std::fopen(path, "wb");
  if (!f) {
    err = std::string("cannot write ") + path;
    return false;
  }
  uint32_t version = 1, n = (uint32_t)q.size();
  std::fwrite("DGQM", 1, 4, f);
  std::fwrite(&version, 4, 1, f);
  std::fwrite(&n, 4, 1, f);
  for (uint32_t i = 0; i < n; ++i) {
    double x = q.x[i], y = q.y[i], z = q.z[i];
    std::fwrite(&x, 8, 1, f);
    std::fwrite(&y, 8, 1, f);
    std::fwrite(&z, 8, 1, f);
  }
  std::fclose(f);
  return true;
}
