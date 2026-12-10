#include "commission.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Minimal JSON value tree, sufficient for commission files.  No dependency
// beyond the standard library so the native tools and tests stay portable.
struct JVal {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;

  const JVal* get(const std::string& k) const {
    for (const auto& kv : obj)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
};

struct JParser {
  const char* p;
  const char* e;
  std::string err;
  bool ok = true;

  void skip_ws() {
    while (p < e) {
      if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
      else break;
    }
  }
  bool fail(const char* m) {
    if (ok) err = m;
    ok = false;
    return false;
  }
  bool parse(JVal& v) {
    skip_ws();
    if (p >= e) return fail("unexpected end of input");
    switch (*p) {
      case '{': return parse_obj(v);
      case '[': return parse_arr(v);
      case '"': v.type = JVal::Str; return parse_str(v.s);
      case 't':
      case 'f': return parse_bool(v);
      case 'n': return parse_null(v);
      default: return parse_num(v);
    }
  }
  bool parse_null(JVal& v) {
    if (e - p >= 4 && std::strncmp(p, "null", 4) == 0) {
      p += 4;
      v.type = JVal::Null;
      return true;
    }
    return fail("expected null");
  }
  bool parse_bool(JVal& v) {
    if (e - p >= 4 && std::strncmp(p, "true", 4) == 0) {
      p += 4; v.type = JVal::Bool; v.b = true; return true;
    }
    if (e - p >= 5 && std::strncmp(p, "false", 5) == 0) {
      p += 5; v.type = JVal::Bool; v.b = false; return true;
    }
    return fail("expected boolean");
  }
  bool parse_num(JVal& v) {
    const char* s = p;
    if (*p == '-' ) ++p;
    while (p < e && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                     *p == 'E' || *p == '+' || *p == '-'))
      ++p;
    std::string tok(s, p);
    char* end = nullptr;
    v.n = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0') return fail("bad number");
    v.type = JVal::Num;
    return true;
  }
  bool parse_str(std::string& out) {
    if (*p != '"') return fail("expected string");
    ++p;
    out.clear();
    while (p < e && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= e) return fail("bad escape");
        switch (*p) {
          case 'n': out.push_back('\n'); break;
          case 't': out.push_back('\t'); break;
          case 'r': out.push_back('\r'); break;
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'u': {
            if (e - p < 5) return fail("bad unicode escape");
            uint32_t code = 0;
            for (int k = 1; k <= 4; ++k) {
              char c = p[k];
              code <<= 4;
              if (c >= '0' && c <= '9') code |= (uint32_t)(c - '0');
              else if (c >= 'a' && c <= 'f') code |= (uint32_t)(c - 'a' + 10);
              else if (c >= 'A' && c <= 'F') code |= (uint32_t)(c - 'A' + 10);
              else return fail("bad unicode escape");
            }
            p += 4;
            out.push_back((char)code);  // BMP only; fixture names are ASCII
            break;
          }
          default: return fail("bad escape");
        }
        ++p;
      } else {
        out.push_back(*p++);
      }
    }
    if (p >= e) return fail("unterminated string");
    ++p;  // closing quote
    return true;
  }
  bool parse_arr(JVal& v) {
    v.type = JVal::Arr;
    ++p;
    skip_ws();
    if (p < e && *p == ']') { ++p; return true; }
    for (;;) {
      JVal item;
      if (!parse(item)) return false;
      v.arr.push_back(std::move(item));
      skip_ws();
      if (p >= e) return fail("unterminated array");
      if (*p == ',') { ++p; continue; }
      if (*p == ']') { ++p; return true; }
      return fail("expected , or ]");
    }
  }
  bool parse_obj(JVal& v) {
    v.type = JVal::Obj;
    ++p;
    skip_ws();
    if (p < e && *p == '}') { ++p; return true; }
    for (;;) {
      skip_ws();
      std::string key;
      if (!parse_str(key)) return false;
      skip_ws();
      if (p >= e || *p != ':') return fail("expected :");
      ++p;
      JVal val;
      if (!parse(val)) return false;
      v.obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (p >= e) return fail("unterminated object");
      if (*p == ',') { ++p; continue; }
      if (*p == '}') { ++p; return true; }
      return fail("expected , or }");
    }
  }
};

std::string dirname(const std::string& path) {
  size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return ".";
  return path.substr(0, slash);
}

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty() || dir == ".") return name;
  return dir + "/" + name;
}

bool read_file(const std::string& path, std::string& out, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool jget_num(const JVal& o, const char* k, double& out, std::string& err) {
  const JVal* v = o.get(k);
  if (!v || v->type != JVal::Num) {
    err = std::string("missing or non-numeric ") + k;
    return false;
  }
  out = v->n;
  return true;
}

bool jget_str(const JVal& o, const char* k, std::string& out, std::string& err) {
  const JVal* v = o.get(k);
  if (!v || v->type != JVal::Str) {
    err = std::string("missing or non-string ") + k;
    return false;
  }
  out = v->s;
  return true;
}

const char* sample_to_key(CommissionSample s) {
  switch (s) {
    case kSampleStraightProbe: return "straight_probe";
    case kSampleElbow: return "elbow";
    case kSampleShortSleeve: return "short_sleeve";
  }
  return "straight_probe";
}

bool key_to_sample(const std::string& k, CommissionSample& out) {
  if (k == "straight_probe") { out = kSampleStraightProbe; return true; }
  if (k == "elbow") { out = kSampleElbow; return true; }
  if (k == "short_sleeve") { out = kSampleShortSleeve; return true; }
  return false;
}

const char* part_to_key(uint8_t p) {
  switch (p) {
    case kPartTip: return "tip";
    case kPartShaft: return "shaft";
    case kPartElbow: return "elbow";
    case kPartSleeve: return "sleeve";
  }
  return "tip";
}

bool key_to_part(const std::string& k, uint8_t& out) {
  if (k == "tip") { out = kPartTip; return true; }
  if (k == "shaft") { out = kPartShaft; return true; }
  if (k == "elbow") { out = kPartElbow; return true; }
  if (k == "sleeve") { out = kPartSleeve; return true; }
  return false;
}

std::string num(double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

}  // namespace

const char* commission_sample_name(CommissionSample s) {
  switch (s) {
    case kSampleStraightProbe: return "直探头";
    case kSampleElbow: return "弯头";
    case kSampleShortSleeve: return "短套管";
  }
  return "?";
}

bool load_commission(const char* path, Commission& out, std::string& err) {
  std::string text;
  if (!read_file(path, text, err)) return false;
  JParser jp{text.data(), text.data() + text.size()};
  JVal root;
  if (!jp.parse(root) || !jp.ok) {
    err = "JSON: " + jp.err;
    return false;
  }
  if (root.type != JVal::Obj) {
    err = "commission root must be an object";
    return false;
  }
  out = Commission();
  if (!jget_str(root, "id", out.id, err)) return false;
  if (root.get("part")) jget_str(root, "part", out.part_name, err);
  if (root.get("supersedes")) jget_str(root, "supersedes", out.supersedes, err);

  const JVal* samples = root.get("samples");
  if (samples && samples->type == JVal::Arr) {
    for (const JVal& s : samples->arr) {
      CommissionSample cs;
      if (s.type == JVal::Str && key_to_sample(s.s, cs))
        out.samples.push_back(cs);
    }
  }
  if (out.samples.empty())
    out.samples = {kSampleStraightProbe, kSampleElbow, kSampleShortSleeve};

  const JVal* params = root.get("params");
  if (params && params->type == JVal::Obj) {
    const JVal* v = params->get("required_gap");
    if (v && v->type == JVal::Num) out.params.required_gap = v->n;
    v = params->get("contact_eps");
    if (v && v->type == JVal::Num) out.params.contact_eps = v->n;
  }

  const JVal* probe = root.get("probe");
  if (probe && probe->type == JVal::Obj) {
    const JVal* markers = probe->get("markers");
    if (markers && markers->type == JVal::Arr) {
      for (const JVal& m : markers->arr) {
        if (m.type != JVal::Obj) continue;
        SweepMarker mk{0, 0, 0, kPartTip};
        double x = 0, y = 0, z = 0;
        if (!jget_num(m, "x", x, err) || !jget_num(m, "y", y, err) ||
            !jget_num(m, "z", z, err))
          return false;
        mk.x = x; mk.y = y; mk.z = z;
        std::string part_name = "tip";
        jget_str(m, "part", part_name, err);
        key_to_part(part_name, mk.part);
        out.probe.markers.push_back(mk);
      }
    }
    const JVal* clusters = probe->get("clusters");
    if (clusters && clusters->type == JVal::Arr) {
      for (const JVal& c : clusters->arr) {
        if (c.type != JVal::Obj) continue;
        SweepClusterBound b{0, 0, 0, 0};
        double x = 0, y = 0, z = 0, r = 0;
        if (!jget_num(c, "x", x, err) || !jget_num(c, "y", y, err) ||
            !jget_num(c, "z", z, err))
          return false;
        jget_num(c, "radius", r, err);
        b.cx = x; b.cy = y; b.cz = z; b.radius = r;
        out.probe.clusters.push_back(b);
      }
    }
    out.probe.finalize();
  }

  const JVal* traj = root.get("trajectory");
  if (traj && traj->type == JVal::Arr) {
    for (const JVal& pose : traj->arr) {
      if (pose.type != JVal::Obj) continue;
      SweepPose p{};
      double vals[7] = {0, 0, 0, 0, 0, 0, 1};
      const char* keys[7] = {"tx", "ty", "tz", "qx", "qy", "qz", "qw"};
      for (int k = 0; k < 7; ++k)
        if (!jget_num(pose, keys[k], vals[k], err)) return false;
      p.tx = vals[0]; p.ty = vals[1]; p.tz = vals[2];
      p.qx = vals[3]; p.qy = vals[4]; p.qz = vals[5]; p.qw = vals[6];
      out.trajectory.poses.push_back(p);
    }
  }

  const JVal* fixtures = root.get("fixtures");
  if (fixtures && fixtures->type == JVal::Arr) {
    std::string dir = dirname(path);
    for (const JVal& fx : fixtures->arr) {
      if (fx.type != JVal::Obj) continue;
      CommissionFixture f;
      double fid = 0;
      if (!jget_num(fx, "id", fid, err)) return false;
      f.fixture_id = (uint32_t)fid;
      jget_str(fx, "name", f.name, err);
      std::string file;
      if (!jget_str(fx, "surface", file, err)) return false;
      if (!load_samples(join_path(dir, file).c_str(), f.surface, err, nullptr))
        return false;
      out.fixtures.push_back(std::move(f));
    }
  }
  return true;
}

bool save_commission(const char* path, const Commission& c, std::string& err) {
  std::string dir = dirname(path);
  // Fixture surfaces are written as sidecars; embedded sample ids already
  // carry the fixture id in the top byte.
  for (const CommissionFixture& f : c.fixtures) {
    char file[256];
    std::snprintf(file, sizeof file, "_fixture_%u.samples.bin", f.fixture_id);
    if (!save_samples_binary(join_path(dir, file).c_str(), f.surface, err))
      return false;
  }

  std::ostringstream o;
  o << "{\n";
  o << "  \"id\": \"" << c.id << "\",\n";
  o << "  \"part\": \"" << c.part_name << "\",\n";
  if (!c.supersedes.empty())
    o << "  \"supersedes\": \"" << c.supersedes << "\",\n";
  o << "  \"samples\": [";
  for (size_t i = 0; i < c.samples.size(); ++i)
    o << (i ? ", " : "") << "\"" << sample_to_key(c.samples[i]) << "\"";
  o << "],\n";
  o << "  \"params\": { \"required_gap\": " << num(c.params.required_gap)
    << ", \"contact_eps\": " << num(c.params.contact_eps) << " },\n";

  o << "  \"probe\": {\n    \"markers\": [\n";
  for (size_t i = 0; i < c.probe.markers.size(); ++i) {
    const SweepMarker& m = c.probe.markers[i];
    o << "      { \"x\": " << num(m.x) << ", \"y\": " << num(m.y)
      << ", \"z\": " << num(m.z) << ", \"part\": \"" << part_to_key(m.part)
      << "\" }" << (i + 1 < c.probe.markers.size() ? "," : "") << "\n";
  }
  o << "    ],\n    \"clusters\": [\n";
  for (size_t i = 0; i < c.probe.clusters.size(); ++i) {
    const SweepClusterBound& b = c.probe.clusters[i];
    o << "      { \"x\": " << num(b.cx) << ", \"y\": " << num(b.cy)
      << ", \"z\": " << num(b.cz) << ", \"radius\": " << num(b.radius) << " }"
      << (i + 1 < c.probe.clusters.size() ? "," : "") << "\n";
  }
  o << "    ]\n  },\n";

  o << "  \"trajectory\": [\n";
  for (size_t i = 0; i < c.trajectory.poses.size(); ++i) {
    const SweepPose& p = c.trajectory.poses[i];
    o << "    { \"tx\": " << num(p.tx) << ", \"ty\": " << num(p.ty)
      << ", \"tz\": " << num(p.tz) << ", \"qx\": " << num(p.qx)
      << ", \"qy\": " << num(p.qy) << ", \"qz\": " << num(p.qz)
      << ", \"qw\": " << num(p.qw) << " }"
      << (i + 1 < c.trajectory.poses.size() ? "," : "") << "\n";
  }
  o << "  ],\n";

  o << "  \"fixtures\": [\n";
  for (size_t i = 0; i < c.fixtures.size(); ++i) {
    const CommissionFixture& f = c.fixtures[i];
    o << "    { \"id\": " << f.fixture_id << ", \"name\": \"" << f.name
      << "\", \"surface\": \"_fixture_" << f.fixture_id << ".samples.bin\" }"
      << (i + 1 < c.fixtures.size() ? "," : "") << "\n";
  }
  o << "  ]\n}\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    err = "cannot write " + std::string(path);
    return false;
  }
  out << o.str();
  if (!out) {
    err = "write failed " + std::string(path);
    return false;
  }
  return true;
}
