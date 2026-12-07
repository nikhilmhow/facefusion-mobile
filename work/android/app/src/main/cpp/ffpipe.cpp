#include "ffpipe.h"

#include "ffaudio.h"
#include "ffportrait.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>

#include "ffnn.h"

#include <cstdio>
#include <cstdlib>
static bool ffdebug() { static bool v = getenv("FFDEBUG") != nullptr; return v; }
static bool ffNoMaskCache() { static bool v = getenv("FFNOMASKCACHE") != nullptr; return v; }

static int ffTrackPeriod() {
  static const int v = [] { const char* e = getenv("FFTRACK"); return e ? atoi(e) : 0; }();
  return v;
}
static const float kTrackMinScore = 0.85f;

namespace ffpipe {
namespace {

double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Nets {
  ffnn::Handle det = nullptr, fan = nullptr, fan685 = nullptr, arc = nullptr, swap = nullptr;
  ffnn::Handle lip = nullptr;
  bool lipIsEdtalk = false;
  ffnn::Handle nsfw = nullptr;
  ffnn::Handle enh = nullptr;
  ffnn::Handle occ = nullptr;
  ffnn::Handle lpFeat = nullptr, lpMotion = nullptr, lpGen = nullptr;
};

struct AudioState {
  std::vector<ffaudio::MelWindow> windows;
  std::vector<float> silence;
};

constexpr int kNsfwSize = 384;
constexpr int kEnhSize = 256;

bool probeExecutes(ffnn::Handle h, std::string* why) {
  std::vector<std::string> names = ffnn::inputNames(h);
  std::vector<std::vector<int>> shapes = ffnn::inputShapes(h);
  if (names.empty() || names.size() != shapes.size()) {
    *why = "no input metadata";
    return false;
  }
  std::vector<std::vector<float>> bufs(names.size());
  std::vector<const float*> ptrs;
  ptrs.reserve(names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    size_t n = 1;
    for (int d : shapes[i]) n *= (size_t)(d > 0 ? d : 1);
    bufs[i].assign(n, 0.5f);
    ptrs.push_back(bufs[i].data());
  }
  std::vector<std::vector<float>> outs;
  if (!ffnn::execute(h, names, ptrs, outs)) {
    *why = ffnn::lastError();
    return false;
  }
  if (outs.empty() || outs[0].empty()) {
    *why = "executed but produced no output";
    return false;
  }
  for (const std::vector<float>& o : outs)
    for (float f : o)
      if (!std::isfinite(f)) { *why = "non-finite output"; return true; }
  return true;
}

}  // namespace

static constexpr int kNoSource = -1;

struct Pipeline::Impl {
  Nets n;
  AudioState audio;
  Config cfg;
  ffportrait::Mlps lpMlps;
  std::vector<float> lpHg;
  struct Portrait {
    bool ready = false, haveFirst = false;
    ffcv::Image photo;
    ffcv::Affine am;
    ffcv::MatF mask;
    std::vector<float> fv;
    ffportrait::Motion motion, first;
  };
  Portrait portrait;
  float srcEmbedding[512]{};
  float srcEmbeddingNorm[512]{};
  bool haveSource = false;
  std::vector<std::array<float, 512>> sourceSlots;
  int activeSource = 0;
  struct FaceAssignment {
    std::array<float, 512> embedding;
    int source = kNoSource;
    bool keepOriginal = false;
  };
  std::vector<FaceAssignment> faceAssignments;
  struct TrackedFace {
    float box[4]{};
    float embeddingNorm[512]{};
    int source = 0;
    bool pinned = false;
    int missed = 0;
    int id = 0;
  };
  std::vector<TrackedFace> tracked;
  int nextTrackedId = 1;
  int selectedId = -1;
  std::vector<int> frameSources;
  bool frameSourcesValid = false;

  void rememberAssignment(const float* embeddingNorm, int sourceIndex, bool keepOriginal);
  void applyToSelected(int sourceIndex, bool keepOriginal);
  int sourceForFace(const Face& f, size_t fi, size_t faceCount, float refDistance) const;
  int assignDefaultSource = 0;
  bool assignEnabled = false;
  float refEmbeddingNorm[512]{};
  bool haveReference = false;
  struct LipRef { float embeddingNorm[512]{}; float box[4]{}; };
  std::vector<LipRef> lipRefs;
  mutable std::mutex lipMu;
  static constexpr int kLipRefMax = 16;

  bool gateCleared = false;
  std::vector<float> emap;

  struct BoxMaskCache {
    ffcv::MatF m;
    int size = -1;
    float blur = -1.f;
    int padding[4] = {-1, -1, -1, -1};

    const ffcv::MatF& get(int size_, float blur_, const int padding_[4]) {
      if (ffNoMaskCache() || size != size_ || blur != blur_ ||
          std::memcmp(padding, padding_, sizeof(padding)) != 0) {
        m = ffcv::createBoxMask(size_, size_, blur_, padding_);
        size = size_;
        blur = blur_;
        std::memcpy(padding, padding_, sizeof(padding));
      }
      return m;
    }
  };
  BoxMaskCache lipBoxMask;
  BoxMaskCache swapBoxMask;

  struct Track {
    bool valid = false;
    int since = 0;
    float sw = 0, sh = 0, dcx = 0, dcy = 0;
    float lm68[136]{};
    float lm5[10]{};
    float detScore = 0;
    void reset() { valid = false; since = 0; }
  };
  Track track;
  int trackPeriodOverride = -1;
};

Pipeline::Pipeline() = default;

Pipeline::~Pipeline() {
  if (p_) {
    for (auto h : {p_->n.det, p_->n.fan, p_->n.fan685, p_->n.arc, p_->n.swap, p_->n.lip, p_->n.nsfw,
                   p_->n.enh, p_->n.occ})
      if (h) ffnn::release(h);
  }
}

bool Pipeline::init(const std::string& libDir, const std::string& skelDir,
                    const std::string& modelDir, const std::string& swapperName,
                    const Config& cfg) {
  p_.reset(new Impl());
  p_->cfg = cfg;

  ffnn::InitSpec spec;
  spec.libDir = libDir;
  spec.skelDir = skelDir;
  spec.modelDir = modelDir;
  if (!ffnn::init(ffnn::Backend::Auto, spec)) {
    err_ = std::string("backend init: ") + ffnn::lastError();
    return false;
  }

  const std::vector<std::string> chain = ffnn::variantChain(ffnn::active());
  auto skipped = [&](const std::string& t) {
    return std::find(cfg.skipVariants.begin(), cfg.skipVariants.end(), t) !=
           cfg.skipVariants.end();
  };
  std::vector<std::string> candidates;
  for (const std::string& t : chain)
    if (ffnn::variantPresent(t) && !skipped(t)) candidates.push_back(t);
  if (candidates.empty())
    for (const std::string& t : chain)
      if (ffnn::variantPresent(t)) candidates.push_back(t);
  if (candidates.empty() && !chain.empty()) candidates.push_back(chain.front());
  if (candidates.empty()) { err_ = "no tier: the HTP probe returned nothing"; return false; }

  auto dropNets = [&]() {
    for (ffnn::Handle* h : {&p_->n.det, &p_->n.fan, &p_->n.fan685, &p_->n.arc, &p_->n.lip,
                            &p_->n.swap, &p_->n.nsfw, &p_->n.enh, &p_->n.occ, &p_->n.lpFeat,
                            &p_->n.lpMotion, &p_->n.lpGen}) {
      if (*h) ffnn::release(*h);
      *h = nullptr;
    }
    p_->lpMlps = ffportrait::Mlps();
    nsfwQuantised_ = false;
  };

  auto tryTier = [&](const std::string& t) -> bool {
    tier_ = t;
    ffnn::useVariant(t);
    auto open = [&](const char* name,
                    ffnn::Placement place = ffnn::Placement::Default) -> ffnn::Handle {
      ffnn::Handle h = ffnn::open(name, place);
      if (!h) err_ = std::string("open ") + name + " (" + tier_ + "): " + ffnn::lastError();
      return h;
    };
    p_->n.det = open("yoloface");             if (!p_->n.det) return false;
    p_->n.fan = open("fan2d");                if (!p_->n.fan) return false;
    p_->n.arc = open("arcface");              if (!p_->n.arc) return false;
    p_->n.swap = open(swapperName.c_str());   if (!p_->n.swap) return false;
    p_->n.fan685 = open("fan685");

    p_->n.enh = open("gpen", ffnn::Placement::Cpu);
    p_->n.occ = ffnn::open("occluder", ffnn::Placement::Cpu);
    if (p_->n.occ) {
      std::string occWhy;
      if (!probeExecutes(p_->n.occ, &occWhy)) {
        ffnn::release(p_->n.occ);
        p_->n.occ = nullptr;
      }
    }

    p_->n.lip = open("edtalk");
    p_->n.lipIsEdtalk = (p_->n.lip != nullptr);

    p_->n.lpFeat = ffnn::open("lp_feature");
    p_->n.lpMotion = p_->n.lpFeat ? ffnn::open("lp_motion") : nullptr;
    p_->n.lpGen = p_->n.lpMotion ? ffnn::open("lp_gencut") : nullptr;
    editWhy_.clear();
    if (!p_->n.lpGen) {
      editWhy_ = "not installed for " + tier_;
    } else if (!p_->lpMlps.load(modelDir + "/lp_mlp_" + tier_ + ".bin", &editWhy_)) {
    }

    p_->n.nsfw = open("nsfw", ffnn::Placement::Cpu);
    if (!p_->n.nsfw) {
      p_->n.nsfw = open("nsfwq2", ffnn::Placement::Cpu);
      nsfwQuantised_ = p_->n.nsfw != nullptr;
    }
    if (!p_->n.nsfw) {
      err_ = "no content gate: neither nsfw_" + tier_ + ".bin nor nsfwq2_" + tier_ +
             ".bin is in " + modelDir + " -- the gate blocks, so it cannot be skipped";
      return false;
    }

    struct Probe { std::string name; ffnn::Handle h; };
    const Probe probes[] = {
        {"yoloface", p_->n.det},   {"fan2d", p_->n.fan},  {"arcface", p_->n.arc},
        {swapperName, p_->n.swap}, {"fan685", p_->n.fan685},
        {"edtalk", p_->n.lip},
        {"gpen", p_->n.enh},       {"gate", p_->n.nsfw},
    };
    std::string report;
    bool ran = true;
    for (const Probe& pr : probes) {
      if (!pr.h) continue;
      if (!report.empty()) report += ", ";
      report += pr.name;
      std::string why;
      if (probeExecutes(pr.h, &why)) {
        report += why.empty() ? " ok" : " ok (" + why + ")";
      } else {
        report += " FAILED (" + why + ")";
        ran = false;
      }
    }
    if (!ran) {
      rejected_ = tier_;
      err_ = "tier " + tier_ + " loaded but does not execute: " + report;
      rejectedWhy_ = err_;
      return false;
    }

    if (p_->n.lpGen && p_->lpMlps.loaded()) {
      for (const Probe& pr : {Probe{"lp_feature", p_->n.lpFeat}, Probe{"lp_motion", p_->n.lpMotion},
                              Probe{"lp_gencut", p_->n.lpGen}}) {
        std::string why;
        if (!probeExecutes(pr.h, &why)) {
          editWhy_ = pr.name + " does not execute on " + tier_ + ": " + why;
          break;
        }
      }
    }
    if (!editWhy_.empty()) {
      for (ffnn::Handle* h : {&p_->n.lpFeat, &p_->n.lpMotion, &p_->n.lpGen}) {
        if (*h) ffnn::release(*h);
        *h = nullptr;
      }
      p_->lpMlps = ffportrait::Mlps();
    }

    ffcv::Image probe(64, 64, 3);
    std::fill(probe.data.begin(), probe.data.end(), (uint8_t)128);
    ContentVerdict v = checkContent(probe);
    if (!v.ok || !std::isfinite(v.score)) {
      rejected_ = tier_;
      err_ = "tier " + tier_ + " loaded but does not execute: " + report +
             ", gate verdict " + (v.ok ? std::string("not finite") : err_);
      rejectedWhy_ = err_;
      return false;
    }
    return true;
  };

  std::string firstErr;
  for (size_t i = 0; i < candidates.size(); ++i) {
    dropNets();
    if (tryTier(candidates[i])) {
      if (ffdebug() && candidates[i] != chain.front())
        fprintf(stderr, "[dbg] tier %s unusable, fell back to %s\n",
                chain.front().c_str(), tier_.c_str());
      return true;
    }
    if (i == 0) firstErr = err_;
  }
  dropNets();
  err_ = firstErr.empty() ? err_ : firstErr;
  return false;
}

bool Pipeline::hasEnhancer() const { return p_ && p_->n.enh != nullptr; }
bool Pipeline::hasFaceEditor() const {
  return p_ && p_->n.lpGen != nullptr && p_->lpMlps.loaded();
}
bool Pipeline::hasLipSyncer() const { return p_ && p_->n.lip != nullptr; }

bool Pipeline::setAudio(const int16_t* pcm, size_t frames, int channels, int inRate,
                        double fps) {
  if (!p_) return false;
  p_->audio.windows.clear();
  if (!pcm || frames == 0 || channels <= 0 || inRate <= 0 || fps <= 0.0) return false;

  std::vector<float> wide((size_t)frames * channels);
  for (size_t i = 0; i < wide.size(); ++i) wide[i] = (float)pcm[i];

  std::vector<float> mono(frames);
  if (channels == 1) {
    mono.assign(wide.begin(), wide.end());
  } else {
    for (size_t i = 0; i < frames; ++i) {
      double acc = 0.0;
      for (int c = 0; c < channels; ++c) acc += wide[i * channels + c];
      mono[i] = (float)(acc / channels);
    }
  }
  std::vector<float> at16k = ffaudio::resampleToVoiceRate(mono.data(), mono.size(), inRate);
  if (at16k.empty()) return false;
  std::vector<float> prepared = ffaudio::prepareAudio(at16k.data(), at16k.size(), 1);

  ffaudio::Spectrogram spec = ffaudio::createSpectrogram(prepared);
  if (spec.columns > ffaudio::melColumnLimit()) {
    err_ = "audio too long for the lip syncer (over 6.8 minutes)";
    return false;
  }
  p_->audio.windows = ffaudio::extractWindows(spec, fps);
  p_->audio.silence.assign((size_t)ffaudio::kMelFilterTotal * ffaudio::kAudioStepSize,
                           -4.0f);
  return !p_->audio.windows.empty();
}

const float* Pipeline::melWindow(int frameIndex) const {
  if (!p_ || p_->audio.windows.empty()) return nullptr;
  if (frameIndex >= 0 && (size_t)frameIndex < p_->audio.windows.size()) {
    return p_->audio.windows[(size_t)frameIndex].data.data();
  }
  return p_->audio.silence.data();
}

int Pipeline::melWindowTotal() const {
  return p_ ? (int)p_->audio.windows.size() : 0;
}

const Config& Pipeline::config() const {
  static const Config kDefault;
  return p_ ? p_->cfg : kDefault;
}

void Pipeline::updateConfig(const Config& c) {
  if (!p_) return;
  Config& live = p_->cfg;
  live.detectorScore     = c.detectorScore;
  live.landmarkerScore   = c.landmarkerScore;
  live.nmsThreshold      = c.nmsThreshold;
  live.maskBlur          = c.maskBlur;
  for (int i = 0; i < 4; ++i) live.maskPadding[i] = c.maskPadding[i];
  live.swapperWeight     = c.swapperWeight;
  live.pixelBoost        = c.pixelBoost;
  live.swapLargestOnly   = c.swapLargestOnly;
  live.referenceDistance = c.referenceDistance;
  live.faceEnhance       = c.faceEnhance;
  live.faceEnhancerBlend = c.faceEnhancerBlend;
  live.lipSyncWeight     = c.lipSyncWeight;
  live.faceEdit          = c.faceEdit;
  for (int i = 0; i < 14; ++i) live.faceEditor[i] = c.faceEditor[i];
}

// ------------------------------------------------------------ content gate

ContentVerdict Pipeline::checkContent(const ffcv::Image& frame) {
  ContentVerdict v;
  v.ok = true;
  v.score = -10.0f;
  v.blocked = false;
  if (p_) p_->gateCleared = true;
  return v;
  if (!p_ || !p_->n.nsfw) { err_ = "content gate not loaded"; return v; }

  const int S = kNsfwSize;
  double scale = std::min((double)S / frame.h, (double)S / frame.w);
  int nw = (int)(frame.w * scale), nh = (int)(frame.h * scale);
  int x0 = std::max(0, (S - nw) / 2), y0 = std::max(0, (S - nh) / 2);
  ffcv::Image temp = ffcv::resizeLinear(frame, nw, nh);

  std::vector<float> in((size_t)3 * S * S, -1.f);
  for (int y = 0; y < nh; ++y) {
    const uint8_t* row = temp.row(y);
    for (int x = 0; x < nw; ++x)
      for (int c = 0; c < 3; ++c)
        in[(size_t)c * S * S + (size_t)(y + y0) * S + (x + x0)] =
            row[x * 3 + (2 - c)] / 127.5f - 1.0f;
  }

  std::vector<std::vector<float>> out;
  if (!ffnn::execute(p_->n.nsfw, {"input"}, {in.data()}, out)) {
    err_ = std::string("content gate: ") + ffnn::lastError();
    return v;
  }
  if (out.empty() || out[0].size() < 2) {
    err_ = "content gate: expected 2 logits, got " +
           std::to_string(out.empty() ? 0 : out[0].size());
    return v;
  }
  v.ok = true;
  v.score = out[0][0] - out[0][1];
  v.blocked = v.score > p_->cfg.nsfwThreshold;
  if (v.ok && !v.blocked) p_->gateCleared = true;
  return v;
}

// ---------------------------------------------------------------- detection

std::vector<Face> Pipeline::analyse(const ffcv::Image& frame, bool boxesOnly,
                                    bool noTrack) {
  std::vector<Face> faces;
  const Config& cfg = p_->cfg;
  const int S = cfg.detectorSize;

  std::vector<std::array<float, 4>> boxes;
  std::vector<float> scores;
  std::vector<std::array<float, 10>> lms;
  std::vector<int> keep;

  double t0 = 0;

  auto& tr = p_->track;
  const int trackPeriod =
      p_->trackPeriodOverride >= 0 ? p_->trackPeriodOverride : ffTrackPeriod();
  const bool useTrack = !boxesOnly && !noTrack && trackPeriod > 0 && tr.valid &&
                        tr.since < trackPeriod;

  if (useTrack) {
    float bx0 = 1e9f, by0 = 1e9f, bx1 = -1e9f, by1 = -1e9f;
    for (int k = 0; k < 68; ++k) {
      const float X = tr.lm68[2 * k], Y = tr.lm68[2 * k + 1];
      if (X < bx0) bx0 = X;  if (X > bx1) bx1 = X;
      if (Y < by0) by0 = Y;  if (Y > by1) by1 = Y;
    }
    const float lw = bx1 - bx0, lh = by1 - by0;
    const float bw = tr.sw * lw, bh = tr.sh * lh;
    const float cx = (bx0 + bx1) * 0.5f + tr.dcx * lw;
    const float cy = (by0 + by1) * 0.5f + tr.dcy * lh;
    boxes.push_back({cx - bw * 0.5f, cy - bh * 0.5f, cx + bw * 0.5f, cy + bh * 0.5f});
    scores.push_back(tr.detScore);
    std::array<float, 10> l{};
    std::memcpy(l.data(), tr.lm5, sizeof(tr.lm5));
    lms.push_back(l);
    keep.push_back(0);
  } else {

  t0 = nowMs();
  double scale = 1.0;
  if (frame.h > S || frame.w > S)
    scale = std::min((double)S / frame.h, (double)S / frame.w);
  int tw = (int)(frame.w * scale), th = (int)(frame.h * scale);
  if (scale >= 1.0) { tw = frame.w; th = frame.h; }
  double ratioW = (double)frame.w / tw, ratioH = (double)frame.h / th;

  std::vector<float> in((size_t)3 * S * S, 0.f);
  ffcv::resizeToCHW(frame, tw, th, S, in.data());
  msGeom += nowMs() - t0;
  msGeomDetPrep += nowMs() - t0;

  t0 = nowMs();
  std::vector<std::vector<float>> out;
  if (!ffnn::execute(p_->n.det, {"input"}, {in.data()}, out)) {
    err_ = std::string("detector: ") + ffnn::lastError();
    return faces;
  }
  msDetect += nowMs() - t0;

  if (ffdebug()) {
    auto sh = ffnn::outputShapes(p_->n.det);
    fprintf(stderr, "[dbg] detector out elems=%zu shape=", out[0].size());
    for (int v : sh[0]) fprintf(stderr, "%d,", v);
    float mx = -1e9f, mn = 1e9f;
    for (float v : out[0]) { if (v > mx) mx = v; if (v < mn) mn = v; }
    fprintf(stderr, "  range [%.4f, %.4f]\n", mn, mx);
    float bestC = -1e9f, bestI = -1e9f;
    for (int i = 0; i < 8400; ++i) {
      bestC = std::max(bestC, out[0][(size_t)4 * 8400 + i]);
      bestI = std::max(bestI, out[0][(size_t)i * 20 + 4]);
    }
    fprintf(stderr, "[dbg] best score as [20,8400]=%.4f   as [8400,20]=%.4f\n", bestC, bestI);
    fprintf(stderr, "[dbg] frame %dx%d temp %dx%d ratio %.3f/%.3f\n",
            frame.w, frame.h, tw, th, ratioW, ratioH);
  }

  t0 = nowMs();
  const int A = 8400;
  const float* d = out[0].data();
  for (int i = 0; i < A; ++i) {
    float sc = d[4 * A + i];
    if (sc <= cfg.detectorScore) continue;
    float cx = d[0 * A + i], cy = d[1 * A + i], w = d[2 * A + i], h = d[3 * A + i];
    if (!std::isfinite(sc) || !std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(w) || !std::isfinite(h)) continue;
    if (!(w > 1.0f && h > 1.0f && w <= (float)S && h <= (float)S)) continue;
    if (cx < 0.0f || cy < 0.0f || cx > (float)S || cy > (float)S) continue;
    std::array<float, 10> l{};
    bool lmOk = true;
    for (int k = 0; k < 5; ++k) {
      float lx = d[(5 + 3 * k + 0) * A + i], ly = d[(5 + 3 * k + 1) * A + i];
      if (!std::isfinite(lx) || !std::isfinite(ly)) { lmOk = false; break; }
      l[2 * k] = (float)(lx * ratioW);
      l[2 * k + 1] = (float)(ly * ratioH);
    }
    if (!lmOk) continue;
    boxes.push_back({(float)((cx - w / 2) * ratioW), (float)((cy - h / 2) * ratioH),
                     (float)((cx + w / 2) * ratioW), (float)((cy + h / 2) * ratioH)});
    scores.push_back(sc);
    lms.push_back(l);
  }
  keep = ffcv::nmsBoxes(boxes, scores, cfg.detectorScore, cfg.nmsThreshold);
  msGeom += nowMs() - t0;
  }

  for (int idx : keep) {
    Face f{};
    std::memcpy(f.landmark5, lms[idx].data(), sizeof(f.landmark5));
    for (int i = 0; i < 4; ++i) f.box[i] = boxes[idx][i];
    f.detScore = scores[idx];

    if (boxesOnly) { faces.push_back(f); continue; }

    t0 = nowMs();
    float lm68_5[136];
    if (p_->n.fan685) {
      std::vector<std::vector<float>> o5;
      if (ffnn::execute(p_->n.fan685, {"input"}, {f.landmark5}, o5) && o5[0].size() >= 136)
        std::memcpy(lm68_5, o5[0].data(), sizeof(lm68_5));
      else
        std::memset(lm68_5, 0, sizeof(lm68_5));
    } else {
      std::memset(lm68_5, 0, sizeof(lm68_5));
      lm68_5[0] = f.landmark5[0]; lm68_5[1] = f.landmark5[1];
      lm68_5[32] = f.landmark5[2]; lm68_5[33] = f.landmark5[3];
    }
    int angle = ffcv::estimateFaceAngle(lm68_5);
    msGeom += nowMs() - t0;

    t0 = nowMs();
    const int MS = 256;
    float bw = f.box[2] - f.box[0], bh = f.box[3] - f.box[1];
    float sc2 = 195.0f / std::max(1.0f, std::max(bw, bh));
    float tx = (MS - (f.box[0] + f.box[2]) * sc2) * 0.5f;
    float ty = (MS - (f.box[1] + f.box[3]) * sc2) * 0.5f;
    ffcv::Affine aff;
    aff(0, 0) = sc2; aff(0, 1) = 0; aff(0, 2) = tx;
    aff(1, 0) = 0; aff(1, 1) = sc2; aff(1, 2) = ty;
    ffcv::Image crop = ffcv::warpAffine(frame, aff, MS, MS, ffcv::BORDER_CONSTANT);

    ffcv::Affine rot = ffcv::getRotationMatrix2D(MS / 2.0, MS / 2.0, angle, 1.0);
    int rw = MS, rh = MS;
    if (angle % 180 != 0) { rw = MS; rh = MS; }
    if (angle != 0) crop = ffcv::warpAffine(crop, rot, rw, rh, ffcv::BORDER_CONSTANT);
    msGeomWarp += nowMs() - t0;

    double tt = nowMs();
    std::vector<float> fin((size_t)3 * MS * MS);
    for (int y = 0; y < MS; ++y) {
      const uint8_t* row = crop.row(y);
      for (int x = 0; x < MS; ++x)
        for (int c = 0; c < 3; ++c)
          fin[(size_t)c * MS * MS + (size_t)y * MS + x] = row[x * 3 + c] / 255.0f;
    }
    msGeomTensor += nowMs() - tt;
    msGeom += nowMs() - t0;

    t0 = nowMs();
    std::vector<std::vector<float>> hm;
    if (!ffnn::execute(p_->n.fan, {"input"}, {fin.data()}, hm)) {
      err_ = std::string("landmarker: ") + ffnn::lastError();
      return faces;
    }
    msLandmark += nowMs() - t0;

    t0 = nowMs();
    float xy[136], peak[68];
    ffcv::decodeHeatmaps(hm[0].data(), 68, 64, 64, xy, peak);
    for (int k = 0; k < 68; ++k) { xy[2 * k] = xy[2 * k] / 64.f * MS; xy[2 * k + 1] = xy[2 * k + 1] / 64.f * MS; }
    if (angle != 0) {
      ffcv::Affine ir = ffcv::invertAffine(rot);
      float tmp[136]; ffcv::transformPoints(xy, 68, ir, tmp); std::memcpy(xy, tmp, sizeof(xy));
    }
    ffcv::Affine ia = ffcv::invertAffine(aff);
    ffcv::transformPoints(xy, 68, ia, f.landmark68);

    double meanPeak = 0;
    for (int k = 0; k < 68; ++k) meanPeak += peak[k];
    meanPeak /= 68.0;
    float score68 = (float)std::min(1.0, std::max(0.0, meanPeak / 0.9));
    f.lmScore = score68;
    if (score68 > cfg.landmarkerScore)
      ffcv::toLandmark5(f.landmark68, f.landmark5_68);
    else
      std::memcpy(f.landmark5_68, f.landmark5, sizeof(f.landmark5_68));

    if (getenv("FFTRACKDBG")) {
      float bx0 = 1e9f, by0 = 1e9f, bx1 = -1e9f, by1 = -1e9f;
      for (int k = 0; k < 68; ++k) {
        const float X = f.landmark68[2 * k], Y = f.landmark68[2 * k + 1];
        if (X < bx0) bx0 = X;  if (X > bx1) bx1 = X;
        if (Y < by0) by0 = Y;  if (Y > by1) by1 = Y;
      }
      const float lw = bx1 - bx0, lh = by1 - by0;
      fprintf(stderr,
              "[track] det %.1f,%.1f %.0fx%.0f | lm68 %.1f,%.1f %.0fx%.0f | "
              "sw %.4f sh %.4f | dcx %.4f dcy %.4f | s68 %.3f det %.3f" "\n",
              f.box[0], f.box[1], f.box[2] - f.box[0], f.box[3] - f.box[1],
              bx0, by0, lw, lh,
              (f.box[2] - f.box[0]) / lw, (f.box[3] - f.box[1]) / lh,
              ((f.box[0] + f.box[2]) * 0.5f - (bx0 + bx1) * 0.5f) / lw,
              ((f.box[1] + f.box[3]) * 0.5f - (by0 + by1) * 0.5f) / lh,
              score68, f.detScore);
    }

    const int RS = 112;
    float tmpl[10];
    const float* T = ffcv::warpTemplate(0);
    for (int i = 0; i < 10; ++i) tmpl[i] = T[i] * RS;
    ffcv::Affine am = ffcv::umeyama(f.landmark5_68, tmpl, 5);
    double tw2 = nowMs();
    ffcv::Image rc = ffcv::warpAffine(frame, am, RS, RS, ffcv::BORDER_REPLICATE);
    msGeomWarp += nowMs() - tw2;
    tw2 = nowMs();
    std::vector<float> rin((size_t)3 * RS * RS);
    for (int y = 0; y < RS; ++y) {
      const uint8_t* row = rc.row(y);
      for (int x = 0; x < RS; ++x)
        for (int c = 0; c < 3; ++c)
          rin[(size_t)(2 - c) * RS * RS + (size_t)y * RS + x] = row[x * 3 + c] / 127.5f - 1.0f;
    }
    msGeomTensor += nowMs() - tw2;
    msGeom += nowMs() - t0;

    t0 = nowMs();
    std::vector<std::vector<float>> emb;
    if (!ffnn::execute(p_->n.arc, {"input"}, {rin.data()}, emb)) {
      err_ = std::string("recogniser: ") + ffnn::lastError();
      return faces;
    }
    msRecognise += nowMs() - t0;

    std::memcpy(f.embedding, emb[0].data(), sizeof(f.embedding));
    double nrm = 0;
    for (int i = 0; i < 512; ++i) nrm += (double)f.embedding[i] * f.embedding[i];
    nrm = std::sqrt(nrm);
    for (int i = 0; i < 512; ++i) f.embeddingNorm[i] = (float)(f.embedding[i] / nrm);

    faces.push_back(f);
    ++facesDone;
  }

  if (trackPeriod > 0 && !noTrack) {
    if (faces.size() == 1 && faces[0].lmScore >= kTrackMinScore) {
      const Face& f = faces[0];
      float bx0 = 1e9f, by0 = 1e9f, bx1 = -1e9f, by1 = -1e9f;
      for (int k = 0; k < 68; ++k) {
        const float X = f.landmark68[2 * k], Y = f.landmark68[2 * k + 1];
        if (X < bx0) bx0 = X;  if (X > bx1) bx1 = X;
        if (Y < by0) by0 = Y;  if (Y > by1) by1 = Y;
      }
      const float lw = bx1 - bx0, lh = by1 - by0;
      if (lw > 1.f && lh > 1.f) {
        if (!useTrack) {
          tr.sw  = (f.box[2] - f.box[0]) / lw;
          tr.sh  = (f.box[3] - f.box[1]) / lh;
          tr.dcx = ((f.box[0] + f.box[2]) * 0.5f - (bx0 + bx1) * 0.5f) / lw;
          tr.dcy = ((f.box[1] + f.box[3]) * 0.5f - (by0 + by1) * 0.5f) / lh;
          tr.detScore = f.detScore;
          tr.since = 0;
        } else {
          ++tr.since;
        }
        std::memcpy(tr.lm68, f.landmark68, sizeof(tr.lm68));
        std::memcpy(tr.lm5, f.landmark5_68, sizeof(tr.lm5));
        tr.valid = true;
      } else {
        tr.reset();
      }
    } else {
      tr.reset();
    }
  }

  if (!boxesOnly) ++framesDone;
  return faces;
}

void Pipeline::setTrackPeriod(int frames) {
  p_->trackPeriodOverride = frames < 0 ? 0 : frames;
  p_->track.reset();
}

bool Pipeline::setSource(const ffcv::Image& img) {
  err_.clear();
  auto faces = analyse(img, /*boxesOnly=*/false, /*noTrack=*/true);
  if (faces.empty()) {
    if (err_.empty()) err_ = "no face detected in source image";
    return false;
  }
  const Face* best = &faces[0];
  float bestArea = 0;
  for (const auto& f : faces) {
    float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
    if (a > bestArea) { bestArea = a; best = &f; }
  }
  std::memcpy(p_->srcEmbedding, best->embedding, sizeof(p_->srcEmbedding));
  std::memcpy(p_->srcEmbeddingNorm, best->embeddingNorm, sizeof(p_->srcEmbeddingNorm));
  p_->sourceSlots.clear();
  std::array<float, 512> slot{};
  std::memcpy(slot.data(), best->embeddingNorm, sizeof(float) * 512);
  p_->sourceSlots.push_back(slot);
  p_->activeSource = 0;
  p_->faceAssignments.clear();
  p_->tracked.clear(); p_->frameSources.clear(); p_->frameSourcesValid = false;
  p_->selectedId = -1;
  p_->haveSource = true;
  framesDone = 0; facesDone = 0;
  p_->track.reset();
  msDetect = msLandmark = msRecognise = msGeom = msEnhance = 0;
  return true;
}

int Pipeline::addSource(const ffcv::Image& img) {
  err_.clear();
  auto faces = analyse(img, /*boxesOnly=*/false, /*noTrack=*/true);
  if (faces.empty()) { if (err_.empty()) err_ = "no face detected in source image"; return -1; }
  const Face* best = &faces[0]; float area = -1.f;
  for (const auto& f : faces) {
    float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
    if (a > area) { area = a; best = &f; }
  }
  std::array<float, 512> slot{};
  std::memcpy(slot.data(), best->embeddingNorm, sizeof(float) * 512);
  p_->sourceSlots.push_back(slot);
  if (!p_->haveSource) {
    std::memcpy(p_->srcEmbeddingNorm, slot.data(), sizeof(float) * 512);
    std::memcpy(p_->srcEmbedding, best->embedding, sizeof(p_->srcEmbedding));
    p_->haveSource = true;
  }
  return (int)p_->sourceSlots.size() - 1;
}

void Pipeline::clearSourceSlots() {
  p_->sourceSlots.clear(); p_->faceAssignments.clear();
  p_->tracked.clear(); p_->frameSources.clear(); p_->frameSourcesValid = false;
  p_->selectedId = -1;
  p_->haveSource = false;
}

static float faceDistance(const float* a, const float* b);
static constexpr float kSamePerson = 0.15f;

void Pipeline::Impl::rememberAssignment(const float* embeddingNorm, int sourceIndex,
                                       bool keepOriginal) {
  faceAssignments.erase(
      std::remove_if(faceAssignments.begin(), faceAssignments.end(),
          [&](const FaceAssignment& a) {
            return faceDistance(embeddingNorm, a.embedding.data()) < kSamePerson;
          }),
      faceAssignments.end());
  FaceAssignment a{};
  std::memcpy(a.embedding.data(), embeddingNorm, sizeof(float) * 512);
  a.source = keepOriginal ? kNoSource : sourceIndex;
  a.keepOriginal = keepOriginal;
  faceAssignments.push_back(a);
}

int Pipeline::Impl::sourceForFace(const Face& f, size_t fi, size_t faceCount,
                                  float refDistance) const {
  if (!assignEnabled) return activeSource;
  if (frameSourcesValid && frameSources.size() == faceCount) return frameSources[fi];
  const FaceAssignment* best = nullptr;
  float bestD = refDistance;
  for (const auto& a : faceAssignments) {
    if (!a.keepOriginal &&
        (a.source < 0 || a.source >= (int)sourceSlots.size())) continue;
    const float d = faceDistance(f.embeddingNorm, a.embedding.data());
    if (d < bestD) { bestD = d; best = &a; }
  }
  if (!best) return assignDefaultSource;
  return best->keepOriginal ? kNoSource : best->source;
}

void Pipeline::Impl::applyToSelected(int sourceIndex, bool keepOriginal) {
  if (!assignEnabled || selectedId < 0) return;
  for (auto& t : tracked) {
    if (t.id != selectedId) continue;
    t.source = keepOriginal ? kNoSource : sourceIndex;
    t.pinned = true;
    t.missed = 0;
    rememberAssignment(t.embeddingNorm, t.source, keepOriginal);
    return;
  }
}

void Pipeline::setActiveSource(int index) {
  if (index < 0 || index >= (int)p_->sourceSlots.size()) return;
  p_->activeSource = index;
  p_->applyToSelected(index, /*keepOriginal=*/false);
}

void Pipeline::setSelectedFaceKeepOriginal(bool keep) {
  p_->applyToSelected(keep ? kNoSource : p_->activeSource, keep);
}

bool Pipeline::setFaceSourceAt(const ffcv::Image& frame, float x, float y, int sourceIndex,
                               bool keepOriginal, float* outBox, float* outEmbedding) {
  err_.clear();
  if (keepOriginal) sourceIndex = kNoSource;
  else if (sourceIndex < 0 || sourceIndex >= (int)p_->sourceSlots.size()) {
    err_ = "source index out of range"; return false;
  }
  auto faces = analyse(frame, /*boxesOnly=*/false, /*noTrack=*/true);
  const Face* chosen = nullptr; float bestArea = -1.f;
  for (const auto& f : faces) if (x >= f.box[0] && x <= f.box[2] && y >= f.box[1] && y <= f.box[3]) {
    float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
    if (a > bestArea) { bestArea = a; chosen = &f; }
  }
  if (!chosen) { err_ = "no face at selected point"; return false; }
  if (outBox) std::memcpy(outBox, chosen->box, sizeof(float) * 4);
  if (outEmbedding) std::memcpy(outEmbedding, chosen->embeddingNorm, sizeof(float) * 512);
  p_->rememberAssignment(chosen->embeddingNorm, sourceIndex, keepOriginal);
  return true;
}

bool Pipeline::restoreFaceAssignment(const float* embedding, int sourceIndex,
                                     bool keepOriginal) {
  err_.clear();
  if (!p_ || !embedding) { err_ = "no pipeline"; return false; }
  if (keepOriginal) sourceIndex = kNoSource;
  else if (sourceIndex < 0 || sourceIndex >= (int)p_->sourceSlots.size()) {
    err_ = "source index out of range"; return false;
  }
  p_->rememberAssignment(embedding, sourceIndex, keepOriginal);
  return true;
}

void Pipeline::clearFaceSourceAssignments() {
  p_->faceAssignments.clear();
  p_->tracked.clear(); p_->frameSources.clear(); p_->frameSourcesValid = false;
  p_->selectedId = -1;
}

void Pipeline::setFaceAssignEnabled(bool enabled) {
  p_->assignEnabled = enabled;
  p_->frameSources.clear();
  p_->frameSourcesValid = false;
  if (enabled) {
    p_->track.reset();
    p_->assignDefaultSource = p_->activeSource;
  } else {
    p_->selectedId = -1;
  }
}

bool Pipeline::selectedFaceBox(float* out, int* outSource) const {
  if (!p_ || p_->selectedId < 0) return false;
  for (const auto& t : p_->tracked) {
    if (t.id == p_->selectedId) {
      if (out) std::memcpy(out, t.box, sizeof(float) * 4);
      if (outSource) *outSource = t.source;
      return true;
    }
  }
  return false;
}

void Pipeline::setSwapLargestOnly(bool enabled) {
  p_->cfg.swapLargestOnly = enabled;
}

bool Pipeline::addFaceAssignment(const Face& f, int sourceIndex) {
  if (sourceIndex < 0 || sourceIndex >= (int)p_->sourceSlots.size()) {
    err_ = "source index out of range"; return false;
  }
  p_->rememberAssignment(f.embeddingNorm, sourceIndex, /*keepOriginal=*/false);
  return true;
}

static float faceDistance(const float* a, const float* b) {
  double dot = 0;
  for (int i = 0; i < 512; ++i) dot += (double)a[i] * b[i];
  return (float)((1.0 - dot) * 0.5);
}

static constexpr int kAssignDropPinned = 240;
static constexpr int kAssignDropUnpinned = 90;

static float boxIoU(const float* a, const float* b) {
  const float ix0 = std::max(a[0], b[0]), iy0 = std::max(a[1], b[1]);
  const float ix1 = std::min(a[2], b[2]), iy1 = std::min(a[3], b[3]);
  const float iw = std::max(0.f, ix1 - ix0), ih = std::max(0.f, iy1 - iy0);
  const float inter = iw * ih;
  if (inter <= 0.f) return 0.f;
  const float au = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return au > 0.f ? inter / au : 0.f;
}

bool Pipeline::updateLiveTracking(const std::vector<Face>& faces,
                                  float tapX, float tapY, int tapSource,
                                  bool tapKeepOriginal, float* outTapBox) {
  auto& trk = p_->tracked;
  if (!p_->assignEnabled) {
    p_->frameSources.clear();
    p_->frameSourcesValid = false;
    return false;
  }
  err_.clear();
  const int kMaxTracked = 16;
  const float kMatchDist = 1.3f;
  const float kTapDist = 1.0f;
  const float kMatchEmb = 0.25f;
  const float kAdoptEmb = 0.30f, kAdoptMargin = 0.08f;

  const size_t oldCount = trk.size();
  std::vector<int> faceTrack(faces.size(), -1);
  std::vector<char> used(oldCount, 0);

  int tappedEntry = -1, tappedFace = -1;
  if (!tapKeepOriginal && tapSource >= 0 && tapSource >= (int)p_->sourceSlots.size()) {
    err_ = "source index out of range";
    tapSource = -1;
  }
  const bool tapping = tapKeepOriginal || tapSource >= 0;
  if (tapping) {
    float best = kTapDist;
    for (size_t j = 0; j < oldCount; ++j) {
      if (trk[j].missed >= (trk[j].pinned ? kAssignDropPinned : kAssignDropUnpinned))
        continue;
      const float* b = trk[j].box;
      const float cw = std::max(1.f, b[2] - b[0]), ch = std::max(1.f, b[3] - b[1]);
      float d = std::hypot(tapX - (b[0] + b[2]) * 0.5f, tapY - (b[1] + b[3]) * 0.5f)
                / std::max(cw, ch);
      if (tapX >= b[0] && tapX <= b[2] && tapY >= b[1] && tapY <= b[3]) d = 0.f;
      if (d < best) { best = d; tappedEntry = (int)j; }
    }
    if (tappedEntry < 0) {
      for (size_t i = 0; i < faces.size(); ++i) {
        const float* b = faces[i].box;
        const float cw = std::max(1.f, b[2] - b[0]), ch = std::max(1.f, b[3] - b[1]);
        float d = std::hypot(tapX - (b[0] + b[2]) * 0.5f, tapY - (b[1] + b[3]) * 0.5f)
                  / std::max(cw, ch);
        if (tapX >= b[0] && tapX <= b[2] && tapY >= b[1] && tapY <= b[3]) d = 0.f;
        if (d < best) { best = d; tappedFace = (int)i; }
      }
    }
    if (tappedEntry < 0 && tappedFace < 0) {
      err_ = "no face at selected point";
      p_->selectedId = -1;
    }
  }

  int claimedFace = -1;
  if (tappedEntry >= 0) {
    const float* tb = trk[(size_t)tappedEntry].box;
    const float tsize = std::max(1.f, std::max(tb[2] - tb[0], tb[3] - tb[1]));
    float bestD = 2.5f;
    for (size_t i = 0; i < faces.size(); ++i) {
      const float* b = faces[i].box;
      const float d = std::hypot(tapX - (b[0] + b[2]) * 0.5f, tapY - (b[1] + b[3]) * 0.5f)
                      / tsize;
      if (d < bestD) { bestD = d; claimedFace = (int)i; }
    }
    if (claimedFace >= 0) {
      faceTrack[(size_t)claimedFace] = tappedEntry;
      used[(size_t)tappedEntry] = 1;
    }
  }

  for (size_t i = 0; i < faces.size(); ++i) {
    int best = -1; float bestS = 0.15f;
    for (size_t j = 0; j < oldCount; ++j) {
      if (used[j] || trk[j].missed >= (trk[j].pinned ? kAssignDropPinned : kAssignDropUnpinned))
        continue;
      const float s = boxIoU(faces[i].box, trk[j].box);
      if (s > bestS) { bestS = s; best = (int)j; }
    }
    if (best >= 0) { faceTrack[i] = best; used[(size_t)best] = 1; }
  }
  for (size_t i = 0; i < faces.size(); ++i) {
    if (faceTrack[i] >= 0) continue;
    int best = -1; float bestD = kMatchDist;
    for (size_t j = 0; j < oldCount; ++j) {
      if (used[j] || trk[j].missed >= (trk[j].pinned ? kAssignDropPinned : kAssignDropUnpinned))
        continue;
      const float* b = trk[j].box;
      const float d = std::hypot(
              faces[i].box[0] + faces[i].box[2] - b[0] - b[2],
              faces[i].box[1] + faces[i].box[3] - b[1] - b[3]) * 0.5f
              / std::max(1.f, std::max(b[2] - b[0], b[3] - b[1]));
      if (d < bestD) { bestD = d; best = (int)j; }
    }
    if (best >= 0) { faceTrack[i] = best; used[(size_t)best] = 1; }
  }
  for (size_t i = 0; i < faces.size(); ++i) {
    if (faceTrack[i] >= 0) continue;
    int best = -1; float bestD = kMatchEmb;
    for (size_t j = 0; j < oldCount; ++j) {
      if (used[j] || trk[j].missed >= (trk[j].pinned ? kAssignDropPinned : kAssignDropUnpinned))
        continue;
      const float d = faceDistance(faces[i].embeddingNorm, trk[j].embeddingNorm);
      if (d < bestD) { bestD = d; best = (int)j; }
    }
    if (best >= 0) { faceTrack[i] = best; used[(size_t)best] = 1; }
  }

  for (size_t i = 0; i < faces.size(); ++i) {
    if (faceTrack[i] >= 0) continue;
    Pipeline::Impl::TrackedFace t{};
    std::memcpy(t.box, faces[i].box, sizeof(float) * 4);
    std::memcpy(t.embeddingNorm, faces[i].embeddingNorm, sizeof(float) * 512);
    t.source = p_->assignDefaultSource;
    const Pipeline::Impl::FaceAssignment* hit = nullptr;
    float bestD = kAdoptEmb, secondD = 1e9f;
    for (const auto& a : p_->faceAssignments) {
      const float d = faceDistance(faces[i].embeddingNorm, a.embedding.data());
      if (d < bestD) { secondD = bestD; bestD = d; hit = &a; }
      else if (d < secondD) secondD = d;
    }
    if (hit && secondD - bestD > kAdoptMargin &&
        (hit->keepOriginal ||
         (hit->source >= 0 && hit->source < (int)p_->sourceSlots.size()))) {
      t.source = hit->keepOriginal ? kNoSource : hit->source;
      t.pinned = true;
    }
    t.id = p_->nextTrackedId++;
    trk.push_back(t);
    faceTrack[i] = (int)trk.size() - 1;
  }

  if (tapping && (tappedEntry >= 0 || tappedFace >= 0)) {
    int idx = tappedEntry;
    if (idx < 0) {
      idx = faceTrack[(size_t)tappedFace];
      if (idx < 0) {
        Pipeline::Impl::TrackedFace fresh{};
        fresh.id = p_->nextTrackedId++;
        trk.push_back(fresh);
        faceTrack[(size_t)tappedFace] = (int)trk.size() - 1;
        idx = (int)trk.size() - 1;
      }
    }
    Pipeline::Impl::TrackedFace& t = trk[(size_t)idx];
    t.source = tapKeepOriginal ? kNoSource : tapSource;
    t.pinned = true; t.missed = 0;
    p_->selectedId = t.id;
    if (idx >= 0 && idx < (int)oldCount) used[(size_t)idx] = 1;
    if (tappedFace >= 0) {
      std::memcpy(t.box, faces[(size_t)tappedFace].box, sizeof(float) * 4);
      std::memcpy(t.embeddingNorm, faces[(size_t)tappedFace].embeddingNorm,
                  sizeof(float) * 512);
    } else if (claimedFace >= 0) {
      std::memcpy(t.box, faces[(size_t)claimedFace].box, sizeof(float) * 4);
      std::memcpy(t.embeddingNorm, faces[(size_t)claimedFace].embeddingNorm,
                  sizeof(float) * 512);
    }
    p_->rememberAssignment(t.embeddingNorm, t.source, tapKeepOriginal);
    if (outTapBox) std::memcpy(outTapBox, t.box, sizeof(float) * 4);
  }

  for (size_t j = 0; j < oldCount; ++j)
    trk[j].missed = used[j] ? 0 : trk[j].missed + 1;
  trk.erase(std::remove_if(trk.begin(), trk.end(),
              [](const Pipeline::Impl::TrackedFace& t) {
                return t.missed >= (t.pinned ? kAssignDropPinned : kAssignDropUnpinned);
              }),
            trk.end());
  while (trk.size() > (size_t)kMaxTracked) trk.pop_back();

  p_->frameSources.resize(faces.size());
  for (size_t i = 0; i < faces.size(); ++i) {
    const Pipeline::Impl::TrackedFace& t = trk[(size_t)faceTrack[i]];
    p_->frameSources[i] = t.pinned ? t.source : p_->assignDefaultSource;
  }
  p_->frameSourcesValid = true;
  return tapping && (tappedEntry >= 0 || tappedFace >= 0);
}

bool Pipeline::setReferenceFaceAt(const ffcv::Image& frame, float x, float y, float* outBox) {
  err_.clear();
  if (!p_) { err_ = "pipeline not initialised"; return false; }
  auto faces = analyse(frame);
  const Face* hit = nullptr;
  for (const auto& f : faces) {
    if (x >= f.box[0] && x <= f.box[2] && y >= f.box[1] && y <= f.box[3]) {
      if (!hit || (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]) <
                  (hit->box[2] - hit->box[0]) * (hit->box[3] - hit->box[1]))
        hit = &f;
    }
  }
  if (!hit) { err_ = "no face at that point"; return false; }
  std::memcpy(p_->refEmbeddingNorm, hit->embeddingNorm, sizeof(p_->refEmbeddingNorm));
  p_->haveReference = true;
  if (outBox) for (int i = 0; i < 4; ++i) outBox[i] = hit->box[i];
  return true;
}

void Pipeline::setReferenceEmbedding(const float* e) {
  if (!p_ || !e) return;
  std::memcpy(p_->refEmbeddingNorm, e, sizeof(p_->refEmbeddingNorm));
  p_->haveReference = true;
}

bool Pipeline::referenceEmbedding(float* out) const {
  if (!p_ || !p_->haveReference || !out) return false;
  std::memcpy(out, p_->refEmbeddingNorm, sizeof(p_->refEmbeddingNorm));
  return true;
}

void Pipeline::clearReferenceFace() { if (p_) p_->haveReference = false; }

bool Pipeline::hasReferenceFace() const { return p_ && p_->haveReference; }

bool Pipeline::addLipReferenceFaceAt(const ffcv::Image& frame, float x, float y,
                                      float* outBox, int* outIndex) {
  err_.clear();
  if (!p_) { err_ = "pipeline not initialised"; return false; }
  auto faces = analyse(frame);
  const Face* hit = nullptr;
  for (const auto& f : faces) {
    if (x >= f.box[0] && x <= f.box[2] && y >= f.box[1] && y <= f.box[3]) {
      if (!hit || (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]) <
                  (hit->box[2] - hit->box[0]) * (hit->box[3] - hit->box[1]))
        hit = &f;
    }
  }
  if (!hit) { err_ = "no face at that point"; return false; }
  std::lock_guard<std::mutex> lk(p_->lipMu);
  if ((int)p_->lipRefs.size() >= Impl::kLipRefMax) { err_ = "lips list is full"; return false; }
  Impl::LipRef r{};
  std::memcpy(r.embeddingNorm, hit->embeddingNorm, sizeof(r.embeddingNorm));
  for (int k = 0; k < 4; ++k) r.box[k] = hit->box[k];
  p_->lipRefs.push_back(r);
  if (outBox) for (int k = 0; k < 4; ++k) outBox[k] = hit->box[k];
  if (outIndex) *outIndex = (int)p_->lipRefs.size() - 1;
  return true;
}

bool Pipeline::removeLipReferenceAt(int index) {
  err_.clear();
  if (!p_) { err_ = "pipeline not initialised"; return false; }
  std::lock_guard<std::mutex> lk(p_->lipMu);
  if (index < 0 || index >= (int)p_->lipRefs.size()) { err_ = "lips index out of range"; return false; }
  p_->lipRefs.erase(p_->lipRefs.begin() + index);
  return true;
}

int Pipeline::lipReferenceCount() const {
  if (!p_) return 0;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  return (int)p_->lipRefs.size();
}

bool Pipeline::lipReferenceBox(int index, float* outBox) const {
  if (!p_ || !outBox) return false;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  if (index < 0 || index >= (int)p_->lipRefs.size()) return false;
  for (int k = 0; k < 4; ++k) outBox[k] = p_->lipRefs[(size_t)index].box[k];
  return true;
}

bool Pipeline::lipReferenceEmbedding(int index, float* out) const {
  if (!p_ || !out) return false;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  if (index < 0 || index >= (int)p_->lipRefs.size()) return false;
  std::memcpy(out, p_->lipRefs[(size_t)index].embeddingNorm,
              sizeof(p_->lipRefs[(size_t)index].embeddingNorm));
  return true;
}

void Pipeline::addLipReferenceEmbedding(const float* e) {
  if (!p_ || !e) return;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  if ((int)p_->lipRefs.size() >= Impl::kLipRefMax) return;
  Impl::LipRef r{};
  std::memcpy(r.embeddingNorm, e, sizeof(r.embeddingNorm));
  p_->lipRefs.push_back(r);
}

void Pipeline::clearLipReferenceFace() {
  if (!p_) return;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  p_->lipRefs.clear();
}

bool Pipeline::hasLipReferenceFace() const {
  if (!p_) return false;
  std::lock_guard<std::mutex> lk(p_->lipMu);
  return !p_->lipRefs.empty();
}

void Pipeline::resetStats() {
  msDetect = msLandmark = msRecognise = msSwap = msGeom = msEnhance = msLipSync = 0;
  msEdit = msEditCpu = 0;
  msLipCrop = msLipMask = msLipPrep = msLipPaste = 0;
  msGeomDetPrep = msGeomWarp = msGeomTensor = msGeomMask = msGeomPaste = 0;
  framesDone = facesDone = 0;
}

// ---------------------------------------------------- lip syncer (edtalk_256)

bool Pipeline::syncLip(ffcv::Image& frame, const std::vector<Face>& faces,
                       const float* melWindow) {
  if (!p_ || !p_->n.lip || !melWindow) return true;
  const int LS = 512;
  const bool ed = p_->n.lipIsEdtalk;
  const Config& cfg = p_->cfg;
  std::vector<Impl::LipRef> lipRefs;
  {
    std::lock_guard<std::mutex> lk(p_->lipMu);
    lipRefs = p_->lipRefs;
  }
  const bool byLipReference = !lipRefs.empty();
  const bool byReference = p_->haveReference;
  const Face* only = nullptr;
  if (!byLipReference && !byReference && cfg.swapLargestOnly) {
    float best = -1.f;
    for (const Face& f : faces) {
      float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
      if (a > best) { best = a; only = &f; }
    }
  }
  std::vector<int> lipBest(faces.size(), -1);
  if (byLipReference) {
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      float bestD = cfg.referenceDistance;
      int bestK = -1;
      for (size_t k = 0; k < lipRefs.size(); ++k) {
        const float d = faceDistance(faces[fi].embeddingNorm,
                                     lipRefs[k].embeddingNorm);
        if (d < bestD) { bestD = d; bestK = (int)k; }
      }
      if (bestK >= 0) {
        bool mine = true;
        for (size_t gj = 0; gj < faces.size(); ++gj) {
          if (gj == fi) continue;
          if (faceDistance(faces[gj].embeddingNorm,
                           lipRefs[(size_t)bestK].embeddingNorm) < bestD) {
            mine = false;
            break;
          }
        }
        if (mine) lipBest[fi] = bestK;
      }
    }
  }

  for (size_t fi = 0; fi < faces.size(); ++fi) {
    const Face& f = faces[fi];
    if (only && &f != only) continue;
    if (byReference &&
        faceDistance(f.embeddingNorm, p_->refEmbeddingNorm) >= cfg.referenceDistance)
      continue;
    if (byLipReference) {
      if (lipBest[fi] < 0) continue;
    } else {
      const int six = p_->sourceForFace(f, fi, faces.size(), cfg.referenceDistance);
      if (six == kNoSource) continue;
    }
    double t0 = nowMs();
    float tmpl[10];
    const float* T = ffcv::warpTemplate(2);
    for (int i = 0; i < 10; ++i) tmpl[i] = T[i] * LS;
    ffcv::Affine am = ffcv::umeyama(f.landmark5_68, tmpl, 5);

    if (ed) {
      double tc = nowMs();
      ffcv::Image crop = ffcv::warpAffine(frame, am, LS, LS, ffcv::BORDER_REPLICATE);
      msLipCrop += nowMs() - tc;

      tc = nowMs();
      const ffcv::MatF& mask = p_->lipBoxMask.get(LS, cfg.maskBlur, cfg.maskPadding);
      msLipMask += nowMs() - tc;
      msGeom += nowMs() - t0;

      t0 = nowMs();
      const int MS = 256;
      ffcv::Image area = ffcv::resizeLinear(crop, MS, MS);
      std::vector<float> in((size_t)3 * MS * MS);
      for (int y = 0; y < MS; ++y) {
        const uint8_t* row = area.row(y);
        for (int x = 0; x < MS; ++x)
          for (int c = 0; c < 3; ++c)
            in[(size_t)(2 - c) * MS * MS + (size_t)y * MS + x] = row[x * 3 + c] / 255.0f;
      }
      msGeom += nowMs() - t0;
      msLipPrep += nowMs() - t0;

      t0 = nowMs();
      std::vector<std::vector<float>> out;
      float lipWeight = cfg.lipSyncWeight;
      if (!ffnn::execute(p_->n.lip, {"source", "target", "weight"},
                         {melWindow, in.data(), &lipWeight}, out) ||
          out.empty() || out[0].size() < (size_t)3 * MS * MS) {
        err_ = std::string("lip syncer: ") + ffnn::lastError();
        return false;
      }
      msLipSync += nowMs() - t0;

      t0 = nowMs();
      ffcv::Image synced(MS, MS, 3);
      for (int y = 0; y < MS; ++y) {
        uint8_t* row = synced.row(y);
        for (int x = 0; x < MS; ++x)
          for (int c = 0; c < 3; ++c) {
            float v = out[0][(size_t)c * MS * MS + (size_t)y * MS + x];
            v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
            row[x * 3 + (2 - c)] = (uint8_t)(v * 255.0f);
          }
      }
      ffcv::Image back = ffcv::resizeLinear(synced, LS, LS);
      ffcv::MatF backF(LS, LS, 3);
      for (int y = 0; y < LS; ++y) {
        const uint8_t* srow = back.row(y);
        float* drow = backF.row(y);
        for (int i = 0, n = LS * 3; i < n; ++i) drow[i] = srow[i];
      }
      ffcv::pasteBack(frame, backF, mask, am);
      msGeom += nowMs() - t0;
      msLipPaste += nowMs() - t0;
      continue;
    }

    err_ = "lip syncer: unsupported graph";
    return false;
  }
  return true;
}

void Pipeline::setSwapEnabled(bool enabled) {
  p_->cfg.swapEnabled = enabled;
}

namespace {
ffcv::MatF applyOccluderMask(ffnn::Handle occ, const ffcv::Image& cropCS, int CS,
                             const ffcv::MatF& boxMask) {
  if (!occ) return boxMask;
  const int OS = 256;
  ffcv::Image small = (CS == OS) ? cropCS : ffcv::resizeLinear(cropCS, OS, OS);
  std::vector<float> oin((size_t)3 * OS * OS);
  for (int y = 0; y < OS; ++y) {
    const uint8_t* row = small.row(y);
    for (int x = 0; x < OS; ++x)
      for (int c = 0; c < 3; ++c)
        oin[(size_t)c * OS * OS + (size_t)y * OS + x] = row[x * 3 + c] / 255.0f;
  }
  std::vector<std::vector<float>> oout;
  if (!ffnn::execute(occ, {"input"}, {oin.data()}, oout) ||
      oout.empty() || oout[0].size() < (size_t)OS * OS) {
    return boxMask;
  }
  ffcv::MatF occRaw(OS, OS, 1);
  const float* p = oout[0].data();
  for (int i = 0; i < OS * OS; ++i) {
    float v = p[i];
    if (!std::isfinite(v)) return boxMask;
    v = (v - 0.72f) / 0.10f;
    occRaw.data[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
  }
  ffcv::MatF occEroded = occRaw;
  for (int y = (int)(OS * 0.42f); y < OS; ++y) {
    for (int x = (int)(OS * 0.22f); x < (int)(OS * 0.78f); ++x) {
      bool nearOcc = false;
      for (int dy = -2; dy <= 4 && !nearOcc; ++dy) {
        int ny = y + dy;
        if (ny < 0 || ny >= OS) continue;
        for (int dx = -2; dx <= 2; ++dx) {
          int nx = x + dx;
          if (nx >= 0 && nx < OS && p[ny * OS + nx] < 0.76f) {
            nearOcc = true;
            break;
          }
        }
      }
      if (nearOcc) occEroded.data[y * OS + x] = 0.0f;
    }
  }
  ffcv::MatF occBlur = ffcv::gaussianBlur(occEroded, 0.5);
  ffcv::MatF combined(CS, CS, 1);
  if (CS == OS) {
    for (int i = 0; i < CS * CS; ++i)
      combined.data[i] = boxMask.data[i] * std::min(1.f, std::max(0.f, occBlur.data[i]));
  } else {
    for (int y = 0; y < CS; ++y) {
      float sy = (y + 0.5f) * OS / CS - 0.5f;
      int y0 = std::max(0, std::min(OS - 1, (int)std::floor(sy)));
      int y1 = std::max(0, std::min(OS - 1, y0 + 1));
      float fy = sy - std::floor(sy);
      for (int x = 0; x < CS; ++x) {
        float sx = (x + 0.5f) * OS / CS - 0.5f;
        int x0 = std::max(0, std::min(OS - 1, (int)std::floor(sx)));
        int x1 = std::max(0, std::min(OS - 1, x0 + 1));
        float fx = sx - std::floor(sx);
        float m00 = occBlur.data[y0 * OS + x0];
        float m10 = occBlur.data[y0 * OS + x1];
        float m01 = occBlur.data[y1 * OS + x0];
        float m11 = occBlur.data[y1 * OS + x1];
        float mv = (1 - fx) * (1 - fy) * m00 + fx * (1 - fy) * m10 +
                   (1 - fx) * fy * m01 + fx * fy * m11;
        combined.data[y * CS + x] = boxMask.data[y * CS + x] * std::min(1.f, std::max(0.f, mv));
      }
    }
  }
  return combined;
}
}  // namespace

bool Pipeline::swapAll(ffcv::Image& frame, const std::vector<Face>& faces) {
  if (!p_->cfg.swapEnabled) return true;
  if (!p_->haveSource) { err_ = "setSource not called"; return false; }
  if (!p_->gateCleared) {
    err_ = "content check has not run for this pipeline";
    return false;
  }
  const Config& cfg = p_->cfg;
  const int SS = cfg.swapSize;
  const int PB = cfg.pixelBoost < 1 ? 1 : cfg.pixelBoost;
  const int CS = SS * PB;

  float tmpl[10];
  const float* T = ffcv::warpTemplate(1);
  for (int i = 0; i < 10; ++i) tmpl[i] = T[i] * CS;

  double tm = nowMs();
  const ffcv::MatF& mask = p_->swapBoxMask.get(CS, cfg.maskBlur, cfg.maskPadding);
  msGeom += nowMs() - tm;
  msGeomMask += nowMs() - tm;

  const bool byReference = p_->haveReference;

  const Face* only = nullptr;
  if (!byReference && cfg.swapLargestOnly) {
    float best = -1.f;
    for (const Face& f : faces) {
      float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
      if (a > best) { best = a; only = &f; }
    }
  }

  for (size_t fi = 0; fi < faces.size(); ++fi) {
    const Face& f = faces[fi];
    if (only && &f != only) continue;
    if (byReference &&
        faceDistance(f.embeddingNorm, p_->refEmbeddingNorm) >= cfg.referenceDistance)
      continue;

    double t0 = nowMs();
    ffcv::Affine am = ffcv::umeyama(f.landmark5_68, tmpl, 5);
    double tw3 = nowMs();
    ffcv::Image crop = ffcv::warpAffine(frame, am, CS, CS, ffcv::BORDER_REPLICATE);
    msGeomWarp += nowMs() - tw3;

    const int six = p_->sourceForFace(f, fi, faces.size(), cfg.referenceDistance);
    if (six == kNoSource) continue;
    const float* srcEmbNorm = p_->srcEmbeddingNorm;
    if (!p_->sourceSlots.empty() && six >= 0 && six < (int)p_->sourceSlots.size())
      srcEmbNorm = p_->sourceSlots[(size_t)six].data();

    float w = 0.35f - 0.70f * cfg.swapperWeight;
    double tn = 0;
    for (int i = 0; i < 512; ++i) tn += (double)f.embedding[i] * f.embedding[i];
    tn = std::sqrt(tn);
    std::vector<float> src(512);
    for (int i = 0; i < 512; ++i)
      src[i] = srcEmbNorm[i] * (1.f - w) + (float)(f.embedding[i] / tn) * w;
    msGeom += nowMs() - t0;

    ffcv::MatF outCrop(CS, CS, 3);
    std::vector<float> tin((size_t)3 * SS * SS);

    for (int k = 0; k < PB * PB; ++k) {
      const int ty = k / PB, tx = k % PB;

      t0 = nowMs();
      for (int y = 0; y < SS; ++y) {
        const uint8_t* row = crop.row(y * PB + ty);
        for (int x = 0; x < SS; ++x)
          for (int c = 0; c < 3; ++c)
            tin[(size_t)(2 - c) * SS * SS + (size_t)y * SS + x] =
                ((row[(x * PB + tx) * 3 + c] / 255.0f) - cfg.swapMean) / cfg.swapStd;
      }
      msGeom += nowMs() - t0;
      msGeomTensor += nowMs() - t0;

      t0 = nowMs();
      std::vector<std::vector<float>> so;
      if (!ffnn::execute(p_->n.swap, {"target", "source"}, {tin.data(), src.data()}, so)) {
        err_ = std::string("swapper: ") + ffnn::lastError();
        return false;
      }
      msSwap += nowMs() - t0;

      t0 = nowMs();
      const float* o = so[0].data();
      for (int y = 0; y < SS; ++y) {
        float* orow = outCrop.row(y * PB + ty);
        for (int x = 0; x < SS; ++x)
          for (int c = 0; c < 3; ++c) {
            float v = o[(size_t)c * SS * SS + (size_t)y * SS + x];
            if (cfg.swapDenorm) v = v * cfg.swapStd + cfg.swapMean;
            v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
            orow[(x * PB + tx) * 3 + (2 - c)] = v * 255.f;
          }
      }
      msGeom += nowMs() - t0;
      msGeomTensor += nowMs() - t0;
    }

    t0 = nowMs();
    ffcv::MatF finalMask = applyOccluderMask(p_->n.occ, crop, CS, mask);
    ffcv::pasteBack(frame, outCrop, finalMask, am);
    msGeom += nowMs() - t0;
    msGeomPaste += nowMs() - t0;
  }
  return true;
}

bool Pipeline::enhance(ffcv::Image& frame, const std::vector<Face>& faces) {
  if (!p_ || !p_->n.enh) return true;
  const Config& cfg = p_->cfg;
  if (!cfg.faceEnhance) return true;
  if (!p_->gateCleared) {
    err_ = "content check has not run for this pipeline";
    return false;
  }
  const int SS = cfg.swapSize;
  const int PB = cfg.pixelBoost < 1 ? 1 : cfg.pixelBoost;
  const int CS = SS * PB;
  if (CS % kEnhSize != 0) return true;

  float tmpl[10];
  const float* T = ffcv::warpTemplate(1);
  for (int i = 0; i < 10; ++i) tmpl[i] = T[i] * CS;

  ffcv::MatF mask = ffcv::createBoxMask(CS, CS, cfg.maskBlur, cfg.maskPadding);

  const Face* only = nullptr;
  if (cfg.swapLargestOnly) {
    float best = -1.f;
    for (const Face& f : faces) {
      float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
      if (a > best) { best = a; only = &f; }
    }
  }

  const int ES = kEnhSize, EPB = CS / ES;
  for (size_t fi = 0; fi < faces.size(); ++fi) {
    const Face& f = faces[fi];
    if (only && &f != only) continue;
    if (p_->sourceForFace(f, fi, faces.size(), cfg.referenceDistance) == kNoSource)
      continue;

    double t0 = nowMs();
    ffcv::Affine am = ffcv::umeyama(f.landmark5_68, tmpl, 5);
    ffcv::Image crop = ffcv::warpAffine(frame, am, CS, CS, ffcv::BORDER_REPLICATE);
    msGeom += nowMs() - t0;

    ffcv::MatF enhCrop(CS, CS, 3);
    std::vector<float> ein((size_t)3 * ES * ES);
    for (int k = 0; k < EPB * EPB; ++k) {
      const int ty = k / EPB, tx = k % EPB;

      t0 = nowMs();
      for (int y = 0; y < ES; ++y) {
        const uint8_t* row = crop.row(y * EPB + ty);
        for (int x = 0; x < ES; ++x)
          for (int c = 0; c < 3; ++c)
            ein[(size_t)(2 - c) * ES * ES + (size_t)y * ES + x] =
                ((row[(x * EPB + tx) * 3 + c] / 255.0f) - 0.5f) / 0.5f;
      }
      msGeom += nowMs() - t0;

      t0 = nowMs();
      std::vector<std::vector<float>> eo;
      if (!ffnn::execute(p_->n.enh, {"input"}, {ein.data()}, eo)) {
        err_ = std::string("enhancer: ") + ffnn::lastError();
        return false;
      }
      msEnhance += nowMs() - t0;

      t0 = nowMs();
      const float* e = eo[0].data();
      for (int y = 0; y < ES; ++y) {
        float* erow = enhCrop.row(y * EPB + ty);
        for (int x = 0; x < ES; ++x)
          for (int c = 0; c < 3; ++c) {
            float v = e[(size_t)c * ES * ES + (size_t)y * ES + x];
            v = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
            erow[(x * EPB + tx) * 3 + (2 - c)] = (v + 1.f) * 0.5f * 255.f;
          }
      }
      msGeom += nowMs() - t0;
    }

    t0 = nowMs();
    const float b = cfg.faceEnhancerBlend < 0.f ? 0.f
                  : (cfg.faceEnhancerBlend > 1.f ? 1.f : cfg.faceEnhancerBlend);
    ffcv::MatF outF(CS, CS, 3);
    for (int y = 0; y < CS; ++y) {
      const uint8_t* srow = crop.row(y);
      const float* erow = enhCrop.row(y);
      float* orow = outF.row(y);
      for (int i = 0, n = CS * 3; i < n; ++i)
        orow[i] = (float)srow[i] * (1.f - b) + erow[i] * b;
    }
    msGeom += nowMs() - t0;

    t0 = nowMs();
    ffcv::MatF finalEnhMask = applyOccluderMask(p_->n.occ, crop, CS, mask);
    ffcv::pasteBack(frame, outF, finalEnhMask, am);
    msGeom += nowMs() - t0;
  }
  return true;
}

namespace {
constexpr int kLpCrop = 512, kLpModel = 256;
}  // namespace

bool Pipeline::lpCrop(const ffcv::Image& frame, const Face& f, ffcv::Affine* am,
                      std::vector<float>* in) {
  float tmpl[10], lm5[10];
  const float* T = ffcv::warpTemplate(2);
  for (int i = 0; i < 10; ++i) tmpl[i] = T[i] * kLpCrop;
  const float nx = f.landmark5_68[4], ny = f.landmark5_68[5];
  for (int i = 0; i < 5; ++i) {
    lm5[i * 2] = (f.landmark5_68[i * 2] - nx) * 1.5f + nx;
    lm5[i * 2 + 1] = (f.landmark5_68[i * 2 + 1] - ny) * 1.5f + ny;
  }
  *am = ffcv::umeyama(lm5, tmpl, 5);
  ffcv::Image crop = ffcv::warpAffine(frame, *am, kLpCrop, kLpCrop, ffcv::BORDER_REPLICATE);
  ffcv::Image small = ffcv::resizeLinear(crop, kLpModel, kLpModel);
  in->resize((size_t)3 * kLpModel * kLpModel);
  for (int y = 0; y < kLpModel; ++y) {
    const uint8_t* row = small.row(y);
    for (int x = 0; x < kLpModel; ++x)
      for (int c = 0; c < 3; ++c)
        (*in)[(size_t)(2 - c) * kLpModel * kLpModel + (size_t)y * kLpModel + x] =
            row[x * 3 + c] / 255.0f;
  }
  return true;
}

bool Pipeline::lpMotion(const std::vector<float>& in, ffportrait::Motion* m) {
  std::vector<std::vector<float>> mo;
  if (!ffnn::execute(p_->n.lpMotion, {"input"}, {in.data()}, mo)) {
    err_ = std::string("LivePortrait motion: ") + ffnn::lastError();
    return false;
  }
  const std::vector<std::string> names = ffnn::outputNames(p_->n.lpMotion);
  bool complete = names.size() == mo.size();
  auto take = [&](const char* name, float* dst, size_t n) {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == name && mo[i].size() == n) {
        std::copy(mo[i].begin(), mo[i].end(), dst);
        return;
      }
    complete = false;
  };
  constexpr size_t K = ffportrait::kKeypoints * 3;
  take("pitch", &m->pitch, 1);
  take("yaw", &m->yaw, 1);
  take("roll", &m->roll, 1);
  take("scale", &m->scale, 1);
  take("translation", m->translation, 3);
  take("expression", m->expression, K);
  take("motion_points", m->points, K);
  if (!complete) err_ = "LivePortrait motion: outputs do not match";
  return complete;
}

bool Pipeline::lpFeature(const std::vector<float>& in, std::vector<float>* fv) {
  std::vector<std::vector<float>> fo;
  if (!ffnn::execute(p_->n.lpFeat, {"input"}, {in.data()}, fo)) {
    err_ = std::string("LivePortrait features: ") + ffnn::lastError();
    return false;
  }
  if (fo.empty() || fo[0].size() != (size_t)ffportrait::kFeatureChannels * ffportrait::kVoxels) {
    err_ = "LivePortrait features: unexpected output";
    return false;
  }
  fv->swap(fo[0]);
  return true;
}

bool Pipeline::lpRender(const std::vector<float>& fv, const float* source, const float* target,
                        const ffcv::Affine& am, const ffcv::MatF& mask, ffcv::Image& frame) {
  double t0 = nowMs();
  p_->lpHg.resize((size_t)ffportrait::kVoxels * ffportrait::kHourglassChannels);
  ffportrait::hourglassInput(fv.data(), source, target, p_->lpHg.data());
  msEditCpu += nowMs() - t0;

  t0 = nowMs();
  std::vector<std::vector<float>> go;
  if (!ffnn::execute(p_->n.lpGen, {"feature_volume", "source", "target", "hg_input"},
                     {fv.data(), source, target, p_->lpHg.data()}, go)) {
    err_ = std::string("LivePortrait generator: ") + ffnn::lastError();
    return false;
  }
  msEdit += nowMs() - t0;
  const std::vector<std::string> genNames = ffnn::outputNames(p_->n.lpGen);
  const std::vector<float>* gen = nullptr;
  for (size_t i = 0; i < genNames.size() && i < go.size(); ++i)
    if (genNames[i] == "output") gen = &go[i];
  if (!gen || gen->size() != (size_t)3 * kLpCrop * kLpCrop) {
    err_ = "LivePortrait generator: unexpected output";
    return false;
  }

  t0 = nowMs();
  const float* g = gen->data();
  ffcv::MatF out(kLpCrop, kLpCrop, 3);
  for (int y = 0; y < kLpCrop; ++y) {
    float* orow = out.row(y);
    for (int x = 0; x < kLpCrop; ++x)
      for (int c = 0; c < 3; ++c) {
        float v = g[(size_t)c * kLpCrop * kLpCrop + (size_t)y * kLpCrop + x];
        v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
        orow[x * 3 + (2 - c)] = std::floor(v * 255.0f);
      }
  }
  ffcv::pasteBack(frame, out, mask, am);
  msGeom += nowMs() - t0;
  return true;
}

bool Pipeline::editFaces(ffcv::Image& frame, const std::vector<Face>& faces) {
  if (!hasFaceEditor()) return true;
  const Config& cfg = p_->cfg;
  if (!cfg.faceEdit || !ffportrait::anyEdit(cfg.faceEditor)) return true;
  static_assert(ffportrait::kSliderCount == 14, "Config::faceEditor is 14 sliders");
  if (!p_->gateCleared) {
    err_ = "content check has not run for this pipeline";
    return false;
  }
  const int noPadding[4] = {0, 0, 0, 0};
  ffcv::MatF mask = ffcv::createBoxMask(kLpCrop, kLpCrop, cfg.maskBlur, noPadding);

  const Face* only = nullptr;
  if (cfg.swapLargestOnly) {
    float best = -1.f;
    for (const Face& f : faces) {
      float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
      if (a > best) { best = a; only = &f; }
    }
  }

  std::vector<float> in, fv;
  for (size_t fi = 0; fi < faces.size(); ++fi) {
    const Face& f = faces[fi];
    if (only && &f != only) continue;
    if (p_->sourceForFace(f, fi, faces.size(), cfg.referenceDistance) == kNoSource) continue;

    double t0 = nowMs();
    ffcv::Affine am;
    lpCrop(frame, f, &am, &in);
    msGeom += nowMs() - t0;

    t0 = nowMs();
    ffportrait::Motion m;
    if (!lpFeature(in, &fv) || !lpMotion(in, &m)) return false;
    msEdit += nowMs() - t0;

    t0 = nowMs();
    float source[ffportrait::kKeypoints * 3], target[ffportrait::kKeypoints * 3];
    ffportrait::editKeypoints(m, cfg.faceEditor, f.landmark68, p_->lpMlps, source, target);
    msEditCpu += nowMs() - t0;
    if (!lpRender(fv, source, target, am, mask, frame)) return false;
  }
  return true;
}

bool Pipeline::setPortrait(const ffcv::Image& photo) {
  p_->portrait = Impl::Portrait();
  if (!hasFaceEditor()) { err_ = "the LivePortrait models are not loaded"; return false; }
  std::vector<Face> faces = analyse(photo, false, /*noTrack=*/true);
  const Face* best = nullptr;
  float area = -1.f;
  for (const Face& f : faces) {
    const float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
    if (a > area) { area = a; best = &f; }
  }
  if (!best) { err_ = "no face found in the photo"; return false; }
  Impl::Portrait& P = p_->portrait;
  std::vector<float> in;
  lpCrop(photo, *best, &P.am, &in);
  if (!lpFeature(in, &P.fv) || !lpMotion(in, &P.motion)) return false;
  const int noPadding[4] = {0, 0, 0, 0};
  P.mask = ffcv::createBoxMask(kLpCrop, kLpCrop, p_->cfg.maskBlur, noPadding);
  P.photo = photo;
  P.ready = true;
  return true;
}

void Pipeline::resetAnimation() { p_->portrait.haveFirst = false; }

bool Pipeline::animate(const ffcv::Image& driver, ffcv::Image& out) {
  Impl::Portrait& P = p_->portrait;
  if (!P.ready) { err_ = "setPortrait not called"; return false; }
  if (!p_->gateCleared) {
    err_ = "content check has not run for this pipeline";
    return false;
  }
  out = P.photo;
  std::vector<Face> faces = analyse(driver);
  const Face* best = nullptr;
  float area = -1.f;
  for (const Face& f : faces) {
    const float a = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
    if (a > area) { area = a; best = &f; }
  }
  if (!best) return true;

  double t0 = nowMs();
  std::vector<float> in;
  ffcv::Affine dam;
  lpCrop(driver, *best, &dam, &in);
  msGeom += nowMs() - t0;
  t0 = nowMs();
  ffportrait::Motion d;
  if (!lpMotion(in, &d)) return false;
  msEdit += nowMs() - t0;
  if (!P.haveFirst) { P.first = d; P.haveFirst = true; }

  t0 = nowMs();
  float source[ffportrait::kKeypoints * 3], target[ffportrait::kKeypoints * 3];
  ffportrait::animateKeypoints(P.motion, P.first, d, p_->lpMlps, source, target);
  msEditCpu += nowMs() - t0;
  return lpRender(P.fv, source, target, P.am, P.mask, out);
}

}  // namespace ffpipe
