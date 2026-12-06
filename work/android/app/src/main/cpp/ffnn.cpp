// The ffnn dispatcher: one entry point per seam function, routed to the active backend.
#include "ffnn.h"

#include <cstdlib>
#include <cstring>

namespace ffnn {

#ifdef FFNN_HAVE_NCNN
// Implemented in ffnn_ncnn.cpp.
bool ncnnInit(const InitSpec&);
Handle ncnnOpen(const std::string&, Placement);
void ncnnRelease(Handle);
bool ncnnExecute(Handle, const std::vector<std::string>&, const std::vector<const float*>&,
                 std::vector<std::vector<float>>&);
std::vector<std::vector<int>> ncnnOutputShapes(Handle);
std::vector<std::string> ncnnInputNames(Handle);
std::vector<std::vector<int>> ncnnInputShapes(Handle);
const char* ncnnLastError();
bool ncnnVariantPresent(const std::string&);
DeviceInfo ncnnDeviceInfo();
void ncnnSetGpuPolicy(GpuPolicy);
void ncnnSetLowMemory(bool);
#endif

namespace {
Backend g_active = Backend::Ncnn;
bool g_ready = false;
std::string g_variant = "ncnn";

struct HandleRec {
  Backend backend;
  Handle inner;
};
}  // namespace

void setGpuPolicy(GpuPolicy p) {
#ifdef FFNN_HAVE_NCNN
  ncnnSetGpuPolicy(p);
#else
  (void)p;
#endif
}

void setLowMemory(bool on) {
#ifdef FFNN_HAVE_NCNN
  ncnnSetLowMemory(on);
#else
  (void)on;
#endif
}

bool init(Backend b, const InitSpec& spec) {
  if (b == Backend::Auto) {
    if (const char* forced = getenv("FFBACKEND")) {
      if (std::strcmp(forced, "ncnn") == 0) return init(Backend::Ncnn, spec);
      if (std::strcmp(forced, "qnn") == 0) return init(Backend::Qnn, spec);
    }
    if (init(Backend::Qnn, spec)) return true;
    return init(Backend::Ncnn, spec);
  }
  g_active = b;
  switch (b) {
    case Backend::Qnn:
      g_ready = false;
      return g_ready;
    case Backend::Auto:
      return false;
    case Backend::Ncnn:
#ifdef FFNN_HAVE_NCNN
      g_ready = ncnnInit(spec);
#else
      g_ready = false;
#endif
      return g_ready;
  }
  return false;
}

Backend active() { return g_active; }

Handle open(const std::string& logicalName, Placement p) {
  if (!g_ready) return nullptr;
  Handle inner = nullptr;
  switch (g_active) {
    case Backend::Qnn:
      inner = nullptr;
      break;
#ifdef FFNN_HAVE_NCNN
    case Backend::Ncnn:
      inner = ncnnOpen(logicalName, p);
      break;
#else
    case Backend::Ncnn:
      return nullptr;
#endif
    case Backend::Auto:
      return nullptr;
  }
  if (!inner) return nullptr;
  return new HandleRec{g_active, inner};
}

void release(Handle h) {
  if (!h) return;
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) ncnnRelease(r->inner);
#endif
  delete r;
}

bool execute(Handle h, const std::vector<std::string>& names,
             const std::vector<const float*>& data,
             std::vector<std::vector<float>>& outs) {
  if (!h) return false;
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnExecute(r->inner, names, data, outs);
#endif
  return false;
}

std::vector<std::vector<int>> outputShapes(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnOutputShapes(r->inner);
#endif
  return {};
}

std::vector<std::string> outputNames(Handle h) {
  (void)h;
  return {};
}

std::vector<std::string> inputNames(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnInputNames(r->inner);
#endif
  return {};
}

std::vector<std::vector<int>> inputShapes(Handle h) {
  if (!h) return {};
  HandleRec* r = static_cast<HandleRec*>(h);
#ifdef FFNN_HAVE_NCNN
  if (r->backend == Backend::Ncnn) return ncnnInputShapes(r->inner);
#endif
  return {};
}

const char* lastError() {
#ifdef FFNN_HAVE_NCNN
  return ncnnLastError();
#else
  return "QNN disabled in this build";
#endif
}

DeviceInfo deviceInfo(Backend b) {
#ifdef FFNN_HAVE_NCNN
  if (b == Backend::Ncnn || b == Backend::Auto) return ncnnDeviceInfo();
#else
  (void)b;
#endif
  DeviceInfo info;
  info.ok = false;
  info.backend = Backend::Qnn;
  return info;
}

std::vector<std::string> variantChain(Backend b) {
  if (b == Backend::Ncnn || b == Backend::Auto) return {"ncnn"};
  return {};
}

bool variantPresent(const std::string& v) {
#ifdef FFNN_HAVE_NCNN
  return ncnnVariantPresent(v);
#else
  (void)v;
  return false;
#endif
}

void useVariant(const std::string& v) {
  g_variant = v;
}

const std::string& variant() {
  return g_variant;
}

}  // namespace ffnn
