#include "ffqnn.h"

namespace ffqnn {

bool init(const std::string&, const std::string&, const std::string&) {
  return false;
}

Handle load(const std::string&) {
  return nullptr;
}

void release(Handle) {}

std::vector<std::string> inputNames(Handle) {
  return {};
}

std::vector<std::string> outputNames(Handle) {
  return {};
}

std::vector<std::vector<int>> inputShapes(Handle) {
  return {};
}

std::vector<std::vector<int>> outputShapes(Handle) {
  return {};
}

bool execute(Handle, const std::vector<std::string>&,
             const std::vector<const float*>&,
             std::vector<std::vector<float>>&) {
  return false;
}

const char* lastError() {
  return "QNN disabled in this build";
}

DeviceInfo deviceInfo() {
  return DeviceInfo{};
}

std::vector<std::string> tierChain(const DeviceInfo&) {
  return {};
}

std::string pickTier(const DeviceInfo&) {
  return "";
}

Fp16 fp16Canary(const std::string&) {
  return Fp16::Unknown;
}

}  // namespace ffqnn
