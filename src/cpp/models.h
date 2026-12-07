#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <json.hpp>

namespace rig
{

enum class Format
{
  None = 0,
  Nam = 1,
  AidaX = 2,
  Proteus = 3,
};

const char* FormatName(Format f);
Format DetectFormat(const nlohmann::json& j);

struct ParamInfo
{
  std::string name;
  float min = 0.0f;
  float max = 1.0f;
  float def = 0.5f;
};

// A loaded network running at its own sample rate, mono in / mono out.
class Runner
{
public:
  virtual ~Runner() = default;

  // Allocate for blocks of up to maxBlock samples, reset state and prewarm.
  virtual void Prepare(int maxBlock) = 0;
  // Reset state and prewarm (keeps parameter values).
  virtual void Reset() = 0;
  // n <= maxBlock. in and out may alias.
  virtual void Process(float* in, float* out, int n) = 0;

  virtual void SetParam(int, float) {}
  virtual bool IsSlimmable() const { return false; }
  virtual void SetSlimmableSize(float) {}
  virtual std::vector<double> SlimmableBreakpoints() const { return {}; }

  Format format = Format::None;
  std::string architecture;
  double sampleRate = 48000.0; // rate the network was trained at
  bool sampleRateKnown = false;
  bool hasLoudness = false;    // loudness from file metadata
  double loudnessDb = 0.0;
  int prewarmSamples = 0;
  std::vector<ParamInfo> params;
  nlohmann::json metadata = nlohmann::json::object();
};

std::unique_ptr<Runner> MakeNamRunner(const nlohmann::json& j, float slimSize);
std::unique_ptr<Runner> MakeAidaXRunner(const nlohmann::json& j);
std::unique_ptr<Runner> MakeProteusRunner(const nlohmann::json& j);

// Keep only small scalar metadata fields (strings, numbers, bools).
nlohmann::json ScalarMetadata(const nlohmann::json& m);

} // namespace rig
