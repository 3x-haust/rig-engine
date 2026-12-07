#include "models.h"

#include <cmath>

#include <NAM/activations.h>
#include <NAM/dsp.h>
#include <NAM/get_dsp.h>
#include <NAM/slimmable.h>

namespace rig
{
namespace
{

class NamRunner final : public Runner
{
public:
  explicit NamRunner(std::unique_ptr<nam::DSP> dsp)
  : mDsp(std::move(dsp))
  {
  }

  void Prepare(int maxBlock) override
  {
    mMaxBlock = maxBlock;
    mDsp->Reset(sampleRate, maxBlock); // NAM core prewarms on Reset()
  }

  void Reset() override { mDsp->Reset(sampleRate, mMaxBlock); }

  void Process(float* in, float* out, int n) override
  {
    NAM_SAMPLE* ip = in;
    NAM_SAMPLE* op = out;
    mDsp->process(&ip, &op, n);
  }

  bool IsSlimmable() const override { return Slim() != nullptr; }

  void SetSlimmableSize(float size) override
  {
    if (auto* s = Slim())
      s->SetSlimmableSize((double)size);
  }

  std::vector<double> SlimmableBreakpoints() const override
  {
    if (auto* s = Slim())
      return s->GetSlimmableSizeBreakpoints();
    return {};
  }

private:
  nam::SlimmableModel* Slim() const { return dynamic_cast<nam::SlimmableModel*>(mDsp.get()); }

  std::unique_ptr<nam::DSP> mDsp;
  int mMaxBlock = 128;
};

} // namespace

std::unique_ptr<Runner> MakeNamRunner(const nlohmann::json& j, float slimSize)
{
  static bool fastTanh = false;
  if (!fastTanh)
  {
    // Same global setting as the NAM plugin and neural-amp-modeler-wasm.
    nam::activations::Activation::enable_fast_tanh();
    fastTanh = true;
  }
  std::unique_ptr<nam::DSP> dsp = nam::get_dsp(j);
  if (!dsp)
    throw std::runtime_error("NAM model construction returned null");
  if (dsp->NumInputChannels() != 1 || dsp->NumOutputChannels() != 1)
    throw std::runtime_error("only mono NAM models are supported");
  if (slimSize >= 0.0f)
  {
    if (auto* s = dynamic_cast<nam::SlimmableModel*>(dsp.get()))
      s->SetSlimmableSize((double)slimSize);
  }

  const double expected = dsp->GetExpectedSampleRate();
  const bool hasLoudness = dsp->HasLoudness();
  const double loudness = hasLoudness ? dsp->GetLoudness() : 0.0;
  const int prewarm = dsp->GetPrewarmSamples();

  auto r = std::make_unique<NamRunner>(std::move(dsp));
  r->format = Format::Nam;
  r->architecture = j.value("architecture", std::string("unknown"));
  r->sampleRateKnown = expected > 0.0;
  r->sampleRate = expected > 0.0 ? expected : 48000.0; // NAM's standard rate
  r->hasLoudness = hasLoudness && std::isfinite(loudness);
  r->loudnessDb = loudness;
  r->prewarmSamples = prewarm;
  if (j.contains("metadata") && j["metadata"].is_object())
    r->metadata = ScalarMetadata(j["metadata"]);
  return r;
}

} // namespace rig
