// rig-engine: one WebAssembly module that runs NAM, AIDA-X and Proteus models.
//
// Plain multi-instance C API with no Web Audio or threading scaffolding. The JS
// AudioWorkletProcessor (src/ts/worklet.ts) instantiates the module once per
// AudioWorkletGlobalScope from bytes fetched on the main thread and owns one
// instance id per node. Node.js can drive the same API directly.
//
// Per instance and render quantum (context rate):
//   input -> [resample to model rate] -> model -> [resample back]
//         -> loudness normalization (smoothed) -> 10 Hz DC blocker -> fade envelope
// With no model loaded the instance passes audio through.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <emscripten/emscripten.h>
#include <malloc.h>

#include "loudness.h"
#include "models.h"
#include "resampler.h"

#ifndef RIG_ENGINE_VERSION
#define RIG_ENGINE_VERSION "0.1.0"
#endif

namespace
{

using rig::Format;
using rig::Runner;

constexpr float kLoudnessTargetDb = -18.0f;
constexpr float kMaxNormalizeDb = 12.0f;
constexpr float kGainSmoothingCoeff = 0.99f;
constexpr float kGainSmoothingEpsilon = 1e-4f;
constexpr float kDcBlockerCutoffHz = 10.0f;
constexpr int kFadeInFrames = 1024;
constexpr int kFifoPrime = 2;

enum LoadFlags
{
  kFlagNormalize = 1,
  kFlagIgnoreMetadataLoudness = 2, // measure even when the file has loudness (tests)
  kFlagLoudnessGiven = 4,          // use the loudness argument instead of measuring
};

struct Instance
{
  float sampleRate = 48000.0f;
  int maxFrames = 128;
  std::vector<float> io;

  std::unique_ptr<Runner> runner;
  bool resampling = false;
  rig::Resampler up, down;
  std::vector<float> modelBuf, downBuf, fifo;
  size_t fifoLen = 0;
  int underruns = 0;
  int latencySamples = 0;

  bool normalize = true;
  bool loudnessValid = false;
  double loudnessDb = 0.0;
  float targetGain = 1.0f;
  float gain = 1.0f;

  float dcCoeff = 0.0f, dcIn = 0.0f, dcOut = 0.0f;

  int fadeInRemaining = 0;
  int fadeOutTotal = 0, fadeOutRemaining = 0;
  bool muted = false;

  bool rawOutput = false;
  std::string info = "null";

  void ResetPost()
  {
    dcIn = dcOut = 0.0f;
    gain = targetGain;
  }

  void StartFadeIn()
  {
    muted = false;
    fadeOutTotal = fadeOutRemaining = 0;
    fadeInRemaining = kFadeInFrames;
  }

  void PushFifo(const float* x, int n)
  {
    if (fifoLen + (size_t)n > fifo.size())
      fifo.resize((fifoLen + (size_t)n) * 2, 0.0f);
    std::memcpy(fifo.data() + fifoLen, x, sizeof(float) * (size_t)n);
    fifoLen += (size_t)n;
  }

  void PopFifo(float* out, int n)
  {
    const size_t take = std::min(fifoLen, (size_t)n);
    std::memcpy(out, fifo.data(), sizeof(float) * take);
    if (take < (size_t)n)
    {
      std::fill(out + take, out + n, 0.0f);
      underruns++;
    }
    std::memmove(fifo.data(), fifo.data() + take, sizeof(float) * (fifoLen - take));
    fifoLen -= take;
  }

  void Process(int frames)
  {
    float* a = io.data();
    if (runner)
    {
      if (resampling)
      {
        const int m = up.Process(a, frames, modelBuf.data());
        runner->Process(modelBuf.data(), modelBuf.data(), m);
        const int k = down.Process(modelBuf.data(), m, downBuf.data());
        PushFifo(downBuf.data(), k);
        PopFifo(a, frames);
      }
      else
      {
        runner->Process(a, a, frames);
      }

      if (!rawOutput)
      {
        if (std::fabs(targetGain - gain) > kGainSmoothingEpsilon)
        {
          float g = gain;
          for (int i = 0; i < frames; i++)
          {
            g = kGainSmoothingCoeff * g + (1.0f - kGainSmoothingCoeff) * targetGain;
            a[i] *= g;
          }
          gain = g;
        }
        else
        {
          gain = targetGain;
          for (int i = 0; i < frames; i++)
            a[i] *= gain;
        }
        float pi = dcIn, po = dcOut;
        const float c = dcCoeff;
        for (int i = 0; i < frames; i++)
        {
          const float x = a[i];
          const float y = x - pi + c * po;
          a[i] = y;
          pi = x;
          po = y;
        }
        dcIn = pi;
        dcOut = po;
      }
    }

    // Fade envelope (model swaps, unload, re-slim).
    if (muted)
    {
      std::fill(a, a + frames, 0.0f);
    }
    else if (fadeOutTotal > 0)
    {
      for (int i = 0; i < frames; i++)
      {
        if (fadeOutRemaining <= 0)
        {
          a[i] = 0.0f;
          continue;
        }
        a[i] *= (float)fadeOutRemaining / (float)fadeOutTotal;
        fadeOutRemaining--;
      }
      if (fadeOutRemaining <= 0)
      {
        muted = true;
        fadeOutTotal = 0;
      }
    }
    else if (fadeInRemaining > 0)
    {
      for (int i = 0; i < frames && fadeInRemaining > 0; i++)
      {
        const float progress = 1.0f - (float)fadeInRemaining / (float)kFadeInFrames;
        a[i] *= progress;
        fadeInRemaining--;
      }
    }
  }
};

std::vector<std::unique_ptr<Instance>> gInstances;
std::string gLastError;
std::string gScratch;

Instance* Get(int id)
{
  const size_t index = (size_t)(id - 1);
  if (id <= 0 || index >= gInstances.size())
    return nullptr;
  return gInstances[index].get();
}

double EstimateLoudnessDb(Runner& runner, int maxBlock)
{
  const double fs = runner.sampleRate;
  std::vector<float> y = rig::LoudnessStimulus(fs);
  for (size_t off = 0; off < y.size(); off += (size_t)maxBlock)
  {
    const int n = (int)std::min((size_t)maxBlock, y.size() - off);
    runner.Process(y.data() + off, y.data() + off, n);
  }
  for (float v : y)
    if (!std::isfinite(v))
      throw std::runtime_error("model produced non-finite output on the loudness test signal");
  const double db = rig::BurstTrainLoudnessDb(y, fs);
  runner.Reset();
  return db;
}

bool PlausibleLoudness(double db) { return std::isfinite(db) && db > -100.0 && db <= 24.0; }

void BuildInfo(Instance& inst, const char* loudnessSource)
{
  Runner& r = *inst.runner;
  nlohmann::json info;
  info["format"] = rig::FormatName(r.format);
  info["architecture"] = r.architecture;
  info["sampleRate"] = r.sampleRate;
  info["sampleRateKnown"] = r.sampleRateKnown;
  info["contextSampleRate"] = inst.sampleRate;
  info["resampled"] = inst.resampling;
  info["latencySamples"] = inst.latencySamples;
  if (inst.loudnessValid)
  {
    info["loudnessDb"] = inst.loudnessDb;
    info["loudnessSource"] = loudnessSource;
  }
  else
  {
    info["loudnessDb"] = nullptr;
    info["loudnessSource"] = "none";
  }
  info["normalized"] = inst.normalize && inst.loudnessValid;
  info["outputGainDb"] = 20.0 * std::log10(std::max(1e-9f, inst.targetGain));
  nlohmann::json params = nlohmann::json::array();
  for (const auto& p : r.params)
    params.push_back({{"name", p.name}, {"min", p.min}, {"max", p.max}, {"default", p.def}});
  info["params"] = params;
  info["slimmable"] = r.IsSlimmable();
  info["slimmableBreakpoints"] = r.SlimmableBreakpoints();
  info["prewarmSamples"] = r.prewarmSamples;
  info["metadata"] = r.metadata;
  inst.info = info.dump();
}

} // namespace

extern "C" {

/** Create an instance. maxFrames is the largest block rig_process() will get. Returns id > 0. */
EMSCRIPTEN_KEEPALIVE int rig_create(float sampleRate, int maxFrames)
{
  if (!(sampleRate >= 8000.0f && sampleRate <= 768000.0f) || maxFrames <= 0 || maxFrames > 65536)
  {
    gLastError = "invalid sample rate or block size";
    return 0;
  }
  auto inst = std::make_unique<Instance>();
  inst->sampleRate = sampleRate;
  inst->maxFrames = maxFrames;
  inst->io.assign((size_t)maxFrames, 0.0f);
  inst->dcCoeff = 1.0f - 2.0f * (float)M_PI * kDcBlockerCutoffHz / sampleRate;
  for (size_t i = 0; i < gInstances.size(); i++)
  {
    if (!gInstances[i])
    {
      gInstances[i] = std::move(inst);
      return (int)i + 1;
    }
  }
  gInstances.push_back(std::move(inst));
  return (int)gInstances.size();
}

EMSCRIPTEN_KEEPALIVE void rig_destroy(int id)
{
  const size_t index = (size_t)(id - 1);
  if (id <= 0 || index >= gInstances.size())
    return;
  gInstances[index].reset();
  while (!gInstances.empty() && !gInstances.back())
    gInstances.pop_back();
}

/** In-place audio buffer (maxFrames floats). Re-derive heap views after loads. */
EMSCRIPTEN_KEEPALIVE float* rig_buffer(int id)
{
  Instance* inst = Get(id);
  return inst ? inst->io.data() : nullptr;
}

/** Process frames in place. Real-time safe: no allocation once a model is loaded. */
EMSCRIPTEN_KEEPALIVE void rig_process(int id, int frames)
{
  Instance* inst = Get(id);
  if (!inst || frames <= 0 || frames > inst->maxFrames)
    return;
  inst->Process(frames);
}

/**
 * Parse a model file (NAM .nam, AIDA-X .json/.aidax, Proteus .json; detected from
 * content), build it, prewarm it, measure loudness if needed, and swap it in with a
 * fade-in. Not real-time safe. Returns 1 on success, 0 on failure (rig_last_error());
 * on failure the previous model keeps running.
 * slimSize: NAM slimmable size in [0, 1], negative for full size.
 * flags: 1 = normalize loudness, 2 = measure loudness even if the file has it,
 *        4 = use `loudnessDb` (e.g. cached from an earlier load) instead of measuring.
 */
EMSCRIPTEN_KEEPALIVE int rig_load(int id, const char* text, float slimSize, int flags, float loudnessDb)
{
  Instance* inst = Get(id);
  if (!inst)
  {
    gLastError = "invalid instance id";
    return 0;
  }
  try
  {
    const nlohmann::json j = nlohmann::json::parse(text);
    const Format format = rig::DetectFormat(j);
    std::unique_ptr<Runner> runner;
    switch (format)
    {
      case Format::Nam: runner = rig::MakeNamRunner(j, slimSize); break;
      case Format::AidaX: runner = rig::MakeAidaXRunner(j); break;
      case Format::Proteus: runner = rig::MakeProteusRunner(j); break;
      default:
        if (j.is_object() && j.contains("architecture") && !j.contains("config"))
          throw std::runtime_error("AIDA-X WaveNet models (aida-x-train \"architecture\": \"wavenet\") are not supported");
        throw std::runtime_error(
          "unrecognized model file: expected NAM (.nam), AIDA-X (RTNeural keras JSON) or Proteus (state_dict JSON)");
    }

    const bool resampling = std::fabs(runner->sampleRate - (double)inst->sampleRate) > 0.5;
    rig::Resampler up, down;
    int maxBlock = inst->maxFrames;
    if (resampling)
    {
      up.Init(inst->sampleRate, runner->sampleRate);
      down.Init(runner->sampleRate, inst->sampleRate);
      maxBlock = up.MaxOutput(inst->maxFrames);
    }
    runner->Prepare(maxBlock);

    const bool normalize = (flags & kFlagNormalize) != 0;
    bool fromMetadata = false;
    const char* source = "estimated";
    double loudness = 0.0;
    bool valid = false;
    if (runner->hasLoudness && PlausibleLoudness(runner->loudnessDb) && !(flags & kFlagIgnoreMetadataLoudness))
    {
      loudness = runner->loudnessDb;
      valid = true;
      fromMetadata = true;
      source = "metadata";
    }
    else if (normalize && (flags & kFlagLoudnessGiven))
    {
      loudness = loudnessDb;
      valid = PlausibleLoudness(loudness);
      source = "provided";
    }
    else if (normalize)
    {
      loudness = EstimateLoudnessDb(*runner, maxBlock);
      valid = PlausibleLoudness(loudness);
    }

    // Commit.
    inst->runner = std::move(runner);
    inst->resampling = resampling;
    inst->latencySamples = 0;
    inst->fifoLen = 0;
    inst->underruns = 0;
    if (resampling)
    {
      inst->up = std::move(up);
      inst->down = std::move(down);
      inst->modelBuf.assign((size_t)maxBlock + 8, 0.0f);
      inst->downBuf.assign((size_t)inst->down.MaxOutput(maxBlock) + 8, 0.0f);
      inst->fifo.assign((size_t)inst->maxFrames * 4 + 64, 0.0f);
      const float zeros[kFifoPrime] = {};
      inst->PushFifo(zeros, kFifoPrime);
      inst->latencySamples = (int)std::lround(inst->up.LatencyOut() * inst->sampleRate / inst->runner->sampleRate
                                              + inst->down.LatencyOut() + kFifoPrime);
    }
    inst->normalize = normalize;
    inst->loudnessValid = valid;
    inst->loudnessDb = loudness;
    // NAM convention: only metadata loudness in a sane range normalizes; clamp +/-12 dB.
    // (metadata loudness above 0 dB is treated as implausible, like the reference player)
    float target = 1.0f;
    if (normalize && valid && (!fromMetadata || loudness <= 0.0))
    {
      const float db = std::clamp(kLoudnessTargetDb - (float)loudness, -kMaxNormalizeDb, kMaxNormalizeDb);
      target = std::pow(10.0f, db * 0.05f);
    }
    inst->targetGain = target;
    inst->ResetPost();
    inst->StartFadeIn();
    BuildInfo(*inst, source);
    return 1;
  }
  catch (const std::exception& e)
  {
    gLastError = e.what();
  }
  catch (...)
  {
    gLastError = "unknown error while loading model";
  }
  return 0;
}

/** Unload: the instance passes audio through (with a fade-in). */
EMSCRIPTEN_KEEPALIVE void rig_unload(int id)
{
  Instance* inst = Get(id);
  if (!inst)
    return;
  inst->runner.reset();
  inst->resampling = false;
  inst->latencySamples = 0;
  inst->info = "null";
  inst->ResetPost();
  inst->StartFadeIn();
}

EMSCRIPTEN_KEEPALIVE int rig_has_model(int id)
{
  Instance* inst = Get(id);
  return inst && inst->runner ? 1 : 0;
}

/** JSON description of the loaded model ("null" when none). */
EMSCRIPTEN_KEEPALIVE const char* rig_info(int id)
{
  Instance* inst = Get(id);
  gScratch = inst ? inst->info : "null";
  return gScratch.c_str();
}

/** Set a conditioned-model knob (index into info.params), smoothed. */
EMSCRIPTEN_KEEPALIVE void rig_set_param(int id, int index, float value)
{
  Instance* inst = Get(id);
  if (inst && inst->runner)
    inst->runner->SetParam(index, value);
}

/** Re-slim a slimmable NAM model without reparsing (not real-time safe). */
EMSCRIPTEN_KEEPALIVE void rig_set_slim(int id, float size)
{
  Instance* inst = Get(id);
  if (inst && inst->runner && inst->runner->IsSlimmable())
  {
    inst->runner->SetSlimmableSize(size);
    inst->StartFadeIn();
  }
}

/** Reset the model state (prewarmed) and filters. */
EMSCRIPTEN_KEEPALIVE void rig_reset(int id)
{
  Instance* inst = Get(id);
  if (!inst || !inst->runner)
    return;
  inst->runner->Reset();
  if (inst->resampling)
  {
    inst->up.Reset();
    inst->down.Reset();
    inst->fifoLen = 0;
    const float zeros[kFifoPrime] = {};
    inst->PushFifo(zeros, kFifoPrime);
  }
  inst->ResetPost();
}

/** Fade the output to silence over `frames` frames; it stays muted until a load/unload/fade-in. */
EMSCRIPTEN_KEEPALIVE void rig_fade_out(int id, int frames)
{
  Instance* inst = Get(id);
  if (!inst || inst->muted)
    return;
  inst->fadeInRemaining = 0;
  if (frames <= 0)
  {
    inst->muted = true;
    inst->fadeOutTotal = 0;
    return;
  }
  inst->fadeOutTotal = frames;
  inst->fadeOutRemaining = frames;
}

EMSCRIPTEN_KEEPALIVE void rig_fade_in(int id)
{
  Instance* inst = Get(id);
  if (inst)
    inst->StartFadeIn();
}

/** 1 once a fade-out has completed (output is silent). */
EMSCRIPTEN_KEEPALIVE int rig_is_muted(int id)
{
  Instance* inst = Get(id);
  return inst && inst->muted ? 1 : 0;
}

/** Test hook: 1 = skip loudness normalization and DC blocker (raw model output). */
EMSCRIPTEN_KEEPALIVE void rig_set_raw_output(int id, int raw)
{
  Instance* inst = Get(id);
  if (inst)
    inst->rawOutput = raw != 0;
}

EMSCRIPTEN_KEEPALIVE int rig_underruns(int id)
{
  Instance* inst = Get(id);
  return inst ? inst->underruns : 0;
}

/** Detect the format of a model file: 0 unknown, 1 nam, 2 aidax, 3 proteus. */
EMSCRIPTEN_KEEPALIVE int rig_detect(const char* text)
{
  try
  {
    return (int)rig::DetectFormat(nlohmann::json::parse(text));
  }
  catch (...)
  {
    return 0;
  }
}

EMSCRIPTEN_KEEPALIVE const char* rig_last_error() { return gLastError.c_str(); }

/** Bytes currently allocated on the wasm heap (leak checks). */
EMSCRIPTEN_KEEPALIVE int rig_heap_used()
{
  struct mallinfo mi = mallinfo();
  return (int)mi.uordblks;
}

EMSCRIPTEN_KEEPALIVE const char* rig_version()
{
  return "{\"engine\":\"" RIG_ENGINE_VERSION "\",\"namCore\":\"0.6.0+d3189ed\",\"rtneural\":\"c74c295\"}";
}

} // extern "C"
