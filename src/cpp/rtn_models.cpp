// AIDA-X (RTNeural keras-style JSON) and Proteus / GuitarML (PyTorch state_dict JSON)
// loaders. Both run on RTNeural's dynamic model API.
//
// Written from the file formats only (field names and tensor layouts); no code is
// taken from the GPL-licensed AIDA-X or Proteus plugins.
#include "models.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <RTNeural/RTNeural.h>

namespace rig
{

const char* FormatName(Format f)
{
  switch (f)
  {
    case Format::Nam: return "nam";
    case Format::AidaX: return "aidax";
    case Format::Proteus: return "proteus";
    default: return "none";
  }
}

Format DetectFormat(const nlohmann::json& j)
{
  if (!j.is_object())
    return Format::None;
  if (j.contains("architecture") && j.contains("config") && j.contains("weights"))
    return Format::Nam;
  if (j.contains("model_data") && j.contains("state_dict"))
    return Format::Proteus;
  if (j.contains("layers") && j["layers"].is_array() && j.contains("in_shape"))
    return Format::AidaX;
  return Format::None;
}

nlohmann::json ScalarMetadata(const nlohmann::json& m)
{
  nlohmann::json out = nlohmann::json::object();
  if (!m.is_object())
    return out;
  for (auto it = m.begin(); it != m.end(); ++it)
  {
    const auto& v = it.value();
    if (v.is_string())
    {
      const auto& s = v.get_ref<const std::string&>();
      if (s.size() <= 1024)
        out[it.key()] = s;
    }
    else if (v.is_number() || v.is_boolean())
      out[it.key()] = v;
  }
  return out;
}

namespace
{

using Json = nlohmann::json;

[[noreturn]] void Fail(const std::string& what) { throw std::runtime_error(what); }

// Shape of a (possibly nested) numeric JSON array: {rows, cols} or {len, 0}.
std::pair<size_t, size_t> Shape2(const Json& a, const std::string& what)
{
  if (!a.is_array() || a.empty())
    Fail(what + ": expected a non-empty array");
  if (a[0].is_array())
  {
    const size_t cols = a[0].size();
    for (const auto& row : a)
    {
      if (!row.is_array() || row.size() != cols)
        Fail(what + ": ragged matrix");
      for (const auto& v : row)
        if (!v.is_number())
          Fail(what + ": non-numeric weight");
    }
    return {a.size(), cols};
  }
  for (const auto& v : a)
    if (!v.is_number())
      Fail(what + ": non-numeric weight");
  return {a.size(), 0};
}

void Expect(bool ok, const std::string& what)
{
  if (!ok)
    Fail(what);
}

std::string Upper(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::toupper(c); });
  return s;
}

double ParseRate(const Json& v)
{
  if (v.is_number())
    return v.get<double>();
  if (v.is_string())
  {
    try
    {
      return std::stod(v.get<std::string>());
    }
    catch (...)
    {
      return -1.0;
    }
  }
  return -1.0;
}

// Inference runs on RTNeural's dynamic Model (Eigen backend). Fixed-size ModelT
// variants were measured too: in wasm they were slower with Eigen and only ~20%
// faster with xsimd while tripling the binary, so they are not used.
class RtnRunner final : public Runner
{
public:
  std::unique_ptr<RTNeural::Model<float>> model;
  int inSize = 1;
  float inGain = 1.0f;
  float outGain = 1.0f;
  bool skip = false;

  void Prepare(int) override
  {
    // ~20 ms one-pole smoothing for knob inputs
    mSmooth = (float)std::exp(-1.0 / (0.02 * sampleRate));
    Reset();
  }

  void Reset() override
  {
    model->reset();
    for (int p = 0; p < 2; p++)
      mCur[p] = mTarget[p];
    float x[4] = {0, 0, 0, 0};
    for (int i = 0; i < prewarmSamples; i++)
    {
      x[0] = 0.0f;
      for (int p = 0; p + 1 < inSize; p++)
        x[1 + p] = mCur[p];
      model->forward(x);
    }
  }

  void Process(float* in, float* out, int n) override
  {
    alignas(16) float x[4] = {0, 0, 0, 0};
    const int np = inSize - 1;
    for (int i = 0; i < n; i++)
    {
      const float s = in[i] * inGain;
      x[0] = s;
      for (int p = 0; p < np; p++)
      {
        mCur[p] = mTarget[p] + mSmooth * (mCur[p] - mTarget[p]);
        x[1 + p] = mCur[p];
      }
      float y = model->forward(x);
      if (skip)
        y += s;
      out[i] = y * outGain;
    }
  }

  void SetParam(int index, float value) override
  {
    if (index < 0 || index >= (int)params.size() || !std::isfinite(value))
      return;
    mTarget[index] = std::clamp(value, params[(size_t)index].min, params[(size_t)index].max);
  }

  void InitParams(const std::vector<std::string>& names)
  {
    params.clear();
    for (int p = 0; p + 1 < inSize; p++)
    {
      ParamInfo info;
      info.name = p < (int)names.size() ? names[(size_t)p] : ("Param " + std::to_string(p + 1));
      params.push_back(info);
      mTarget[p] = mCur[p] = info.def;
    }
  }

private:
  float mTarget[2] = {0.5f, 0.5f};
  float mCur[2] = {0.5f, 0.5f};
  float mSmooth = 0.999f;
};

std::vector<std::string> ParamNames(const Json& md, int count)
{
  std::vector<std::string> names;
  for (const char* key : {"params", "parameters", "param_names", "knobs"})
  {
    if (!md.is_object() || !md.contains(key) || !md[key].is_array())
      continue;
    for (const auto& p : md[key])
    {
      if (p.is_string())
        names.push_back(p.get<std::string>());
      else if (p.is_object() && p.contains("name") && p["name"].is_string())
        names.push_back(p["name"].get<std::string>());
    }
    break;
  }
  if ((int)names.size() > count)
    names.resize((size_t)count);
  for (auto& n : names)
    if (n.size() > 64)
      n.resize(64);
  for (int i = 0; i < (int)names.size(); i++)
    if (names[(size_t)i].empty())
      names[(size_t)i] = "Param " + std::to_string(i + 1);
  return names;
}

} // namespace

// ---------------------------------------------------------------------------
// AIDA-X: {"in_shape":[null,null,N], "layers":[{type, shape, weights, activation}...],
//          "in_skip"?, "in_gain"? (dB), "out_gain"? (dB), "metadata"?}
// Keras conventions: LSTM weights [W (in x 4H), U (H x 4H), b (4H)] gate order i,f,c,o;
// GRU weights [W (in x 3H), U (H x 3H), b (2 x 3H)] gate order z,r,h (reset_after);
// Dense weights [W (in x out), b (out)]. Recurrent layers may carry a settled
// initial state as trailing entries (h, c); it is the state after one second of
// silence, which the prewarm below reproduces.
std::unique_ptr<Runner> MakeAidaXRunner(const Json& j)
{
  const Json& inShape = j.at("in_shape");
  Expect(inShape.is_array() && !inShape.empty() && inShape.back().is_number_integer(), "in_shape: expected [null, null, N]");
  const int inSize = inShape.back().get<int>();
  Expect(inSize >= 1 && inSize <= 3, "in_shape: 1 to 3 inputs (audio + up to 2 knobs) are supported, got " + std::to_string(inSize));

  const Json& layers = j.at("layers");
  Expect(layers.is_array() && !layers.empty(), "layers: expected a non-empty array");

  auto r = std::make_unique<RtnRunner>();
  r->format = Format::AidaX;
  r->inSize = inSize;
  auto model = std::make_unique<RTNeural::Model<float>>(inSize);

  bool settled = false;
  std::ostringstream arch;
  int cur = inSize;
  for (size_t li = 0; li < layers.size(); li++)
  {
    const Json& l = layers[li];
    const std::string where = "layers[" + std::to_string(li) + "]";
    const std::string type = l.at("type").get<std::string>();
    const Json& shape = l.at("shape");
    Expect(shape.is_array() && !shape.empty() && shape.back().is_number_integer(), where + ".shape: expected [null, null, N]");
    const int dims = shape.back().get<int>();
    Expect(dims >= 1 && dims <= 1024, where + ": unsupported size " + std::to_string(dims));
    const Json empty = Json::array();
    const Json& w = l.contains("weights") ? l["weights"] : empty;
    const std::string act = l.contains("activation") && l["activation"].is_string() ? l["activation"].get<std::string>() : "";

    if (arch.tellp() > 0)
      arch << " > ";

    if (type == "lstm" || type == "gru")
    {
      const bool lstm = type == "lstm";
      const size_t g = lstm ? 4 : 3;
      Expect(w.is_array() && w.size() >= 3, where + ": expected [kernel, recurrent, bias] weights");
      Expect(Shape2(w[0], where + ".kernel") == std::make_pair((size_t)cur, g * dims), where + ": kernel shape mismatch");
      Expect(Shape2(w[1], where + ".recurrent") == std::make_pair((size_t)dims, g * dims), where + ": recurrent shape mismatch");
      const auto b = Shape2(w[2], where + ".bias");
      if (lstm)
        Expect(b == std::make_pair(g * dims, (size_t)0), where + ": bias shape mismatch");
      else
        Expect(b == std::make_pair((size_t)2, g * dims), where + ": GRU bias must be 2 x 3H (reset_after)");
      if (w.size() > 3)
        settled = true;
      if (lstm)
        model->addLayer(RTNeural::json_parser::createLSTM<float>(cur, dims, w).release());
      else
        model->addLayer(RTNeural::json_parser::createGRU<float>(cur, dims, w).release());
      Expect(act.empty() || act == "tanh", where + ": recurrent activation '" + act + "' not supported");
      arch << (lstm ? "LSTM-" : "GRU-") << dims;
      cur = dims;
    }
    else if (type == "dense" || type == "time-distributed-dense")
    {
      Expect(w.is_array() && w.size() >= 1, where + ": expected [kernel, bias] weights");
      Expect(Shape2(w[0], where + ".kernel") == std::make_pair((size_t)cur, (size_t)dims), where + ": kernel shape mismatch");
      if (w.size() >= 2)
        Expect(Shape2(w[1], where + ".bias") == std::make_pair((size_t)dims, (size_t)0), where + ": bias shape mismatch");
      model->addLayer(RTNeural::json_parser::createDense<float>(cur, dims, w).release());
      arch << "Dense-" << dims;
      cur = dims;
      if (!act.empty())
      {
        auto a = RTNeural::json_parser::createActivation<float>(act, dims);
        Expect(a != nullptr, where + ": activation '" + act + "' not supported");
        model->addLayer(a.release());
        arch << "(" << act << ")";
      }
    }
    else if (type == "activation")
    {
      Expect(dims == cur, where + ": activation size mismatch");
      auto a = RTNeural::json_parser::createActivation<float>(act, dims);
      Expect(a != nullptr, where + ": activation '" + act + "' not supported");
      model->addLayer(a.release());
      arch << act;
    }
    else if (type == "prelu")
    {
      model->addLayer(RTNeural::json_parser::createPReLU<float>(cur, w).release());
      arch << "PReLU";
    }
    else
    {
      Fail(where + ": layer type '" + type + "' is not supported (supported: lstm, gru, dense, activation, prelu)");
    }
  }
  Expect(cur == 1, "the last layer must have exactly one output, got " + std::to_string(cur));
  r->architecture = arch.str();

  r->model = std::move(model);

  if (j.contains("in_skip") && j["in_skip"].is_number())
  {
    const int s = j["in_skip"].get<int>();
    Expect(s == 0 || s == 1, "in_skip: only 0 or 1 is supported");
    r->skip = s == 1;
  }
  if (j.contains("in_gain") && j["in_gain"].is_number())
    r->inGain = (float)std::pow(10.0, j["in_gain"].get<double>() / 20.0);
  if (j.contains("out_gain") && j["out_gain"].is_number())
    r->outGain = (float)std::pow(10.0, j["out_gain"].get<double>() / 20.0);

  const Json md = j.contains("metadata") ? j["metadata"] : Json::object();
  double rate = -1.0;
  for (const char* key : {"samplerate", "sample_rate", "sampleRate"})
  {
    if (md.is_object() && md.contains(key))
      rate = ParseRate(md[key]);
    else if (j.contains(key))
      rate = ParseRate(j[key]);
    if (rate > 0.0)
      break;
  }
  r->sampleRateKnown = rate >= 8000.0 && rate <= 384000.0;
  r->sampleRate = r->sampleRateKnown ? rate : 48000.0;
  r->metadata = ScalarMetadata(md);
  r->InitParams(ParamNames(md, inSize - 1));
  // One second of silence reproduces an exported settled state; otherwise a
  // short settle is enough to remove the start-up transient.
  r->prewarmSamples = settled ? (int)std::lround(r->sampleRate) : 2048;
  return r;
}

// ---------------------------------------------------------------------------
// Proteus / GuitarML (Automated-GuitarAmpModelling "SimpleRNN"):
// {"model_data": {model, input_size, skip, output_size, unit_type, num_layers,
//  hidden_size, bias_fl}, "state_dict": {"rec.weight_ih_l0": [[..]] (gH x in),
//  "rec.weight_hh_l0" (gH x H), "rec.bias_ih_l0", "rec.bias_hh_l0", "lin.weight" (1 x H),
//  "lin.bias"}} with PyTorch gate order (LSTM i,f,g,o; GRU r,z,n). Output =
//  lin(rnn(x)) + x when skip. Trained at 44.1 kHz unless the file says otherwise.
std::unique_ptr<Runner> MakeProteusRunner(const Json& j)
{
  const Json& md = j.at("model_data");
  const Json& sd = j.at("state_dict");
  Expect(md.is_object() && sd.is_object(), "model_data and state_dict must be objects");

  const std::string unit = Upper(md.value("unit_type", std::string("LSTM")));
  Expect(unit == "LSTM" || unit == "GRU", "unit_type '" + unit + "' is not supported (LSTM or GRU)");
  const bool lstm = unit == "LSTM";
  const int inSize = md.value("input_size", 1);
  Expect(inSize >= 1 && inSize <= 3, "input_size: 1 to 3 inputs (audio + up to 2 knobs) are supported");
  const int hidden = md.at("hidden_size").get<int>();
  Expect(hidden >= 1 && hidden <= 1024, "hidden_size out of range");
  const int numLayers = md.value("num_layers", 1);
  Expect(numLayers >= 1 && numLayers <= 8, "num_layers out of range");
  const int outSize = md.value("output_size", 1);
  Expect(outSize == 1, "only output_size 1 is supported");
  const bool bias = md.value("bias_fl", true);
  const size_t g = lstm ? 4 : 3;

  auto r = std::make_unique<RtnRunner>();
  r->format = Format::Proteus;
  r->inSize = inSize;
  r->skip = md.value("skip", 0) != 0;
  auto model = std::make_unique<RTNeural::Model<float>>(inSize);

  for (int n = 0; n < numLayers; n++)
  {
    const std::string sfx = "_l" + std::to_string(n);
    const int in = n == 0 ? inSize : hidden;
    Expect(Shape2(sd.at("rec.weight_ih" + sfx), "rec.weight_ih" + sfx) == std::make_pair(g * hidden, (size_t)in), "rec.weight_ih" + sfx + ": shape mismatch");
    Expect(Shape2(sd.at("rec.weight_hh" + sfx), "rec.weight_hh" + sfx) == std::make_pair(g * hidden, (size_t)hidden), "rec.weight_hh" + sfx + ": shape mismatch");
    if (bias)
    {
      Expect(Shape2(sd.at("rec.bias_ih" + sfx), "rec.bias_ih" + sfx) == std::make_pair(g * hidden, (size_t)0), "rec.bias_ih" + sfx + ": shape mismatch");
      Expect(Shape2(sd.at("rec.bias_hh" + sfx), "rec.bias_hh" + sfx) == std::make_pair(g * hidden, (size_t)0), "rec.bias_hh" + sfx + ": shape mismatch");
    }
    if (lstm)
    {
      auto layer = std::make_unique<RTNeural::LSTMLayer<float>>(in, hidden);
      RTNeural::torch_helpers::loadLSTM<float>(sd, "rec.", *layer, bias, n);
      model->addLayer(layer.release());
    }
    else
    {
      auto layer = std::make_unique<RTNeural::GRULayer<float>>(in, hidden);
      RTNeural::torch_helpers::loadGRU<float>(sd, "rec.", *layer, bias, n);
      model->addLayer(layer.release());
    }
  }
  Expect(Shape2(sd.at("lin.weight"), "lin.weight") == std::make_pair((size_t)1, (size_t)hidden), "lin.weight: shape mismatch");
  const bool linBias = sd.contains("lin.bias");
  if (linBias)
    Expect(Shape2(sd.at("lin.bias"), "lin.bias") == std::make_pair((size_t)1, (size_t)0), "lin.bias: shape mismatch");
  auto dense = std::make_unique<RTNeural::Dense<float>>(hidden, 1);
  RTNeural::torch_helpers::loadDense<float>(sd, "lin.", *dense, linBias);
  model->addLayer(dense.release());

  r->model = std::move(model);

  std::ostringstream arch;
  if (numLayers > 1)
    arch << numLayers << "x";
  arch << unit << "-" << hidden;
  r->architecture = arch.str();

  double rate = -1.0;
  for (const char* key : {"sample_rate", "samplerate", "sampleRate"})
  {
    if (md.contains(key))
      rate = ParseRate(md[key]);
    else if (j.contains(key))
      rate = ParseRate(j[key]);
    if (rate > 0.0)
      break;
  }
  r->sampleRateKnown = rate >= 8000.0 && rate <= 384000.0;
  r->sampleRate = r->sampleRateKnown ? rate : 44100.0;
  r->metadata = ScalarMetadata(md);
  if (j.contains("metadata"))
    r->metadata.update(ScalarMetadata(j["metadata"]));
  std::vector<std::string> names = ParamNames(j.contains("metadata") ? j["metadata"] : md, inSize - 1);
  if (names.empty() && inSize == 2)
    names.push_back("Gain"); // Proteus maps its single conditioned knob to drive/gain
  r->InitParams(names);
  r->prewarmSamples = 2048;
  return r;
}

} // namespace rig
