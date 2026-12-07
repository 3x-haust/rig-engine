// Loudness estimate for models that carry no loudness metadata.
//
// Follows the measurement described by the NAM trainer (MIT) for its
// `metadata.loudness` field so the numbers are comparable across formats:
// a 1.75 s train of 7 x 0.25 s bursts of instrument-shaped pink noise
// (pink, 2nd-order high-pass 70 Hz, 2nd-order low-pass 1 kHz) at -39 .. -15
// dBFS RMS in 4 dB steps with 10 ms raised-cosine edges; the model output is
// K-weighted (ITU-R BS.1770), each burst measured with 30 ms trimmed from
// both edges, burst levels averaged in dB, plus a +3 dB calibration offset.
// The stimulus is generated here from a fixed seed (not the trainer's file),
// at the model's own sample rate.
#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace rig
{

struct Biquad
{
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  double z1 = 0, z2 = 0;
  double Tick(double x)
  {
    const double y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
  static Biquad LowPass(double fs, double f, double q)
  {
    const double w = 2 * M_PI * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q);
    const double a0 = 1 + al;
    Biquad b;
    b.b0 = (1 - c) / 2 / a0;
    b.b1 = (1 - c) / a0;
    b.b2 = (1 - c) / 2 / a0;
    b.a1 = -2 * c / a0;
    b.a2 = (1 - al) / a0;
    return b;
  }
  static Biquad HighPass(double fs, double f, double q)
  {
    const double w = 2 * M_PI * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q);
    const double a0 = 1 + al;
    Biquad b;
    b.b0 = (1 + c) / 2 / a0;
    b.b1 = -(1 + c) / a0;
    b.b2 = (1 + c) / 2 / a0;
    b.a1 = -2 * c / a0;
    b.a2 = (1 - al) / a0;
    return b;
  }
};

// ITU-R BS.1770 K-weighting at an arbitrary rate (stage 1 shelf, stage 2 HPF).
inline void KWeighting(double fs, Biquad& shelf, Biquad& hpf)
{
  {
    const double G = 3.999843853973347, Q = 0.7071752369554196, fc = 1681.974450955533;
    const double K = std::tan(M_PI * fc / fs);
    const double Vh = std::pow(10.0, G / 20.0);
    const double Vb = std::pow(Vh, 0.4996667741545416);
    const double a0 = 1.0 + K / Q + K * K;
    shelf.b0 = (Vh + Vb * K / Q + K * K) / a0;
    shelf.b1 = 2.0 * (K * K - Vh) / a0;
    shelf.b2 = (Vh - Vb * K / Q + K * K) / a0;
    shelf.a1 = 2.0 * (K * K - 1.0) / a0;
    shelf.a2 = (1.0 - K / Q + K * K) / a0;
  }
  {
    const double Q = 0.5003270373238773, fc = 38.13547087602444;
    const double K = std::tan(M_PI * fc / fs);
    const double a0 = 1.0 + K / Q + K * K;
    hpf.b0 = 1.0;
    hpf.b1 = -2.0;
    hpf.b2 = 1.0;
    hpf.a1 = 2.0 * (K * K - 1.0) / a0;
    hpf.a2 = (1.0 - K / Q + K * K) / a0;
  }
}

constexpr int kLoudnessBursts = 7;

inline std::vector<float> LoudnessStimulus(double fs)
{
  const int burstLen = (int)std::lround(0.25 * fs);
  const int edge = (int)std::lround(0.010 * fs);
  std::vector<float> out((size_t)burstLen * kLoudnessBursts, 0.0f);
  uint64_t state = 0x9E3779B97F4A7C15ull;
  auto white = [&state]() {
    // xorshift64* -> uniform in [-1, 1)
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    const uint64_t r = state * 0x2545F4914F6CDD1Dull;
    return (double)(r >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  };
  // Paul Kellet's refined pink filter
  double p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0;
  Biquad hp = Biquad::HighPass(fs, 70.0, M_SQRT1_2);
  Biquad lp = Biquad::LowPass(fs, 1000.0, M_SQRT1_2);
  // Settle filters before the first burst.
  std::vector<double> shaped((size_t)burstLen * kLoudnessBursts);
  for (int i = -(int)fs; i < (int)shaped.size(); i++)
  {
    const double w = white();
    p0 = 0.99886 * p0 + w * 0.0555179;
    p1 = 0.99332 * p1 + w * 0.0750759;
    p2 = 0.96900 * p2 + w * 0.1538520;
    p3 = 0.86650 * p3 + w * 0.3104856;
    p4 = 0.55000 * p4 + w * 0.5329522;
    p5 = -0.7616 * p5 - w * 0.0168980;
    const double pink = p0 + p1 + p2 + p3 + p4 + p5 + p6 + w * 0.5362;
    p6 = w * 0.115926;
    const double y = lp.Tick(hp.Tick(pink));
    if (i >= 0)
      shaped[(size_t)i] = y;
  }
  for (int b = 0; b < kLoudnessBursts; b++)
  {
    const double targetDb = -39.0 + 4.0 * b;
    double ms = 0.0;
    for (int i = 0; i < burstLen; i++)
      ms += shaped[(size_t)(b * burstLen + i)] * shaped[(size_t)(b * burstLen + i)];
    ms /= burstLen;
    const double gain = std::pow(10.0, targetDb / 20.0) / std::sqrt(ms);
    for (int i = 0; i < burstLen; i++)
    {
      double env = 1.0;
      if (i < edge)
        env = 0.5 - 0.5 * std::cos(M_PI * i / edge);
      else if (i >= burstLen - edge)
        env = 0.5 - 0.5 * std::cos(M_PI * (burstLen - 1 - i) / edge);
      out[(size_t)(b * burstLen + i)] = (float)(shaped[(size_t)(b * burstLen + i)] * gain * env);
    }
  }
  return out;
}

// Measure the loudness (dB) of y, the model's response to LoudnessStimulus(fs).
inline double BurstTrainLoudnessDb(const std::vector<float>& y, double fs)
{
  Biquad shelf, hpf;
  KWeighting(fs, shelf, hpf);
  const int n = (int)y.size();
  const int burstLen = n / kLoudnessBursts;
  const int trim = std::min((int)(0.030 * fs), burstLen / 4);
  std::vector<double> k((size_t)n);
  for (int i = 0; i < n; i++)
    k[(size_t)i] = hpf.Tick(shelf.Tick((double)y[(size_t)i]));
  double sumDb = 0.0;
  for (int b = 0; b < kLoudnessBursts; b++)
  {
    double ms = 0.0;
    int count = 0;
    for (int i = b * burstLen + trim; i < (b + 1) * burstLen - trim; i++)
    {
      ms += k[(size_t)i] * k[(size_t)i];
      count++;
    }
    ms = count > 0 ? ms / count : 0.0;
    if (!(ms > 0.0) || !std::isfinite(ms))
      return -INFINITY;
    sumDb += -0.691 + 10.0 * std::log10(ms);
  }
  return sumDb / kLoudnessBursts + 3.0;
}

} // namespace rig
