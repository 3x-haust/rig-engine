// Streaming arbitrary-ratio resampler (Kaiser-windowed sinc, polyphase table with
// linear interpolation between phases). Push any number of input samples, get the
// output samples that became computable. Latency: kHalf input samples.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace rig
{

class Resampler
{
public:
  static constexpr int kHalf = 32;      // taps on each side of the centre
  static constexpr int kTaps = 2 * kHalf;
  static constexpr int kPhases = 512;   // table resolution (linear interp between)

  void Init(double inRate, double outRate)
  {
    mStep = inRate / outRate;
    // Kaiser window, beta 8.6 (~ -90 dB sidelobes). Transition band of a
    // 64-tap kernel at this beta is ~0.16 * inRate wide; centre the cutoff
    // half a transition below the lower Nyquist so the stop band starts there.
    const double beta = 8.6;
    const double attenuationDb = beta / 0.1102 + 8.7;
    const double transition = (attenuationDb - 8.0) / (2.285 * 2.0 * M_PI * kTaps); // cycles/sample (input)
    const double lowNyquist = 0.5 * std::min(1.0, outRate / inRate);
    const double cutoff = std::max(0.05, lowNyquist - 0.5 * std::min(transition, lowNyquist * 0.5));
    mTable.assign((size_t)(kPhases + 1) * kTaps, 0.0f);
    const double i0Beta = BesselI0(beta);
    for (int p = 0; p <= kPhases; p++)
    {
      const double frac = (double)p / kPhases;
      double sum = 0.0;
      double row[kTaps];
      for (int i = 0; i < kTaps; i++)
      {
        // tap i multiplies input sample (floor(t) - kHalf + 1 + i); distance from t:
        const double d = (double)(kHalf - 1 - i) + frac;
        const double x = d / (double)kHalf;
        double w = 0.0;
        if (std::fabs(x) <= 1.0)
          w = BesselI0(beta * std::sqrt(1.0 - x * x)) / i0Beta;
        const double arg = 2.0 * cutoff * d;
        const double sinc = std::fabs(arg) < 1e-12 ? 1.0 : std::sin(M_PI * arg) / (M_PI * arg);
        row[i] = 2.0 * cutoff * sinc * w;
        sum += row[i];
      }
      for (int i = 0; i < kTaps; i++)
        mTable[(size_t)p * kTaps + i] = (float)(row[i] / sum);
    }
    Reset();
  }

  void Reset()
  {
    // Pre-roll kTaps zeros: the output stream is the input delayed by kHalf
    // input samples, and every Process() call yields ~n/step outputs at once.
    mHistory.assign((size_t)kTaps * 4, 0.0f);
    mLength = kTaps;
    mIdx = (double)(kHalf - 1);
  }

  // Upper bound on outputs produced by pushing n inputs.
  int MaxOutput(int n) const { return (int)std::ceil((double)n / mStep) + 2; }

  // Push n samples; writes produced samples to out (capacity >= MaxOutput(n)).
  int Process(const float* in, int n, float* out)
  {
    if ((size_t)(mLength + n) > mHistory.size())
      mHistory.resize((size_t)(mLength + n) * 2, 0.0f);
    std::copy(in, in + n, mHistory.begin() + mLength);
    mLength += n;

    int produced = 0;
    // The output at history position idx uses samples floor(idx)-kHalf+1 ..
    // floor(idx)+kHalf.
    while (true)
    {
      const int base = (int)mIdx;
      if (base + kHalf >= mLength)
        break;
      const double phase = (mIdx - base) * kPhases;
      const int p = std::min((int)phase, kPhases - 1);
      const float a = (float)(phase - p);
      const float* c0 = &mTable[(size_t)p * kTaps];
      const float* c1 = c0 + kTaps;
      const float* x = &mHistory[(size_t)(base - kHalf + 1)];
      float acc0 = 0.0f, acc1 = 0.0f;
      for (int i = 0; i < kTaps; i++)
      {
        acc0 += c0[i] * x[i];
        acc1 += c1[i] * x[i];
      }
      out[produced++] = acc0 + a * (acc1 - acc0);
      mIdx += mStep;
    }

    // Drop history that no future output can reach.
    const int drop = (int)mIdx - kHalf + 1 - 1;
    if (drop > kTaps)
    {
      std::copy(mHistory.begin() + drop, mHistory.begin() + mLength, mHistory.begin());
      mLength -= drop;
      mIdx -= drop;
    }
    return produced;
  }

  // Group delay in output samples.
  double LatencyOut() const { return (double)(kHalf + 1) / mStep; }

private:
  static double BesselI0(double x)
  {
    double sum = 1.0, term = 1.0;
    const double q = x * x / 4.0;
    for (int k = 1; k < 64; k++)
    {
      term *= q / ((double)k * k);
      sum += term;
      if (term < sum * 1e-17)
        break;
    }
    return sum;
  }

  std::vector<float> mTable;
  std::vector<float> mHistory;
  int mLength = 0;
  double mIdx = 0.0;
  double mStep = 1.0;
};

} // namespace rig
