// Streaming arbitrary-ratio resampler: minimum-phase Kaiser-windowed sinc, polyphase table with
// linear interpolation between phases. Push any number of input samples, get the output samples
// that became computable. The kernel is causal (no look-ahead), so the only delay is its group
// delay: a few samples at guitar frequencies instead of the kHalf samples of a linear-phase kernel.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace rig
{

class Resampler
{
public:
  static constexpr int kHalf = 32;
  static constexpr int kTaps = 2 * kHalf;
  static constexpr int kPhases = 512;

  void Init(double inRate, double outRate)
  {
    mStep = inRate / outRate;
    const Design& d = DesignFor(inRate, outRate);
    mTable = d.table;
    mDelay = d.delay;
    Reset();
  }

  void Reset()
  {
    mHistory.assign((size_t)kTaps * 4, 0.0f);
    mLength = kTaps;
    mIdx = (double)kTaps;
  }

  int MaxOutput(int n) const { return (int)std::ceil((double)n / mStep) + 2; }

  int Process(const float* in, int n, float* out)
  {
    if ((size_t)(mLength + n) > mHistory.size())
      mHistory.resize((size_t)(mLength + n) * 2, 0.0f);
    std::copy(in, in + n, mHistory.begin() + mLength);
    mLength += n;

    int produced = 0;
    // The output at history position idx uses samples floor(idx) - kTaps + 1 .. floor(idx).
    while (true)
    {
      const int base = (int)mIdx;
      if (base >= mLength)
        break;
      const double phase = (mIdx - base) * kPhases;
      const int p = std::min((int)phase, kPhases - 1);
      const float a = (float)(phase - p);
      const float* c0 = &mTable[(size_t)p * kTaps];
      const float* c1 = c0 + kTaps;
      const float* x = &mHistory[(size_t)base];
      float acc0 = 0.0f, acc1 = 0.0f;
      for (int i = 0; i < kTaps; i++)
      {
        acc0 += c0[i] * x[-i];
        acc1 += c1[i] * x[-i];
      }
      out[produced++] = acc0 + a * (acc1 - acc0);
      mIdx += mStep;
    }

    const int drop = (int)mIdx - kTaps;
    if (drop > kTaps)
    {
      std::copy(mHistory.begin() + drop, mHistory.begin() + mLength, mHistory.begin());
      mLength -= drop;
      mIdx -= drop;
    }
    return produced;
  }

  // Group delay at low frequencies, in output samples.
  double LatencyOut() const { return mDelay / mStep; }

private:
  struct Design
  {
    std::vector<float> table;
    double delay = 0.0;
  };

  static const Design& DesignFor(double inRate, double outRate)
  {
    static std::map<std::pair<long, long>, std::unique_ptr<Design>> cache;
    const auto key = std::make_pair(std::lround(inRate * 16), std::lround(outRate * 16));
    auto it = cache.find(key);
    if (it != cache.end())
      return *it->second;
    auto d = std::make_unique<Design>();
    Build(inRate, outRate, *d);
    return *(cache[key] = std::move(d));
  }

  static void Build(double inRate, double outRate, Design& out)
  {
    // Linear-phase prototype at kPhases x the input rate: Kaiser (beta 8.6, ~-90 dB) windowed sinc
    // spanning kTaps input samples, cutoff half a transition below the lower Nyquist.
    const double beta = 8.6;
    const double attenuationDb = beta / 0.1102 + 8.7;
    const double transition = (attenuationDb - 8.0) / (2.285 * 2.0 * M_PI * kTaps);
    const double lowNyquist = 0.5 * std::min(1.0, outRate / inRate);
    const double cutoff = std::max(0.05, lowNyquist - 0.5 * std::min(transition, lowNyquist * 0.5));
    const int len = kTaps * kPhases + 1;
    const double i0Beta = BesselI0(beta);
    std::vector<double> h((size_t)len);
    for (int n = 0; n < len; n++)
    {
      const double d = (double)n / kPhases - kHalf;
      const double x = d / (double)kHalf;
      const double w = std::fabs(x) <= 1.0 ? BesselI0(beta * std::sqrt(1.0 - x * x)) / i0Beta : 0.0;
      const double arg = 2.0 * cutoff * d;
      const double sinc = std::fabs(arg) < 1e-12 ? 1.0 : std::sin(M_PI * arg) / (M_PI * arg);
      h[(size_t)n] = 2.0 * cutoff * sinc * w;
    }

    // Minimum-phase version with the same magnitude response (real cepstrum, folded).
    size_t N = 1;
    while (N < (size_t)len * 8)
      N <<= 1;
    std::vector<std::complex<double>> X(N);
    for (int n = 0; n < len; n++)
      X[(size_t)n] = h[(size_t)n];
    Fft(X, false);
    for (auto& v : X)
      v = std::log(std::max(std::abs(v), 1e-12));
    Fft(X, true);
    for (size_t n = 1; n < N / 2; n++)
      X[n] = 2.0 * X[n].real();
    for (size_t n = N / 2 + 1; n < N; n++)
      X[n] = 0.0;
    X[0] = X[0].real();
    X[N / 2] = X[N / 2].real();
    Fft(X, false);
    for (auto& v : X)
      v = std::exp(v);
    Fft(X, true);
    std::vector<double> m((size_t)len);
    for (int n = 0; n < len; n++)
      m[(size_t)n] = X[(size_t)n].real();

    double sum = 0.0, moment = 0.0;
    for (int n = 0; n < len; n++)
    {
      sum += m[(size_t)n];
      moment += (double)n * m[(size_t)n];
    }
    out.delay = moment / sum / kPhases;

    out.table.assign((size_t)(kPhases + 1) * kTaps, 0.0f);
    for (int p = 0; p <= kPhases; p++)
    {
      double row[kTaps];
      double rs = 0.0;
      for (int i = 0; i < kTaps; i++)
      {
        const int n = i * kPhases + p;
        row[i] = n < len ? m[(size_t)n] : 0.0;
        rs += row[i];
      }
      for (int i = 0; i < kTaps; i++)
        out.table[(size_t)p * kTaps + i] = (float)(row[i] / rs);
    }
  }

  static void Fft(std::vector<std::complex<double>>& a, bool inverse)
  {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++)
    {
      size_t bit = n >> 1;
      for (; j & bit; bit >>= 1)
        j ^= bit;
      j ^= bit;
      if (i < j)
        std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1)
    {
      const double ang = 2.0 * M_PI / (double)len * (inverse ? 1.0 : -1.0);
      const std::complex<double> wl(std::cos(ang), std::sin(ang));
      for (size_t i = 0; i < n; i += len)
      {
        std::complex<double> w(1.0, 0.0);
        for (size_t k = 0; k < len / 2; k++)
        {
          const std::complex<double> u = a[i + k];
          const std::complex<double> v = a[i + k + len / 2] * w;
          a[i + k] = u + v;
          a[i + k + len / 2] = u - v;
          w *= wl;
        }
      }
    }
    if (inverse)
      for (auto& v : a)
        v /= (double)n;
  }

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
  double mDelay = 0.0;
};

} // namespace rig
