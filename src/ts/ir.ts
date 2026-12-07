/** The parts of an AudioBuffer irGainDb() reads (a real AudioBuffer works). */
export interface ImpulseResponseLike {
  readonly numberOfChannels: number;
  readonly sampleRate: number;
  readonly length: number;
  getChannelData(channel: number): Float32Array;
}

export interface IrGainOptions {
  /** Band edges in Hz. Default 100 and 5000. */
  lowHz?: number;
  highHz?: number;
}

/**
 * Gain in dB that brings a cabinet impulse response to unity mean in-band
 * response. The IR (channels averaged) is transformed with an FFT, its power
 * response is averaged over lowHz..highHz with equal weight per octave, and the
 * returned gain is -10*log10(mean power). Apply it as a GainNode after (or
 * baked into) a ConvolverNode with `normalize = false`.
 */
export function irGainDb(buffer: ImpulseResponseLike, options: IrGainOptions = {}): number {
  const lowHz = options.lowHz ?? 100;
  const highHz = options.highHz ?? 5000;
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const channels = buffer.numberOfChannels;
  if (!(len > 0) || !(channels > 0) || !(sr > 0)) throw new Error('irGainDb: empty buffer');
  if (!(highHz > lowHz) || lowHz <= 0) throw new Error('irGainDb: invalid band');

  // FFT size: at least the IR, and fine enough for ~1/12-octave resolution at lowHz.
  const minSize = Math.max(len, Math.ceil(sr / (lowHz * 0.05)));
  let n = 1;
  while (n < minSize) n <<= 1;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let c = 0; c < channels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < len; i++) re[i] += data[i] / channels;
  }
  fft(re, im);

  const binHz = sr / n;
  const first = Math.max(1, Math.ceil(lowHz / binHz));
  const last = Math.min(n / 2, Math.floor(highHz / binHz));
  let num = 0;
  let den = 0;
  for (let k = first; k <= last; k++) {
    const w = 1 / (k * binHz); // equal weight per octave
    num += w * (re[k] * re[k] + im[k] * im[k]);
    den += w;
  }
  if (!(den > 0)) throw new Error('irGainDb: band is outside the IR bandwidth');
  const mean = num / den;
  if (!(mean > 0) || !Number.isFinite(mean)) throw new Error('irGainDb: silent impulse response');
  return -10 * Math.log10(mean);
}

/** In-place iterative radix-2 complex FFT (n must be a power of two). */
function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    const wr = Math.cos(step);
    const wi = Math.sin(step);
    for (let start = 0; start < n; start += size) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k++) {
        const a = start + k;
        const b = a + half;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}
