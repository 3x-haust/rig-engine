/**
 * Capture (reamp) test signals: the signal played into the gear, a level-check
 * signal and a latency-measurement signal. Everything is generated here except
 * optional guitar DI recordings passed in by the caller.
 */

export type Range = [start: number, end: number];

export interface CaptureLayout {
  /** Identifies the signal layout; stored with captures. */
  version: string;
  sampleRate: number;
  length: number;
  /** Quiet region before any sound, for the noise floor of the return. */
  noise: Range;
  /** Start sample of the start / end sync chirps (see `syncChirp`). */
  syncStart: number;
  syncEnd: number;
  syncLength: number;
  /** Regions used for training. */
  train: Range[];
  /** Held-out region used for the validation ESR. */
  validation: Range;
  /** Largest absolute sample value of the signal. */
  peak: number;
  /** What the train regions contain, for display. */
  parts: { name: string; range: Range }[];
}

export interface CaptureSignal {
  signal: Float32Array;
  layout: CaptureLayout;
}

export interface CaptureSignalOptions {
  sampleRate?: number;
  /** 'full' (~2.5 min, single capture) or 'short' (~70 s, one pass of a knob capture). */
  kind?: 'full' | 'short';
  /** Guitar / bass DI recordings at `sampleRate`, mono. Optional; synthetic plucks are always included. */
  di?: { train: Float32Array[]; validation?: Float32Array };
  seed?: number;
}

export const SIGNAL_VERSION = 'rig-capture-1';
export const SIGNAL_PEAK = 0.9;

function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

/** Exponential sine chirp with raised-cosine edges, used to align recordings. */
export function syncChirp(sampleRate = 48000, amp = 0.5): Float32Array {
  const n = Math.round(sampleRate * 0.085);
  const f0 = 150;
  const f1 = Math.min(12000, sampleRate * 0.4);
  const T = n / sampleRate;
  const k = Math.log(f1 / f0);
  const out = new Float32Array(n);
  const edge = Math.round(n * 0.08);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const ph = ((2 * Math.PI * f0 * T) / k) * (Math.exp((t / T) * k) - 1);
    let w = 1;
    if (i < edge) w = 0.5 - 0.5 * Math.cos((Math.PI * i) / edge);
    else if (i > n - edge) w = 0.5 - 0.5 * Math.cos((Math.PI * (n - i)) / edge);
    out[i] = amp * w * Math.sin(ph);
  }
  return out;
}

function sweep(sampleRate: number, seconds: number, amp: number, f0 = 30, f1 = 18000): Float32Array {
  const n = Math.round(sampleRate * seconds);
  const out = new Float32Array(n);
  const k = Math.log(f1 / f0);
  const fade = Math.round(sampleRate * 0.01);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const ph = ((2 * Math.PI * f0 * seconds) / k) * (Math.exp((t / seconds) * k) - 1);
    const w = Math.min(1, i / fade, (n - 1 - i) / fade);
    out[i] = amp * w * Math.sin(ph);
  }
  return out;
}

/** Pink-ish noise in blocks of random level, each block peak-limited. */
function noiseBlocks(sampleRate: number, seconds: number, rand: () => number, maxAmp: number): Float32Array {
  const n = Math.round(sampleRate * seconds);
  const out = new Float32Array(n);
  const block = Math.round(sampleRate * 0.5);
  let b0 = 0, b1 = 0, b2 = 0;
  for (let s = 0; s < n; s += block) {
    const db = -42 + 41 * rand();
    const amp = Math.min(maxAmp, Math.pow(10, db / 20));
    const len = Math.min(block, n - s);
    const fade = Math.round(sampleRate * 0.005);
    for (let i = 0; i < len; i++) {
      const w = (rand() + rand() + rand() - 1.5) * 1.15;
      // Paul Kellet's economy pink filter
      b0 = 0.99765 * b0 + w * 0.099046;
      b1 = 0.963 * b1 + w * 0.2965164;
      b2 = 0.57 * b2 + w * 1.0526913;
      const p = (b0 + b1 + b2 + w * 0.1848) * 0.25;
      const e = Math.min(1, i / fade, (len - 1 - i) / fade);
      out[s + i] = Math.max(-amp, Math.min(amp, p * amp * 1.6)) * e;
    }
  }
  return out;
}

/** Karplus-Strong plucked notes and chords with random dynamics. */
export function plucks(sampleRate: number, seconds: number, seed: number, maxAmp = SIGNAL_PEAK): Float32Array {
  const rand = rng(seed);
  const n = Math.round(sampleRate * seconds);
  const y = new Float64Array(n);
  const roots = [82.41, 87.31, 98.0, 110.0, 123.47, 146.83, 164.81, 196.0, 220.0, 246.94, 293.66, 329.63, 392.0, 440.0, 659.25];
  const shapes = [[0], [0, 7, 12], [0, 4, 7, 12], [0, 3, 7, 12, 15], [0, 7], [0, 5, 10]];
  let t = 0;
  while (t < n) {
    const root = roots[Math.floor(rand() * roots.length)];
    const shape = shapes[Math.floor(rand() * shapes.length)];
    const vel = Math.pow(10, (-34 + 33 * rand()) / 20);
    const muted = rand() < 0.25;
    const len = Math.round(sampleRate * (muted ? 0.08 + 0.15 * rand() : 0.25 + 1.4 * rand()));
    const strum = Math.round(sampleRate * (0.004 + 0.02 * rand()));
    shape.forEach((semi, si) => {
      const f = root * Math.pow(2, semi / 12);
      const period = Math.max(2, Math.round(sampleRate / f));
      const buf = new Float64Array(period);
      for (let i = 0; i < period; i++) buf[i] = rand() * 2 - 1;
      const damp = muted ? 0.93 : 0.996;
      const start = t + si * strum;
      const brightness = 0.35 + 0.6 * rand();
      let prev = 0;
      for (let i = 0; i < len && start + i < n; i++) {
        const k = i % period;
        const v = buf[k];
        const nk = (k + 1) % period;
        buf[k] = damp * (brightness * v + (1 - brightness) * 0.5 * (v + buf[nk]));
        const env = i > len - 200 ? (len - i) / 200 : 1;
        const s = (v - prev * 0.2) * env;
        prev = v;
        y[start + i] += s * vel;
      }
    });
    t += Math.round(len * (0.6 + 0.6 * rand())) + (rand() < 0.2 ? Math.round(sampleRate * 0.2 * rand()) : 0);
  }
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(y[i]));
  const out = new Float32Array(n);
  const g = peak > 0 ? maxAmp / peak : 0;
  for (let i = 0; i < n; i++) out[i] = y[i] * g;
  return out;
}

function prepDi(x: Float32Array, peakTo: number, maxSeconds: number, sampleRate: number): Float32Array {
  const n = Math.min(x.length, Math.round(maxSeconds * sampleRate));
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= Math.max(1, n);
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(x[i] - mean));
  const g = peak > 0 ? peakTo / peak : 0;
  const out = new Float32Array(n);
  const fade = Math.round(sampleRate * 0.01);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * g * Math.min(1, i / fade, (n - 1 - i) / fade);
  return out;
}

/** The signal played into the gear for a capture. */
export function captureSignal(opts: CaptureSignalOptions = {}): CaptureSignal {
  const sr = opts.sampleRate ?? 48000;
  const full = (opts.kind ?? 'full') === 'full';
  const rand = rng(opts.seed ?? 7);
  const chunks: Float32Array[] = [];
  const parts: { name: string; range: Range }[] = [];
  let len = 0;
  const push = (x: Float32Array) => {
    chunks.push(x);
    const start = len;
    len += x.length;
    return [start, len] as Range;
  };
  const gap = (s: number) => push(new Float32Array(Math.round(sr * s)));
  const part = (name: string, x: Float32Array) => {
    parts.push({ name, range: push(x) });
    gap(0.2);
  };

  gap(0.6);
  const syncStart = len;
  const chirp = syncChirp(sr);
  push(chirp);
  gap(0.9);

  const sweepAmps = full ? [0.03, 0.12, 0.35, SIGNAL_PEAK] : [0.1, SIGNAL_PEAK];
  sweepAmps.forEach((a) => part('sweep', sweep(sr, full ? 3 : 2.5, a)));
  part('noise', noiseBlocks(sr, full ? 10 : 5, rand, SIGNAL_PEAK));
  part('plucks', plucks(sr, full ? 22 : 10, (opts.seed ?? 7) * 31 + 1));

  const levels = [0.85, 0.45, 0.22, 0.65, 0.9, 0.3];
  const di = opts.di?.train ?? [];
  const maxClips = full ? di.length : Math.min(2, di.length);
  for (let i = 0; i < maxClips; i++) part('di', prepDi(di[i], levels[i % levels.length], 20, sr));
  if (!maxClips) part('plucks', plucks(sr, full ? 50 : 25, (opts.seed ?? 7) * 31 + 2));

  const validationSrc = opts.di?.validation
    ? prepDi(opts.di.validation, 0.7, full ? 15 : 9, sr)
    : plucks(sr, full ? 15 : 9, (opts.seed ?? 7) * 31 + 3, 0.7);
  const validation = push(validationSrc);
  gap(0.6);
  const syncEnd = len;
  push(chirp);
  gap(1.0);

  const signal = new Float32Array(len);
  let o = 0;
  for (const c of chunks) {
    signal.set(c, o);
    o += c.length;
  }
  let peak = 0;
  for (let i = 0; i < len; i++) peak = Math.max(peak, Math.abs(signal[i]));
  return {
    signal,
    layout: {
      version: SIGNAL_VERSION,
      sampleRate: sr,
      length: len,
      noise: [Math.round(0.05 * sr), Math.round(0.5 * sr)],
      syncStart,
      syncEnd,
      syncLength: chirp.length,
      train: parts.map((p) => p.range),
      validation,
      peak,
      parts,
    },
  };
}

/** Level check: the loudest material of the capture signal, 3.5 s. */
export function levelSignal(sampleRate = 48000): Float32Array {
  const a = sweep(sampleRate, 1.5, SIGNAL_PEAK, 40, 12000);
  const b = plucks(sampleRate, 2, 99, SIGNAL_PEAK);
  const out = new Float32Array(a.length + b.length);
  out.set(a);
  out.set(b, a.length);
  return out;
}

/** Latency measurement: three sync chirps 0.75 s apart after 0.3 s of silence (round trips up to 0.5 s). */
export function latencySignal(sampleRate = 48000): { signal: Float32Array; marks: number[]; chirp: Float32Array } {
  const chirp = syncChirp(sampleRate);
  const lead = Math.round(0.3 * sampleRate);
  const step = Math.round(0.75 * sampleRate);
  const marks = [lead, lead + step, lead + 2 * step];
  const out = new Float32Array(lead + 3 * step + Math.round(0.4 * sampleRate));
  for (const m of marks) out.set(chirp, m);
  return { signal: out, marks, chirp };
}

/**
 * A user-supplied reamp file such as the standard NAM `input.wav`: trains on the
 * first 90 % and validates on the rest. No sync chirps; alignment uses the
 * latency measured beforehand.
 */
export function layoutForFile(signal: Float32Array, sampleRate: number): CaptureLayout {
  const length = signal.length;
  const v = Math.round(length * 0.9);
  let peak = 0;
  for (let i = 0; i < length; i++) peak = Math.max(peak, Math.abs(signal[i]));
  return {
    version: 'file',
    sampleRate,
    length,
    noise: [0, 0],
    syncStart: -1,
    syncEnd: -1,
    syncLength: 0,
    train: [[0, v]],
    validation: [v, length],
    peak,
    parts: [{ name: 'file', range: [0, v] }],
  };
}
