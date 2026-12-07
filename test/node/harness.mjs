// Shared helpers for the Node tests (no browser).
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const cache = path.join(root, 'fixtures-cache');
export const dist = path.join(root, 'dist');

export async function loadEngine() {
  const create = (await import(pathToFileURL(path.join(dist, 'rig-engine.mjs')).href)).default;
  return create({ wasmBinary: readFileSync(path.join(dist, 'rig-engine.wasm')) });
}

export class Inst {
  constructor(M, sampleRate = 48000, maxFrames = 128) {
    this.M = M;
    this.sampleRate = sampleRate;
    this.maxFrames = maxFrames;
    this.id = M._rig_create(sampleRate, maxFrames);
    if (this.id <= 0) throw new Error('rig_create failed');
  }
  load(text, { slimSize = -1, normalize = true, estimate = false, loudnessDb } = {}) {
    const M = this.M;
    const len = M.lengthBytesUTF8(text) + 1;
    const p = M._malloc(len);
    M.stringToUTF8(text, p, len);
    const ok = M._rig_load(this.id, p, slimSize, (normalize ? 1 : 0) | (estimate ? 2 : 0) | (loudnessDb !== undefined ? 4 : 0), loudnessDb ?? 0);
    M._free(p);
    if (!ok) throw new Error(M.UTF8ToString(M._rig_last_error()));
    return this.info();
  }
  info() {
    return JSON.parse(this.M.UTF8ToString(this.M._rig_info(this.id)));
  }
  raw(on) {
    this.M._rig_set_raw_output(this.id, on ? 1 : 0);
  }
  setParam(i, v) {
    this.M._rig_set_param(this.id, i, v);
  }
  reset() {
    this.M._rig_reset(this.id);
  }
  /** Process a whole signal in blocks of `block` frames; returns a new Float32Array. */
  process(x, block = this.maxFrames) {
    const M = this.M;
    const y = new Float32Array(x.length);
    const bp = M._rig_buffer(this.id) >> 2;
    for (let off = 0; off < x.length; off += block) {
      const n = Math.min(block, x.length - off);
      M.HEAPF32.set(x.subarray(off, off + n), bp);
      M._rig_process(this.id, n);
      y.set(M.HEAPF32.subarray(bp, bp + n), off);
    }
    return y;
  }
  destroy() {
    this.M._rig_destroy(this.id);
  }
}

export function sine(freq, amp, n, sr) {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = amp * Math.sin((2 * Math.PI * freq * i) / sr);
  return x;
}

/** Guitar-like DI signal: Karplus-Strong plucked notes and chords, peak ~0.5. */
export function guitar(n, sr, seed = 1) {
  let s = seed >>> 0 || 1;
  const rand = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 4294967296) * 2 - 1;
  };
  const y = new Float64Array(n);
  const notes = [
    [82.41], [110.0], [146.83], [196.0], [82.41, 123.47, 164.81], [110.0, 164.81, 220.0, 277.18], [329.63], [246.94], [98.0, 146.83, 196.0],
  ];
  const step = Math.floor(sr * 0.35);
  for (let k = 0, t0 = 0; t0 < n; k++, t0 += step) {
    for (const f of notes[k % notes.length]) {
      const period = Math.max(2, Math.round(sr / f));
      const buf = new Float64Array(period);
      for (let i = 0; i < period; i++) buf[i] = rand();
      const amp = 0.25 + 0.2 * ((k * 7) % 5) / 4;
      let idx = 0;
      for (let t = t0 + Math.floor(rand() * 0.004 * sr + 0.004 * sr); t < n && t < t0 + 3 * sr; t++) {
        const next = (idx + 1) % period;
        const v = buf[idx];
        buf[idx] = 0.996 * 0.5 * (buf[idx] + buf[next]);
        y[t] += amp * v;
        idx = next;
      }
    }
  }
  // Remove DC (random string excitations have some), like a real DI signal.
  const a = 1 - (2 * Math.PI * 20) / sr;
  for (let i = 0, px = 0, py = 0; i < n; i++) {
    const v = y[i] - px + a * py;
    px = y[i];
    py = v;
    y[i] = v;
  }
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(y[i]));
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (0.5 * y[i]) / peak;
  return out;
}

export function rms(x, from = 0, to = x.length) {
  let s = 0;
  for (let i = from; i < to; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, to - from));
}

export const db = (v) => 20 * Math.log10(Math.max(v, 1e-12));

export function allFinite(x) {
  for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) return false;
  return true;
}

export function maxAbsDiff(a, b, from = 0) {
  let m = 0;
  const n = Math.min(a.length, b.length);
  for (let i = from; i < n; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

const namCore = path.join(root, 'third_party/NeuralAmpModelerCore/example_models');

/** Real public models, at least one per format (after `npm run fixtures`). */
export function realFixtures() {
  const list = [
    ['nam', path.join(cache, 'nam/deluxe-a1.nam')],
    ['nam', path.join(cache, 'nam/deluxe-a2.nam')],
    ['nam', path.join(cache, 'nam/jcm-a2.nam')],
    ['nam', path.join(namCore, 'lstm.nam')],
    ['aidax', path.join(cache, 'aidax/tw40_california_clean.json')],
    ['aidax', path.join(cache, 'aidax/tw40_british_lead.json')],
    ['proteus', path.join(cache, 'proteus/TS9_DriveKnob.json')],
    ['proteus', path.join(cache, 'proteus/BossMT2_PedalHighGain.json')],
    ['proteus', path.join(cache, 'proteus/NeuralPi_BluesJR.json')],
    ['proteus', path.join(cache, 'proteus/DS1_Parameterized_LSTM20_2knobs.json')],
    ['proteus', path.join(cache, 'proteus/muff_GRU64.json')],
    ['proteus', path.join(cache, 'proteus/ht1_GRU32.json')],
  ];
  const missing = list.filter(([, f]) => !existsSync(f));
  if (missing.length) throw new Error(`missing fixtures (run: npm run fixtures): ${missing.map((m) => m[1]).join(', ')}`);
  return list;
}

export function syntheticFixtures() {
  const dir = path.join(cache, 'synthetic');
  if (!existsSync(dir)) throw new Error('missing synthetic fixtures (run: npm run fixtures)');
  return readdirSync(dir)
    .filter((f) => f.endsWith('.json') && f !== 'manifest.json')
    .map((f) => [f.startsWith('proteus') ? 'proteus' : 'aidax', path.join(dir, f)]);
}

let failures = 0;
export function check(name, ok, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}`);
  if (!ok) failures++;
  return ok;
}
export function done(title) {
  console.log(failures === 0 ? `\n${title}: all passed` : `\n${title}: ${failures} FAILED`);
  process.exitCode = failures === 0 ? 0 : 1;
  return failures;
}
