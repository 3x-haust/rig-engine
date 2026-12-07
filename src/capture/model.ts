/**
 * LSTM + Dense model trained by the capture trainer, its flat parameter layout,
 * a CPU forward/backward pass (reference and fallback), and export to the
 * AIDA-X (RTNeural keras-style JSON) format that rig-engine loads.
 *
 * Layout of the flat parameter vector (G = 4H, gate order i, f, c, o as in keras):
 *   Wih [G x I] | Whh [G x H] | b [G] | Wd [H] | bd [1]
 * Output: p_t = Wd . h_t + bd (+ x_t when skip).
 */

export interface LstmShape {
  hidden: number;
  /** 1 (audio) + number of knobs (0..2). */
  inputs: number;
  skip: boolean;
}

export interface Offsets {
  wih: number;
  whh: number;
  b: number;
  wd: number;
  bd: number;
  total: number;
}

export function offsets(s: LstmShape): Offsets {
  const G = 4 * s.hidden;
  const wih = 0;
  const whh = wih + G * s.inputs;
  const b = whh + G * s.hidden;
  const wd = b + G;
  const bd = wd + s.hidden;
  return { wih, whh, b, wd, bd, total: bd + 1 };
}

export function makeRng(seed: number) {
  let s = seed >>> 0 || 0x9e3779b9;
  const next = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
  return { next, get state() { return s >>> 0; }, set state(v: number) { s = v >>> 0 || 1; } };
}

export function initParams(s: LstmShape, seed = 1): Float32Array {
  const o = offsets(s);
  const H = s.hidden;
  const p = new Float32Array(o.total);
  const r = makeRng(seed);
  const k = 1 / Math.sqrt(H);
  for (let i = 0; i < o.wd; i++) p[i] = (r.next() * 2 - 1) * k;
  for (let j = 0; j < H; j++) p[o.b + H + j] += 1; // forget-gate bias (keras unit_forget_bias)
  for (let j = 0; j < H; j++) p[o.wd + j] = (r.next() * 2 - 1) * k * 0.5;
  p[o.bd] = 0;
  return p;
}

const sig = (v: number) => 1 / (1 + Math.exp(-v));

/** Settings of one training step shared by the CPU and GPU passes. */
export interface StepConfig {
  /** Segment length including warm-up. */
  T: number;
  /** Warm-up samples: no loss and no gradient there. */
  W: number;
  /** Pre-emphasis coefficient of the loss (e_t = p_t - a p_{t-1}). */
  a: number;
  /** 1 / sum of the pre-emphasized target energy over the batch. */
  dInv: number;
}

export interface Segment {
  xStart: number;
  yStart: number;
  cond: number[];
}

export class CpuLstm {
  readonly shape: LstmShape;
  readonly o: Offsets;
  private z: Float64Array;
  private act: Float64Array;
  private dz: Float64Array;
  private h: Float64Array;
  private c: Float64Array;
  private dh: Float64Array;
  private dc: Float64Array;
  private hist = new Float64Array(0);
  private pred = new Float64Array(0);
  private err = new Float64Array(0);

  constructor(shape: LstmShape) {
    this.shape = shape;
    this.o = offsets(shape);
    const G = 4 * shape.hidden;
    this.z = new Float64Array(G);
    this.act = new Float64Array(G);
    this.dz = new Float64Array(G);
    this.h = new Float64Array(shape.hidden);
    this.c = new Float64Array(shape.hidden);
    this.dh = new Float64Array(shape.hidden);
    this.dc = new Float64Array(shape.hidden);
  }

  private gates(p: Float32Array, x0: number, cond: number[], h: ArrayLike<number>, hOff: number) {
    const { hidden: H, inputs: I } = this.shape;
    const G = 4 * H;
    const o = this.o;
    for (let g = 0; g < G; g++) {
      let z = p[o.b + g] + p[o.wih + g * I] * x0;
      for (let k = 1; k < I; k++) z += p[o.wih + g * I + k] * cond[k - 1];
      const row = o.whh + g * H;
      for (let j = 0; j < H; j++) z += p[row + j] * h[hOff + j];
      this.act[g] = g >= 2 * H && g < 3 * H ? Math.tanh(z) : sig(z);
    }
  }

  /** Forward from zero state over n samples; writes predictions to out. */
  forward(p: Float32Array, x: Float32Array, xStart: number, cond: number[], n: number, out: Float32Array | Float64Array, outStart = 0) {
    const H = this.shape.hidden;
    const o = this.o;
    const h = this.h.fill(0);
    const c = this.c.fill(0);
    const skip = this.shape.skip ? 1 : 0;
    for (let t = 0; t < n; t++) {
      const x0 = x[xStart + t];
      this.gates(p, x0, cond, h, 0);
      const a = this.act;
      let y = p[o.bd] + skip * x0;
      for (let j = 0; j < H; j++) {
        c[j] = a[H + j] * c[j] + a[j] * a[2 * H + j];
        h[j] = a[3 * H + j] * Math.tanh(c[j]);
        y += p[o.wd + j] * h[j];
      }
      out[outStart + t] = y;
    }
  }

  /**
   * Forward + truncated backward over one segment. Adds the gradient of
   * dInv * sum_t e_t^2 to `grad` and returns sum_t e_t^2. The backward pass
   * stops at the warm-up (as on the GPU); `full` backpropagates through the
   * warm-up too, giving the exact gradient (for tests).
   */
  segment(p: Float32Array, x: Float32Array, y: Float32Array, seg: Segment, cfg: StepConfig, grad: Float32Array | Float64Array, full = false): number {
    const { hidden: H, inputs: I } = this.shape;
    const G = 4 * H;
    const o = this.o;
    const { T, W, a } = cfg;
    const S = full ? 0 : W;
    const L = T - S;
    const skip = this.shape.skip ? 1 : 0;
    if (this.hist.length < (L + 1) * 2 * H) this.hist = new Float64Array((L + 1) * 2 * H);
    if (this.pred.length < T + 1) {
      this.pred = new Float64Array(T + 1);
      this.err = new Float64Array(T + 1);
    }
    const hist = this.hist;
    if (full) hist.fill(0, 0, 2 * H);
    const pred = this.pred;
    const h = this.h.fill(0);
    const c = this.c.fill(0);
    const xs = seg.xStart;
    const ys = seg.yStart;
    const cond = seg.cond;
    for (let t = 0; t < T; t++) {
      const x0 = x[xs + t];
      this.gates(p, x0, cond, h, 0);
      const ac = this.act;
      let out = p[o.bd] + skip * x0;
      for (let j = 0; j < H; j++) {
        c[j] = ac[H + j] * c[j] + ac[j] * ac[2 * H + j];
        h[j] = ac[3 * H + j] * Math.tanh(c[j]);
        out += p[o.wd + j] * h[j];
      }
      pred[t] = out;
      if (t + 1 >= S) {
        const hb = (t + 1 - S) * 2 * H;
        for (let j = 0; j < H; j++) {
          hist[hb + j] = h[j];
          hist[hb + H + j] = c[j];
        }
      }
    }
    const err = this.err;
    let sse = 0;
    err.fill(0, 0, W);
    for (let t = W; t < T; t++) {
      const e = pred[t] - a * pred[t - 1] - (y[ys + t] - a * y[ys + t - 1]);
      err[t] = e;
      sse += e * e;
    }
    err[T] = 0;
    const k2 = 2 * cfg.dInv;
    const dhrec = this.dh.fill(0);
    const dc = this.dc.fill(0);
    const dz = this.dz;
    const dhv = new Float64Array(H);
    for (let t = T - 1; t >= S; t--) {
      const x0 = x[xs + t];
      const hb1 = (t - S) * 2 * H;
      const hb0 = (t - S + 1) * 2 * H;
      const dp = k2 * (err[t] - a * err[t + 1]);
      for (let j = 0; j < H; j++) {
        dhv[j] = dhrec[j] + dp * p[o.wd + j];
        grad[o.wd + j] += dp * hist[hb0 + j];
      }
      grad[o.bd] += dp;
      this.gates(p, x0, cond, hist, hb1);
      const ac = this.act;
      for (let j = 0; j < H; j++) {
        const ig = ac[j];
        const fg = ac[H + j];
        const gg = ac[2 * H + j];
        const og = ac[3 * H + j];
        const tc = Math.tanh(hist[hb0 + H + j]);
        const dO = dhv[j] * tc;
        const dC = dc[j] + dhv[j] * og * (1 - tc * tc);
        dz[j] = dC * gg * ig * (1 - ig);
        dz[H + j] = dC * hist[hb1 + H + j] * fg * (1 - fg);
        dz[2 * H + j] = dC * ig * (1 - gg * gg);
        dz[3 * H + j] = dO * og * (1 - og);
        dc[j] = dC * fg;
      }
      dhrec.fill(0);
      for (let g = 0; g < G; g++) {
        const d = dz[g];
        if (d === 0) continue;
        grad[o.b + g] += d;
        grad[o.wih + g * I] += d * x0;
        for (let k = 1; k < I; k++) grad[o.wih + g * I + k] += d * cond[k - 1];
        const row = o.whh + g * H;
        for (let j = 0; j < H; j++) {
          grad[row + j] += d * hist[hb1 + j];
          dhrec[j] += p[row + j] * d;
        }
      }
    }
    return sse;
  }
}

export interface ExportMeta {
  name?: string;
  sampleRate: number;
  /** Knob names for conditioned models (one per extra input). */
  params?: string[];
  /** Output gain in dB applied by the loader (undoes training-time target scaling). */
  outGainDb?: number;
  [key: string]: string | number | boolean | string[] | undefined;
}

const r7 = (v: number) => Number(v.toPrecision(7));

/** AIDA-X / RTNeural keras-style JSON, as rig-engine's AIDA-X loader reads it. */
export function exportAidaX(params: Float32Array, shape: LstmShape, meta: ExportMeta): string {
  const { hidden: H, inputs: I } = shape;
  const G = 4 * H;
  const o = offsets(shape);
  const kernel: number[][] = [];
  for (let k = 0; k < I; k++) {
    const row: number[] = [];
    for (let g = 0; g < G; g++) row.push(r7(params[o.wih + g * I + k]));
    kernel.push(row);
  }
  const recurrent: number[][] = [];
  for (let j = 0; j < H; j++) {
    const row: number[] = [];
    for (let g = 0; g < G; g++) row.push(r7(params[o.whh + g * H + j]));
    recurrent.push(row);
  }
  const bias: number[] = [];
  for (let g = 0; g < G; g++) bias.push(r7(params[o.b + g]));
  const dense: number[][] = [];
  for (let j = 0; j < H; j++) dense.push([r7(params[o.wd + j])]);
  const { outGainDb, ...rest } = meta;
  const metadata: Record<string, unknown> = { ...rest, samplerate: meta.sampleRate };
  delete metadata.sampleRate;
  const model = {
    in_shape: [null, null, I],
    in_skip: shape.skip ? 1 : 0,
    ...(outGainDb ? { out_gain: Number(outGainDb.toFixed(4)) } : {}),
    metadata,
    layers: [
      { type: 'lstm', activation: 'tanh', shape: [null, null, H], weights: [kernel, recurrent, bias] },
      { type: 'dense', activation: '', shape: [null, null, 1], weights: [dense, [r7(params[o.bd])]] },
    ],
  };
  return JSON.stringify(model);
}
