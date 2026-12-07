/**
 * Capture trainer: fits an LSTM to a (played signal, recorded return) pair,
 * optionally conditioned on one or two knob positions, on WebGPU when the
 * browser has it and on the CPU otherwise. Runs anywhere (window, Worker, Node).
 */
import { CpuLstm, exportAidaX, initParams, makeRng, offsets, type ExportMeta, type LstmShape, type Segment } from './model.js';
import { GpuLstm } from './gpu.js';
import type { Range } from './signal.js';

export interface TrainingPass {
  /** Recorded return aligned to `x` (same length). */
  y: Float32Array;
  /** Knob positions 0..1 for conditioned captures. */
  knobs?: number[];
}

export interface TrainingData {
  sampleRate: number;
  x: Float32Array;
  passes: TrainingPass[];
  train: Range[];
  validation: Range;
  /** Knob names when the passes carry knob positions. */
  knobNames?: string[];
}

export interface TrainOptions {
  hidden?: number;
  steps?: number;
  batch?: number;
  backend?: 'auto' | 'webgpu' | 'cpu';
  seed?: number;
  lr?: number;
  /** Trained samples per segment. */
  segment?: number;
  /** Warm-up samples before each segment (state settles, no loss). */
  warmup?: number;
  validateEvery?: number;
  /** Output = network + input. Default true. */
  skip?: boolean;
  /** Pre-emphasis of the training loss, e_t = p_t - a p_{t-1}. */
  preEmphasis?: number;
  /** Global gradient-norm clip. */
  clip?: number;
}

export interface TrainProgress {
  step: number;
  steps: number;
  /** Smoothed training loss (pre-emphasized ESR of the batches). */
  loss: number;
  /** Latest validation ESR (plain), null before the first validation. */
  esr: number | null;
  bestEsr: number | null;
  elapsed: number;
  eta: number;
  backend: 'webgpu' | 'cpu';
  stepsPerSecond: number;
}

export interface TrainerState {
  version: 1;
  shape: LstmShape;
  options: Required<TrainOptions>;
  step: number;
  params: Float32Array;
  mom: Float32Array;
  best: Float32Array;
  bestEsr: number | null;
  rng: number;
  loss: number;
  elapsed: number;
  targetScale: number;
  history: { step: number; loss: number; esr: number | null }[];
}

export interface Grade {
  /** 0 (bad) .. 4 (excellent) */
  level: 0 | 1 | 2 | 3 | 4;
  label: string;
  text: string;
}

/** Honest grade of a validation ESR (error-to-signal ratio on held-out audio). */
export function grade(esr: number): Grade {
  if (!(esr >= 0)) return { level: 0, label: '실패', text: '학습이 제대로 되지 않았어요.' };
  if (esr < 0.01) return { level: 4, label: '아주 좋음', text: '원래 장비와 거의 구별되지 않아요.' };
  if (esr < 0.03) return { level: 3, label: '좋음', text: '귀 기울이면 조금 다른 정도예요.' };
  if (esr < 0.08) return { level: 2, label: '쓸 만함', text: '느낌은 닮았지만 들으면 차이가 나요. 더 오래 또는 더 큰 모델로 학습해 보세요.' };
  if (esr < 0.2) return { level: 1, label: '아쉬움', text: '차이가 커요. 모델을 키우거나 녹음을 다시 확인해 보세요.' };
  return { level: 0, label: '다시 해야 함', text: '원래 소리와 많이 달라요. 녹음 상태(잡음·지연)를 확인하고 다시 해 보세요.' };
}

const B1 = 0.9;
const B2 = 0.999;

export function defaultOptions(backend: 'webgpu' | 'cpu', o: TrainOptions = {}): Required<TrainOptions> {
  const gpu = backend === 'webgpu';
  return {
    hidden: o.hidden ?? (gpu ? 32 : 12),
    steps: o.steps ?? (gpu ? 3000 : 1500),
    batch: o.batch ?? (gpu ? 128 : 12),
    backend: o.backend ?? 'auto',
    seed: o.seed ?? 1,
    lr: o.lr ?? 0.01,
    segment: o.segment ?? 2048,
    warmup: o.warmup ?? 1024,
    validateEvery: o.validateEvery ?? (gpu ? 100 : 25),
    skip: o.skip ?? true,
    preEmphasis: o.preEmphasis ?? 0.85,
    clip: o.clip ?? 1,
  };
}

interface Backend {
  kind: 'webgpu' | 'cpu';
  label: string;
  setState(params: Float32Array, mom: Float32Array): void;
  /** Queue/run a step; returns the step's batch sse when it is available synchronously. */
  step(segs: Segment[], packed: Uint32Array, dInv: number, lr: number, t: number): number | null;
  sync(): Promise<void>;
  lastSse(): Promise<number>;
  read(): Promise<{ params: Float32Array; mom: Float32Array }>;
  forward(params: Float32Array, segs: Segment[], packed: Uint32Array, T: number): Promise<Float32Array>;
  dispose(): void;
}

class CpuBackend implements Backend {
  kind = 'cpu' as const;
  label = 'CPU';
  private net: CpuLstm;
  private params!: Float32Array;
  private mom!: Float32Array;
  private grad: Float64Array;
  private P: number;
  private x: Float32Array;
  private y: Float32Array;
  private cfg: { T: number; W: number };

  constructor(shape: LstmShape, x: Float32Array, y: Float32Array, T: number, W: number, private a: number, private clip: number) {
    this.net = new CpuLstm(shape);
    this.P = offsets(shape).total;
    this.grad = new Float64Array(this.P);
    this.x = x;
    this.y = y;
    this.cfg = { T, W };
  }
  setState(params: Float32Array, mom: Float32Array) {
    this.params = params.slice();
    this.mom = mom.slice();
  }
  step(segs: Segment[], _p: Uint32Array, dInv: number, lr: number, t: number) {
    const g = this.grad.fill(0);
    let sse = 0;
    for (const s of segs) sse += this.net.segment(this.params, this.x, this.y, s, { T: this.cfg.T, W: this.cfg.W, a: this.a, dInv }, g);
    let n2 = 0;
    for (let i = 0; i < this.P; i++) n2 += g[i] * g[i];
    const norm = Math.sqrt(n2);
    if (!(norm < 1e30)) return sse;
    const sc = Math.min(1, this.clip / (norm + 1e-12));
    const b1c = 1 - Math.pow(B1, t);
    const b2c = 1 - Math.pow(B2, t);
    const P = this.P;
    for (let i = 0; i < P; i++) {
      const gi = g[i] * sc;
      const m = B1 * this.mom[i] + (1 - B1) * gi;
      const v = B2 * this.mom[P + i] + (1 - B2) * gi * gi;
      this.mom[i] = m;
      this.mom[P + i] = v;
      this.params[i] -= (lr * (m / b1c)) / (Math.sqrt(v / b2c) + 1e-8);
    }
    return sse;
  }
  async sync() {}
  async lastSse() {
    return NaN;
  }
  async read() {
    return { params: this.params.slice(), mom: this.mom.slice() };
  }
  async forward(params: Float32Array, segs: Segment[], _p: Uint32Array, T: number) {
    const out = new Float32Array(segs.length * T);
    segs.forEach((s, i) => this.net.forward(params, this.x, s.xStart, s.cond, T, out, i * T));
    return out;
  }
  dispose() {}
}

class WebGpuBackend implements Backend {
  kind = 'webgpu' as const;
  label: string;
  private g: GpuLstm;
  private current: Float32Array | null = null;
  private clip: number;
  constructor(g: GpuLstm, label: string, clip: number) {
    this.g = g;
    this.clip = clip;
    this.label = label;
  }
  setState(params: Float32Array, mom: Float32Array) {
    this.g.setState(params, mom);
    this.current = params;
  }
  step(_s: Segment[], packed: Uint32Array, dInv: number, lr: number, t: number) {
    this.g.step({ segs: packed, dInv, lr, step: t }, { b1: B1, b2: B2, clip: this.clip });
    this.current = null;
    return null;
  }
  sync() {
    return this.g.done();
  }
  lastSse() {
    return this.g.lastSse();
  }
  async read() {
    const r = await this.g.read(true);
    this.current = r.params;
    return { params: r.params, mom: r.mom! };
  }
  async forward(params: Float32Array, _s: Segment[], packed: Uint32Array, T: number) {
    const live = await this.g.read(true);
    this.g.setState(params, live.mom!);
    const out = await this.g.forward(packed, T);
    this.g.setState(live.params, live.mom!);
    return out;
  }
  dispose() {
    this.g.dispose();
  }
}

function pack(segs: Segment[]): Uint32Array {
  const u = new Uint32Array(segs.length * 4);
  const f = new Float32Array(u.buffer);
  segs.forEach((s, i) => {
    u[i * 4] = s.xStart;
    u[i * 4 + 1] = s.yStart;
    f[i * 4 + 2] = s.cond[0] ?? 0;
    f[i * 4 + 3] = s.cond[1] ?? 0;
  });
  return u;
}

export class CaptureTrainer {
  readonly shape: LstmShape;
  readonly options: Required<TrainOptions>;
  readonly backend: 'webgpu' | 'cpu';
  readonly device: string;
  readonly data: TrainingData;
  private be: Backend;
  private ys: Float32Array;
  private passLen: number;
  private starts: { pass: number; a: number; n: number }[] = [];
  private totalStarts = 0;
  private rng: ReturnType<typeof makeRng>;
  private st: TrainerState;
  private valSegs: Segment[] = [];
  private valT = 0;
  private valWarm = 2048;

  private constructor(data: TrainingData, shape: LstmShape, options: Required<TrainOptions>, be: Backend, ys: Float32Array, scale: number, resume?: TrainerState) {
    this.data = data;
    this.shape = shape;
    this.options = options;
    this.be = be;
    this.backend = be.kind;
    this.device = be.label;
    this.ys = ys;
    this.passLen = data.x.length;
    const T = options.segment + options.warmup;
    data.passes.forEach((_, p) => {
      for (const [a, b] of data.train) {
        const n = b - a - T;
        if (n > 0) {
          this.starts.push({ pass: p, a, n });
          this.totalStarts += n;
        }
      }
    });
    if (!this.totalStarts) throw new Error('학습할 구간이 너무 짧아요');
    this.rng = makeRng(options.seed * 7919 + 13);
    const P = offsets(shape).total;
    if (resume) {
      this.st = { ...resume, params: resume.params.slice(), mom: resume.mom.slice(), best: resume.best.slice(), history: [...resume.history] };
      this.rng.state = resume.rng;
    } else {
      const params = initParams(shape, options.seed);
      this.st = {
        version: 1,
        shape,
        options,
        step: 0,
        params,
        mom: new Float32Array(P * 2),
        best: params.slice(),
        bestEsr: null,
        rng: this.rng.state,
        loss: NaN,
        elapsed: 0,
        targetScale: scale,
        history: [],
      };
    }
    be.setState(this.st.params, this.st.mom);
    this.buildValidation();
  }

  static async create(data: TrainingData, opts: TrainOptions = {}, resume?: TrainerState): Promise<CaptureTrainer> {
    if (!data.passes.length) throw new Error('녹음이 없어요');
    for (const p of data.passes) if (p.y.length !== data.x.length) throw new Error('녹음 길이가 신호와 달라요');
    const want = resume?.options.backend ?? opts.backend ?? 'auto';
    let gpu: Awaited<ReturnType<typeof GpuLstm.device>> = null;
    if (want !== 'cpu') gpu = await GpuLstm.device();
    if (want === 'webgpu' && !gpu) throw new Error('이 브라우저는 WebGPU를 쓸 수 없어요');
    const kind = gpu ? 'webgpu' : 'cpu';
    const options = resume ? resume.options : defaultOptions(kind, opts);
    const knobs = data.passes[0].knobs?.length ?? 0;
    const shape: LstmShape = resume?.shape ?? { hidden: options.hidden, inputs: 1 + knobs, skip: options.skip };

    let ex = 0;
    let ey = 0;
    for (const [a, b] of data.train) {
      for (let i = a; i < b; i++) ex += data.x[i] * data.x[i];
      for (const p of data.passes) for (let i = a; i < b; i++) ey += p.y[i] * p.y[i];
    }
    ey /= data.passes.length;
    const scale = resume?.targetScale ?? Math.min(30, Math.max(1 / 30, ey > 0 ? Math.sqrt(ex / ey) : 1));
    const ys = new Float32Array(data.x.length * data.passes.length);
    data.passes.forEach((p, i) => {
      const o = i * data.x.length;
      for (let n = 0; n < p.y.length; n++) ys[o + n] = p.y[n] * scale;
    });

    const T = options.segment + options.warmup;
    let be: Backend;
    if (gpu) {
      const L = options.segment;
      const perSeq = (L + 1) * 2 * shape.hidden * 4;
      const maxB = Math.max(8, Math.floor(Math.min(gpu.device.limits.maxStorageBufferBindingSize, 1 << 29) / perSeq));
      const batch = Math.min(options.batch, maxB);
      if (batch !== options.batch) options.batch = batch;
      const g = new GpuLstm(gpu.device, shape, { batch, T, W: options.warmup, a: options.preEmphasis, x: data.x, y: ys });
      be = new WebGpuBackend(g, gpu.adapter, options.clip);
    } else {
      be = new CpuBackend(shape, data.x, ys, T, options.warmup, options.preEmphasis, options.clip);
    }
    return new CaptureTrainer(data, shape, options, be, ys, scale, resume);
  }

  private buildValidation() {
    const W = this.valWarm;
    const L = 8192;
    this.valT = W + L;
    const [va, vb] = this.data.validation;
    const segs: Segment[] = [];
    const regions: { pass: number; from: number; to: number }[] = [];
    this.data.passes.forEach((p, pi) => {
      for (let s = va; s < vb; s += L) {
        let xs = s - W;
        if (xs + this.valT > this.passLen) xs = this.passLen - this.valT;
        if (xs < 0) xs = 0;
        segs.push({ xStart: xs, yStart: pi * this.passLen + xs, cond: p.knobs ?? [] });
        regions.push({ pass: pi, from: s, to: Math.min(vb, s + L) });
      }
    });
    this.valSegs = segs;
    this.valRegions = regions;
  }

  private valRegions: { pass: number; from: number; to: number }[] = [];

  /** Validation ESR (plain, no pre-emphasis) of `params` (default: current), overall and per pass. */
  async validate(params?: Float32Array): Promise<{ esr: number; perPass: number[] }> {
    const p = params ?? (await this.be.read()).params;
    const T = this.valT;
    const pred = await this.be.forward(p, this.valSegs, pack(this.valSegs), T);
    const num = new Float64Array(this.data.passes.length);
    const den = new Float64Array(this.data.passes.length);
    this.valSegs.forEach((seg, k) => {
      const r = this.valRegions[k];
      for (let n = r.from; n < r.to; n++) {
        const t = n - seg.xStart;
        if (t < 0 || t >= T) continue;
        const yv = this.ys[seg.yStart + t];
        const e = pred[k * T + t] - yv;
        num[r.pass] += e * e;
        den[r.pass] += yv * yv;
      }
    });
    const perPass = Array.from(num, (v, i) => v / Math.max(1e-12, den[i]));
    const esr = num.reduce((a, b) => a + b, 0) / Math.max(1e-12, den.reduce((a, b) => a + b, 0));
    return { esr, perPass };
  }

  private sample(): Segment[] {
    const B = this.options.batch;
    const out: Segment[] = [];
    for (let b = 0; b < B; b++) {
      let r = Math.floor(this.rng.next() * this.totalStarts);
      let k = 0;
      while (r >= this.starts[k].n) {
        r -= this.starts[k].n;
        k++;
      }
      const s = this.starts[k];
      const xs = s.a + r;
      out.push({ xStart: xs, yStart: s.pass * this.passLen + xs, cond: this.data.passes[s.pass].knobs ?? [] });
    }
    return out;
  }

  private lr(step: number) {
    const { steps, lr } = this.options;
    const warm = Math.min(50, steps / 10);
    if (step < warm) return (lr * (step + 1)) / warm;
    const f = (step - warm) / Math.max(1, steps - warm);
    return lr * (0.04 + 0.96 * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, f))));
  }

  get step() {
    return this.st.step;
  }

  /**
   * Train until `options.steps` or until `shouldStop()` returns true. Progress is
   * reported after validations and about twice a second.
   */
  async run(onProgress: (p: TrainProgress) => void = () => {}, shouldStop: () => boolean = () => false): Promise<TrainerState> {
    const { steps, warmup: W, segment: L, validateEvery } = this.options;
    const T = W + L;
    const gpu = this.be.kind === 'webgpu';
    const t0 = now() - this.st.elapsed * 1000;
    let lastReport = 0;
    let lossEma = this.st.loss;
    let pendingDInv: number[] = [];
    let esr: number | null = this.st.history.length ? this.st.history[this.st.history.length - 1].esr : null;
    const report = () => {
      const elapsed = (now() - t0) / 1000;
      const done = this.st.step;
      const rate = done > 0 ? done / elapsed : 0;
      onProgress({
        step: done,
        steps,
        loss: lossEma,
        esr,
        bestEsr: this.st.bestEsr,
        elapsed,
        eta: rate > 0 ? (steps - done) / rate : NaN,
        backend: this.be.kind,
        stepsPerSecond: rate,
      });
      lastReport = now();
    };
    report();
    while (this.st.step < steps && !shouldStop()) {
      const segs = this.sample();
      let D = 0;
      for (const s of segs) {
        for (let t = W; t < T; t++) {
          const e = this.ys[s.yStart + t] - this.options.preEmphasis * this.ys[s.yStart + t - 1];
          D += e * e;
        }
      }
      const dInv = 1 / Math.max(D, 1e-9);
      this.st.step++;
      const sse = this.be.step(segs, gpu ? pack(segs) : new Uint32Array(0), dInv, this.lr(this.st.step - 1), this.st.step);
      if (sse !== null) lossEma = Number.isNaN(lossEma) ? sse * dInv : 0.9 * lossEma + 0.1 * sse * dInv;
      else pendingDInv.push(dInv);
      if (gpu && this.st.step % 10 === 0) {
        const s = await this.be.lastSse();
        const l = s * pendingDInv[pendingDInv.length - 1];
        pendingDInv = [];
        if (Number.isFinite(l)) lossEma = Number.isNaN(lossEma) ? l : 0.7 * lossEma + 0.3 * l;
      } else if (!gpu) {
        await new Promise((r) => setTimeout(r, 0));
      }
      if (this.st.step % validateEvery === 0 || this.st.step === steps) {
        const { params } = await this.be.read();
        esr = (await this.validate(params)).esr;
        if (Number.isFinite(esr) && (this.st.bestEsr === null || esr < this.st.bestEsr)) {
          this.st.bestEsr = esr;
          this.st.best = params.slice();
        }
        this.st.history.push({ step: this.st.step, loss: lossEma, esr });
        report();
      } else if (now() - lastReport > 500) {
        report();
      }
    }
    await this.be.sync();
    const { params, mom } = await this.be.read();
    this.st.params = params;
    this.st.mom = mom;
    this.st.loss = lossEma;
    this.st.rng = this.rng.state;
    this.st.elapsed = (now() - t0) / 1000;
    report();
    return this.state();
  }

  /** Snapshot for resuming later (copies). */
  state(): TrainerState {
    return { ...this.st, params: this.st.params.slice(), mom: this.st.mom.slice(), best: this.st.best.slice(), history: [...this.st.history] };
  }

  /** The best model so far as AIDA-X JSON (rig-engine loads it as 'aidax'). */
  exportModel(meta: Omit<ExportMeta, 'sampleRate' | 'outGainDb'> & { sampleRate?: number } = {}): string {
    const params = this.st.bestEsr !== null ? this.st.best : this.st.params;
    return exportAidaX(params, this.shape, {
      ...meta,
      sampleRate: meta.sampleRate ?? this.data.sampleRate,
      outGainDb: -20 * Math.log10(this.st.targetScale),
      ...(this.data.knobNames?.length ? { params: this.data.knobNames } : {}),
      ...(this.st.bestEsr !== null ? { esr: Number(this.st.bestEsr.toPrecision(4)) } : {}),
      architecture: `LSTM-${this.shape.hidden}`,
      trainer: 'rig-engine/capture',
    });
  }

  dispose() {
    this.be.dispose();
  }
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
