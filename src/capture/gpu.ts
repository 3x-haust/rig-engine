/// <reference types="@webgpu/types" />
/**
 * WebGPU backend of the capture trainer. One workgroup runs one training
 * segment: 4H threads, one per gate row; the time loop runs inside the shader
 * (forward, loss, truncated backward through the same segment), so a whole
 * training step is three dispatches: segments -> gradient sum -> Adam.
 * The math is the same as CpuLstm.segment (model.ts).
 */
import { offsets, type LstmShape } from './model.js';

function shader(s: LstmShape): string {
  const H = s.hidden;
  const G = 4 * H;
  const I = s.inputs;
  const o = offsets(s);
  const condZ = (v: string) =>
    I > 1 ? `${v} += wi[1] * c0;${I > 2 ? ` ${v} += wi[2] * c1;` : ''}` : '';
  const condG = I > 1 ? `gwi[1] += d * c0;${I > 2 ? ' gwi[2] += d * c1;' : ''}` : '';
  return /* wgsl */ `
const H: u32 = ${H}u;
const G: u32 = ${G}u;
const I: u32 = ${I}u;
const OWIH: u32 = ${o.wih}u;
const OWHH: u32 = ${o.whh}u;
const OB: u32 = ${o.b}u;
const OWD: u32 = ${o.wd}u;
const OBD: u32 = ${o.bd}u;
const P: u32 = ${o.total}u;
const SKIP: f32 = ${s.skip ? '1.0' : '0.0'};

struct Cfg { T: u32, W: u32, a: f32, dInv: f32, mode: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var<storage, read> params: array<f32>;
@group(0) @binding(2) var<storage, read> xs: array<f32>;
@group(0) @binding(3) var<storage, read> ys: array<f32>;
@group(0) @binding(4) var<storage, read> segs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> hist: array<f32>;
@group(0) @binding(6) var<storage, read_write> work: array<f32>;
@group(0) @binding(7) var<storage, read_write> grads: array<f32>;

var<workgroup> hs: array<f32, ${H}>;
var<workgroup> ga: array<f32, ${G}>;
var<workgroup> dz: array<f32, ${G}>;
var<workgroup> part: array<f32, ${G}>;

fn sigm(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn th(v: f32) -> f32 {
  let e = exp(-2.0 * abs(v));
  let t = (1.0 - e) / (1.0 + e);
  return select(-t, t, v >= 0.0);
}
fn act(g: u32, z: f32) -> f32 {
  if (g >= 2u * H && g < 3u * H) { return th(z); }
  return sigm(z);
}
fn dense() -> f32 {
  var y = params[OBD];
  for (var j = 0u; j < H; j++) { y += params[OWD + j] * hs[j]; }
  return y;
}

@compute @workgroup_size(${G})
fn seq(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let b = wid.x;
  let T = cfg.T;
  let W = cfg.W;
  let L = T - W;
  let sg = segs[b];
  let x0s = sg.x;
  let y0s = sg.y;
  let c0 = bitcast<f32>(sg.z);
  let c1 = bitcast<f32>(sg.w);
  let g = lid;
  var wr: array<f32, ${H}>;
  for (var j = 0u; j < H; j++) { wr[j] = params[OWHH + g * H + j]; }
  var wi: array<f32, ${I}>;
  for (var k = 0u; k < I; k++) { wi[k] = params[OWIH + g * I + k]; }
  let bg = params[OB + g];
  let hbase = b * (L + 1u) * 2u * H;
  let wb = b * 2u * T;
  var c = 0.0;
  if (lid < H) { hs[lid] = 0.0; }
  workgroupBarrier();
  for (var t = 0u; t < T; t++) {
    let x0 = xs[x0s + t];
    var z = bg + wi[0] * x0;
    ${condZ('z')}
    for (var j = 0u; j < H; j++) { z += wr[j] * hs[j]; }
    if (lid == 0u && t > 0u) { work[wb + t - 1u] = dense() + SKIP * xs[x0s + t - 1u]; }
    ga[g] = act(g, z);
    workgroupBarrier();
    if (lid < H) {
      c = ga[H + lid] * c + ga[lid] * ga[2u * H + lid];
      let hn = ga[3u * H + lid] * th(c);
      hs[lid] = hn;
      if (cfg.mode == 0u && t + 1u >= W) {
        let hb = hbase + (t + 1u - W) * 2u * H;
        hist[hb + lid] = hn;
        hist[hb + H + lid] = c;
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u) { work[wb + T - 1u] = dense() + SKIP * xs[x0s + T - 1u]; }
  if (cfg.mode != 0u) { return; }
  storageBarrier();
  workgroupBarrier();

  let a = cfg.a;
  var sse = 0.0;
  for (var t = W + lid; t < T; t += G) {
    let e = (work[wb + t] - a * work[wb + t - 1u]) - (ys[y0s + t] - a * ys[y0s + t - 1u]);
    var en = 0.0;
    if (t + 1u < T) {
      en = (work[wb + t + 1u] - a * work[wb + t]) - (ys[y0s + t + 1u] - a * ys[y0s + t]);
    }
    work[wb + T + t] = 2.0 * cfg.dInv * (e - a * en);
    sse += e * e;
  }
  part[lid] = sse;
  storageBarrier();
  workgroupBarrier();
  if (lid == 0u) {
    var s = 0.0;
    for (var k = 0u; k < G; k++) { s += part[k]; }
    grads[b * (P + 1u) + P] = s;
  }

  var gwh: array<f32, ${H}>;
  var gwi: array<f32, ${I}>;
  var gb = 0.0;
  var gwd = 0.0;
  var gbd = 0.0;
  var dhrec = 0.0;
  var dcj = 0.0;
  let q = lid / H;
  let jj = lid % H;
  workgroupBarrier();
  for (var i = 0u; i < L; i++) {
    let t = T - 1u - i;
    let x0 = xs[x0s + t];
    let hb1 = hbase + (t - W) * 2u * H;
    let hb0 = hb1 + 2u * H;
    var cp = 0.0;
    var cc = 0.0;
    var dh = 0.0;
    if (lid < H) {
      hs[lid] = hist[hb1 + lid];
      cp = hist[hb1 + H + lid];
      cc = hist[hb0 + H + lid];
      let dp = work[wb + T + t];
      dh = dhrec + dp * params[OWD + lid];
      gwd += dp * hist[hb0 + lid];
      gbd += dp;
    }
    workgroupBarrier();
    var z = bg + wi[0] * x0;
    ${condZ('z')}
    for (var j = 0u; j < H; j++) { z += wr[j] * hs[j]; }
    ga[g] = act(g, z);
    workgroupBarrier();
    if (lid < H) {
      let ig = ga[lid];
      let fg = ga[H + lid];
      let gg = ga[2u * H + lid];
      let og = ga[3u * H + lid];
      let tc = th(cc);
      let dO = dh * tc;
      let dC = dcj + dh * og * (1.0 - tc * tc);
      dz[lid] = dC * gg * ig * (1.0 - ig);
      dz[H + lid] = dC * cp * fg * (1.0 - fg);
      dz[2u * H + lid] = dC * ig * (1.0 - gg * gg);
      dz[3u * H + lid] = dO * og * (1.0 - og);
      dcj = dC * fg;
    }
    workgroupBarrier();
    let d = dz[g];
    gb += d;
    gwi[0] += d * x0;
    ${condG}
    for (var j = 0u; j < H; j++) { gwh[j] += d * hs[j]; }
    var s = 0.0;
    for (var m = 0u; m < H; m++) { s += params[OWHH + (q * H + m) * H + jj] * dz[q * H + m]; }
    part[lid] = s;
    workgroupBarrier();
    if (lid < H) { dhrec = part[lid] + part[H + lid] + part[2u * H + lid] + part[3u * H + lid]; }
  }
  let gbase = b * (P + 1u);
  for (var k = 0u; k < I; k++) { grads[gbase + OWIH + g * I + k] = gwi[k]; }
  for (var j = 0u; j < H; j++) { grads[gbase + OWHH + g * H + j] = gwh[j]; }
  grads[gbase + OB + g] = gb;
  if (lid < H) { grads[gbase + OWD + lid] = gwd; }
  if (lid == 0u) { grads[gbase + OBD] = gbd; }
}
`;
}

function optShader(s: LstmShape): string {
  const P = offsets(s).total;
  return /* wgsl */ `
const P: u32 = ${P}u;
struct Opt { B: u32, step: u32, lr: f32, b1: f32, b2: f32, b1c: f32, b2c: f32, clip: f32 }
@group(0) @binding(0) var<uniform> opt: Opt;
@group(0) @binding(1) var<storage, read> grads: array<f32>;
@group(0) @binding(2) var<storage, read_write> gsum: array<f32>;
@group(0) @binding(3) var<storage, read_write> params: array<f32>;
@group(0) @binding(4) var<storage, read_write> mom: array<f32>;

@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p > P) { return; }
  var s = 0.0;
  for (var b = 0u; b < opt.B; b++) { s += grads[b * (P + 1u) + p]; }
  gsum[p] = s;
}

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn adam(@builtin(local_invocation_index) lid: u32) {
  var s = 0.0;
  for (var p = lid; p < P; p += 256u) { let g = gsum[p]; s += g * g; }
  red[lid] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (lid < k) { red[lid] += red[lid + k]; }
    workgroupBarrier();
  }
  let n2 = workgroupUniformLoad(&red[0]);
  let norm = sqrt(n2);
  if (!(norm < 1e30)) {
    if (lid == 0u) { gsum[P + 1u] = gsum[P + 1u] + 1.0; }
    return;
  }
  if (lid == 0u) { gsum[P + 2u] = norm; }
  let sc = min(1.0, opt.clip / (norm + 1e-12));
  for (var p = lid; p < P; p += 256u) {
    let g = gsum[p] * sc;
    let m = opt.b1 * mom[p] + (1.0 - opt.b1) * g;
    let v = opt.b2 * mom[P + p] + (1.0 - opt.b2) * g * g;
    mom[p] = m;
    mom[P + p] = v;
    params[p] -= opt.lr * (m / opt.b1c) / (sqrt(v / opt.b2c) + 1e-8);
  }
}
`;
}

export interface GpuStepInfo {
  segs: Uint32Array;
  dInv: number;
  lr: number;
  step: number;
}

const U = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 } as const;
const MAP_READ = 1;
const bs = (a: ArrayBufferView | ArrayBuffer) => a as ArrayBufferView<ArrayBuffer>;

export class GpuLstm {
  readonly shape: LstmShape;
  readonly batch: number;
  readonly T: number;
  readonly W: number;
  readonly P: number;
  private device: GPUDevice;
  private bufs: Record<string, GPUBuffer> = {};
  private seqPipe!: GPUComputePipeline;
  private reducePipe!: GPUComputePipeline;
  private adamPipe!: GPUComputePipeline;
  private trainGroup!: GPUBindGroup;
  private valGroup: GPUBindGroup | null = null;
  private optGroup!: GPUBindGroup;
  private adamGroup!: GPUBindGroup;
  private valSize = { B: 0, T: 0 };
  private a: number;
  private lost = false;

  static async device(): Promise<{ device: GPUDevice; adapter: string } | null> {
    const nav = (globalThis as { navigator?: Navigator }).navigator;
    const gpu = nav && (nav as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return null;
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
    if (!adapter) return null;
    const lim = adapter.limits;
    const device = await adapter
      .requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
          maxBufferSize: lim.maxBufferSize,
          maxComputeWorkgroupSizeX: Math.min(256, lim.maxComputeWorkgroupSizeX),
          maxComputeInvocationsPerWorkgroup: Math.min(256, lim.maxComputeInvocationsPerWorkgroup),
        },
      })
      .catch(() => null);
    if (!device) return null;
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    return { device, adapter: info ? [info.vendor, info.architecture].filter(Boolean).join(' ') : 'gpu' };
  }

  constructor(device: GPUDevice, shape: LstmShape, opts: { batch: number; T: number; W: number; a: number; x: Float32Array; y: Float32Array }) {
    this.device = device;
    this.shape = shape;
    this.batch = opts.batch;
    this.T = opts.T;
    this.W = opts.W;
    this.a = opts.a;
    this.P = offsets(shape).total;
    device.lost.then(() => {
      this.lost = true;
    });
    const B = opts.batch;
    const L = opts.T - opts.W;
    const H = shape.hidden;
    const mk = (name: string, size: number, usage: number) => {
      this.bufs[name] = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      return this.bufs[name];
    };
    const S = U.STORAGE;
    mk('cfg', 32, U.UNIFORM | U.COPY_DST);
    mk('vcfg', 32, U.UNIFORM | U.COPY_DST);
    mk('opt', 32, U.UNIFORM | U.COPY_DST);
    mk('params', this.P * 4, S | U.COPY_DST | U.COPY_SRC);
    mk('mom', this.P * 8, S | U.COPY_DST | U.COPY_SRC);
    mk('x', opts.x.byteLength, S | U.COPY_DST);
    mk('y', opts.y.byteLength, S | U.COPY_DST);
    mk('segs', B * 16, S | U.COPY_DST);
    mk('hist', B * (L + 1) * 2 * H * 4, S);
    mk('work', B * 2 * opts.T * 4, S | U.COPY_SRC);
    mk('grads', B * (this.P + 1) * 4, S);
    mk('gsum', (this.P + 3) * 4, S | U.COPY_SRC | U.COPY_DST);
    mk('read', (this.P + 3) * 4, U.MAP_READ | U.COPY_DST);
    device.queue.writeBuffer(this.bufs.x, 0, bs(opts.x));
    device.queue.writeBuffer(this.bufs.y, 0, bs(opts.y));
    device.queue.writeBuffer(this.bufs.mom, 0, bs(new Float32Array(this.P * 2)));
    device.queue.writeBuffer(this.bufs.gsum, 0, bs(new Float32Array(this.P + 3)));
    this.writeCfg(this.bufs.cfg, opts.T, opts.W, 0, 0);

    const seqMod = device.createShaderModule({ code: shader(shape) });
    const optMod = device.createShaderModule({ code: optShader(shape) });
    this.seqPipe = device.createComputePipeline({ layout: 'auto', compute: { module: seqMod, entryPoint: 'seq' } });
    this.reducePipe = device.createComputePipeline({ layout: 'auto', compute: { module: optMod, entryPoint: 'reduce' } });
    this.adamPipe = device.createComputePipeline({ layout: 'auto', compute: { module: optMod, entryPoint: 'adam' } });
    this.trainGroup = this.seqGroup(this.bufs.cfg, this.bufs.segs, this.bufs.work);
    const group = (pipe: GPUComputePipeline, names: [number, string][]) =>
      device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: names.map(([binding, n]) => ({ binding, resource: { buffer: this.bufs[n] } })) });
    this.optGroup = group(this.reducePipe, [[0, 'opt'], [1, 'grads'], [2, 'gsum']]);
    this.adamGroup = group(this.adamPipe, [[0, 'opt'], [2, 'gsum'], [3, 'params'], [4, 'mom']]);
  }


  get isLost() {
    return this.lost;
  }

  private seqGroup(cfg: GPUBuffer, segs: GPUBuffer, work: GPUBuffer) {
    return this.device.createBindGroup({
      layout: this.seqPipe.getBindGroupLayout(0),
      entries: [cfg, this.bufs.params, this.bufs.x, this.bufs.y, segs, this.bufs.hist, work, this.bufs.grads].map((buffer, i) => ({ binding: i, resource: { buffer } })),
    });
  }

  private writeCfg(buf: GPUBuffer, T: number, W: number, dInv: number, mode: number) {
    const b = new ArrayBuffer(32);
    const u = new Uint32Array(b);
    const f = new Float32Array(b);
    u[0] = T;
    u[1] = W;
    f[2] = this.a;
    f[3] = dInv;
    u[4] = mode;
    this.device.queue.writeBuffer(buf, 0, bs(b));
  }

  setState(params: Float32Array, mom?: Float32Array) {
    this.device.queue.writeBuffer(this.bufs.params, 0, bs(params));
    this.device.queue.writeBuffer(this.bufs.mom, 0, bs(mom ?? new Float32Array(this.P * 2)));
  }

  /** Queue one training step (does not wait). */
  step(info: GpuStepInfo, hp: { b1: number; b2: number; clip: number }) {
    const d = this.device;
    d.queue.writeBuffer(this.bufs.segs, 0, bs(info.segs));
    this.writeCfg(this.bufs.cfg, this.T, this.W, info.dInv, 0);
    const ob = new ArrayBuffer(32);
    const u = new Uint32Array(ob);
    const f = new Float32Array(ob);
    u[0] = this.batch;
    u[1] = info.step;
    f[2] = info.lr;
    f[3] = hp.b1;
    f[4] = hp.b2;
    f[5] = 1 - Math.pow(hp.b1, info.step);
    f[6] = 1 - Math.pow(hp.b2, info.step);
    f[7] = hp.clip;
    d.queue.writeBuffer(this.bufs.opt, 0, bs(ob));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.seqPipe);
    pass.setBindGroup(0, this.trainGroup);
    pass.dispatchWorkgroups(this.batch);
    pass.setPipeline(this.reducePipe);
    pass.setBindGroup(0, this.optGroup);
    pass.dispatchWorkgroups(Math.ceil((this.P + 1) / 64));
    pass.setPipeline(this.adamPipe);
    pass.setBindGroup(0, this.adamGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  async done() {
    await this.device.queue.onSubmittedWorkDone();
  }

  /** Read [params..., sse of the last step, bad-step count, last grad norm] and Adam moments. */
  async read(withMom = false): Promise<{ params: Float32Array; sse: number; bad: number; norm: number; mom?: Float32Array }> {
    const d = this.device;
    const P = this.P;
    const enc = d.createCommandEncoder();
    const out = d.createBuffer({ size: P * 4 + (withMom ? P * 8 : 0), usage: U.MAP_READ | U.COPY_DST });
    enc.copyBufferToBuffer(this.bufs.params, 0, out, 0, P * 4);
    if (withMom) enc.copyBufferToBuffer(this.bufs.mom, 0, out, P * 4, P * 8);
    enc.copyBufferToBuffer(this.bufs.gsum, P * 4, this.bufs.read, 0, 12);
    d.queue.submit([enc.finish()]);
    await Promise.all([out.mapAsync(MAP_READ), this.bufs.read.mapAsync(MAP_READ, 0, 12)]);
    const all = new Float32Array(out.getMappedRange().slice(0));
    const tail = new Float32Array(this.bufs.read.getMappedRange(0, 12).slice(0));
    out.unmap();
    out.destroy();
    this.bufs.read.unmap();
    return { params: all.slice(0, P), mom: withMom ? all.slice(P) : undefined, sse: tail[0], bad: tail[1], norm: tail[2] };
  }

  /** Last step's batch sum of squared (pre-emphasized) errors. */
  async lastSse(): Promise<number> {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.gsum, this.P * 4, this.bufs.read, 0, 12);
    this.device.queue.submit([enc.finish()]);
    await this.bufs.read.mapAsync(MAP_READ, 0, 12);
    const v = new Float32Array(this.bufs.read.getMappedRange(0, 12).slice(0));
    this.bufs.read.unmap();
    return v[0];
  }

  /** Forward-only over validation chunks; returns predictions [B][T]. */
  async forward(segs: Uint32Array, T: number): Promise<Float32Array> {
    const d = this.device;
    const B = segs.length / 4;
    if (!this.valGroup || this.valSize.B !== B || this.valSize.T !== T) {
      this.bufs.vsegs?.destroy();
      this.bufs.vwork?.destroy();
      this.bufs.vread?.destroy();
      this.bufs.vsegs = d.createBuffer({ size: B * 16, usage: U.STORAGE | U.COPY_DST });
      this.bufs.vwork = d.createBuffer({ size: B * 2 * T * 4, usage: U.STORAGE | U.COPY_SRC });
      this.bufs.vread = d.createBuffer({ size: B * 2 * T * 4, usage: U.MAP_READ | U.COPY_DST });
      this.valGroup = this.seqGroup(this.bufs.vcfg, this.bufs.vsegs, this.bufs.vwork);
      this.valSize = { B, T };
    }
    d.queue.writeBuffer(this.bufs.vsegs, 0, bs(segs));
    this.writeCfg(this.bufs.vcfg, T, 1, 0, 1);
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.seqPipe);
    pass.setBindGroup(0, this.valGroup);
    pass.dispatchWorkgroups(B);
    pass.end();
    enc.copyBufferToBuffer(this.bufs.vwork, 0, this.bufs.vread, 0, B * 2 * T * 4);
    d.queue.submit([enc.finish()]);
    await this.bufs.vread.mapAsync(MAP_READ);
    const all = new Float32Array(this.bufs.vread.getMappedRange().slice(0));
    this.bufs.vread.unmap();
    const out = new Float32Array(B * T);
    for (let b = 0; b < B; b++) out.set(all.subarray(b * 2 * T, b * 2 * T + T), b * T);
    return out;
  }

  /** One segment's gradient (for tests): runs seq + reduce without Adam. */
  async gradient(segs: Uint32Array, dInv: number): Promise<{ grad: Float32Array; sse: number }> {
    const d = this.device;
    d.queue.writeBuffer(this.bufs.segs, 0, bs(segs));
    this.writeCfg(this.bufs.cfg, this.T, this.W, dInv, 0);
    const ob = new Uint32Array(8);
    ob[0] = this.batch;
    d.queue.writeBuffer(this.bufs.opt, 0, bs(ob));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.seqPipe);
    pass.setBindGroup(0, this.trainGroup);
    pass.dispatchWorkgroups(this.batch);
    pass.setPipeline(this.reducePipe);
    pass.setBindGroup(0, this.optGroup);
    pass.dispatchWorkgroups(Math.ceil((this.P + 1) / 64));
    pass.end();
    const out = d.createBuffer({ size: (this.P + 1) * 4, usage: U.MAP_READ | U.COPY_DST });
    enc.copyBufferToBuffer(this.bufs.gsum, 0, out, 0, (this.P + 1) * 4);
    d.queue.submit([enc.finish()]);
    await out.mapAsync(MAP_READ);
    const v = new Float32Array(out.getMappedRange().slice(0));
    out.unmap();
    out.destroy();
    return { grad: v.slice(0, this.P), sse: v[this.P] };
  }

  dispose() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.bufs = {};
  }
}
