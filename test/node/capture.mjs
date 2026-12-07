// Capture module: latency estimation, gradients, training on a synthetic
// target and loading the exported model in the engine. CPU backend (Node).
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { dist, loadEngine, Inst } from './harness.mjs';

const C = await import(pathToFileURL(path.join(dist, 'capture/index.js')).href);
const quick = process.argv.includes('--quick');
let failed = 0;
const check = (ok, msg) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`);
  if (!ok) failed++;
};

function rand(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 4294967296) * 2 - 1;
  };
}

/** Simulated gear: delay, optional processing, gain, noise. */
function gear(x, { delay = 0, gain = 1, noiseDb = -90, fx = null, seed = 3, length = x.length + delay + 4800 }) {
  const r = rand(seed);
  const y = new Float32Array(length);
  const p = fx ? fx(x) : x;
  const nAmp = Math.pow(10, noiseDb / 20) * Math.sqrt(3);
  for (let i = 0; i < length; i++) {
    const j = i - delay;
    y[i] = (j >= 0 && j < p.length ? p[j] * gain : 0) + nAmp * r();
  }
  return y;
}

/** A mild overdrive like a Tube Screamer: mid boost, soft clip, tone low-pass. */
export function mildDrive(x, drive = 0.5, sr = 48000) {
  const y = new Float32Array(x.length);
  const hp = Math.exp((-2 * Math.PI * 720) / sr);
  const lp = Math.exp((-2 * Math.PI * 3200) / sr);
  const g = 1 + 12 * drive;
  let h1 = 0, px = 0, l1 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    h1 = hp * (h1 + v - px);
    px = v;
    const pre = v + h1 * (g - 1) * 0.6;
    const s = Math.tanh(pre * 1.2) / 1.2;
    l1 = (1 - lp) * s + lp * l1;
    y[i] = 0.7 * l1;
  }
  return y;
}

const onePoleLp = (hz) => (x) => {
  const a = Math.exp((-2 * Math.PI * hz) / 48000);
  const y = new Float32Array(x.length);
  let s = 0;
  for (let i = 0; i < x.length; i++) y[i] = s = (1 - a) * x[i] + a * s;
  return y;
};

// ---------------------------------------------------------------- latency
{
  const { signal, marks, chirp } = C.latencySignal(48000);
  const cases = [
    { delay: 0 }, { delay: 1 }, { delay: 17 }, { delay: 128 }, { delay: 441, gain: 0.05 }, { delay: 1234, gain: -0.5 },
    { delay: 4800, noiseDb: -40 }, { delay: 12001 }, { delay: 300, fx: (x) => mildDrive(x, 0.9) }, { delay: 517, fx: onePoleLp(2000) },
    { delay: 777, noiseDb: -30, gain: 0.3 },
  ];
  let worst = 0;
  for (const c of cases) {
    const rec = gear(signal, c);
    const r = C.measureLatency(rec, chirp, marks);
    const err = r.samples - c.delay;
    worst = Math.max(worst, Math.abs(err));
    // Through a filter or drive the correlation peak sits on the group delay: at most 1 sample late.
    check((c.fx ? err >= 0 && err <= 1 : err === 0) && r.ok, `latency ${c.delay}${c.fx ? ' +fx' : ''}${c.noiseDb ? ` noise ${c.noiseDb}dB` : ''}${c.gain ? ` gain ${c.gain}` : ''}: got ${r.samples} (spread ${r.spread}, clarity ${r.clarity.toFixed(1)}, sim ${r.similarity.toFixed(2)}, polarity ${r.polarity})`);
  }
  console.log(`  latency worst error: ${worst} samples over ${cases.length} cases`);
  const silent = C.measureLatency(gear(signal, { gain: 0, noiseDb: -70 }), chirp, marks);
  check(!silent.ok, `silent return is not ok (clarity ${silent.clarity.toFixed(2)})`);
}

// ---------------------------------------------------------------- take checks
{
  const { signal, layout } = C.captureSignal({ kind: 'short' });
  console.log(`  short capture signal ${(layout.length / 48000).toFixed(1)} s, full ${(C.captureSignal().layout.length / 48000).toFixed(1)} s`);
  const good = gear(signal, { delay: 211, fx: (x) => mildDrive(x, 0.5), noiseDb: -80 });
  const rep = C.checkTake([new Float32Array(good.length), good], 1, signal, layout, 211);
  check(rep.ok && rep.latency - 211 >= 0 && rep.latency - 211 <= 1 && rep.drift === 0, `good take: latency ${rep.latency}, drift ${rep.drift}, snr ${rep.snrDb.toFixed(0)} dB, problems ${rep.problems.map((p) => p.code).join(',') || '-'}`);
  const wrong = C.checkTake([good, new Float32Array(good.length)], 1, signal, layout, 211);
  check(wrong.problems[0]?.code === 'wrong-channel' && wrong.problems[0].channel === 0, `wrong channel: ${wrong.problems[0]?.text}`);
  const clip = gear(signal, { delay: 211, gain: 3 }).map((v) => Math.max(-1, Math.min(1, v)));
  const rc = C.checkTake([clip], 0, signal, layout, 211);
  check(rc.problems.some((p) => p.code === 'clip' && p.level === 'error'), `clipping: ${rc.problems.map((p) => p.text).join(' / ')}`);
  const noisy = gear(signal, { delay: 211, noiseDb: -25, gain: 0.5 });
  const rn = C.checkTake([noisy], 0, signal, layout, 211);
  check(rn.problems.some((p) => p.code === 'noise'), `noise: ${rn.problems.map((p) => p.text).join(' / ')}`);
  // drift: the return runs 0.01 % slow (two devices with different clocks)
  const n = good.length;
  const drifted = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 0.9999;
    const k = Math.floor(s);
    drifted[i] = good[k] + (good[k + 1] - good[k]) * (s - k) || 0;
  }
  const rd = C.checkTake([drifted], 0, signal, layout, 211);
  check(rd.problems.some((p) => p.code === 'drift'), `drift ${rd.drift}: ${rd.problems.map((p) => p.text).join(' / ')}`);
  const lv = C.checkLevel([gear(C.levelSignal(), { gain: 1.4 }).map((v) => Math.max(-1, Math.min(1, v)))], 0);
  check(lv.problems[0]?.code === 'clip', `level clip: ${lv.problems[0]?.text}`);
  const fileSig = C.captureSignal({ kind: 'short', seed: 3 }).signal;
  const fl = C.layoutForFile(fileSig, 48000);
  const fr = C.checkTake([gear(fileSig, { delay: 99, fx: (x) => mildDrive(x, 0.3) })], 0, fileSig, fl, 99);
  check(fr.ok && fr.latency === 99 && fl.validation[1] === fileSig.length, `user file (no sync chirps): uses the measured latency ${fr.latency}, validates on the last 10 %`);
  const wav = C.decodeWav(C.encodeWav([fileSig.subarray(0, 4800)], 48000, 'pcm24'));
  let werr = 0;
  for (let i = 0; i < 4800; i++) werr = Math.max(werr, Math.abs(wav.channels[0][i] - fileSig[i]));
  check(wav.sampleRate === 48000 && werr < 2e-7, `24-bit WAV round trip (max error ${werr.toExponential(1)})`);
  const lq = C.checkLevel([gear(C.levelSignal(), { gain: 0.01 })], 0);
  check(lq.problems[0]?.code === 'quiet', `level quiet: ${lq.problems[0]?.text}`);
}

// ---------------------------------------------------------------- gradient check
for (const [hidden, inputs, skip] of [[5, 2, true], [4, 1, false], [3, 3, true]]) {
  const shape = { hidden, inputs, skip };
  const net = new C.CpuLstm(shape);
  const p = C.initParams(shape, 3);
  const r = rand(5);
  const n = 64;
  const x = new Float32Array(n).map(() => 0.6 * r());
  const y = new Float32Array(n).map((_, i) => Math.tanh(2 * x[i]) * 0.8 + 0.1 * r());
  const seg = { xStart: 0, yStart: 0, cond: [0.3, 0.8].slice(0, inputs - 1) };
  const cfg = { T: 48, W: 9, a: 0.85, dInv: 0.7 };
  const g = new Float64Array(p.length);
  net.segment(p, x, y, seg, cfg, g, true);
  const loss = (q) => net.segment(q, x, y, seg, cfg, new Float64Array(p.length)) * cfg.dInv;
  let worst = 0;
  for (let i = 0; i < p.length; i++) {
    const eps = 1e-4;
    const q = Float64Array.from(p);
    q[i] = p[i] + eps;
    const lp = loss(q);
    q[i] = p[i] - eps;
    const lm = loss(q);
    const fd = (lp - lm) / (2 * eps);
    worst = Math.max(worst, Math.abs(fd - g[i]) / Math.max(1e-6, Math.abs(fd) + Math.abs(g[i])));
  }
  check(worst < 1e-4, `CPU gradient vs finite differences, LSTM-${hidden} ${inputs} input(s)${skip ? ' skip' : ''} (${p.length} params): worst relative error ${worst.toExponential(2)}`);
}

// ---------------------------------------------------------------- training + engine
{
  const sr = 48000;
  const { signal, layout } = C.captureSignal({ kind: quick ? 'short' : 'full' });
  const latency = 157;
  const rec = gear(signal, { delay: latency, fx: (x) => mildDrive(x, 0.5), noiseDb: -85, gain: 0.8 });
  const take = C.checkTake([rec], 0, signal, layout, null);
  check(take.ok && take.latency - latency >= 0 && take.latency - latency <= 1, `synthetic take: latency ${take.latency}`);
  const y = C.alignReturn(rec, take.align, signal.length);
  check(take.align <= latency && take.align >= latency - 2, `alignment ${take.align} is not after the true start ${latency}`);
  const data = { sampleRate: sr, x: signal, passes: [{ y }], train: layout.train, validation: layout.validation };
  const steps = quick ? 150 : 1000;
  const t0 = Date.now();
  const tr = await C.CaptureTrainer.create(data, { backend: 'cpu', hidden: 12, steps, batch: 12, validateEvery: 50 });
  let last;
  await tr.run((pr) => {
    last = pr;
    if (pr.step % 50 === 0 && pr.esr !== null) console.log(`  step ${pr.step}/${pr.steps} loss ${pr.loss.toFixed(4)} val ESR ${pr.esr.toFixed(4)} ${pr.stepsPerSecond.toFixed(2)} step/s`);
  });
  const secs = (Date.now() - t0) / 1000;
  const v = await tr.validate(tr.state().best);
  console.log(`  CPU LSTM-12, ${steps} steps x batch 12 x 2048: ${secs.toFixed(1)} s (${(secs / steps * 1000).toFixed(0)} ms/step), best val ESR ${v.esr.toFixed(4)}`);
  if (!quick) check(v.esr < 0.05, `mild drive ESR < 0.05 (got ${v.esr.toFixed(4)}, grade ${C.grade(v.esr).label})`);

  const json = tr.exportModel({ name: 'test drive' });
  const M = await loadEngine();
  const inst = new Inst(M, sr, 128);
  const info = inst.load(json, { normalize: false });
  check(info.format === 'aidax' && info.sampleRate === 48000 && !info.resampled, `exported model loads in the engine: ${info.format} ${info.architecture} @${info.sampleRate}`);
  inst.raw(true);
  const [va, vb] = layout.validation;
  const pre = 4096;
  const xin = signal.slice(va - pre, vb);
  const out = inst.process(xin);
  let num = 0, den = 0;
  for (let i = pre; i < xin.length; i++) {
    const e = out[i] - y[va - pre + i];
    num += e * e;
    den += y[va - pre + i] ** 2;
  }
  const esrEngine = num / den;
  const rmsErrDb = 10 * Math.log10(esrEngine);
  check(Math.abs(esrEngine - v.esr) < 0.01 + v.esr * 0.2, `engine output vs recorded target: ESR ${esrEngine.toFixed(4)} (trainer ${v.esr.toFixed(4)}), RMS error ${rmsErrDb.toFixed(1)} dB re target`);
  inst.destroy();
  tr.dispose();
}

console.log(failed ? `\n${failed} capture check(s) failed` : '\nall capture checks passed');
process.exit(failed ? 1 : 0);
