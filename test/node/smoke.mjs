// Node smoke test through the C API: every format loads, processes a sine and a
// guitar-like signal to finite output at a sensible level; knobs, slimming,
// resampling, unload, errors, multi-instance and heap stability across 50 loads.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Inst, allFinite, cache, check, db, dist, done, guitar, loadEngine, realFixtures, rms, sine, syntheticFixtures } from './harness.mjs';

const { detectFormat } = await import(pathToFileURL(path.join(dist, 'index.js')).href);
const M = await loadEngine();
const SR = 48000;

const version = JSON.parse(M.UTF8ToString(M._rig_version()));
check('version', typeof version.engine === 'string', JSON.stringify(version));

const sig = { sine: sine(220, 0.3, SR, SR), guitar: guitar(2 * SR, SR) };
const fixtures = [...realFixtures(), ...syntheticFixtures()];

for (const [format, file] of fixtures) {
  const name = path.basename(file);
  const text = readFileSync(file, 'utf8');
  check(`${name}: detectFormat`, detectFormat(text) === format, String(detectFormat(text)));
  const inst = new Inst(M, SR);
  let info;
  try {
    info = inst.load(text, { normalize: !name.startsWith('aidax_identity') });
  } catch (e) {
    check(`${name}: load`, false, e.message);
    inst.destroy();
    continue;
  }
  check(`${name}: info`, info.format === format && info.params.length >= 0, `${info.architecture} @${info.sampleRate} loud=${info.loudnessDb?.toFixed?.(1)} (${info.loudnessSource}) gain=${info.outputGainDb.toFixed(1)}dB params=${info.params.map((p) => p.name).join('/')} lat=${info.latencySamples}`);
  for (const [sname, x] of Object.entries(sig)) {
    inst.reset();
    const y = inst.process(x);
    const level = db(rms(y, 4096));
    const peak = y.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    // Identity: unchanged level. Synthetic random-weight models: just audible.
    // Real models (normalized to -18 dB): a sensible playing level.
    const synthetic = file.includes('/synthetic/');
    const sensible = name.startsWith('aidax_identity')
      ? Math.abs(level - db(rms(x, 4096))) < 0.1
      : synthetic
        ? level > -80 && peak < 4
        : level > -40 && level < -3 && peak < 2;
    check(`${name}: ${sname}`, allFinite(y) && sensible, `rms ${level.toFixed(1)} dBFS, peak ${peak.toFixed(2)}`);
  }
  if (info.resampled) check(`${name}: no resampler underruns`, M._rig_underruns(inst.id) === 0);
  if (info.params.length > 0) {
    inst.reset();
    const a = inst.process(sig.guitar.subarray(0, SR));
    for (let p = 0; p < info.params.length; p++) inst.setParam(p, 1.0);
    inst.reset();
    const b = inst.process(sig.guitar.subarray(0, SR));
    check(`${name}: knobs change the sound`, Math.abs(db(rms(a)) - db(rms(b))) > 0.05 || maxDiff(a, b) > 1e-3, `${db(rms(a)).toFixed(2)} -> ${db(rms(b)).toFixed(2)} dB`);
  }
  inst.destroy();
}

function maxDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

// Slimmable NAM A2: sizes produce different, finite output.
{
  const inst = new Inst(M, SR);
  const text = readFileSync(path.join(cache, 'nam/deluxe-a2.nam'), 'utf8');
  const full = inst.load(text);
  check('A2 slimmable', full.slimmable === true && full.slimmableBreakpoints.length > 0, `breakpoints ${JSON.stringify(full.slimmableBreakpoints)}`);
  const yFull = inst.process(sig.guitar);
  inst.load(text, { slimSize: 0 });
  const ySlim = inst.process(sig.guitar);
  check('A2 slim 0 differs from full', allFinite(ySlim) && maxDiff(yFull.subarray(4096), ySlim.subarray(4096)) > 1e-3);
  inst.destroy();
}

// Pass-through without a model and after unload.
{
  const inst = new Inst(M, SR);
  const x = sine(440, 0.5, 8192, SR);
  const y0 = inst.process(x);
  check('pass-through without model', maxDiff(x, y0) < 1e-7);
  inst.load(readFileSync(path.join(cache, 'aidax/tw40_california_clean.json'), 'utf8'));
  M._rig_unload(inst.id);
  const y1 = inst.process(x);
  check('pass-through after unload (after fade-in)', maxDiff(x.subarray(1024), y1.subarray(1024)) < 1e-7 && M._rig_has_model(inst.id) === 0);
  inst.destroy();
}

// Errors are reported, never abort, and keep the previous model running.
{
  const inst = new Inst(M, SR);
  inst.load(readFileSync(path.join(cache, 'proteus/TS9_DriveKnob.json'), 'utf8'));
  const before = inst.info();
  const aida = JSON.parse(readFileSync(path.join(cache, 'aidax/tw40_california_clean.json'), 'utf8'));
  const bad = {
    'invalid JSON': '{"layers": [',
    'unknown format': '{"hello": "world"}',
    'NAM without weights': '{"version":"0.5.4","architecture":"WaveNet","config":{},"weights":[]}',
    'NAM unknown architecture': '{"version":"0.5.4","architecture":"Transformer","config":{},"weights":[1,2]}',
    'AIDA-X wrong kernel shape': JSON.stringify({ ...aida, layers: [{ ...aida.layers[0], weights: [aida.layers[0].weights[0].slice(0, 0), ...aida.layers[0].weights.slice(1)] }, aida.layers[1]] }),
    'AIDA-X 5 inputs': JSON.stringify({ ...aida, in_shape: [null, null, 5] }),
    'AIDA-X conv2d layer': JSON.stringify({ ...aida, layers: [{ type: 'conv2d', shape: [null, null, 1], weights: [] }] }),
    'Proteus unit_type': '{"model_data":{"unit_type":"Transformer","hidden_size":8},"state_dict":{}}',
    'Proteus missing tensor': '{"model_data":{"unit_type":"LSTM","hidden_size":8,"input_size":1},"state_dict":{"rec.weight_ih_l0":[[1]]}}',
  };
  for (const [what, text] of Object.entries(bad)) {
    let msg = '';
    try {
      inst.load(text);
    } catch (e) {
      msg = e.message;
    }
    check(`rejects ${what}`, msg.length > 0, msg.slice(0, 90));
  }
  const after = inst.info();
  const y = inst.process(sig.guitar.subarray(0, SR));
  check('previous model survives failed loads', after.architecture === before.architecture && allFinite(y) && rms(y, 2048) > 1e-3);
  inst.destroy();
}

// Other context rates: NAM (48k) under a 44.1 kHz context is resampled; Proteus (44.1k) is not.
{
  const inst = new Inst(M, 44100);
  const i1 = inst.load(readFileSync(path.join(cache, 'nam/deluxe-a1.nam'), 'utf8'));
  const y1 = inst.process(guitar(44100, 44100));
  check('NAM at 44.1 kHz context is resampled', i1.resampled && allFinite(y1) && rms(y1, 4096) > 1e-3 && M._rig_underruns(inst.id) === 0, `latency ${i1.latencySamples}`);
  const i2 = inst.load(readFileSync(path.join(cache, 'proteus/TS9_DriveKnob.json'), 'utf8'));
  check('Proteus at 44.1 kHz context runs natively', !i2.resampled && i2.latencySamples === 0);
  inst.destroy();
  const i96 = new Inst(M, 96000);
  const i3 = i96.load(readFileSync(path.join(cache, 'aidax/tw40_british_lead.json'), 'utf8'));
  const y3 = i96.process(guitar(96000, 96000));
  check('AIDA-X at 96 kHz context is resampled', i3.resampled && allFinite(y3) && rms(y3, 8192) > 1e-3 && M._rig_underruns(i96.id) === 0);
  i96.destroy();
}

// Resampler quality: identity model trained at 44.1 kHz in a 48 kHz context.
{
  const inst = new Inst(M, SR);
  const info = inst.load(readFileSync(path.join(cache, 'synthetic/aidax_identity_44k.json'), 'utf8'), { normalize: false });
  inst.raw(true);
  for (const f of [100, 1000, 5000, 10000, 15000]) {
    inst.reset();
    const x = sine(f, 0.5, SR, SR);
    const y = inst.process(x);
    // Least-squares fit of sin/cos at f over the steady part; the residual is THD+N.
    const from = 8192;
    let ss = 0, sc = 0, cc = 0, ys = 0, yc = 0;
    for (let i = from; i < y.length; i++) {
      const s = Math.sin((2 * Math.PI * f * i) / SR);
      const c = Math.cos((2 * Math.PI * f * i) / SR);
      ss += s * s; sc += s * c; cc += c * c; ys += y[i] * s; yc += y[i] * c;
    }
    const det = ss * cc - sc * sc;
    const a = (ys * cc - yc * sc) / det;
    const b = (yc * ss - ys * sc) / det;
    let res = 0, sig2 = 0;
    for (let i = from; i < y.length; i++) {
      const fit = a * Math.sin((2 * Math.PI * f * i) / SR) + b * Math.cos((2 * Math.PI * f * i) / SR);
      res += (y[i] - fit) ** 2;
      sig2 += fit * fit;
    }
    const snr = 10 * Math.log10(sig2 / res);
    const gainDb = db(Math.hypot(a, b) / 0.5);
    const delay = (Math.atan2(-b, a) / (2 * Math.PI * f)) * SR; // samples (mod period)
    check(`resampler 48k->44.1k->48k @ ${f} Hz`, snr > 80 && Math.abs(gainDb) < 0.1, `SNR ${snr.toFixed(1)} dB, gain ${gainDb.toFixed(3)} dB, phase delay ${delay.toFixed(2)} smp, reported latency ${info.latencySamples}`);
  }
  inst.destroy();
}

// Loudness estimate vs NAM metadata (the estimator is what AIDA-X/Proteus models get).
{
  const inst = new Inst(M, SR);
  for (const f of ['nam/deluxe-a1.nam', 'nam/deluxe-a2.nam', 'nam/jcm-a2.nam']) {
    const text = readFileSync(path.join(cache, f), 'utf8');
    const meta = inst.load(text).loudnessDb;
    const est = inst.load(text, { estimate: true }).loudnessDb;
    check(`loudness estimate vs metadata: ${f}`, Math.abs(meta - est) < 3, `metadata ${meta.toFixed(2)} dB, estimated ${est.toFixed(2)} dB`);
  }
  inst.destroy();
}

// A cached loudness skips the measurement and gives the same gain.
{
  const inst = new Inst(M, SR);
  const text = readFileSync(path.join(cache, 'proteus/muff_GRU64.json'), 'utf8');
  let t = performance.now();
  const measured = inst.load(text);
  const tMeasured = performance.now() - t;
  t = performance.now();
  const given = inst.load(text, { loudnessDb: measured.loudnessDb });
  const tGiven = performance.now() - t;
  check('loudnessDb option skips the measurement', given.loudnessSource === 'provided' && given.outputGainDb === measured.outputGainDb, `load ${tMeasured.toFixed(0)} ms -> ${tGiven.toFixed(0)} ms`);
  inst.destroy();
}

// Independent instances.
{
  const a = new Inst(M, SR);
  const b = new Inst(M, SR);
  a.load(readFileSync(path.join(cache, 'nam/deluxe-a1.nam'), 'utf8'));
  b.load(readFileSync(path.join(cache, 'proteus/TS9_DriveKnob.json'), 'utf8'));
  const x = guitar(SR, SR, 7);
  const ya = a.process(x);
  const c = new Inst(M, SR);
  c.load(readFileSync(path.join(cache, 'nam/deluxe-a1.nam'), 'utf8'));
  const yc = c.process(x);
  check('instances are independent', maxDiff(ya, yc) === 0 && b.info().format === 'proteus');
  a.destroy();
  b.destroy();
  c.destroy();
}

// Heap stability across 50 loads cycling every format (incl. resampled and failing loads).
{
  const inst = new Inst(M, SR);
  const cycle = [
    'nam/deluxe-a1.nam',
    'nam/deluxe-a2.nam',
    'aidax/tw40_british_lead.json',
    'proteus/TS9_DriveKnob.json',
    'proteus/muff_GRU64.json',
    'synthetic/aidax_2xlstm12_knob_settled.json',
    'synthetic/proteus_2xgru8.json',
  ].map((f) => readFileSync(path.join(cache, f), 'utf8'));
  const x = guitar(4096, SR);
  const step = (i) => {
    inst.load(cycle[i % cycle.length]);
    inst.process(x);
    try {
      inst.load('{"model_data":{"unit_type":"GRU","hidden_size":8},"state_dict":{}}');
    } catch {
      /* expected */
    }
  };
  for (let i = 0; i < cycle.length; i++) step(i); // warm-up: largest buffers allocated once
  const heap0 = M._rig_heap_used();
  const mem0 = M.HEAPU8.length;
  const loads = 8 * cycle.length; // 56 loads (+56 failed loads), ending on the same model as the baseline
  for (let i = 0; i < loads; i++) step(i);
  const heap1 = M._rig_heap_used();
  const mem1 = M.HEAPU8.length;
  check(`heap stable across ${loads} loads`, Math.abs(heap1 - heap0) <= 1024 && mem1 === mem0, `allocated ${heap0} -> ${heap1} bytes, wasm memory ${(mem0 / 1048576).toFixed(0)} -> ${(mem1 / 1048576).toFixed(0)} MiB`);
  inst.destroy();
}

done('smoke');
