// Real-time factor per format: wall time to process 1 s of 48 kHz audio in
// 128-sample blocks through the C API (best of 21 runs, to filter out other load
// on the machine), plus load time. Also the NAM reference engine
// (neural-amp-modeler-wasm@3.3.0) through its worklet, for comparison.
import { readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { Inst, cache, dist, guitar, loadEngine, root } from './harness.mjs';
import { Host, importWorklet } from './worklet-host.mjs';

const SR = 48000;
const M = await loadEngine();
const x = guitar(SR, SR, 9);
const ex = path.join(root, 'third_party/NeuralAmpModelerCore/example_models');
const cases = [
  ['NAM', 'WaveNet A1 standard (deluxe)', path.join(cache, 'nam/deluxe-a1.nam'), -1],
  ['NAM', 'A2 SlimmableContainer, full (deluxe)', path.join(cache, 'nam/deluxe-a2.nam'), -1],
  ['NAM', 'A2 SlimmableContainer, slim 0 (deluxe)', path.join(cache, 'nam/deluxe-a2.nam'), 0],
  ['NAM', 'LSTM (core example)', path.join(ex, 'lstm.nam'), -1],
  ['AIDA-X', 'LSTM-12 (tw40 british lead)', path.join(cache, 'aidax/tw40_british_lead.json'), -1],
  ['AIDA-X', 'GRU-16 + 2 knobs, 44.1k resampled (synthetic)', path.join(cache, 'synthetic/aidax_gru16_2knobs.json'), -1],
  ['Proteus', 'LSTM-40 + knob, 44.1k resampled (TS9)', path.join(cache, 'proteus/TS9_DriveKnob.json'), -1],
  ['Proteus', 'LSTM-20, 44.1k resampled (NeuralPi BluesJR)', path.join(cache, 'proteus/NeuralPi_BluesJR.json'), -1],
  ['Proteus', 'GRU-64, 44.1k resampled (muff)', path.join(cache, 'proteus/muff_GRU64.json'), -1],
];

const rows = [];
for (const [format, label, file, slim] of cases) {
  const text = readFileSync(file, 'utf8');
  const inst = new Inst(M, SR, 128);
  const t0 = performance.now();
  inst.load(text, { slimSize: slim });
  const loadMs = performance.now() - t0;
  inst.process(x); // warm up JIT
  const times = [];
  for (let r = 0; r < 21; r++) {
    const t = performance.now();
    inst.process(x, 128);
    times.push(performance.now() - t);
  }
  times.sort((a, b) => a - b);
  const ms = times[0];
  rows.push({ format, label, msPerSecond: ms, rtf: ms / 1000, loadMs });
  inst.destroy();
}

// Worklet-level comparison with the reference NAM engine (same models, same harness).
const refDir = path.join(cache, 'npm/package/dist/engine');
const cmp = [];
if (existsSync(path.join(refDir, 'nam-worklet.js'))) {
  const Ref = await importWorklet(path.join(refDir, 'nam-worklet.js'), SR);
  const Ours = await importWorklet(path.join(dist, 'rig-worklet.js'), SR);
  const refWasm = readFileSync(path.join(refDir, 'nam-engine.wasm'));
  const ourWasm = readFileSync(path.join(dist, 'rig-engine.wasm'));
  for (const [label, file] of [['WaveNet A1 standard (deluxe)', 'nam/deluxe-a1.nam'], ['A2 full (deluxe)', 'nam/deluxe-a2.nam']]) {
    const json = readFileSync(path.join(cache, file), 'utf8');
    const best = async (Ctor, wasm, load) => {
      const h = new Host(Ctor);
      await h.send({ type: 'init', wasmBytes: wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength) });
      await h.send(load(json));
      h.render(x);
      let m = Infinity;
      for (let r = 0; r < 21; r++) {
        const t = performance.now();
        h.render(x);
        m = Math.min(m, performance.now() - t);
      }
      await h.send({ type: 'destroy' });
      return m;
    };
    const ref = await best(Ref, refWasm, (j) => ({ type: 'load-model', json: j, slimSize: -1 }));
    const ours = await best(Ours, ourWasm, (j) => ({ type: 'load', text: j, slimSize: -1, normalize: true, fade: false }));
    cmp.push({ label, ref, ours });
  }
}

console.log(`Node ${process.version}, ${os.cpus()[0].model}, wasm SIMD -O3\n`);
console.log('| Format | Model | ms per 1 s of audio | RTF | Load (ms) |');
console.log('|---|---|---:|---:|---:|');
for (const r of rows) {
  console.log(`| ${r.format} | ${r.label} | ${r.msPerSecond.toFixed(1)} | ${r.rtf.toFixed(3)} | ${r.loadMs.toFixed(0)} |`);
}
if (cmp.length) {
  console.log('\n| NAM model (through the worklet) | neural-amp-modeler-wasm 3.3.0 (-Os) | rig-engine (-O3) |');
  console.log('|---|---:|---:|');
  for (const c of cmp) console.log(`| ${c.label} | ${c.ref.toFixed(1)} ms | ${c.ours.toFixed(1)} ms |`);
}
