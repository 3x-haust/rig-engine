// AIDA-X / Proteus correctness: engine (RTNeural, float32) vs an independent numpy
// float64 implementation of the LSTM/GRU + Dense forward pass
// (test/reference/rnn_ref.py), same model, same input, same knob values and the
// same prewarm. The engine runs at the model's own rate (no resampling) with
// normalization and DC blocker bypassed (raw model output).
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { Inst, cache, check, db, done, guitar, loadEngine, maxAbsDiff, realFixtures, rms, root, sine, syntheticFixtures } from './harness.mjs';

const python = existsSync(path.join(root, '.venv/bin/python')) ? path.join(root, '.venv/bin/python') : 'python3';
const tmp = path.join(cache, 'tmp');
mkdirSync(tmp, { recursive: true });
const M = await loadEngine();

const FADE = 1024; // engine fade-in after load; compared from here on
const fixtures = [...realFixtures(), ...syntheticFixtures()].filter(([f, file]) => f !== 'nam' && !file.includes('identity'));
let worst = 0;
let worstRel = 0;

for (const [, file] of fixtures) {
  const name = path.basename(file);
  const text = readFileSync(file, 'utf8');
  const probe = new Inst(M, 48000);
  const rate = probe.load(text, { normalize: false }).sampleRate;
  probe.destroy();

  const inst = new Inst(M, rate);
  const info = inst.load(text, { normalize: false });
  inst.raw(true);
  const params = info.params.map((p, i) => [0.3, 0.8][i]);
  params.forEach((v, i) => inst.setParam(i, v));
  inst.reset(); // knob smoothing starts at the target; prewarm runs with these knob values

  const n = Math.round(rate * 0.6);
  const x = new Float32Array(FADE + n);
  x.set(guitar(n - Math.round(rate * 0.1), rate, 11), FADE);
  x.set(sine(330, 0.4, Math.round(rate * 0.1), rate), FADE + n - Math.round(rate * 0.1));
  const y = inst.process(x);
  inst.destroy();

  const inFile = path.join(tmp, `${name}.in.f32`);
  const outFile = path.join(tmp, `${name}.ref.f32`);
  writeFileSync(inFile, Buffer.from(x.buffer));
  execFileSync(python, ['-I', path.join(root, 'test/reference/rnn_ref.py'), file, inFile, outFile, '--prewarm', String(info.prewarmSamples), '--params', params.join(',')]);
  const ref = readF32(outFile);
  const diff = maxAbsDiff(ref, y, FADE);
  const level = rms(ref, FADE);
  let tol = 1e-4;
  let note = '';
  if (diff >= tol) {
    // Some trained models are ill-conditioned (tiny input changes flip a state at a
    // note onset). Measure the reference's own spread under float32-level input
    // noise; agreeing within that spread is as close as float32 can get.
    let spread = 0;
    for (let seed = 0; seed < 4; seed++) {
      const pertFile = path.join(tmp, `${name}.pert${seed}.f32`);
      execFileSync(python, ['-I', path.join(root, 'test/reference/rnn_ref.py'), file, inFile, pertFile, '--prewarm', String(info.prewarmSamples), '--params', params.join(','), '--perturb', '1e-7', '--seed', String(seed)]);
      spread = Math.max(spread, maxAbsDiff(ref, readF32(pertFile), FADE));
    }
    tol = Math.max(tol, 2 * spread);
    const sorted = Array.from(y.subarray(FADE), (v, i) => Math.abs(v - ref[FADE + i])).sort((a, b) => a - b);
    const p999 = sorted[Math.floor(sorted.length * 0.999)];
    note = `; ill-conditioned: 1e-7 input noise moves the float64 reference itself by up to ${spread.toExponential(2)}; 99.9th pct |diff| ${p999.toExponential(2)}`;
  } else {
    worst = Math.max(worst, diff);
    worstRel = Math.max(worstRel, diff / level);
  }
  check(`${name} matches numpy reference`, diff < tol && level > 1e-5, `max |diff| ${diff.toExponential(2)} (${db(diff / level).toFixed(0)} dB re RMS), ${info.architecture} @${rate} Hz, knobs [${params.join(', ')}], prewarm ${info.prewarmSamples}${note}`);
}

function readF32(file) {
  const buf = readFileSync(file);
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}
console.log(`\nworst-case max |diff| vs numpy (well-conditioned models): ${worst.toExponential(2)} (${db(worstRel).toFixed(0)} dB re output RMS) over ${fixtures.length} models`);
done('rnn-correctness');
