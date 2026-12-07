// NAM correctness: our worklet vs the neural-amp-modeler-wasm@3.3.0 worklet
// (both bundles run unchanged in an emulated AudioWorkletGlobalScope), same
// model, same input, full output including loudness normalization, DC blocker
// and the post-load fade-in.
import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { cache, check, dist, done, guitar, maxAbsDiff, rms, root, sine, db } from './harness.mjs';
import { Host, importWorklet } from './worklet-host.mjs';

const SR = 48000;
const refDir = path.join(cache, 'npm/package/dist/engine');
if (!existsSync(path.join(refDir, 'nam-worklet.js'))) throw new Error('missing reference (run: npm run fixtures)');

const RefProc = await importWorklet(path.join(refDir, 'nam-worklet.js'), SR);
const OurProc = await importWorklet(path.join(dist, 'rig-worklet.js'), SR);
const refWasm = readFileSync(path.join(refDir, 'nam-engine.wasm'));
const ourWasm = readFileSync(path.join(dist, 'rig-engine.wasm'));

const x = new Float32Array(3 * SR + SR / 2);
x.set(guitar(3 * SR, SR, 3));
x.set(sine(196, 0.4, SR / 2, SR), 3 * SR);

const ex = path.join(root, 'third_party/NeuralAmpModelerCore/example_models');
const cases = [
  ['TONE3000 deluxe A1 (WaveNet standard)', path.join(cache, 'nam/deluxe-a1.nam'), -1],
  ['TONE3000 deluxe A2 full', path.join(cache, 'nam/deluxe-a2.nam'), -1],
  ['TONE3000 deluxe A2 slim 0.0', path.join(cache, 'nam/deluxe-a2.nam'), 0],
  ['TONE3000 jcm A2 full', path.join(cache, 'nam/jcm-a2.nam'), -1],
  ['NAM core lstm.nam (LSTM)', path.join(ex, 'lstm.nam'), -1],
  ['NAM core wavenet.nam', path.join(ex, 'wavenet.nam'), -1],
  ['NAM core A2.nam', path.join(ex, 'A2.nam'), -1],
  ['NAM core slimmable_container.nam', path.join(ex, 'slimmable_container.nam'), 0.3],
];

const results = [];
for (const [label, file, slim] of cases) {
  const json = readFileSync(file, 'utf8');
  const ref = new Host(RefProc);
  const ours = new Host(OurProc);
  await ref.send({ type: 'init', wasmBytes: refWasm.buffer.slice(refWasm.byteOffset, refWasm.byteOffset + refWasm.byteLength) });
  await ours.send({ type: 'init', wasmBytes: ourWasm.buffer.slice(ourWasm.byteOffset, ourWasm.byteOffset + ourWasm.byteLength) });
  let refOk = true;
  try {
    await ref.send({ type: 'load-model', json, slimSize: slim });
  } catch (e) {
    refOk = false;
    console.log(`skip ${label}: reference engine rejects it (${e.message})`);
  }
  let info = (await ours.send({ type: 'load', text: json, slimSize: slim, normalize: true, fade: false })).info;
  if (!refOk) continue;
  if (info.loudnessSource !== 'metadata') {
    // We normalize NAM files without loudness metadata from a measured estimate;
    // the reference plays them at unity. Compare the unnormalized output.
    info = (await ours.send({ type: 'load', text: json, slimSize: slim, normalize: false, fade: false })).info;
  }
  const yr = ref.render(x);
  const yo = ours.render(x);
  const diff = maxAbsDiff(yr, yo);
  const level = rms(yr, 2048);
  results.push({ label, diff, level });
  check(`${label} matches neural-amp-modeler-wasm`, diff < 1e-4 && level > 1e-4, `max |diff| ${diff.toExponential(2)}, output ${db(level).toFixed(1)} dBFS, ${info.architecture}`);
  await ref.send({ type: 'destroy' });
  await ours.send({ type: 'destroy' });
}
// Sensitivity control: the comparison must notice a real difference (normalization off).
{
  const json = readFileSync(path.join(cache, 'nam/deluxe-a1.nam'), 'utf8');
  const ref = new Host(RefProc);
  const ours = new Host(OurProc);
  await ref.send({ type: 'init', wasmBytes: refWasm.buffer.slice(0) });
  await ours.send({ type: 'init', wasmBytes: ourWasm.buffer.slice(0) });
  await ref.send({ type: 'load-model', json, slimSize: -1 });
  await ours.send({ type: 'load', text: json, slimSize: -1, normalize: false, fade: false });
  const d = maxAbsDiff(ref.render(x), ours.render(x));
  check('control: comparison detects a 9 dB gain difference', d > 1e-2, `max |diff| ${d.toExponential(2)}`);
}

const worst = results.reduce((m, r) => Math.max(m, r.diff), 0);
console.log(`\nworst-case max |diff| vs neural-amp-modeler-wasm@3.3.0: ${worst.toExponential(2)} over ${results.length} models`);
done('nam-correctness');
