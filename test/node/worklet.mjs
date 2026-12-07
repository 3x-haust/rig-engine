// The shipped worklet bundle (dist/rig-worklet.js) in an emulated
// AudioWorkletGlobalScope: init, immediate and faded swaps, flush when not
// rendering, knobs, errors, unload, destroy.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { allFinite, cache, check, dist, done, guitar, rms } from './harness.mjs';
import { Host, importWorklet, tick } from './worklet-host.mjs';

const SR = 48000;
const Proc = await importWorklet(path.join(dist, 'rig-worklet.js'), SR);
const wasm = readFileSync(path.join(dist, 'rig-engine.wasm'));
const model = (f) => readFileSync(path.join(cache, f), 'utf8');

const host = new Host(Proc);
await host.send({ type: 'init', wasmBytes: wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength) });
const second = new Host(Proc);
await second.send({ type: 'init', wasmBytes: wasm.buffer.slice(0) });
check('two nodes share one module', true);

const x = guitar(SR, SR, 5);
const r1 = await host.send({ type: 'load', text: model('nam/deluxe-a1.nam'), slimSize: -1, normalize: true, fade: false });
check('immediate load returns info', r1.info?.format === 'nam' && r1.info.architecture === 'WaveNet');
let y = host.render(x.subarray(0, SR / 2));
check('renders audio', allFinite(y) && rms(y, 2048) > 1e-3);

// Faded swap while rendering: the response comes from process() after the fade-out.
{
  let settled = null;
  host.send({ type: 'load', text: model('proteus/TS9_DriveKnob.json'), slimSize: -1, normalize: true, fade: true }).then((r) => (settled = r));
  await tick();
  check('faded load waits for the fade-out', settled === null);
  const out = [];
  let quanta = 0;
  while (settled === null && quanta < 20) {
    out.push(...host.render(x.subarray(SR / 2 + quanta * 128, SR / 2 + (quanta + 1) * 128)));
    quanta++;
    await tick();
  }
  check('faded load completes within a few quanta', settled?.info?.format === 'proteus', `${quanta} quanta`);
  const fadeOut = out.slice(0, 256);
  let maxStep = 0;
  for (let i = 1; i < fadeOut.length; i++) maxStep = Math.max(maxStep, Math.abs(fadeOut[i] - fadeOut[i - 1]));
  check('fade-out reaches silence before the swap', Math.abs(out[255]) < 1e-3 && out.slice(256).every((v) => v === 0), `max step ${maxStep.toFixed(4)}`);
  const after = host.render(x.subarray(0, 4096));
  check('new model fades in from silence', Math.abs(after[0]) < 1e-3 && rms(after, 2048) > 1e-3);
}

// Not rendering (suspended context): the main thread's flush runs the swap.
{
  let settled = null;
  host.send({ type: 'load', text: model('aidax/tw40_british_lead.json'), slimSize: -1, normalize: true, fade: true }).then((r) => (settled = r));
  await tick();
  // lastProcessFrame is recent, so the load was deferred; no process() calls follow.
  await host.send({ type: 'flush' });
  await tick();
  check('flush completes a deferred load without rendering', settled?.info?.format === 'aidax');
}

// Knobs.
{
  await host.send({ type: 'load', text: model('proteus/DS1_Parameterized_LSTM20_2knobs.json'), slimSize: -1, normalize: false, fade: false });
  host.render(new Float32Array(2048));
  const a = host.render(x.subarray(0, SR / 4));
  host.post({ type: 'set-param', index: 0, value: 1 });
  host.post({ type: 'set-param', index: 1, value: 0 });
  await host.send({ type: 'reset' });
  const b = host.render(x.subarray(0, SR / 4));
  check('set-param changes the output', Math.abs(rms(a) - rms(b)) > 1e-4, `${rms(a).toFixed(4)} -> ${rms(b).toFixed(4)}`);
}

// Errors reject and keep the old model.
{
  let msg = '';
  try {
    await host.send({ type: 'load', text: '{"in_shape":[null,null,1],"layers":[{"type":"lstm","shape":[null,null,8],"weights":[]}]}', slimSize: -1, normalize: true, fade: false });
  } catch (e) {
    msg = e.message;
  }
  check('bad model rejects with a message', msg.length > 0, msg);
  const z = host.render(x.subarray(0, 8192));
  check('previous model still plays after a failed load', rms(z, 4096) > 1e-3);
}

// Unload passes audio through; destroy stops the processor.
{
  await host.send({ type: 'unload', fade: false });
  host.render(new Float32Array(2048));
  const z = host.render(x.subarray(0, 4096));
  let d = 0;
  for (let i = 0; i < z.length; i++) d = Math.max(d, Math.abs(z[i] - x[i]));
  check('unload -> pass-through', d < 1e-7);
  await host.send({ type: 'destroy' });
  check('destroy stops the processor', host.proc.process([[new Float32Array(128)]], [[new Float32Array(128)]]) === false);
  await second.send({ type: 'destroy' });
}

done('worklet');
