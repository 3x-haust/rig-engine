// irGainDb(): gain to unity mean in-band (100 Hz - 5 kHz) response.
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { check, dist, done } from './harness.mjs';

const { irGainDb } = await import(pathToFileURL(path.join(dist, 'index.js')).href);
const buf = (channels, sr = 48000) => ({
  numberOfChannels: channels.length,
  sampleRate: sr,
  length: channels[0].length,
  getChannelData: (c) => channels[c],
});
const impulse = (n, at, v) => {
  const x = new Float32Array(n);
  x[at] = v;
  return x;
};

check('unit impulse -> 0 dB', Math.abs(irGainDb(buf([impulse(4800, 0, 1)]))) < 1e-9);
check('impulse at 0.5 -> +6.02 dB', Math.abs(irGainDb(buf([impulse(4800, 10, 0.5)])) - 6.0206) < 1e-3);
check('stereo averages channels', Math.abs(irGainDb(buf([impulse(4800, 0, 1), impulse(4800, 0, 0.5)])) - 2.4988) < 1e-3);
{
  // Out-of-band energy is ignored: a 10 kHz tone burst added to an impulse changes little.
  const x = impulse(48000, 0, 1);
  for (let i = 0; i < 480; i++) x[i + 1] += 0.5 * Math.sin((2 * Math.PI * 10000 * i) / 48000) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 479));
  check('ignores out-of-band content', Math.abs(irGainDb(buf([x]))) < 0.5);
}
{
  // Decaying cab-like IR at 44.1 kHz: applying the gain gives unity in-band power.
  const n = 8192;
  const x = new Float32Array(n);
  let s = 7;
  for (let i = 0; i < n; i++) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    x[i] = ((s / 0x7fffffff) * 2 - 1) * Math.exp(-i / 400) * 0.3;
  }
  const g = irGainDb(buf([x], 44100));
  const y = x.map((v) => v * 10 ** (g / 20));
  check('applying the gain gives 0 dB', Math.abs(irGainDb(buf([y], 44100))) < 1e-6, `gain ${g.toFixed(2)} dB`);
}
let threw = false;
try {
  irGainDb(buf([new Float32Array(1024)]));
} catch {
  threw = true;
}
check('silent IR throws', threw);
done('ir');
