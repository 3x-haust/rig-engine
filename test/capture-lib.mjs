// Shared by the Node and browser capture tests: a synthetic "gear" to capture.

/** A mild overdrive like a Tube Screamer: mid boost, soft clip, tone low-pass. `drive` 0..1. */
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

export function esr(a, b, from = 0, to = a.length) {
  let num = 0, den = 0;
  for (let i = from; i < to; i++) {
    num += (a[i] - b[i]) ** 2;
    den += b[i] ** 2;
  }
  return num / den;
}
