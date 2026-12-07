/** Latency measurement, alignment and checks of recorded reamp takes. */
import { deconvolve, xcorr } from './fft.js';
import type { CaptureLayout } from './signal.js';

export interface LagEstimate {
  /** Lag in samples of `ref` inside `rec` (relative to the searched region start). */
  lag: number;
  /** Normalized correlation at the lag, 0..1 (1 = identical shape). */
  similarity: number;
  /** Peak over the largest correlation outside ±2 ms of it. > 2 is a clear peak. */
  clarity: number;
  /** -1 when the gear inverts polarity. */
  polarity: 1 | -1;
  /**
   * Earliest lag within 1 ms before the peak where the correlation already
   * reaches half the peak: where the gear's response starts. Equals the peak
   * (or one sample before it) for a pure delay; earlier for gear that smears
   * the sound in time (filters, cabinets).
   */
  onset: number;
}

const ONSET_LEVEL = 0.3;

/**
 * Shift used to line the return up with the played signal: never later than
 * the response really starts, because a model cannot predict ahead (one sample
 * too late ruins training; a sample or two early costs little).
 */
export function alignmentOf(e: Pick<LagEstimate, 'lag' | 'onset'>): number {
  return Math.max(0, Math.min(e.lag - 1, e.onset));
}

/** Find `ref` inside `rec[from .. from + maxLag + ref.length]` by cross-correlation. */
export function findLag(rec: Float32Array, ref: Float32Array, from = 0, maxLag = 48000): LagEstimate {
  const end = Math.min(rec.length, from + maxLag + ref.length);
  const seg = rec.subarray(Math.max(0, from), end);
  const r = xcorr(seg, ref, Math.min(maxLag, Math.max(0, seg.length - 1)));
  let best = 0;
  for (let k = 1; k < r.length; k++) if (Math.abs(r[k]) > Math.abs(r[best])) best = k;
  const guard = Math.max(96, Math.round(ref.length * 0.05));
  let second = 0;
  for (let k = 0; k < r.length; k++) if (Math.abs(k - best) > guard) second = Math.max(second, Math.abs(r[k]));
  let eRef = 0;
  for (let i = 0; i < ref.length; i++) eRef += ref[i] * ref[i];
  let eRec = 0;
  for (let i = 0; i < ref.length && best + i < seg.length; i++) eRec += seg[best + i] * seg[best + i];
  const similarity = eRef > 0 && eRec > 0 ? Math.abs(r[best]) / Math.sqrt(eRef * eRec) : 0;
  // Onset from the whitened response around the peak (narrow main lobe).
  const lo = Math.max(0, best - 64);
  const h = deconvolve(seg.subarray(lo, Math.min(seg.length, best + ref.length + 64)), ref, 128);
  let hp = 0;
  for (let k = 0; k < h.length; k++) hp = Math.max(hp, Math.abs(h[k]));
  let onset = best;
  for (let k = 0; k <= best - lo && k < h.length; k++) {
    if (Math.abs(h[k]) >= ONSET_LEVEL * hp) {
      onset = lo + k;
      break;
    }
  }
  return {
    lag: best,
    onset,
    similarity,
    clarity: second > 0 ? Math.abs(r[best]) / second : r[best] !== 0 ? Infinity : 0,
    polarity: r[best] < 0 ? -1 : 1,
  };
}

export interface LatencyResult {
  /** Round-trip latency in samples (median of the marks). */
  samples: number;
  /** Largest difference between marks, samples. */
  spread: number;
  similarity: number;
  clarity: number;
  polarity: 1 | -1;
  ok: boolean;
  lags: number[];
}

/**
 * Latency from a recording of `latencySignal()`: each mark is searched in a
 * window that starts at the mark, so the result is the absolute round trip.
 */
export function measureLatency(rec: Float32Array, chirp: Float32Array, marks: number[], maxLatency = 24000): LatencyResult {
  const ests = marks.map((m) => findLag(rec, chirp, m, maxLatency));
  const lags = ests.map((e) => e.lag);
  const sorted = [...lags].sort((a, b) => a - b);
  const samples = sorted[Math.floor(sorted.length / 2)];
  const spread = sorted[sorted.length - 1] - sorted[0];
  const similarity = Math.min(...ests.map((e) => e.similarity));
  const clarity = Math.min(...ests.map((e) => e.clarity));
  return {
    samples,
    spread,
    similarity,
    clarity,
    polarity: ests[0].polarity,
    ok: spread <= 1 && clarity > 1.5 && similarity > 0.2,
    lags,
  };
}

/** y[n] = rec[n + latency], zero where the recording ends. */
export function alignReturn(rec: Float32Array, latency: number, length: number): Float32Array {
  const y = new Float32Array(length);
  for (let n = 0; n < length; n++) {
    const i = n + latency;
    if (i >= 0 && i < rec.length) y[n] = rec[i];
  }
  return y;
}

export type ProblemCode = 'silent' | 'wrong-channel' | 'clip' | 'quiet' | 'noise' | 'drift' | 'latency-changed' | 'no-sync' | 'short';

export interface Problem {
  code: ProblemCode;
  /** 'error' blocks training; 'warn' allows it. */
  level: 'error' | 'warn';
  /** Short plain Korean: what is wrong and what to do. */
  text: string;
  /** For 'wrong-channel': the 0-based input channel that carries the signal. */
  channel?: number;
}

const db = (v: number) => (v > 0 ? 20 * Math.log10(v) : -120);
const fmt = (v: number) => (v <= -100 ? '-∞' : v.toFixed(0));

function stats(x: Float32Array, from = 0, to = x.length) {
  let peak = 0;
  let sum = 0;
  let clips = 0;
  let run = 0;
  const a = Math.max(0, from);
  const b = Math.min(x.length, to);
  for (let i = a; i < b; i++) {
    const v = Math.abs(x[i]);
    if (v > peak) peak = v;
    sum += x[i] * x[i];
    if (v >= 0.998) {
      run++;
      if (run === 3) clips++;
    } else run = 0;
  }
  return { peak, rms: Math.sqrt(sum / Math.max(1, b - a)), clips };
}

export interface LevelReport {
  peakDb: number;
  rmsDb: number;
  /** Peak dB of every input channel. */
  channelsDb: number[];
  problems: Problem[];
  ok: boolean;
}

function channelProblems(channels: Float32Array[], selected: number, peaks: number[]): Problem[] {
  const out: Problem[] = [];
  const sel = peaks[selected] ?? 0;
  if (db(sel) < -60) {
    let best = -1;
    peaks.forEach((p, i) => {
      if (i !== selected && db(p) > -50 && (best < 0 || p > peaks[best])) best = i;
    });
    if (best >= 0) out.push({ code: 'wrong-channel', level: 'error', channel: best, text: `소리가 IN ${best + 1}로 들어와요. 입력 채널을 IN ${best + 1}로 바꿔 주세요.` });
    else out.push({ code: 'silent', level: 'error', text: '돌아오는 소리가 없어요. 장비 전원, 케이블, 출력 채널을 확인해 주세요.' });
  }
  void channels;
  return out;
}

/** Check a recording of `levelSignal()`. */
export function checkLevel(channels: Float32Array[], selected: number): LevelReport {
  const st = channels.map((c) => stats(c));
  const peaks = st.map((s) => s.peak);
  const s = st[selected] ?? { peak: 0, rms: 0, clips: 0 };
  const problems = channelProblems(channels, selected, peaks);
  const peakDb = db(s.peak);
  if (!problems.length) {
    if (s.clips > 0 || s.peak >= 0.98) problems.push({ code: 'clip', level: 'error', text: `소리가 찢어져요(최고 ${fmt(peakDb)} dB). 인터페이스 입력 게인을 줄여 주세요.` });
    else if (peakDb < -30) problems.push({ code: 'quiet', level: 'error', text: `소리가 너무 작아요(최고 ${fmt(peakDb)} dB). 입력 게인을 올려 주세요.` });
    else if (peakDb > -3) problems.push({ code: 'clip', level: 'warn', text: `거의 찢어질 만큼 커요(최고 ${fmt(peakDb)} dB). 입력 게인을 조금 줄이면 안전해요.` });
    else if (peakDb < -20) problems.push({ code: 'quiet', level: 'warn', text: `조금 작아요(최고 ${fmt(peakDb)} dB). 입력 게인을 올리면 잡음이 덜 섞여요.` });
  }
  return { peakDb, rmsDb: db(s.rms), channelsDb: peaks.map(db), problems, ok: !problems.some((p) => p.level === 'error') };
}

export interface TakeReport {
  /** Round-trip latency in samples (from the take's own start chirp when found). */
  latency: number;
  /** Shift that lines the return up with the signal (see `alignmentOf`). */
  align: number;
  startLag: number | null;
  endLag: number | null;
  drift: number | null;
  polarity: 1 | -1;
  peakDb: number;
  noiseDb: number;
  signalDb: number;
  snrDb: number;
  clips: number;
  channelsDb: number[];
  problems: Problem[];
  ok: boolean;
}

/**
 * Check a recorded capture take. `channels` are all recorded input channels,
 * aligned so that index 0 is the moment the first output sample was sent.
 */
export function checkTake(
  channels: Float32Array[],
  selected: number,
  signal: Float32Array,
  layout: CaptureLayout,
  measuredLatency: number | null,
): TakeReport {
  const rec = channels[selected] ?? new Float32Array(0);
  const peaks = channels.map((c) => stats(c).peak);
  const problems = channelProblems(channels, selected, peaks);
  let startLag: number | null = null;
  let startAlign: number | null = null;
  let endLag: number | null = null;
  let polarity: 1 | -1 = 1;
  if (layout.syncStart >= 0 && !problems.length) {
    const chirp = signal.subarray(layout.syncStart, layout.syncStart + layout.syncLength);
    const s = findLag(rec, chirp, layout.syncStart, 24000);
    const e = findLag(rec, chirp, layout.syncEnd, 24000);
    if (s.clarity > 1.5 && s.similarity > 0.15) {
      startLag = s.lag;
      startAlign = alignmentOf(s);
    }
    if (e.clarity > 1.5 && e.similarity > 0.15) endLag = e.lag;
    polarity = s.polarity;
  }
  let latency = startLag ?? measuredLatency ?? 0;
  let drift: number | null = startLag !== null && endLag !== null ? endLag - startLag : null;
  if (!problems.length) {
    if (layout.syncStart >= 0 && startLag === null) {
      if (measuredLatency === null) problems.push({ code: 'no-sync', level: 'error', text: '녹음 시작 신호를 못 찾았어요. 지연 재기부터 다시 해 주세요.' });
      else problems.push({ code: 'no-sync', level: 'warn', text: '녹음 시작 신호를 못 찾아서 처음 잰 지연을 썼어요.' });
    }
    if (drift !== null && Math.abs(drift) > 2)
      problems.push({ code: 'drift', level: 'error', text: `녹음 앞뒤 시간이 ${Math.abs(drift)}샘플 어긋나요. 입력과 출력을 같은 인터페이스로 골라 주세요.` });
    if (startLag !== null && measuredLatency !== null && Math.abs(startLag - measuredLatency) > 2)
      problems.push({ code: 'latency-changed', level: 'warn', text: `지연이 처음 잰 값과 달라요(${measuredLatency} → ${startLag}). 이번 녹음 값으로 맞췄어요.` });
    if (rec.length < layout.length + latency) problems.push({ code: 'short', level: 'error', text: '녹음이 중간에 끊겼어요. 다시 녹음해 주세요.' });
  }
  if (latency < 0) latency = 0;
  const sig = stats(rec, latency, latency + layout.length);
  const noise = layout.noise[1] > layout.noise[0] ? stats(rec, layout.noise[0], Math.min(layout.noise[1], latency + layout.noise[1])) : { rms: 0, peak: 0, clips: 0 };
  let trainE = 0;
  let trainN = 0;
  for (const [a, b] of layout.train) {
    for (let i = a + latency; i < b + latency && i < rec.length; i++) trainE += rec[i] * rec[i];
    trainN += b - a;
  }
  const signalDb = db(Math.sqrt(trainE / Math.max(1, trainN)));
  const noiseDb = noise.rms > 0 ? db(noise.rms) : -120;
  const snrDb = signalDb - noiseDb;
  const peakDb = db(sig.peak);
  if (!problems.some((p) => p.level === 'error' && (p.code === 'silent' || p.code === 'wrong-channel'))) {
    if (sig.clips > 0) problems.push({ code: 'clip', level: 'error', text: `소리가 ${sig.clips}번 찢어졌어요. 인터페이스 입력 게인을 줄이고 다시 녹음해 주세요.` });
    if (peakDb < -36) problems.push({ code: 'quiet', level: 'error', text: `소리가 너무 작아요(최고 ${fmt(peakDb)} dB). 입력 게인을 올리고 다시 녹음해 주세요.` });
    if (layout.noise[1] > layout.noise[0]) {
      if (snrDb < 20) problems.push({ code: 'noise', level: 'error', text: `잡음이 너무 커요(잡음 ${fmt(noiseDb)} dB, 소리와 차이 ${fmt(snrDb)} dB). 케이블·접지를 확인해 주세요.` });
      else if (snrDb < 34) problems.push({ code: 'noise', level: 'warn', text: `잡음이 좀 있어요(소리와 차이 ${fmt(snrDb)} dB). 캡처에 잡음도 같이 배워요.` });
    }
  }
  return {
    latency,
    align: startAlign ?? Math.max(0, latency - 1),
    startLag,
    endLag,
    drift,
    polarity,
    peakDb,
    noiseDb,
    signalDb,
    snrDb,
    clips: sig.clips,
    channelsDb: peaks.map(db),
    problems,
    ok: !problems.some((p) => p.level === 'error'),
  };
}
