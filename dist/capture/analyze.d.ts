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
/**
 * Shift used to line the return up with the played signal: never later than
 * the response really starts, because a model cannot predict ahead (one sample
 * too late ruins training; a sample or two early costs little).
 */
export declare function alignmentOf(e: Pick<LagEstimate, 'lag' | 'onset'>): number;
/** Find `ref` inside `rec[from .. from + maxLag + ref.length]` by cross-correlation. */
export declare function findLag(rec: Float32Array, ref: Float32Array, from?: number, maxLag?: number): LagEstimate;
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
export declare function measureLatency(rec: Float32Array, chirp: Float32Array, marks: number[], maxLatency?: number): LatencyResult;
/** y[n] = rec[n + latency], zero where the recording ends. */
export declare function alignReturn(rec: Float32Array, latency: number, length: number): Float32Array;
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
export interface LevelReport {
    peakDb: number;
    rmsDb: number;
    /** Peak dB of every input channel. */
    channelsDb: number[];
    problems: Problem[];
    ok: boolean;
}
/** Check a recording of `levelSignal()`. */
export declare function checkLevel(channels: Float32Array[], selected: number): LevelReport;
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
export declare function checkTake(channels: Float32Array[], selected: number, signal: Float32Array, layout: CaptureLayout, measuredLatency: number | null): TakeReport;
