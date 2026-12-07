/**
 * Capture (reamp) test signals: the signal played into the gear, a level-check
 * signal and a latency-measurement signal. Everything is generated here except
 * optional guitar DI recordings passed in by the caller.
 */
export type Range = [start: number, end: number];
export interface CaptureLayout {
    /** Identifies the signal layout; stored with captures. */
    version: string;
    sampleRate: number;
    length: number;
    /** Quiet region before any sound, for the noise floor of the return. */
    noise: Range;
    /** Start sample of the start / end sync chirps (see `syncChirp`). */
    syncStart: number;
    syncEnd: number;
    syncLength: number;
    /** Regions used for training. */
    train: Range[];
    /** Held-out region used for the validation ESR. */
    validation: Range;
    /** Largest absolute sample value of the signal. */
    peak: number;
    /** What the train regions contain, for display. */
    parts: {
        name: string;
        range: Range;
    }[];
}
export interface CaptureSignal {
    signal: Float32Array;
    layout: CaptureLayout;
}
export interface CaptureSignalOptions {
    sampleRate?: number;
    /** 'full' (~2.5 min, single capture) or 'short' (~70 s, one pass of a knob capture). */
    kind?: 'full' | 'short';
    /** Guitar / bass DI recordings at `sampleRate`, mono. Optional; synthetic plucks are always included. */
    di?: {
        train: Float32Array[];
        validation?: Float32Array;
    };
    seed?: number;
}
export declare const SIGNAL_VERSION = "rig-capture-1";
export declare const SIGNAL_PEAK = 0.9;
/** Exponential sine chirp with raised-cosine edges, used to align recordings. */
export declare function syncChirp(sampleRate?: number, amp?: number): Float32Array;
/** Karplus-Strong plucked notes and chords with random dynamics. */
export declare function plucks(sampleRate: number, seconds: number, seed: number, maxAmp?: number): Float32Array;
/** The signal played into the gear for a capture. */
export declare function captureSignal(opts?: CaptureSignalOptions): CaptureSignal;
/** Level check: the loudest material of the capture signal, 3.5 s. */
export declare function levelSignal(sampleRate?: number): Float32Array;
/** Latency measurement: three sync chirps 0.75 s apart after 0.3 s of silence (round trips up to 0.5 s). */
export declare function latencySignal(sampleRate?: number): {
    signal: Float32Array;
    marks: number[];
    chirp: Float32Array;
};
/**
 * A user-supplied reamp file such as the standard NAM `input.wav`: trains on the
 * first 90 % and validates on the rest. No sync chirps; alignment uses the
 * latency measured beforehand.
 */
export declare function layoutForFile(signal: Float32Array, sampleRate: number): CaptureLayout;
