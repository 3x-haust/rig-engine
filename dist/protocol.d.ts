/**
 * Message protocol between RigNode (main thread) and the worklet processor.
 * Every request carries a requestId and receives exactly one response.
 */
export type ModelFormat = 'nam' | 'aidax' | 'proteus';
/** A conditioned-model knob (extra network input), set with RigNode.setParam(). */
export interface ModelParam {
    name: string;
    min: number;
    max: number;
    default: number;
}
/** What the engine learned about a model while loading it. */
export interface ModelInfo {
    format: ModelFormat;
    /** e.g. "WaveNet", "SlimmableContainer", "LSTM", "LSTM-40", "GRU-12 > Dense-1". */
    architecture: string;
    /** Sample rate the model was trained at (from the file, or the format default). */
    sampleRate: number;
    /** False when the file did not state its rate and the format default was assumed. */
    sampleRateKnown: boolean;
    /** AudioContext sample rate. */
    contextSampleRate: number;
    /** True when the worklet resamples to sampleRate and back around the model. */
    resampled: boolean;
    /** Extra latency added by resampling, in context samples (0 when not resampled). */
    latencySamples: number;
    /** Model loudness in dB (NAM convention); absent when unknown. */
    loudnessDb?: number;
    /** Where loudnessDb came from: file metadata, measured by the engine at load, or LoadOptions.loudnessDb. */
    loudnessSource: 'metadata' | 'estimated' | 'provided' | 'none';
    /** Whether output is normalized towards -18 dB. */
    normalized: boolean;
    /** Output gain applied by normalization, in dB (0 when not normalized). */
    outputGainDb: number;
    /** Knobs of conditioned models (AIDA-X / Proteus with extra inputs). Empty otherwise. */
    params: ModelParam[];
    /** NAM A2 SlimmableContainer models can run smaller sub-models. */
    slimmable?: boolean;
    /** Slimmable size breakpoints in (0, 1). */
    slimmableBreakpoints?: number[];
    /** Samples of silence run through the network at load/reset to settle its state. */
    prewarmSamples: number;
    /** Scalar metadata fields from the file (name, author, gear, ...). */
    metadata: Record<string, string | number | boolean>;
    fileName?: string;
}
export type RigRequest = {
    type: 'init';
    requestId: number;
    wasmBytes: ArrayBuffer;
} | {
    type: 'load';
    requestId: number;
    text: string;
    slimSize: number;
    normalize: boolean;
    /** Known loudness for files without metadata (skips the measurement). */
    loudnessDb?: number;
    /** Fade the current output out before swapping (context is running). */
    fade: boolean;
} | {
    type: 'unload';
    requestId: number;
    fade: boolean;
} | {
    type: 'set-slim';
    requestId: number;
    slimSize: number;
    fade: boolean;
} | {
    type: 'reset';
    requestId: number;
} | {
    type: 'flush';
    requestId: number;
} | {
    type: 'destroy';
    requestId: number;
};
/** Fire-and-forget messages (no response). */
export type RigCommand = {
    type: 'set-param';
    index: number;
    value: number;
};
export type RigResponse = {
    type: 'response';
    requestId: number;
    ok: true;
    info?: ModelInfo | null;
} | {
    type: 'response';
    requestId: number;
    ok: false;
    error: string;
};
export declare const RIG_PROCESSOR_NAME = "rig-engine-processor";
