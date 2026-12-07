import { type ModelInfo } from './protocol.js';
export interface RigEngineOptions {
    /**
     * Base URL of the engine assets (rig-worklet.js, rig-engine.wasm), e.g. '/rig/'.
     * When omitted they are resolved relative to this module with
     * `new URL('./rig-worklet.js', import.meta.url)`, which bundlers such as Vite and
     * webpack 5 detect and emit automatically.
     */
    assetBaseUrl?: string | URL;
}
export interface LoadOptions {
    /** Used in error messages and reported back in ModelInfo.fileName. */
    fileName?: string;
    /** NAM A2 slimmable size in [0, 1] (see ModelInfo.slimmableBreakpoints). Omit for full size. */
    slimSize?: number;
    /** Normalize output loudness to -18 dB (default true). */
    normalize?: boolean;
    /**
     * Loudness of a model whose file has no loudness metadata (AIDA-X, Proteus, some
     * NAM files), e.g. ModelInfo.loudnessDb cached from an earlier load. Skips the
     * measurement the engine otherwise runs at load (1.75 s of audio through the
     * model on the audio thread). Ignored when the file has loudness metadata.
     */
    loudnessDb?: number;
}
declare const AudioWorkletNodeBase: typeof AudioWorkletNode;
/**
 * An AudioWorkletNode running one model (mono in, mono out). Stereo input is
 * downmixed. With no model loaded it passes audio through.
 */
export declare class RigNode extends AudioWorkletNodeBase {
    private readonly pending;
    private disposed;
    private currentInfo;
    /** Use RigEngine.createNode() (the worklet module must be registered first). */
    constructor(context: BaseAudioContext);
    /** Info about the loaded model, or null. */
    get info(): ModelInfo | null;
    private get running();
    /**
     * Load a model from a file's contents (.nam, AIDA-X .json/.aidax, Proteus .json),
     * replacing the current one. The format is detected from the content. The current
     * output fades out (~5 ms), the model is parsed and prewarmed on the audio thread,
     * then fades in (~21 ms). Rejects with a descriptive Error on bad input; the
     * previous model keeps playing in that case.
     */
    load(data: string | ArrayBuffer | ArrayBufferView, options?: LoadOptions): Promise<ModelInfo>;
    /** Unload the model; the node passes audio through. */
    unload(): Promise<void>;
    /** Set a conditioned-model knob (index into info.params). Smoothed (~20 ms). */
    setParam(index: number, value: number): void;
    /** Re-slim a slimmable NAM A2 model without reloading. */
    setSlimSize(slimSize: number): Promise<void>;
    /** Clear the model's internal state (prewarmed) and filters. */
    reset(): Promise<void>;
    /** Free the wasm instance, disconnect, and stop the processor. Idempotent. */
    dispose(): Promise<void>;
}
export declare class RigEngine {
    readonly context: BaseAudioContext;
    private readonly wasmBytes;
    private constructor();
    /**
     * Attach the engine to an AudioContext: registers the worklet and fetches the
     * wasm (once per context; later calls return the same engine).
     */
    static attach(context: BaseAudioContext, options?: RigEngineOptions): Promise<RigEngine>;
    /** Create a node. The first one instantiates the wasm module in the worklet scope. */
    createNode(): Promise<RigNode>;
}
export {};
