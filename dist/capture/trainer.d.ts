/**
 * Capture trainer: fits an LSTM to a (played signal, recorded return) pair,
 * optionally conditioned on one or two knob positions, on WebGPU when the
 * browser has it and on the CPU otherwise. Runs anywhere (window, Worker, Node).
 */
import { type ExportMeta, type LstmShape } from './model.js';
import type { Range } from './signal.js';
export interface TrainingPass {
    /** Recorded return aligned to `x` (same length). */
    y: Float32Array;
    /** Knob positions 0..1 for conditioned captures. */
    knobs?: number[];
}
export interface TrainingData {
    sampleRate: number;
    x: Float32Array;
    passes: TrainingPass[];
    train: Range[];
    validation: Range;
    /** Knob names when the passes carry knob positions. */
    knobNames?: string[];
}
export interface TrainOptions {
    hidden?: number;
    steps?: number;
    batch?: number;
    backend?: 'auto' | 'webgpu' | 'cpu';
    seed?: number;
    lr?: number;
    /** Trained samples per segment. */
    segment?: number;
    /** Warm-up samples before each segment (state settles, no loss). */
    warmup?: number;
    validateEvery?: number;
    /** Output = network + input. Default true. */
    skip?: boolean;
    /** Pre-emphasis of the training loss, e_t = p_t - a p_{t-1}. */
    preEmphasis?: number;
    /** Global gradient-norm clip. */
    clip?: number;
}
export interface TrainProgress {
    step: number;
    steps: number;
    /** Smoothed training loss (pre-emphasized ESR of the batches). */
    loss: number;
    /** Latest validation ESR (plain), null before the first validation. */
    esr: number | null;
    bestEsr: number | null;
    elapsed: number;
    eta: number;
    backend: 'webgpu' | 'cpu';
    stepsPerSecond: number;
}
export interface TrainerState {
    version: 1;
    shape: LstmShape;
    options: Required<TrainOptions>;
    step: number;
    params: Float32Array;
    mom: Float32Array;
    best: Float32Array;
    bestEsr: number | null;
    rng: number;
    loss: number;
    elapsed: number;
    targetScale: number;
    history: {
        step: number;
        loss: number;
        esr: number | null;
    }[];
}
export interface Grade {
    /** 0 (bad) .. 4 (excellent) */
    level: 0 | 1 | 2 | 3 | 4;
    label: string;
    text: string;
}
/** Honest grade of a validation ESR (error-to-signal ratio on held-out audio). */
export declare function grade(esr: number): Grade;
export declare function defaultOptions(backend: 'webgpu' | 'cpu', o?: TrainOptions): Required<TrainOptions>;
export declare class CaptureTrainer {
    readonly shape: LstmShape;
    readonly options: Required<TrainOptions>;
    readonly backend: 'webgpu' | 'cpu';
    readonly device: string;
    readonly data: TrainingData;
    private be;
    private ys;
    private passLen;
    private starts;
    private totalStarts;
    private rng;
    private st;
    private valSegs;
    private valT;
    private valWarm;
    private constructor();
    static create(data: TrainingData, opts?: TrainOptions, resume?: TrainerState): Promise<CaptureTrainer>;
    private buildValidation;
    private valRegions;
    /** Validation ESR (plain, no pre-emphasis) of `params` (default: current), overall and per pass. */
    validate(params?: Float32Array): Promise<{
        esr: number;
        perPass: number[];
    }>;
    private sample;
    private lr;
    get step(): number;
    /**
     * Train until `options.steps` or until `shouldStop()` returns true. Progress is
     * reported after validations and about twice a second.
     */
    run(onProgress?: (p: TrainProgress) => void, shouldStop?: () => boolean): Promise<TrainerState>;
    /** Snapshot for resuming later (copies). */
    state(): TrainerState;
    /** The best model so far as AIDA-X JSON (rig-engine loads it as 'aidax'). */
    exportModel(meta?: Omit<ExportMeta, 'sampleRate' | 'outGainDb'> & {
        sampleRate?: number;
    }): string;
    dispose(): void;
}
