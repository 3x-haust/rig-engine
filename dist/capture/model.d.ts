/**
 * LSTM + Dense model trained by the capture trainer, its flat parameter layout,
 * a CPU forward/backward pass (reference and fallback), and export to the
 * AIDA-X (RTNeural keras-style JSON) format that rig-engine loads.
 *
 * Layout of the flat parameter vector (G = 4H, gate order i, f, c, o as in keras):
 *   Wih [G x I] | Whh [G x H] | b [G] | Wd [H] | bd [1]
 * Output: p_t = Wd . h_t + bd (+ x_t when skip).
 */
export interface LstmShape {
    hidden: number;
    /** 1 (audio) + number of knobs (0..2). */
    inputs: number;
    skip: boolean;
}
export interface Offsets {
    wih: number;
    whh: number;
    b: number;
    wd: number;
    bd: number;
    total: number;
}
export declare function offsets(s: LstmShape): Offsets;
export declare function makeRng(seed: number): {
    next: () => number;
    state: number;
};
export declare function initParams(s: LstmShape, seed?: number): Float32Array;
/** Settings of one training step shared by the CPU and GPU passes. */
export interface StepConfig {
    /** Segment length including warm-up. */
    T: number;
    /** Warm-up samples: no loss and no gradient there. */
    W: number;
    /** Pre-emphasis coefficient of the loss (e_t = p_t - a p_{t-1}). */
    a: number;
    /** 1 / sum of the pre-emphasized target energy over the batch. */
    dInv: number;
}
export interface Segment {
    xStart: number;
    yStart: number;
    cond: number[];
}
export declare class CpuLstm {
    readonly shape: LstmShape;
    readonly o: Offsets;
    private z;
    private act;
    private dz;
    private h;
    private c;
    private dh;
    private dc;
    private hist;
    private pred;
    private err;
    constructor(shape: LstmShape);
    private gates;
    /** Forward from zero state over n samples; writes predictions to out. */
    forward(p: Float32Array, x: Float32Array, xStart: number, cond: number[], n: number, out: Float32Array | Float64Array, outStart?: number): void;
    /**
     * Forward + truncated backward over one segment. Adds the gradient of
     * dInv * sum_t e_t^2 to `grad` and returns sum_t e_t^2. The backward pass
     * stops at the warm-up (as on the GPU); `full` backpropagates through the
     * warm-up too, giving the exact gradient (for tests).
     */
    segment(p: Float32Array, x: Float32Array, y: Float32Array, seg: Segment, cfg: StepConfig, grad: Float32Array | Float64Array, full?: boolean): number;
}
export interface ExportMeta {
    name?: string;
    sampleRate: number;
    /** Knob names for conditioned models (one per extra input). */
    params?: string[];
    /** Output gain in dB applied by the loader (undoes training-time target scaling). */
    outGainDb?: number;
    [key: string]: string | number | boolean | string[] | undefined;
}
/** AIDA-X / RTNeural keras-style JSON, as rig-engine's AIDA-X loader reads it. */
export declare function exportAidaX(params: Float32Array, shape: LstmShape, meta: ExportMeta): string;
