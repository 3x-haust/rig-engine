/**
 * WebGPU backend of the capture trainer. One workgroup runs one training
 * segment: 4H threads, one per gate row; the time loop runs inside the shader
 * (forward, loss, truncated backward through the same segment), so a whole
 * training step is three dispatches: segments -> gradient sum -> Adam.
 * The math is the same as CpuLstm.segment (model.ts).
 */
import { type LstmShape } from './model.js';
export interface GpuStepInfo {
    segs: Uint32Array;
    dInv: number;
    lr: number;
    step: number;
}
export declare class GpuLstm {
    readonly shape: LstmShape;
    readonly batch: number;
    readonly T: number;
    readonly W: number;
    readonly P: number;
    private device;
    private bufs;
    private seqPipe;
    private reducePipe;
    private adamPipe;
    private trainGroup;
    private valGroup;
    private optGroup;
    private adamGroup;
    private valSize;
    private a;
    private lost;
    static device(): Promise<{
        device: GPUDevice;
        adapter: string;
    } | null>;
    constructor(device: GPUDevice, shape: LstmShape, opts: {
        batch: number;
        T: number;
        W: number;
        a: number;
        x: Float32Array;
        y: Float32Array;
    });
    get isLost(): boolean;
    private seqGroup;
    private writeCfg;
    setState(params: Float32Array, mom?: Float32Array): void;
    /** Queue one training step (does not wait). */
    step(info: GpuStepInfo, hp: {
        b1: number;
        b2: number;
        clip: number;
    }): void;
    done(): Promise<void>;
    /** Read [params..., sse of the last step, bad-step count, last grad norm] and Adam moments. */
    read(withMom?: boolean): Promise<{
        params: Float32Array;
        sse: number;
        bad: number;
        norm: number;
        mom?: Float32Array;
    }>;
    /** Last step's batch sum of squared (pre-emphasized) errors. */
    lastSse(): Promise<number>;
    /** Forward-only over validation chunks; returns predictions [B][T]. */
    forward(segs: Uint32Array, T: number): Promise<Float32Array>;
    /** One segment's gradient (for tests): runs seq + reduce without Adam. */
    gradient(segs: Uint32Array, dInv: number): Promise<{
        grad: Float32Array;
        sse: number;
    }>;
    dispose(): void;
}
