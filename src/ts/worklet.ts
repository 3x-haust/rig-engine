/**
 * rig-engine AudioWorkletProcessor.
 *
 * The wasm module is instantiated once per AudioWorkletGlobalScope (shared by
 * every node in the context) from bytes fetched on the main thread, since the
 * worklet scope has no fetch. Each processor owns one engine instance id.
 * Bundled into dist/rig-worklet.js together with the Emscripten glue so it can
 * be served from any URL.
 */
import createRigEngine from '../../dist/rig-engine.mjs';
import type { RigModule } from './module.js';
import { RIG_PROCESSOR_NAME, type ModelInfo, type RigCommand, type RigRequest, type RigResponse } from './protocol.js';

declare const sampleRate: number;
declare const currentFrame: number;
declare function registerProcessor(name: string, ctor: new (options?: unknown) => unknown): void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor();
}

const QUANTUM = 128;
/** Fade-out before a swap: 256 frames (~5 ms at 48 kHz). */
const FADE_OUT_FRAMES = 256;
const FLAG_NORMALIZE = 1;
const FLAG_LOUDNESS_GIVEN = 4;

let modulePromise: Promise<RigModule> | null = null;

type DeferredOp = Extract<RigRequest, { type: 'load' | 'unload' | 'set-slim' }>;

class RigProcessor extends AudioWorkletProcessor {
  private module: RigModule | null = null;
  private id = 0;
  private destroyed = false;
  private bufferPtr = 0;
  private view: Float32Array | null = null;
  private lastProcessFrame = -1;
  private pending: DeferredOp[] = [];
  private fading = false;

  constructor() {
    super();
    this.port.onmessage = (event: MessageEvent<RigRequest | RigCommand>) => this.onMessage(event.data);
  }

  private onMessage(msg: RigRequest | RigCommand): void {
    if (msg.type === 'set-param') {
      if (this.module && this.id > 0) this.module._rig_set_param(this.id, msg.index | 0, +msg.value);
      return;
    }
    void this.handle(msg);
  }

  private async handle(req: RigRequest): Promise<void> {
    try {
      switch (req.type) {
        case 'init': {
          modulePromise ??= createRigEngine({
            wasmBinary: req.wasmBytes,
            // Short-circuits the glue's URL resolution (Chromium's worklet scope has no URL).
            locateFile: (path: string) => path,
          }) as Promise<RigModule>;
          this.module = await modulePromise;
          this.id = this.module._rig_create(sampleRate, QUANTUM);
          if (this.id <= 0) throw new Error(this.lastError() || 'could not create engine instance');
          this.bufferPtr = this.module._rig_buffer(this.id);
          this.respond(req.requestId);
          return;
        }
        case 'load':
        case 'unload':
        case 'set-slim': {
          this.requireModule();
          // Fade out first when audio is flowing, so the swap is click-free; the
          // swap then runs from process() once the output is silent.
          const audible = req.fade && this.lastProcessFrame >= 0 && currentFrame - this.lastProcessFrame <= QUANTUM * 4;
          if (audible || this.pending.length > 0) {
            this.pending.push(req);
            this.startFade();
          } else {
            this.execute(req);
          }
          return;
        }
        case 'flush': {
          // The main thread saw no progress (context suspended / node not pulled).
          this.runPending();
          this.respond(req.requestId);
          return;
        }
        case 'reset': {
          this.requireModule()._rig_reset(this.id);
          this.respond(req.requestId);
          return;
        }
        case 'destroy': {
          for (const op of this.pending) this.fail(op.requestId, 'node disposed');
          this.pending = [];
          if (this.module && this.id > 0) this.module._rig_destroy(this.id);
          this.id = 0;
          this.destroyed = true;
          this.respond(req.requestId);
          this.port.onmessage = null;
          return;
        }
      }
    } catch (error) {
      this.fail(req.requestId, error instanceof Error ? error.message : String(error));
    }
  }

  private startFade(): void {
    if (this.fading || !this.module) return;
    this.fading = true;
    this.module._rig_fade_out(this.id, FADE_OUT_FRAMES);
  }

  private runPending(): void {
    const ops = this.pending;
    this.pending = [];
    this.fading = false;
    for (const op of ops) this.execute(op);
  }

  private execute(op: DeferredOp): void {
    const m = this.module;
    if (!m || this.id <= 0) {
      this.fail(op.requestId, 'worklet not initialized');
      return;
    }
    try {
      if (op.type === 'load') {
        const bytes = m.lengthBytesUTF8(op.text) + 1;
        const ptr = m._malloc(bytes);
        if (!ptr) throw new Error('out of memory');
        m.stringToUTF8(op.text, ptr, bytes);
        const given = typeof op.loudnessDb === 'number' && Number.isFinite(op.loudnessDb);
        const flags = (op.normalize ? FLAG_NORMALIZE : 0) | (given ? FLAG_LOUDNESS_GIVEN : 0);
        const ok = m._rig_load(this.id, ptr, op.slimSize, flags, given ? (op.loudnessDb as number) : 0);
        m._free(ptr);
        this.view = null; // memory may have grown
        if (!ok) {
          m._rig_fade_in(this.id); // previous model keeps playing
          throw new Error(this.lastError() || 'model load failed');
        }
        this.respond(op.requestId, JSON.parse(m.UTF8ToString(m._rig_info(this.id))) as ModelInfo);
      } else if (op.type === 'unload') {
        m._rig_unload(this.id);
        this.respond(op.requestId, null);
      } else {
        m._rig_set_slim(this.id, op.slimSize);
        m._rig_fade_in(this.id);
        this.respond(op.requestId);
      }
    } catch (error) {
      this.fail(op.requestId, error instanceof Error ? error.message : String(error));
    }
  }

  private lastError(): string {
    return this.module ? this.module.UTF8ToString(this.module._rig_last_error()) : '';
  }

  private requireModule(): RigModule {
    if (!this.module || this.id <= 0) throw new Error('worklet not initialized');
    return this.module;
  }

  private respond(requestId: number, info?: ModelInfo | null): void {
    const msg: RigResponse = { type: 'response', requestId, ok: true, ...(info !== undefined ? { info } : {}) };
    this.port.postMessage(msg);
  }

  private fail(requestId: number, error: string): void {
    const msg: RigResponse = { type: 'response', requestId, ok: false, error };
    this.port.postMessage(msg);
  }

  private heapView(m: RigModule): Float32Array {
    if (this.view === null || this.view.buffer !== m.HEAPF32.buffer) {
      const offset = this.bufferPtr >> 2;
      this.view = m.HEAPF32.subarray(offset, offset + QUANTUM);
    }
    return this.view;
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    if (this.destroyed) return false;
    this.lastProcessFrame = currentFrame;
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const out = output[0];
    const m = this.module;
    if (!m || this.id <= 0) {
      out.fill(0);
      return true;
    }
    const input = inputs[0];
    const inp = input && input.length > 0 ? input[0] : null;
    const frames = out.length;
    for (let start = 0; start < frames; start += QUANTUM) {
      const n = Math.min(QUANTUM, frames - start);
      const buf = this.heapView(m);
      if (inp !== null) {
        if (n === QUANTUM && start === 0 && frames === QUANTUM) buf.set(inp);
        else for (let i = 0; i < n; i++) buf[i] = inp[start + i];
      } else {
        buf.fill(0, 0, n);
      }
      m._rig_process(this.id, n);
      if (n === QUANTUM && start === 0 && frames === QUANTUM) out.set(buf);
      else for (let i = 0; i < n; i++) out[start + i] = buf[i];
    }
    for (let c = 1; c < output.length; c++) output[c].set(out);

    if (this.pending.length > 0 && m._rig_is_muted(this.id) === 1) this.runPending();
    return true;
  }
}

registerProcessor(RIG_PROCESSOR_NAME, RigProcessor);
