/**
 * Main-thread API. One RigEngine per AudioContext: it registers the worklet
 * module and fetches the wasm binary once; every RigNode created from it shares
 * the single wasm module instantiated inside the AudioWorkletGlobalScope.
 * No SharedArrayBuffer, no cross-origin isolation requirement.
 */
import { detectFormatFromObject, stripBom } from './detect.js';
import {
  RIG_PROCESSOR_NAME,
  type ModelInfo,
  type RigCommand,
  type RigRequest,
  type RigResponse,
} from './protocol.js';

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

type Pending = { resolve: (info: ModelInfo | null | undefined) => void; reject: (e: Error) => void; timer?: ReturnType<typeof setTimeout> };

let nextRequestId = 1;
/** If a deferred (fade-out first) request makes no progress for this long, flush it. */
const FLUSH_AFTER_MS = 250;

// AudioWorkletNode only exists in secure browser contexts; keep this module importable elsewhere.
const AudioWorkletNodeBase = (globalThis.AudioWorkletNode ?? class {}) as typeof AudioWorkletNode;

/**
 * An AudioWorkletNode running one model (mono in, mono out). Stereo input is
 * downmixed. With no model loaded it passes audio through.
 */
export class RigNode extends AudioWorkletNodeBase {
  private readonly pending = new Map<number, Pending>();
  private disposed = false;
  private currentInfo: ModelInfo | null = null;

  /** Use RigEngine.createNode() (the worklet module must be registered first). */
  constructor(context: BaseAudioContext) {
    super(context, RIG_PROCESSOR_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      channelCount: 1,
      channelCountMode: 'explicit',
      channelInterpretation: 'speakers',
    });
    this.port.onmessage = (event: MessageEvent<RigResponse>) => {
      const res = event.data;
      const p = this.pending.get(res.requestId);
      if (!p) return;
      this.pending.delete(res.requestId);
      if (p.timer !== undefined) clearTimeout(p.timer);
      if (res.ok) p.resolve(res.info);
      else p.reject(new Error(res.error));
    };
  }

  /** Info about the loaded model, or null. */
  get info(): ModelInfo | null {
    return this.currentInfo;
  }

  /** @internal */
  request(message: RigRequest, transfer: Transferable[] = [], deferred = false): Promise<ModelInfo | null | undefined> {
    if (this.disposed) return Promise.reject(new Error('RigNode is disposed'));
    return new Promise((resolve, reject) => {
      const entry: Pending = { resolve, reject };
      if (deferred) {
        // The worklet fades out and swaps from process(); if the graph is not
        // being rendered (suspended context, unconnected node) ask it to swap now.
        entry.timer = setTimeout(() => {
          if (this.pending.has(message.requestId) && !this.disposed) {
            this.port.postMessage({ type: 'flush', requestId: nextRequestId++ } satisfies RigRequest);
          }
        }, FLUSH_AFTER_MS);
      }
      this.pending.set(message.requestId, entry);
      this.port.postMessage(message, transfer);
    });
  }

  private get running(): boolean {
    return (this.context as BaseAudioContext).state === 'running';
  }

  /**
   * Load a model from a file's contents (.nam, AIDA-X .json/.aidax, Proteus .json),
   * replacing the current one. The format is detected from the content. The current
   * output fades out (~5 ms), the model is parsed and prewarmed on the audio thread,
   * then fades in (~21 ms). Rejects with a descriptive Error on bad input; the
   * previous model keeps playing in that case.
   */
  async load(data: string | ArrayBuffer | ArrayBufferView, options: LoadOptions = {}): Promise<ModelInfo> {
    const text = stripBom(typeof data === 'string' ? data : new TextDecoder().decode(data));
    const label = options.fileName ? `${options.fileName}: ` : '';
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch (e) {
      throw new Error(`${label}not a JSON model file (${e instanceof Error ? e.message : String(e)})`);
    }
    if (detectFormatFromObject(parsed) === null) {
      const o = parsed as Record<string, unknown> | null;
      if (o && typeof o === 'object' && typeof o.architecture === 'string' && !('config' in o)) {
        throw new Error(`${label}AIDA-X WaveNet models (aida-x-train "architecture": "wavenet") are not supported`);
      }
      throw new Error(`${label}unrecognized model file: expected NAM (.nam), AIDA-X (RTNeural JSON) or Proteus (state_dict JSON)`);
    }
    const slimSize = options.slimSize ?? -1;
    if (options.slimSize !== undefined && !(slimSize >= 0 && slimSize <= 1)) {
      throw new Error('slimSize must be in [0, 1]');
    }
    try {
      const info = (await this.request(
        {
          type: 'load',
          requestId: nextRequestId++,
          text,
          slimSize,
          normalize: options.normalize ?? true,
          loudnessDb: options.loudnessDb,
          fade: this.running,
        },
        [],
        true,
      )) as ModelInfo;
      if (options.fileName !== undefined) info.fileName = options.fileName;
      if (info.loudnessDb === null) delete info.loudnessDb;
      this.currentInfo = info;
      return info;
    } catch (e) {
      throw new Error(label + (e instanceof Error ? e.message : String(e)));
    }
  }

  /** Unload the model; the node passes audio through. */
  async unload(): Promise<void> {
    await this.request({ type: 'unload', requestId: nextRequestId++, fade: this.running }, [], true);
    this.currentInfo = null;
  }

  /** Set a conditioned-model knob (index into info.params). Smoothed (~20 ms). */
  setParam(index: number, value: number): void {
    if (this.disposed) return;
    this.port.postMessage({ type: 'set-param', index, value } satisfies RigCommand);
  }

  /** Re-slim a slimmable NAM A2 model without reloading. */
  async setSlimSize(slimSize: number): Promise<void> {
    if (!(slimSize >= 0 && slimSize <= 1)) throw new Error('slimSize must be in [0, 1]');
    await this.request({ type: 'set-slim', requestId: nextRequestId++, slimSize, fade: this.running }, [], true);
  }

  /** Clear the model's internal state (prewarmed) and filters. */
  async reset(): Promise<void> {
    await this.request({ type: 'reset', requestId: nextRequestId++ });
  }

  /** Free the wasm instance, disconnect, and stop the processor. Idempotent. */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    try {
      await this.request({ type: 'destroy', requestId: nextRequestId++ });
    } finally {
      this.disposed = true;
      for (const p of this.pending.values()) {
        if (p.timer !== undefined) clearTimeout(p.timer);
        p.reject(new Error('RigNode is disposed'));
      }
      this.pending.clear();
      this.currentInfo = null;
      try {
        this.disconnect();
      } catch {
        /* already disconnected */
      }
    }
  }
}

const engines = new WeakMap<BaseAudioContext, Promise<RigEngine>>();

function assetUrl(base: string | URL | undefined, fallback: () => URL, name: string): URL {
  if (base === undefined) return fallback();
  const b = new URL(base, globalThis.location?.href);
  return new URL(name, b.href.endsWith('/') ? b.href : `${b.href}/`);
}

export class RigEngine {
  private constructor(
    readonly context: BaseAudioContext,
    private readonly wasmBytes: ArrayBuffer,
  ) {}

  /**
   * Attach the engine to an AudioContext: registers the worklet and fetches the
   * wasm (once per context; later calls return the same engine).
   */
  static attach(context: BaseAudioContext, options: RigEngineOptions = {}): Promise<RigEngine> {
    let promise = engines.get(context);
    if (!promise) {
      promise = (async () => {
        if (!globalThis.AudioWorkletNode || !context.audioWorklet) {
          throw new Error('AudioWorklet is not available (it requires a secure context: https or localhost).');
        }
        // Literal `new URL(..., import.meta.url)` so bundlers emit the assets.
        const workletUrl = assetUrl(options.assetBaseUrl, () => new URL('./rig-worklet.js', import.meta.url), 'rig-worklet.js');
        const wasmUrl = assetUrl(options.assetBaseUrl, () => new URL('./rig-engine.wasm', import.meta.url), 'rig-engine.wasm');
        const [wasmBytes] = await Promise.all([
          (async () => {
            const res = await fetch(wasmUrl);
            if (!res.ok) throw new Error(`Failed to fetch ${wasmUrl.href}: HTTP ${res.status}`);
            return res.arrayBuffer();
          })(),
          context.audioWorklet.addModule(workletUrl.href),
        ]);
        return new RigEngine(context, wasmBytes);
      })();
      engines.set(context, promise);
      promise.catch(() => engines.delete(context));
    }
    return promise;
  }

  /** Create a node. The first one instantiates the wasm module in the worklet scope. */
  async createNode(): Promise<RigNode> {
    const node = new RigNode(this.context);
    // Structured-cloned (not transferred) so any number of nodes can init from it.
    await node.request({ type: 'init', requestId: nextRequestId++, wasmBytes: this.wasmBytes });
    return node;
  }
}
