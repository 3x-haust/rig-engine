// Minimal AudioWorkletGlobalScope emulation so worklet bundles (ours and the
// reference neural-amp-modeler-wasm one) run unchanged in Node.
import { pathToFileURL } from 'node:url';

const registry = new Map();
let installed = false;

function install(sampleRate) {
  globalThis.sampleRate = sampleRate;
  globalThis.currentFrame = 0;
  if (installed) return;
  installed = true;
  globalThis.registerProcessor = (name, ctor) => registry.set(name, ctor);
  globalThis.AudioWorkletProcessor = class {
    constructor() {
      this.port = {
        onmessage: null,
        listener: null,
        postMessage(msg) {
          this.listener?.(msg);
        },
      };
    }
  };
}

export async function importWorklet(bundlePath, sampleRate) {
  install(sampleRate);
  const before = new Set(registry.keys());
  await import(`${pathToFileURL(bundlePath).href}?t=${Date.now()}${Math.random()}`);
  const added = [...registry.keys()].filter((k) => !before.has(k));
  if (added.length !== 1) throw new Error(`expected one registerProcessor() in ${bundlePath}`);
  return registry.get(added[0]);
}

/** Wraps a processor instance: request/response by requestId, block processing. */
export class Host {
  constructor(Ctor, quantum = 128) {
    this.proc = new Ctor();
    this.quantum = quantum;
    this.waiting = new Map();
    this.nextId = 1;
    this.proc.port.listener = (msg) => {
      const w = this.waiting.get(msg.requestId);
      if (!w) return;
      this.waiting.delete(msg.requestId);
      if (msg.ok) w.resolve(msg);
      else w.reject(new Error(msg.error));
    };
  }
  /** Send a request; resolves with the response message. */
  send(msg) {
    const requestId = this.nextId++;
    const p = new Promise((resolve, reject) => this.waiting.set(requestId, { resolve, reject }));
    this.proc.port.onmessage({ data: { ...msg, requestId } });
    return p;
  }
  post(msg) {
    this.proc.port.onmessage({ data: msg });
  }
  /** Run the signal through process() in render quanta. */
  render(x) {
    const q = this.quantum;
    const y = new Float32Array(x.length);
    const inBuf = new Float32Array(q);
    const outBuf = new Float32Array(q);
    for (let off = 0; off < x.length; off += q) {
      inBuf.fill(0);
      inBuf.set(x.subarray(off, Math.min(off + q, x.length)));
      this.proc.process([[inBuf]], [[outBuf]], {});
      y.set(outBuf.subarray(0, Math.min(q, x.length - off)), off);
      globalThis.currentFrame += q;
    }
    return y;
  }
}

export const tick = () => new Promise((r) => setImmediate(r));
