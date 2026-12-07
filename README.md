# rig-engine

One WebAssembly module and one AudioWorklet that load and run open neural guitar
amp / pedal models in the browser, in real time:

| Format | Files | Inference | Architectures |
|---|---|---|---|
| **NAM** (Neural Amp Modeler) | `.nam` | [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) 0.6.0+ | WaveNet (A1 standard/lite/feather/nano, A2), A2 `SlimmableContainer`, LSTM, ConvNet, Linear, `Sequential` — everything NAM core loads, mono |
| **AIDA-X** | `.json` / `.aidax` (RTNeural keras-style JSON) | [RTNeural](https://github.com/jatinchowdhury18/RTNeural) | LSTM / GRU (any size, stacked), Dense (+ tanh/relu/sigmoid/elu/softmax), PReLU; 1 audio input + up to 2 knob inputs; `in_skip`, `in_gain`, `out_gain`; settled initial state |
| **Proteus / GuitarML** | `.json` (PyTorch `state_dict` from Automated-GuitarAmpModelling) | RTNeural | `SimpleRNN` LSTM / GRU (any hidden size, `num_layers` ≥ 1), skip connection, 1 audio input + up to 2 knob inputs (e.g. Proteus "Gain") |

The format is detected from the file content. One module instance serves any
number of nodes; no SharedArrayBuffer, no COOP/COEP headers, no threads — the
architecture of [neural-amp-modeler-wasm](https://github.com/tone-3000/neural-amp-modeler-wasm)
(wasm bytes fetched on the main thread and handed to the worklet, one module per
AudioWorkletGlobalScope, one engine instance per node).

Not supported: AIDA-X **WaveNet** `.aidax` files from the new aida-x-train
(`"architecture": "wavenet"`, needs an RTNeural WaveNet that upstream does not
have) — they are rejected with a clear error; multi-channel (stereo) NAM models;
keras JSON with conv layers (SmartAmp-style); more than 2 knob inputs.

## Install

```sh
npm install github:3x-haust/rig-engine
```

or in `package.json`: `"rig-engine": "github:3x-haust/rig-engine"` (pin a tag or
commit with `#v0.1.0` / `#<sha>`). The built files are committed in `dist/`, so
installing needs no Emscripten and runs no build scripts.

## Use

```ts
import { RigEngine, detectFormat, irGainDb } from 'rig-engine';

const ctx = new AudioContext({ latencyHint: 'interactive' });
const engine = await RigEngine.attach(ctx);         // once per context
const amp = await engine.createNode();               // AudioWorkletNode, mono in/out

const file = await (await fetch('/models/TS9_DriveKnob.json')).arrayBuffer();
const info = await amp.load(file, { fileName: 'TS9_DriveKnob.json' });
// info.format === 'proteus', info.params === [{ name: 'Gain', min: 0, max: 1, default: 0.5 }]
amp.setParam(0, 0.7);                                 // conditioned models only

guitarInput.connect(amp).connect(cabinet).connect(ctx.destination);

await amp.load(otherFile);   // click-free swap
await amp.unload();          // pass-through
await amp.dispose();
```

### API

```ts
class RigEngine {
  static attach(ctx: BaseAudioContext, options?: { assetBaseUrl?: string | URL }): Promise<RigEngine>;
  createNode(): Promise<RigNode>;
}

class RigNode extends AudioWorkletNode {           // 1 input, 1 output, mono (stereo input is downmixed)
  load(data: string | ArrayBuffer | ArrayBufferView, options?: LoadOptions): Promise<ModelInfo>;
  unload(): Promise<void>;                          // pass-through afterwards
  setParam(index: number, value: number): void;     // knob of a conditioned model, smoothed ~20 ms
  setSlimSize(slimSize: number): Promise<void>;     // NAM A2 slimmable models, 0..1
  reset(): Promise<void>;                           // clear model state (prewarmed) and filters
  dispose(): Promise<void>;
  readonly info: ModelInfo | null;
}

interface LoadOptions {
  fileName?: string;    // for error messages; echoed in info.fileName
  slimSize?: number;    // NAM A2: 0..1, omit for full size
  normalize?: boolean;  // loudness-normalize to -18 dB (default true)
  loudnessDb?: number;  // cached loudness for files without metadata: skips the measurement
}

interface ModelInfo {
  format: 'nam' | 'aidax' | 'proteus';
  architecture: string;            // "WaveNet", "SlimmableContainer", "LSTM-40", "2xGRU-8", "LSTM-12 > Dense-1", ...
  sampleRate: number;              // training rate of the model
  sampleRateKnown: boolean;        // false: the file did not say; the format default was assumed
  contextSampleRate: number;
  resampled: boolean;              // true when sampleRate != contextSampleRate
  latencySamples: number;          // added by resampling (0 otherwise)
  loudnessDb?: number;
  loudnessSource: 'metadata' | 'estimated' | 'provided' | 'none';
  normalized: boolean;
  outputGainDb: number;            // gain applied by normalization
  params: { name: string; min: number; max: number; default: number }[];
  slimmable?: boolean;
  slimmableBreakpoints?: number[];
  prewarmSamples: number;
  metadata: Record<string, string | number | boolean>;   // name, author, gear, ... from the file
  fileName?: string;
}

function detectFormat(text: string): 'nam' | 'aidax' | 'proteus' | null;
function irGainDb(buffer: AudioBuffer, options?: { lowHz?: number; highHz?: number }): number;
```

All errors (bad JSON, unknown format, wrong tensor shapes, unsupported layers,
out of memory) reject the promise with a descriptive `Error`; the wasm module is
built with native wasm exceptions and never aborts, and the previous model keeps
playing.

### What the node does to the signal

`input → [resample to the model rate] → model → [resample back] → loudness gain → 10 Hz DC blocker → fade envelope`

- **Loudness.** NAM files with `metadata.loudness` are normalized like the NAM
  plugin and neural-amp-modeler-wasm: gain = −18 dB − loudness, clamped to ±12 dB.
  For AIDA-X, Proteus and NAM files without loudness metadata the engine
  *measures* loudness at load with the procedure the NAM trainer uses for that
  field (7 bursts of instrument-shaped pink noise from −39 to −15 dBFS,
  K-weighted, mean of per-burst dB + 3 dB), so all formats land at the same
  level. `info.loudnessSource` says which. The measurement costs 1.75 s of audio
  through the model at load (20–150 ms); cache `info.loudnessDb` and pass it back
  as `loudnessDb` to skip it. `normalize: false` plays the raw model.
  AIDA-X `in_gain` / `out_gain` / `in_skip` and Proteus `skip` are applied as the
  files specify.
- **Sample rate.** NAM models declare their rate (`sample_rate`, default 48 kHz);
  AIDA-X files may carry `metadata.samplerate` (default 48 kHz); Proteus files
  have none and are treated as 44.1 kHz (the rate the Proteus plugin runs them
  at) unless `model_data.sample_rate` is present. When the model rate differs
  from the AudioContext rate, the worklet resamples in and out with a 64-tap
  Kaiser-windowed sinc (measured SNR 97–105 dB and 0.000 dB gain error from
  100 Hz to 15 kHz through a 48→44.1→48 kHz identity model). Added latency is
  `info.latencySamples` (71 samples ≈ 1.5 ms at 48 kHz). To avoid resampling,
  create the AudioContext at the model's rate.
- **Knobs.** Conditioned AIDA-X / Proteus models have extra network inputs;
  they appear in `info.params` (0..1, default 0.5; names from the file's
  metadata when present, else `Gain` for single-knob Proteus models and
  `Param 1`/`Param 2`). `setParam(index, value)` is smoothed per sample.
- **Swaps.** `load()`, `unload()` and `setSlimSize()` on a running context fade
  the current output out (256 samples), do the work, then fade in (1024 samples),
  so swaps do not click. Model parsing, prewarming and the loudness measurement
  run on the audio thread (as in neural-amp-modeler-wasm), so a load briefly
  stalls rendering of the whole context (load times in the table below). If the
  context is suspended or the node is not being rendered, the swap happens
  immediately (the main thread flushes it after 250 ms).
- **Prewarm.** NAM core prewarms on reset; RNN models run 2048 samples of
  silence (1 s when an AIDA-X file carries a settled initial state, which
  reproduces that state exactly).

### Where the assets come from

`RigEngine.attach()` needs two files next to `dist/index.js`: `rig-worklet.js`
(the processor, with the Emscripten glue bundled in) and `rig-engine.wasm`. By
default they are located with `new URL('./rig-worklet.js', import.meta.url)` and
`new URL('./rig-engine.wasm', import.meta.url)`, which Vite and webpack 5 detect
and emit as assets (checked with `vite build`). In Vite **dev** mode exclude the
package from dependency pre-bundling so `import.meta.url` still points into the
package:

```ts
// vite.config.ts
export default { optimizeDeps: { exclude: ['rig-engine'] } };
```

Otherwise (or with other setups), copy `node_modules/rig-engine/dist/rig-worklet.js`
and `rig-engine.wasm` to a public folder and pass its URL:

```ts
const engine = await RigEngine.attach(ctx, { assetBaseUrl: '/rig-engine/' });
```

Package exports: `rig-engine` (API), `rig-engine/rig-worklet.js`,
`rig-engine/rig-engine.wasm`, and `rig-engine/wasm` (the Emscripten factory with
the C API, for Node.js or offline use — see `src/ts/module.ts` and
`test/node/harness.mjs`).

### Cabinet IRs

`irGainDb(audioBuffer)` returns the gain in dB that brings an impulse response to
unity mean response between 100 Hz and 5 kHz (power averaged with equal weight
per octave, channels averaged). Use it with a `ConvolverNode` whose
`normalize = false` so cabinets swap at matching levels.

## Verification

`npm test` (Node, no browser) and `npm run test:browser`. Sample models are
downloaded from their public repositories (pinned commits) into the gitignored
`fixtures-cache/`; none are committed, because their licenses (CC BY-NC-ND,
GPL-3, unspecified) do not allow it or are unclear. Synthetic models for the
variants public files do not cover (GRU, stacked layers, two knobs, settled
state, `in_gain`/`out_gain`, Dense+tanh heads, 44.1 kHz AIDA-X, identity) are
generated by `test/reference/make_synthetic.py`.

| Test | Result |
|---|---|
| Smoke (`test/node/smoke.mjs`): 3 NAM + 1 NAM core, 2 AIDA-X, 6 Proteus real models + 6 synthetic; sine and guitar-like input; finite output, −40…−3 dBFS after normalization; knobs, slimming, unload, 44.1/96 kHz contexts, 9 kinds of bad files | all pass |
| Heap: 56 loads cycling all formats on one instance, plus failed loads | allocated bytes unchanged (278048 → 278056 B) |
| NAM vs `neural-amp-modeler-wasm@3.3.0` (both worklet bundles run unchanged in an emulated AudioWorkletGlobalScope; same model and input, full output incl. normalization, DC blocker and fade-in): deluxe A1, deluxe A2 full and slim 0, jcm A2, NAM core `lstm.nam`, `wavenet.nam`, `A2.nam`, `slimmable_container.nam` | **max \|diff\| = 0 (bit-identical)** on all 8; a control with a 9 dB gain difference is caught (max \|diff\| 0.42) |
| AIDA-X / Proteus vs an independent numpy float64 implementation of the LSTM/GRU + Dense forward pass (`test/reference/rnn_ref.py`), same input, knobs, prewarm | max \|diff\| ≤ **5.3e-6** (≤ −82 dB re output RMS) on 12 models; the numpy reference itself matches the AIDA-X trainer's embedded `input_batch`/`output_batch` to 1.4e-6 |
| — ill-conditioned model `ht1_GRU32` (GuitarML) | 4.7e-2 at one note onset; 1e-7 input noise moves the float64 reference itself by up to 4.9e-2 there (99.9th percentile of \|diff\| 4.9e-3) |
| Resampler, 48→44.1→48 kHz identity model, 100 Hz – 15 kHz | SNR 97.7–105.3 dB, gain error < 0.001 dB |
| Loudness estimate: synthetic stimulus vs the NAM trainer's own `loudness_input.wav` | within ~0.1 dB. Against the `loudness` stored in real `.nam` files: jcm −19.3 vs −20.3 dB; files from older trainer versions (deluxe) differ by ~2.7 dB because the trainer's procedure changed |
| Worklet (`test/node/worklet.mjs`): immediate and faded swaps, flush while suspended, knobs, errors, unload, destroy | all pass |
| Headless Chromium 158 (Playwright): one model of each format in a real `AudioContext` (Proteus resampled 44.1→48 kHz), knob, six swaps on a running node, bad file, unload, load while suspended, `irGainDb(AudioBuffer)` | all pass, outputs finite at −17…−20 dBFS |

### Performance

Time to process 1 s of 48 kHz audio in 128-sample blocks (RTF = time / 1 s;
below 1 is real time). Node 24 (V8), Apple M4 Pro, wasm SIMD, `-O3`, best of 21
runs on a machine that was busy with other work; expect a few times more on
phones. Load time includes parsing, prewarm and (for AIDA-X/Proteus) the
loudness measurement.

| Format | Model | ms per 1 s | RTF | Load (ms) |
|---|---|---:|---:|---:|
| NAM | WaveNet A1 standard (deluxe) | 185.0 | 0.185 | 65 |
| NAM | A2 SlimmableContainer, full (deluxe) | 154.1 | 0.154 | 56 |
| NAM | A2 SlimmableContainer, slim 0 (deluxe) | 20.3 | 0.020 | 37 |
| NAM | LSTM (core example) | 3.5 | 0.004 | 5 |
| AIDA-X | LSTM-12 (tw40 british lead) | 11.6 | 0.012 | 36 |
| AIDA-X | GRU-16 + 2 knobs, 44.1 kHz resampled (synthetic) | 16.3 | 0.016 | 31 |
| Proteus | LSTM-40 + knob, 44.1 kHz resampled (TS9) | 48.8 | 0.049 | 107 |
| Proteus | LSTM-20, 44.1 kHz resampled (NeuralPi BluesJR) | 21.4 | 0.021 | 41 |
| Proteus | GRU-64, 44.1 kHz resampled (muff) | 82.4 | 0.082 | 166 |

On a quieter run the A1 WaveNet took 105–108 ms and A2 full 86–105 ms. Through
the worklet, NAM speed is on par with neural-amp-modeler-wasm 3.3.0 (`-Os`
build): A2 full 104 vs 143 ms, A1 187 vs 175 ms in the same busy run
(`npm run bench`). Build variants measured: no SIMD is about 2× slower; `-Os` is
slower; Eigen through emulated SSE intrinsics speeds A2 up but slows
A1; RTNeural's fixed-size models were slower with Eigen and only ~20 % faster
with xsimd at 3× the binary size, so the dynamic Eigen backend is used.
`rig-engine.wasm` is 760 kB (272 kB gzipped).

## Build from source

```sh
git clone --recursive https://github.com/3x-haust/rig-engine && cd rig-engine
# (or: git submodule update --init --recursive; RTNeural's xsimd submodule is not needed)

# Emscripten, installed inside the repo (gitignored), nothing system-wide:
git clone https://github.com/emscripten-core/emsdk.git .emsdk
.emsdk/emsdk install latest && .emsdk/emsdk activate latest

npm install            # TypeScript + esbuild (dev only)
npm run build          # scripts/build-wasm.sh (emcmake + ninja) then scripts/build-js.mjs
```

Outputs, all committed: `dist/rig-engine.wasm` + `dist/rig-engine.mjs` (module
and Emscripten ES module factory), `dist/rig-worklet.js` (processor + glue,
self-contained), `dist/index.js` + `.d.ts` (API). Built with Emscripten 7.0.3,
`-O3 -msimd128 -fwasm-exceptions`, `ALLOW_MEMORY_GROWTH` (32 MB initial).

Tests:

```sh
python3 -m venv .venv && .venv/bin/pip install numpy   # numpy reference
npm run fixtures        # download sample models + neural-amp-modeler-wasm@3.3.0
npm test                # Node: smoke, worklet, NAM and RNN correctness, IR
npm run bench
# headless Chromium (playwright-core is not a dependency):
PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core CHROMIUM_PATH=/path/to/chrome npm run test:browser
```

Layout: `src/cpp/` engine (C API in `engine.cpp`, loaders in `nam_model.cpp`
and `rtn_models.cpp`, `resampler.h`, `loudness.h`), `src/ts/` API and worklet,
`test/` tests and the numpy reference, `third_party/` submodules.

## License

MIT (see `LICENSE`). The wasm contains NeuralAmpModelerCore (MIT), RTNeural
(BSD-3-Clause), Eigen (MPL-2.0) and nlohmann/json (MIT); see
`THIRD_PARTY_NOTICES.md`. The AIDA-X and Proteus plugins are GPL-3.0: their code
was read only to understand the file formats and none of it is included; the
loaders here are original. Model files keep their own licenses and are not
distributed with this package.
