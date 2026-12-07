// rig-engine AudioWorklet processor (bundled with the Emscripten glue). MIT; see THIRD_PARTY_NOTICES.md

// dist/rig-engine.mjs
async function createRigEngine(moduleArg = {}) {
  var Module = moduleArg, ENVIRONMENT_IS_WEB = !!globalThis.window, ENVIRONMENT_IS_WORKER = !!globalThis.WorkerGlobalScope, ENVIRONMENT_IS_NODE = globalThis.process?.versions?.node && globalThis.process?.type != "renderer";
  if (ENVIRONMENT_IS_NODE) {
    let { createRequire } = await import("node:module");
    var require2 = createRequire(import.meta.url);
  }
  var thisProgram = "./this.program", _scriptName = import.meta.url, scriptDirectory = "";
  function locateFile(path) {
    return Module.locateFile ? Module.locateFile(path, scriptDirectory) : scriptDirectory + path;
  }
  var readAsync, readBinary;
  if (ENVIRONMENT_IS_NODE) {
    var fs = require2("node:fs");
    _scriptName.startsWith("file:") && (scriptDirectory = require2("node:path").dirname(require2("node:url").fileURLToPath(_scriptName)) + "/"), readBinary = (filename) => {
      filename = isFileURI(filename) ? new URL(filename) : filename;
      var ret = fs.readFileSync(filename);
      return ret;
    }, readAsync = async (filename, binary = !0) => {
      filename = isFileURI(filename) ? new URL(filename) : filename;
      var ret = fs.readFileSync(filename, binary ? void 0 : "utf8");
      return ret;
    }, process.argv.length > 1 && (thisProgram = process.argv[1].replace(/\\/g, "/")), process.argv.slice(2);
  } else if (ENVIRONMENT_IS_WEB || ENVIRONMENT_IS_WORKER) {
    try {
      scriptDirectory = new URL(".", _scriptName).href;
    } catch {
    }
    ENVIRONMENT_IS_WORKER && (readBinary = (url) => {
      var xhr = new XMLHttpRequest();
      return xhr.open("GET", url, !1), xhr.responseType = "arraybuffer", xhr.send(null), new Uint8Array(xhr.response);
    }), readAsync = async (url) => {
      var response = await fetch(url, { credentials: "same-origin" });
      if (response.ok) return response.arrayBuffer();
      throw new Error(response.status + " : " + response.url);
    };
  }
  var out = console.log.bind(console), err = console.error.bind(console), wasmBinary, ABORT = !1, isFileURI = (filename) => filename.startsWith("file://"), runtimeInitialized = !1;
  function getMemoryBuffer() {
    return wasmMemory.buffer;
  }
  function updateMemoryViews() {
    if (!HEAP8?.buffer?.resizable) {
      var b = getMemoryBuffer();
      HEAP8 = new Int8Array(b), Module.HEAPU8 = HEAPU8 = new Uint8Array(b), new Int32Array(b), HEAPU32 = new Uint32Array(b), Module.HEAPF32 = new Float32Array(b);
    }
  }
  function preRun() {
  }
  function initRuntime() {
    runtimeInitialized = !0, wasmExports.j();
  }
  function postRun() {
  }
  function abort(what) {
    throw what = `Aborted(${what})`, err(what), ABORT = !0, what += ". Build with -sASSERTIONS for more info.", runtimeInitialized && ___trap(), new WebAssembly.RuntimeError(what);
  }
  var wasmBinaryFile;
  function findWasmBinary() {
    return Module.locateFile ? locateFile("rig-engine.wasm") : new URL("rig-engine.wasm", import.meta.url).href;
  }
  function getBinarySync(file) {
    if (file == wasmBinaryFile && wasmBinary) return new Uint8Array(wasmBinary);
    if (readBinary) return readBinary(file);
    throw "both async and sync fetching of the wasm failed";
  }
  async function getWasmBinary(binaryFile) {
    if (!wasmBinary) try {
      return await readAsync(binaryFile);
    } catch {
    }
    return getBinarySync(binaryFile);
  }
  async function instantiateArrayBuffer(binaryFile, imports) {
    try {
      var binary = await getWasmBinary(binaryFile), instance = await WebAssembly.instantiate(binary, imports);
      return instance;
    } catch (reason) {
      err(`failed to asynchronously prepare wasm: ${reason}`), abort(reason);
    }
  }
  async function instantiateAsync(binary, binaryFile, imports) {
    if (!binary && !ENVIRONMENT_IS_NODE) try {
      var response = fetch(binaryFile, { credentials: "same-origin" }), instantiationResult = await WebAssembly.instantiateStreaming(response, imports);
      return instantiationResult;
    } catch (reason) {
      err(`wasm streaming compile failed: ${reason}`), err("falling back to ArrayBuffer instantiation");
    }
    return instantiateArrayBuffer(binaryFile, imports);
  }
  function getWasmImports() {
    var imports = { a: wasmImports };
    return imports;
  }
  var HEAP8, HEAPU32, HEAPU8, stringToUTF8Array = (str, heap, outIdx, maxBytesToWrite) => {
    if (!(maxBytesToWrite > 0)) return 0;
    for (var startIdx = outIdx, endIdx = outIdx + maxBytesToWrite - 1, i = 0; i < str.length; ++i) {
      var u = str.codePointAt(i);
      if (u <= 127) {
        if (outIdx >= endIdx) break;
        heap[outIdx++] = u;
      } else if (u <= 2047) {
        if (outIdx + 1 >= endIdx) break;
        heap[outIdx++] = 192 | u >> 6, heap[outIdx++] = 128 | u & 63;
      } else if (u <= 65535) {
        if (outIdx + 2 >= endIdx) break;
        heap[outIdx++] = 224 | u >> 12, heap[outIdx++] = 128 | u >> 6 & 63, heap[outIdx++] = 128 | u & 63;
      } else {
        if (outIdx + 3 >= endIdx) break;
        heap[outIdx++] = 240 | u >> 18, heap[outIdx++] = 128 | u >> 12 & 63, heap[outIdx++] = 128 | u >> 6 & 63, heap[outIdx++] = 128 | u & 63, i++;
      }
    }
    return heap[outIdx] = 0, outIdx - startIdx;
  }, stringToUTF8 = (str, outPtr, maxBytesToWrite) => stringToUTF8Array(str, HEAPU8, outPtr, maxBytesToWrite), alignMemory = (size, alignment) => Math.ceil(size / alignment) * alignment, getHeapMax = () => 1073741824, growMemory = (size) => {
    var oldHeapSize = wasmMemory.buffer.byteLength, pages = (size - oldHeapSize + 65535) / 65536 | 0;
    try {
      return wasmMemory.grow(pages), updateMemoryViews(), 1;
    } catch {
    }
  }, ENV = {}, getExecutableName = () => thisProgram, getEnvStrings = () => {
    if (!getEnvStrings.strings) {
      var lang = (globalThis.navigator?.language ?? "C").replace("-", "_") + ".UTF-8", env = { USER: "web_user", LOGNAME: "web_user", PATH: "/", PWD: "/", HOME: "/home/web_user", LANG: lang, _: getExecutableName() };
      for (var x in ENV) ENV[x] === void 0 ? delete env[x] : env[x] = ENV[x];
      var strings = [];
      for (var x in env) strings.push(`${x}=${env[x]}`);
      getEnvStrings.strings = strings;
    }
    return getEnvStrings.strings;
  }, lengthBytesUTF8 = (str) => {
    for (var len = 0, i = 0; i < str.length; ++i) {
      var u = str.codePointAt(i);
      u <= 127 ? len++ : u <= 2047 ? len += 2 : u <= 65535 ? len += 3 : (len += 4, i++);
    }
    return len;
  }, bigintToI53Checked = (num) => num < -9007199254740992 || num > 9007199254740992 ? NaN : Number(num), UTF8Decoder = globalThis.TextDecoder && new TextDecoder(), findStringEnd = (heapOrArray, idx, maxBytesToRead, ignoreNul) => {
    var maxIdx = idx + maxBytesToRead;
    if (ignoreNul) return maxIdx;
    for (; heapOrArray[idx] && !(idx >= maxIdx); ) ++idx;
    return idx;
  }, UTF8ArrayToString = (heapOrArray, idx = 0, maxBytesToRead, ignoreNul) => {
    var endPtr = findStringEnd(heapOrArray, idx, maxBytesToRead, ignoreNul);
    if (endPtr - idx > 16 && heapOrArray.buffer && UTF8Decoder) return UTF8Decoder.decode(heapOrArray.subarray(idx, endPtr));
    for (var str = ""; idx < endPtr; ) {
      var u0 = heapOrArray[idx++];
      if (!(u0 & 128)) {
        str += String.fromCharCode(u0);
        continue;
      }
      var u1 = heapOrArray[idx++] & 63;
      if ((u0 & 224) == 192) {
        str += String.fromCharCode((u0 & 31) << 6 | u1);
        continue;
      }
      var u2 = heapOrArray[idx++] & 63;
      if ((u0 & 240) == 224 ? u0 = (u0 & 15) << 12 | u1 << 6 | u2 : u0 = (u0 & 7) << 18 | u1 << 12 | u2 << 6 | heapOrArray[idx++] & 63, u0 < 65536) str += String.fromCharCode(u0);
      else {
        var ch = u0 - 65536;
        str += String.fromCharCode(55296 | ch >> 10, 56320 | ch & 1023);
      }
    }
    return str;
  }, printCharBuffers = [null, [], []], printChar = (stream, curr) => {
    var buffer = printCharBuffers[stream];
    !curr || curr === 10 ? ((stream === 1 ? out : err)(UTF8ArrayToString(buffer)), buffer.length = 0) : buffer.push(curr);
  }, UTF8ToString_cache = {};
  Module.print && (out = Module.print), Module.printErr && (err = Module.printErr), Module.wasmBinary && (wasmBinary = Module.wasmBinary), Module.UTF8ToString = (ptr, maxBytesToRead, ignoreNul) => {
    var useCache = maxBytesToRead == null && ptr >= 1024 && ptr < 59076;
    if (useCache) {
      var rtn = UTF8ToString_cache[ptr];
      if (rtn != null) return rtn;
    }
    return rtn = ptr ? UTF8ArrayToString(HEAPU8, ptr, maxBytesToRead, ignoreNul) : "", useCache && (UTF8ToString_cache[ptr] = rtn), rtn;
  }, Module.stringToUTF8 = stringToUTF8, Module.lengthBytesUTF8 = lengthBytesUTF8;
  var ___trap, wasmMemory;
  function assignWasmExports(wasmExports2) {
    Module._rig_create = wasmExports2.k, Module._rig_destroy = wasmExports2.l, Module._rig_buffer = wasmExports2.m, Module._rig_process = wasmExports2.n, Module._rig_load = wasmExports2.o, Module._rig_unload = wasmExports2.p, Module._rig_has_model = wasmExports2.q, Module._rig_info = wasmExports2.r, Module._rig_set_param = wasmExports2.s, Module._rig_set_slim = wasmExports2.t, Module._rig_reset = wasmExports2.u, Module._rig_fade_out = wasmExports2.v, Module._rig_fade_in = wasmExports2.w, Module._rig_is_muted = wasmExports2.x, Module._rig_set_raw_output = wasmExports2.y, Module._rig_underruns = wasmExports2.z, Module._rig_detect = wasmExports2.A, Module._rig_last_error = wasmExports2.B, Module._rig_heap_used = wasmExports2.C, Module._rig_version = wasmExports2.D, Module._free = wasmExports2.E, Module._malloc = wasmExports2.F, ___trap = wasmExports2.G, wasmMemory = wasmExports2.i, wasmExports2.__indirect_function_table;
  }
  var wasmImports = { h: () => abort(""), g: (requestedSize) => {
    var oldSize = HEAPU8.length;
    requestedSize >>>= 0;
    var maxHeapSize = getHeapMax();
    if (requestedSize > maxHeapSize) return !1;
    for (var cutDown = 1; cutDown <= 4; cutDown *= 2) {
      var overGrownHeapSize = oldSize * (1 + 0.2 / cutDown);
      overGrownHeapSize = Math.min(overGrownHeapSize, requestedSize + 100663296);
      var newSize = Math.min(maxHeapSize, alignMemory(Math.max(requestedSize, overGrownHeapSize), 65536)), replacement = growMemory(newSize);
      if (replacement) return !0;
    }
    return !1;
  }, b: (__environ, environ_buf) => {
    var bufSize = 0, envp = 0;
    for (var string of getEnvStrings()) {
      var ptr = environ_buf + bufSize;
      HEAPU32[__environ + envp >> 2] = ptr, bufSize += stringToUTF8(string, ptr, 1 / 0) + 1, envp += 4;
    }
    return 0;
  }, c: (penviron_count, penviron_buf_size) => {
    var strings = getEnvStrings();
    HEAPU32[penviron_count >> 2] = strings.length;
    var bufSize = 0;
    for (var string of strings) bufSize += lengthBytesUTF8(string) + 1;
    return HEAPU32[penviron_buf_size >> 2] = bufSize, 0;
  }, d: () => 52, e: () => 52, f: function(fd, offset) {
    return offset = bigintToI53Checked(offset), 70;
  }, a: (fd, iov, iovcnt, pnum) => {
    for (var num = 0, i = 0; i < iovcnt; i++) {
      var ptr = HEAPU32[iov >> 2], len = HEAPU32[iov + 4 >> 2];
      iov += 8;
      for (var j = 0; j < len; j++) printChar(fd, HEAPU8[ptr + j]);
      num += len;
    }
    return HEAPU32[pnum >> 2] = num, 0;
  } }, wasmExports;
  return wasmExports = await (async function() {
    function receiveInstance(instance) {
      return wasmExports = instance.exports, assignWasmExports(wasmExports), updateMemoryViews(), wasmExports;
    }
    var info = getWasmImports(), instantiateWasm = Module.instantiateWasm;
    if (instantiateWasm) return new Promise((resolve) => {
      instantiateWasm(info, (inst, mod) => {
        resolve(receiveInstance(inst));
      });
    });
    wasmBinaryFile ?? (wasmBinaryFile = findWasmBinary());
    var result = await instantiateAsync(wasmBinary, wasmBinaryFile, info);
    return result.module, receiveInstance(result.instance);
  })(), await (async function() {
    !ABORT && (initRuntime(), Module.onRuntimeInitialized?.(), void 0);
  })(), Module;
}
var rig_engine_default = createRigEngine;

// src/ts/protocol.ts
var RIG_PROCESSOR_NAME = "rig-engine-processor";

// src/ts/worklet.ts
var QUANTUM = 128, FADE_OUT_FRAMES = 256, FLAG_NORMALIZE = 1, FLAG_LOUDNESS_GIVEN = 4, modulePromise = null, RigProcessor = class extends AudioWorkletProcessor {
  constructor() {
    super();
    this.module = null;
    this.id = 0;
    this.destroyed = !1;
    this.bufferPtr = 0;
    this.view = null;
    this.lastProcessFrame = -1;
    this.pending = [];
    this.fading = !1;
    this.port.onmessage = (event) => this.onMessage(event.data);
  }
  onMessage(msg) {
    if (msg.type === "set-param") {
      this.module && this.id > 0 && this.module._rig_set_param(this.id, msg.index | 0, +msg.value);
      return;
    }
    this.handle(msg);
  }
  async handle(req) {
    try {
      switch (req.type) {
        case "init": {
          if (modulePromise ?? (modulePromise = rig_engine_default({
            wasmBinary: req.wasmBytes,
            // Short-circuits the glue's URL resolution (Chromium's worklet scope has no URL).
            locateFile: (path) => path
          })), this.module = await modulePromise, this.id = this.module._rig_create(sampleRate, QUANTUM), this.id <= 0) throw new Error(this.lastError() || "could not create engine instance");
          this.bufferPtr = this.module._rig_buffer(this.id), this.respond(req.requestId);
          return;
        }
        case "load":
        case "unload":
        case "set-slim": {
          this.requireModule(), req.fade && this.lastProcessFrame >= 0 && currentFrame - this.lastProcessFrame <= QUANTUM * 4 || this.pending.length > 0 ? (this.pending.push(req), this.startFade()) : this.execute(req);
          return;
        }
        case "flush": {
          this.runPending(), this.respond(req.requestId);
          return;
        }
        case "reset": {
          this.requireModule()._rig_reset(this.id), this.respond(req.requestId);
          return;
        }
        case "destroy": {
          for (let op of this.pending) this.fail(op.requestId, "node disposed");
          this.pending = [], this.module && this.id > 0 && this.module._rig_destroy(this.id), this.id = 0, this.destroyed = !0, this.respond(req.requestId), this.port.onmessage = null;
          return;
        }
      }
    } catch (error) {
      this.fail(req.requestId, error instanceof Error ? error.message : String(error));
    }
  }
  startFade() {
    this.fading || !this.module || (this.fading = !0, this.module._rig_fade_out(this.id, FADE_OUT_FRAMES));
  }
  runPending() {
    let ops = this.pending;
    this.pending = [], this.fading = !1;
    for (let op of ops) this.execute(op);
  }
  execute(op) {
    let m = this.module;
    if (!m || this.id <= 0) {
      this.fail(op.requestId, "worklet not initialized");
      return;
    }
    try {
      if (op.type === "load") {
        let bytes = m.lengthBytesUTF8(op.text) + 1, ptr = m._malloc(bytes);
        if (!ptr) throw new Error("out of memory");
        m.stringToUTF8(op.text, ptr, bytes);
        let given = typeof op.loudnessDb == "number" && Number.isFinite(op.loudnessDb), flags = (op.normalize ? FLAG_NORMALIZE : 0) | (given ? FLAG_LOUDNESS_GIVEN : 0), ok = m._rig_load(this.id, ptr, op.slimSize, flags, given ? op.loudnessDb : 0);
        if (m._free(ptr), this.view = null, !ok)
          throw m._rig_fade_in(this.id), new Error(this.lastError() || "model load failed");
        this.respond(op.requestId, JSON.parse(m.UTF8ToString(m._rig_info(this.id))));
      } else op.type === "unload" ? (m._rig_unload(this.id), this.respond(op.requestId, null)) : (m._rig_set_slim(this.id, op.slimSize), m._rig_fade_in(this.id), this.respond(op.requestId));
    } catch (error) {
      this.fail(op.requestId, error instanceof Error ? error.message : String(error));
    }
  }
  lastError() {
    return this.module ? this.module.UTF8ToString(this.module._rig_last_error()) : "";
  }
  requireModule() {
    if (!this.module || this.id <= 0) throw new Error("worklet not initialized");
    return this.module;
  }
  respond(requestId, info) {
    let msg = { type: "response", requestId, ok: !0, ...info !== void 0 ? { info } : {} };
    this.port.postMessage(msg);
  }
  fail(requestId, error) {
    let msg = { type: "response", requestId, ok: !1, error };
    this.port.postMessage(msg);
  }
  heapView(m) {
    if (this.view === null || this.view.buffer !== m.HEAPF32.buffer) {
      let offset = this.bufferPtr >> 2;
      this.view = m.HEAPF32.subarray(offset, offset + QUANTUM);
    }
    return this.view;
  }
  process(inputs, outputs) {
    if (this.destroyed) return !1;
    this.lastProcessFrame = currentFrame;
    let output = outputs[0];
    if (!output || output.length === 0) return !0;
    let out = output[0], m = this.module;
    if (!m || this.id <= 0)
      return out.fill(0), !0;
    let input = inputs[0], inp = input && input.length > 0 ? input[0] : null, frames = out.length;
    for (let start = 0; start < frames; start += QUANTUM) {
      let n = Math.min(QUANTUM, frames - start), buf = this.heapView(m);
      if (inp !== null)
        if (n === QUANTUM && start === 0 && frames === QUANTUM) buf.set(inp);
        else for (let i = 0; i < n; i++) buf[i] = inp[start + i];
      else
        buf.fill(0, 0, n);
      if (m._rig_process(this.id, n), n === QUANTUM && start === 0 && frames === QUANTUM) out.set(buf);
      else for (let i = 0; i < n; i++) out[start + i] = buf[i];
    }
    for (let c = 1; c < output.length; c++) output[c].set(out);
    return this.pending.length > 0 && m._rig_is_muted(this.id) === 1 && this.runPending(), !0;
  }
};
registerProcessor(RIG_PROCESSOR_NAME, RigProcessor);
