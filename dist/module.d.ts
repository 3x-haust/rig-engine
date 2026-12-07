/** The Emscripten module (dist/rig-engine.mjs) C API. All pointers are byte offsets. */
export interface RigModule {
    HEAPF32: Float32Array;
    HEAPU8: Uint8Array;
    _malloc(size: number): number;
    _free(ptr: number): void;
    lengthBytesUTF8(str: string): number;
    stringToUTF8(str: string, ptr: number, maxBytes: number): void;
    UTF8ToString(ptr: number): string;
    /** Create an instance; returns id > 0 (0 on error). */
    _rig_create(sampleRate: number, maxFrames: number): number;
    _rig_destroy(id: number): void;
    /** Pointer to the in-place buffer of maxFrames floats. */
    _rig_buffer(id: number): number;
    _rig_process(id: number, frames: number): void;
    /**
     * Load a model (UTF-8 JSON at textPtr). Returns 1/0 (see _rig_last_error).
     * flags: 1 = normalize loudness, 2 = measure loudness even if the file has it,
     * 4 = use loudnessDb instead of measuring (files without loudness metadata).
     */
    _rig_load(id: number, textPtr: number, slimSize: number, flags: number, loudnessDb: number): number;
    _rig_unload(id: number): void;
    _rig_has_model(id: number): number;
    /** Pointer to a JSON string (ModelInfo, or "null"). */
    _rig_info(id: number): number;
    _rig_set_param(id: number, index: number, value: number): void;
    _rig_set_slim(id: number, size: number): void;
    _rig_reset(id: number): void;
    _rig_fade_out(id: number, frames: number): void;
    _rig_fade_in(id: number): void;
    _rig_is_muted(id: number): number;
    /** Test hook: bypass loudness normalization and the DC blocker. */
    _rig_set_raw_output(id: number, raw: number): void;
    _rig_underruns(id: number): number;
    /** 0 unknown, 1 nam, 2 aidax, 3 proteus. */
    _rig_detect(textPtr: number): number;
    _rig_last_error(): number;
    /** Bytes currently allocated on the wasm heap. */
    _rig_heap_used(): number;
    _rig_version(): number;
}
export interface RigModuleOptions {
    wasmBinary?: ArrayBuffer | Uint8Array;
    locateFile?: (path: string, prefix: string) => string;
}
export type CreateRigEngine = (options?: RigModuleOptions) => Promise<RigModule>;
