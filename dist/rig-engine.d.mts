import type { CreateRigEngine } from './module.js';
export type { RigModule, RigModuleOptions, CreateRigEngine } from './module.js';
/** Emscripten factory for the engine's C API (Node.js or a browser main thread/worker). */
declare const createRigEngine: CreateRigEngine;
export default createRigEngine;
