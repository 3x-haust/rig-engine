import type { ModelFormat } from './protocol.js';
/**
 * Detect a model file's format from its contents.
 * - NAM: `{ architecture, config, weights, ... }`
 * - Proteus / GuitarML: `{ model_data, state_dict }`
 * - AIDA-X (RTNeural keras-style): `{ in_shape, layers: [...] }`
 * Returns null for anything else (including invalid JSON).
 */
export declare function detectFormat(text: string): ModelFormat | null;
