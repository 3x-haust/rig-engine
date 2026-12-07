import type { ModelFormat } from './protocol.js';

/**
 * Detect a model file's format from its contents.
 * - NAM: `{ architecture, config, weights, ... }`
 * - Proteus / GuitarML: `{ model_data, state_dict }`
 * - AIDA-X (RTNeural keras-style): `{ in_shape, layers: [...] }`
 * Returns null for anything else (including invalid JSON).
 */
export function detectFormat(text: string): ModelFormat | null {
  let json: unknown;
  try {
    json = JSON.parse(stripBom(text));
  } catch {
    return null;
  }
  return detectFormatFromObject(json);
}

/** @internal */
export function detectFormatFromObject(json: unknown): ModelFormat | null {
  if (json === null || typeof json !== 'object' || Array.isArray(json)) return null;
  const o = json as Record<string, unknown>;
  if ('architecture' in o && 'config' in o && 'weights' in o) return 'nam';
  if ('model_data' in o && 'state_dict' in o) return 'proteus';
  if (Array.isArray(o.layers) && 'in_shape' in o) return 'aidax';
  return null;
}

/** @internal */
export function stripBom(text: string): string {
  return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
}
