// Build the JS side of dist/: tsc (ESM + .d.ts) and the self-contained worklet bundle.
// Requires dist/rig-engine.{mjs,wasm} from scripts/build-wasm.sh.
import { execFileSync } from 'node:child_process';
import { existsSync, writeFileSync, rmSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');
for (const f of ['rig-engine.mjs', 'rig-engine.wasm']) {
  if (!existsSync(path.join(dist, f))) throw new Error(`dist/${f} missing: run scripts/build-wasm.sh first`);
}
const tsc = path.join(root, 'node_modules/typescript/bin/tsc');
execFileSync(process.execPath, [tsc, '-p', 'tsconfig.worklet.json'], { cwd: root, stdio: 'inherit' });
for (const f of ['index', 'engine', 'detect', 'ir', 'protocol', 'module']) {
  for (const ext of ['.js', '.d.ts']) rmSync(path.join(dist, f + ext), { force: true });
}
execFileSync(process.execPath, [tsc, '-p', 'tsconfig.json'], { cwd: root, stdio: 'inherit' });
rmSync(path.join(dist, 'capture'), { recursive: true, force: true });
execFileSync(process.execPath, [tsc, '-p', 'tsconfig.capture.json'], { cwd: root, stdio: 'inherit' });

await build({
  entryPoints: [path.join(root, 'src/ts/worklet.ts')],
  outfile: path.join(dist, 'rig-worklet.js'),
  bundle: true,
  format: 'esm',
  target: 'es2020',
  platform: 'neutral',
  external: ['node:*'],
  minifySyntax: true,
  legalComments: 'none',
  banner: { js: '// rig-engine AudioWorklet processor (bundled with the Emscripten glue). MIT; see THIRD_PARTY_NOTICES.md' },
  logLevel: 'warning',
});

writeFileSync(
  path.join(dist, 'rig-engine.d.mts'),
  `import type { CreateRigEngine } from './module.js';
export type { RigModule, RigModuleOptions, CreateRigEngine } from './module.js';
/** Emscripten factory for the engine's C API (Node.js or a browser main thread/worker). */
declare const createRigEngine: CreateRigEngine;
export default createRigEngine;
`,
);
console.log('built dist/index.js, dist/rig-worklet.js, dist/capture/, typings');
