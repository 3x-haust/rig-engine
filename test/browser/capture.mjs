// Headless Chromium: WebGPU trainer parity with the CPU pass, training speed and
// quality on a synthetic drive, and the exported model in the real engine.
//   PLAYWRIGHT_CORE=... CHROMIUM_PATH=... node test/browser/capture.mjs [--quick]
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const require = createRequire(import.meta.url);
const pwPath = process.env.PLAYWRIGHT_CORE ? path.join(process.env.PLAYWRIGHT_CORE, 'index.js') : require.resolve('playwright-core');
const pw = await import(pathToFileURL(pwPath).href);
const chromium = pw.chromium ?? pw.default.chromium;
const quick = process.argv.includes('--quick');
const only = process.argv.find((a) => a.startsWith('--only='))?.slice(7);

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const file = path.join(root, decodeURIComponent(url.pathname === '/' ? '/test/browser/capture.html' : url.pathname));
  if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream' });
  createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
  args: ['--autoplay-policy=no-user-gesture-required', '--enable-unsafe-webgpu', '--use-angle=metal'],
});
let failed = 0;
const check = (ok, msg) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`);
  if (!ok) failed++;
};
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`[pageerror] ${e.message}`));
  page.on('console', (m) => m.type() === 'error' && console.log(`[console] ${m.text()}`));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.ready, null, { timeout: 20000 });
  const run = (fn, arg) => page.evaluate(([f, a]) => window[f](a), [fn, arg]);
  if (!only || only === 'parity') {
    for (const shape of [{ hidden: 8, inputs: 1, skip: true }, { hidden: 16, inputs: 2, skip: true }, { hidden: 40, inputs: 3, skip: false }]) {
      const r = await run('parity', shape);
      if (r.error) { check(false, r.error); break; }
      check(r.relErr < 1e-3 && r.fwdMax < 1e-4, `GPU vs CPU gradient LSTM-${shape.hidden} ${shape.inputs} in: rel err ${r.relErr.toExponential(2)}, forward max diff ${r.fwdMax.toExponential(2)}, sse ${r.sseGpu.toFixed(4)} vs ${r.sseCpu.toFixed(4)} (${r.adapter})`);
    }
  }
  const custom = process.argv.find((a) => a.startsWith('--configs='));
  const trains = custom ? JSON.parse(custom.slice(10)) : quick
    ? [{ hidden: 16, steps: 300 }]
    : [
        { hidden: 16, steps: 1500 },
        { hidden: 32, steps: 1500 },
        { hidden: 40, steps: 1500 },
        { hidden: 24, steps: 2000, knob: true },
        { hidden: 16, steps: 150, batch: 8, backend: 'cpu', kind: 'short' },
      ];
  if (!only || only === 'train') {
    for (const t of trains) {
      const r = await page.evaluate((a) => window.train(a), t);
      console.log(`  ${JSON.stringify(t)}\n  ${r.backend} ${r.device} LSTM-${t.hidden}${t.knob ? ' +knob' : ''} batch ${r.batch} x ${t.steps} steps: ${r.secs.toFixed(1)} s, val ESR ${r.esr.toFixed(4)}${t.knob ? ` per knob ${r.perPass.map((v) => v.toFixed(4)).join('/')}` : ''}`);
      for (const l of r.log) console.log(`    ${l}`);
      const engine = Object.entries(r.engineEsr).map(([k, v]) => `${k}: ${v.toFixed(4)}`).join(', ');
      check(r.info.format === 'aidax', `exported ${r.info.arch} (${(r.bytes / 1024).toFixed(0)} kB) loads in RigEngine, params [${r.info.params.join(', ')}], engine ESR vs target ${engine}`);
      if (r.backend === 'webgpu' && t.steps >= 1000) check(r.esr < 0.05, `mild drive ESR < 0.05: ${r.esr.toFixed(4)}`);
    }
  }
} finally {
  await browser.close();
  server.close();
}
console.log(failed ? `\n${failed} FAILED` : '\nall passed');
process.exit(failed ? 1 : 0);
