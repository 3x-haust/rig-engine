// Runs every Node test (fetching fixtures first). Exit code != 0 on any failure.
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { fetchFixtures } from '../../scripts/fetch-fixtures.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
await fetchFixtures();
let failed = 0;
for (const t of ['smoke.mjs', 'worklet.mjs', 'correct-nam.mjs', 'correct-rnn.mjs', 'ir.mjs']) {
  console.log(`\n=== ${t}`);
  const r = spawnSync(process.execPath, [path.join(here, t)], { stdio: 'inherit' });
  if (r.status !== 0) failed++;
}
console.log(failed ? `\n${failed} test file(s) failed` : '\nall Node tests passed');
process.exit(failed ? 1 : 0);
