// Download public sample models (pinned to commits) into fixtures-cache/ (gitignored).
// They are not redistributed in this repo: their licenses (CC BY-NC-ND, GPL-3,
// unspecified) do not allow it or are unclear. Also fetches the npm package
// neural-amp-modeler-wasm@3.3.0 used as the NAM reference, and generates the
// synthetic RNN models (test/reference/make_synthetic.py, needs numpy).
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const cache = path.join(root, 'fixtures-cache');

const NAMWASM = 'https://raw.githubusercontent.com/tone-3000/neural-amp-modeler-wasm/c907574c20216c33892142809f854f75f746ee23/ui/public/models';
const AIDALV2 = 'https://raw.githubusercontent.com/AidaDSP/aidadsp-lv2/4eb8ea7cd2813d0ed21897e824d46be5c297b2ee/models/deer%20ink%20studios';
const TONELIB = 'https://raw.githubusercontent.com/GuitarML/ToneLibrary/d32a73f59501713923a6e28cca3343db3470a9b8';
const AGM = 'https://raw.githubusercontent.com/GuitarML/Automated-GuitarAmpModelling/a0b05caa9066b094de5122222cca3dcb61ec48bd/Results';

export const FIXTURES = [
  // NAM (TONE3000 demo captures used by neural-amp-modeler-wasm)
  ['nam/deluxe-a1.nam', `${NAMWASM}/deluxe.nam`],
  ['nam/deluxe-a2.nam', `${NAMWASM}/deluxe-a2.nam`],
  ['nam/jcm-a2.nam', `${NAMWASM}/jcm.nam`],
  // AIDA-X (deer ink studios, CC BY-NC-ND 4.0)
  ['aidax/tw40_california_clean.json', `${AIDALV2}/tw40_california_clean_deerinkstudios.json`],
  ['aidax/tw40_british_lead.json', `${AIDALV2}/tw40_british_lead_deerinkstudios.json`],
  // Proteus / GuitarML (GPL-3 repositories)
  ['proteus/TS9_DriveKnob.json', `${TONELIB}/Proteus/TS9_DriveKnob.json`],
  ['proteus/BossMT2_PedalHighGain.json', `${TONELIB}/Proteus/BossMT2_PedalHighGain.json`],
  ['proteus/NeuralPi_BluesJR.json', `${TONELIB}/NeuralPi/BluesJR-FullD.json`],
  ['proteus/DS1_Parameterized_LSTM20_2knobs.json', `${AGM}/DS1_Parameterized-RNN3-DS1_Parameterized/model_best.json`],
  ['proteus/muff_GRU64.json', `${AGM}/muff-muff4/model_best.json`],
  ['proteus/ht1_GRU32.json', `${AGM}/ht1-ht13/model_best.json`],
];

async function fetchTo(rel, url) {
  const dest = path.join(cache, rel);
  if (existsSync(dest)) return;
  mkdirSync(path.dirname(dest), { recursive: true });
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  writeFileSync(dest, Buffer.from(await res.arrayBuffer()));
  console.log('fetched', rel);
}

export async function fetchFixtures() {
  mkdirSync(cache, { recursive: true });
  await Promise.all(FIXTURES.map(([rel, url]) => fetchTo(rel, url)));

  const npmDir = path.join(cache, 'npm');
  const pkg = path.join(npmDir, 'package/dist/engine/nam-worklet.js');
  if (!existsSync(pkg)) {
    mkdirSync(npmDir, { recursive: true });
    const out = execFileSync('npm', ['pack', 'neural-amp-modeler-wasm@3.3.0', '--pack-destination', npmDir, '--silent'], { encoding: 'utf8' }).trim();
    execFileSync('tar', ['-xzf', path.join(npmDir, out.split('\n').pop()), '-C', npmDir]);
    console.log('fetched neural-amp-modeler-wasm@3.3.0');
  }

  const synth = path.join(cache, 'synthetic');
  if (!existsSync(path.join(synth, 'manifest.json'))) {
    const py = existsSync(path.join(root, '.venv/bin/python')) ? path.join(root, '.venv/bin/python') : 'python3';
    execFileSync(py, ['-I', path.join(root, 'test/reference/make_synthetic.py'), synth], { stdio: 'inherit' });
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await fetchFixtures();
  console.log('fixtures ready in', cache);
}
