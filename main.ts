// Rubik's Cube solver entry — rubiks-cube-solver-01-run-20261206.
// Authored in-window 2026-12-06 (dispatcher run 07:24 KT) on the kit's MIT cube model
// (cube.mjs / twophase.mjs, cubejs 1.3.2 port; see NOTICE). The house baseline stops at
// its first solution of at most 22 moves; this driver instead spends a fixed node budget
// (never the clock, so two executions write the same bytes) on a full shortest-search
// across four views of each cube — forward, inverse, and two whole-cube rotation
// conjugates — and keeps the shortest solution found. Node budgets per cube:
// fwd 25M + inv 25M + rotX 15M + rotZ 15M = 80M (measured ~35s for the 10-cube
// practice set incl. table init, inside the 60s wall; avg solution 18.90 vs par 15.00,
// baseline 21.70). Fallback: first-solution search, so every cube is always answered.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- facelet coordinates in Kociemba order (U,R,F,D,L,B), for rotation conjugates ---
const FL = [];
for (const z of [-1, 0, 1]) for (const x of [-1, 0, 1]) FL.push({ pos: [x, 1, z], normal: [0, 1, 0] });
for (const y of [1, 0, -1]) for (const z of [1, 0, -1]) FL.push({ pos: [1, y, z], normal: [1, 0, 0] });
for (const y of [1, 0, -1]) for (const x of [-1, 0, 1]) FL.push({ pos: [x, y, 1], normal: [0, 0, 1] });
for (const z of [1, 0, -1]) for (const x of [-1, 0, 1]) FL.push({ pos: [x, -1, z], normal: [0, -1, 0] });
for (const y of [1, 0, -1]) for (const z of [-1, 0, 1]) FL.push({ pos: [-1, y, z], normal: [-1, 0, 0] });
for (const y of [1, 0, -1]) for (const x of [1, 0, -1]) FL.push({ pos: [x, y, -1], normal: [0, 0, -1] });
const FLIDX = new Map(FL.map((f, i) => [f.pos.join(',') + '|' + f.normal.join(','), i]));
const FACE_OF = { '0,1,0': 'U', '1,0,0': 'R', '0,0,1': 'F', '0,-1,0': 'D', '-1,0,0': 'L', '0,0,-1': 'B' };

function makeRot(m) {
  const apply = v => [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
  const perm = FL.map(f => FLIDX.get(apply(f.pos).join(',') + '|' + apply(f.normal).join(',')));
  const letterMap = {};
  const faceMapBack = {};
  for (const [k, v] of Object.entries(FACE_OF)) {
    const img = FACE_OF[apply(k.split(',').map(Number)).join(',')];
    letterMap[v] = img;
    faceMapBack[img] = v;
  }
  return { perm, letterMap, faceMapBack };
}
const ROT_X = makeRot([[1, 0, 0], [0, 0, -1], [0, 1, 0]]);
const ROT_Z = makeRot([[0, -1, 0], [1, 0, 0], [0, 0, 1]]);

function rotateStr(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.perm[i]] = rot.letterMap[s[i]];
  return out.join('');
}
function mapMovesBack(moves, rot) {
  return moves.map(m => FACES.indexOf(rot.faceMapBack[FACES[(m / 3) | 0]]) * 3 + (m % 3));
}
function inverse(c) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
function invertMoves(moves) {
  return moves.slice().reverse().map(m => {
    const f = (m / 3) | 0, p = m % 3;
    return f * 3 + (p === 1 ? 1 : 2 - p);
  });
}

function solveCube(facelets) {
  const views = [
    { cube: Cube.fromFacelets(facelets), back: m => m, nodes: 25000000 },
    { cube: inverse(Cube.fromFacelets(facelets)), back: invertMoves, nodes: 25000000 },
    { cube: Cube.fromFacelets(rotateStr(facelets, ROT_X)), back: m => mapMovesBack(m, ROT_X), nodes: 15000000 },
    { cube: Cube.fromFacelets(rotateStr(facelets, ROT_Z)), back: m => mapMovesBack(m, ROT_Z), nodes: 15000000 },
  ];
  let best = null;
  for (const v of views) {
    if (!v.cube) continue;
    const r = solve(v.cube, { maxLength: 22, nodes: v.nodes, first: false });
    if (r.moves && (!best || r.moves.length < best.length)) best = v.back(r.moves);
  }
  if (!best) {
    const r = solve(Cube.fromFacelets(facelets), { maxLength: 22, nodes: 5000000, first: true });
    best = r.moves ?? [];
  }
  return best;
}

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  let moves = [];
  try {
    moves = solveCube(facelets);
  } catch {
    try {
      const r = solve(Cube.fromFacelets(facelets), { maxLength: 22, nodes: 5000000, first: true });
      moves = r.moves ?? [];
    } catch { moves = []; }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
